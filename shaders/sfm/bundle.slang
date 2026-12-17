// Bundle adjustment after Keystone (keystone_sfm.gpu.bundle, MIT): soft-L1 residuals and their
// Jacobians, the normal equations, the Schur complement of the points, and either its dense
// Cholesky solve or, as Keystone above its dense size, conjugate gradients on the implicit Schur
// complement with the block-Jacobi preconditioner.
//
// Observations are sorted by point. A camera-side column of an observation is one of its pose
// (w, t about the pivot) or free intrinsics; its row in the reduced system is in pose_rows /
// camera_rows, or -1 when constant. The reduced system is Jacobi-scaled (rows by
// 1 / sqrt(U_jj + damping_j), so every entry is at most about 1) and summed in fixed point,
// which makes it exact and independent of the order of the atomics. `real` is double where the
// device has it: V^-1 of nearly two-view points makes U - W V^-1 W^T cancel far below float.

#include "sfm/camera.slang"

static const uint MAX_D = 18;
static const uint MAX_BLOCK = 12;
static const uint GROUP = 128;

static const float DENSE_SCALE = 1099511627776.0;

#include "common/df64.slang"

#if defined(SFM_DF64)
// fp64 emulation (fp32 pairs, same 8-byte layout) where the device has no fp64 at all.
typealias real = df64;
typealias real2 = df64_2;
typealias real3 = df64_3;
typealias real3x3 = df64_mat3;
#elif defined(SFM_NO_DOUBLE)
typealias real = float;
typealias real3 = float3;
typealias real3x3 = float3x3;
typealias real2 = vector<real, 2>;
#else
typealias real = double;
typealias real3 = double3;
typealias real3x3 = double3x3;
typealias real2 = vector<real, 2>;
#endif

// Products written out: DXIL has no double dot.
real rdot(real3 a, real3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
real rdot(real2 a, real2 b) { return a.x * b.x + a.y * b.y; }

#if defined(SFM_DF64)
// The matrices are all symmetric (V, its inverse, the Schur blocks), so rows and columns
// interchange freely; the wrappers hide the layout difference from the native types.
real3x3 rmat3(real m00, real m01, real m02, real m10, real m11, real m12, real m20, real m21, real m22)
{
    return df64_mat3_make(m00, m01, m02, m10, m11, m12, m20, m21, m22);
}
real rmat_at(real3x3 m, uint i, uint j) { return df64_mat3_at(m, i, j); }
void rmat_add(inout real3x3 m, uint i, uint j, real v) { df64_mat3_set(m, i, j, df64_mat3_at(m, i, j) + v); }
real3x3 rmat_div(real3x3 m, real s) { return df64_mat3_div(m, s); }
real3 rmul(real3x3 m, real3 v) { return df64_mat3_mul(m, v); }
#else
real3x3 rmat3(real m00, real m01, real m02, real m10, real m11, real m12, real m20, real m21, real m22)
{
    return real3x3(m00, m01, m02, m10, m11, m12, m20, m21, m22);
}
real rmat_at(real3x3 m, uint i, uint j) { return m[j][i]; }  // m[j] is column j; matrices are symmetric
void rmat_add(inout real3x3 m, uint i, uint j, real v) { m[j][i] += v; }
real3x3 rmat_div(real3x3 m, real s) { return m / s; }
real3 rmul(real3x3 m, real3 v) { return real3(rdot(m[0], v), rdot(m[1], v), rdot(m[2], v)); }
#endif

#if defined(SFM_DF64)
real2 rsplat2(float v) { real r = real(v); return real2(r, r); }
real3 rsplat3(float v) { real r = real(v); return real3(r, r, r); }
#else
real2 rsplat2(float v) { return real2(v); }
real3 rsplat3(float v) { return real3(v); }
#endif

#if defined(SFM_DF64)
int64_t rtoi64(real x) { return df64_to_int64(x); }
real rfromi64(int64_t v) { return df64_from_int64(v); }
#else
int64_t rtoi64(real x) { return int64_t(x); }
real rfromi64(int64_t v) { return real(v); }
#endif

// min/max/abs/clamp through the comparison operators, valid in every real mode.
real rmin(real a, real b) { return a < b ? a : b; }
real rmax(real a, real b) { return a > b ? a : b; }
real rabs(real a) { return a < real(0.0) ? -a : a; }
real rclamp(real x, real lo, real hi) { return rmin(rmax(x, lo), hi); }

struct Columns
{
    int rows[MAX_D];
};

Columns columnsOf(StructuredBuffer<int> pose_rows, StructuredBuffer<int> camera_rows,
                  StructuredBuffer<uint> obs_index, StructuredBuffer<uint> image_camera, uint o, uint free_count)
{
    Columns c;
    uint image = obs_index[2 * o];
    uint camera = image_camera[image];
    [ForceUnroll]
    for (uint k = 0; k < MAX_D; k++)
        c.rows[k] = -1;
    for (uint k = 0; k < 6; k++)
        c.rows[k] = pose_rows[image * 6 + k];
    for (uint k = 0; k < free_count; k++)
        c.rows[6 + k] = camera_rows[camera * free_count + k];
    return c;
}

// --- linearization --------------------------------------------------------------------------

// Weighted residual (2), d residual / camera columns (2 x D) and / point (2 x 3) per observation.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void linearize(
    uint3 tid: SV_DispatchThreadID,
    StructuredBuffer<float> params,
    StructuredBuffer<float> poses,
    StructuredBuffer<float> points,
    StructuredBuffer<uint> obs_index,
    StructuredBuffer<float2> obs_xy,
    StructuredBuffer<uint> obs_face,
    StructuredBuffer<uint> image_camera,
    StructuredBuffer<uint> free_params,
    RWStructuredBuffer<float2> res,
    RWStructuredBuffer<float> jc,
    RWStructuredBuffer<float> jp,
    RWStructuredBuffer<float> cost,
    uniform float3 pivot,
    uniform uint faces,
    uniform uint model,
    uniform uint free_count,
    uniform uint count)
{
    uint o = tid.x;
    if (o >= count) return;
    uint point = obs_index[2 * o + 1];
    Observation ob = observe(params, poses, points, obs_index, obs_xy, obs_face, image_camera, faces, model, o);
    float squared = dot(ob.residual, ob.residual);
    float weight = rsqrt(sqrt(1.0 + squared));
    cost[o] = squared / (sqrt(1.0 + squared) + 1.0);
    res[o] = ob.residual * weight;

    float3 x_lo;
    float3 x_hi = loadPair(points, point * POINT_STRIDE, x_lo);
    float3 lever = mul(ob.rotation, x_hi - pivot);
    float2x3 dp = ob.projection.dp * weight;
    float2x3 dpoint = mul(dp, ob.rotation);
    float2x3 drot = mul(dp, -skew(lever));
    uint width = 6u + free_count;
    [ForceUnroll]
    for (uint row = 0; row < 2; row++)
    {
        uint base = (2u * o + row) * width;
        [ForceUnroll]
        for (uint j = 0; j < 3; j++)
        {
            jc[base + j] = drot[row][j];
            jc[base + 3u + j] = dp[row][j];
            jp[(2u * o + row) * 3u + j] = dpoint[row][j];
        }
        for (uint j = 0; j < free_count; j++)
            jc[base + 6u + j] = ob.projection.dparams[free_params[j]][row] * weight;
    }
}

// Per point: V = sum Jp^T Jp (xx, xy, xz, yy, yz, zz) and g_x = sum Jp^T r.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void pointBlocks(
    uint3 tid: SV_DispatchThreadID,
    StructuredBuffer<uint> point_ptr,
    StructuredBuffer<float2> res,
    StructuredBuffer<float> jp,
    RWStructuredBuffer<real> v,
    RWStructuredBuffer<real> g_x,
    uniform uint count)
{
    uint p = tid.x;
    if (p >= count) return;
    real a[6] = { 0, 0, 0, 0, 0, 0 };
    real3 g = rsplat3(0.0);
    for (uint o = point_ptr[p]; o < point_ptr[p + 1]; o++)
    {
        real3 j0 = real3(real(jp[6 * o]), real(jp[6 * o + 1]), real(jp[6 * o + 2]));
        real3 j1 = real3(real(jp[6 * o + 3]), real(jp[6 * o + 4]), real(jp[6 * o + 5]));
        real2 r = real2(real(res[o].x), real(res[o].y));
        a[0] += j0.x * j0.x + j1.x * j1.x;
        a[1] += j0.x * j0.y + j1.x * j1.y;
        a[2] += j0.x * j0.z + j1.x * j1.z;
        a[3] += j0.y * j0.y + j1.y * j1.y;
        a[4] += j0.y * j0.z + j1.y * j1.z;
        a[5] += j0.z * j0.z + j1.z * j1.z;
        g += j0 * r.x + j1 * r.y;
    }
    [ForceUnroll]
    for (uint k = 0; k < 6; k++)
        v[6 * p + k] = a[k];
    g_x[3 * p] = g.x;
    g_x[3 * p + 1] = g.y;
    g_x[3 * p + 2] = g.z;
}

real3x3 symmetric(StructuredBuffer<real> v, uint p)
{
    real a = v[6 * p], b = v[6 * p + 1], c = v[6 * p + 2];
    real d = v[6 * p + 3], e = v[6 * p + 4], f = v[6 * p + 5];
    return rmat3(a, b, c, b, d, e, c, e, f);
}

real lmDiagonal(real diag)
{
    real scale = real(1.0 + sqrt(max(float(diag), 0.0)));
    return rclamp(diag / (scale * scale), real(1e-6), real(1e32)) * scale * scale;
}

real3 loadVector(StructuredBuffer<real> buffer, uint p)
{
    return real3(buffer[3 * p], buffer[3 * p + 1], buffer[3 * p + 2]);
}

// --- per-image reductions over the camera columns --------------------------------------------

static const uint PART_GROUP = 64;
groupshared real _sums[PART_GROUP * MAX_D * 2];

// Workgroup q reduces over part q, at most PART_GROUP * k observations of one image: its D column
// sums of J^T t, and of J_k^2 in mode 0, where t is the residual (mode 0), Jp V^-1 g_x (mode 1) or
// f (mode 2, the implicit Schur product).
[shader("compute")]
[numthreads(PART_GROUP, 1, 1)]
void partReduce(
    uint3 gid: SV_GroupID,
    uint lid: SV_GroupIndex,
    StructuredBuffer<uint> part_ptr,
    StructuredBuffer<uint> image_obs,
    StructuredBuffer<uint> obs_index,
    StructuredBuffer<float2> res,
    StructuredBuffer<float> jc,
    StructuredBuffer<float> jp,
    StructuredBuffer<real> y,
    StructuredBuffer<real> f,
    RWStructuredBuffer<real> partial,
    uniform uint free_count,
    uniform uint mode)
{
    uint q = gid.x;
    uint width = 6u + free_count;
    real acc[MAX_D], sq[MAX_D];
    [ForceUnroll]
    for (uint k = 0; k < MAX_D; k++)
    {
        acc[k] = real(0.0);
        sq[k] = real(0.0);
    }
    for (uint i = part_ptr[q] + lid; i < part_ptr[q + 1]; i += PART_GROUP)
    {
        uint o = image_obs[i];
        real2 t;
        if (mode == 0u)
            t = real2(real(res[o].x), real(res[o].y));
        else if (mode == 2u)
            t = real2(f[2 * o], f[2 * o + 1]);
        else
        {
            real3 yp = loadVector(y, obs_index[2 * o + 1]);
            t = real2(rdot(real3(real(jp[6 * o]), real(jp[6 * o + 1]), real(jp[6 * o + 2])), yp),
                      rdot(real3(real(jp[6 * o + 3]), real(jp[6 * o + 4]), real(jp[6 * o + 5])), yp));
        }
        uint base = 2u * o * width;
        [ForceUnroll]
        for (uint k = 0; k < MAX_D; k++)
        {
            if (k < width)
            {
                real j0 = real(jc[base + k]), j1 = real(jc[base + width + k]);
                acc[k] += j0 * t.x + j1 * t.y;
                sq[k] += j0 * j0 + j1 * j1;
            }
        }
    }
    [ForceUnroll]
    for (uint k = 0; k < MAX_D; k++)
    {
        _sums[(2 * k) * PART_GROUP + lid] = acc[k];
        _sums[(2 * k + 1) * PART_GROUP + lid] = sq[k];
    }
    for (uint step = PART_GROUP / 2; step > 0; step >>= 1)
    {
        GroupMemoryBarrierWithGroupSync();
        if (lid < step)
            for (uint k = 0; k < 2 * width; k++)
                _sums[k * PART_GROUP + lid] += _sums[k * PART_GROUP + lid + step];
    }
    GroupMemoryBarrierWithGroupSync();
    if (lid < 2 * width)
        partial[2 * q * width + lid] = _sums[lid * PART_GROUP];
}

// One thread per row of the reduced system: the sum over its parts (an image's for a pose row, a
// camera's images' for an intrinsics row), in a fixed order. Mode 0 writes g_y and diag_y; mode 1
// rhs = -g_y + sum.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void partFinish(
    uint3 tid: SV_DispatchThreadID,
    StructuredBuffer<uint> row_ptr,
    StructuredBuffer<uint> row_parts,
    StructuredBuffer<uint> row_column,
    StructuredBuffer<real> partial,
    RWStructuredBuffer<real> g_y,
    RWStructuredBuffer<float> diag_y,
    RWStructuredBuffer<real> rhs,
    uniform uint free_count,
    uniform uint mode,
    uniform uint size)
{
    uint row = tid.x;
    if (row >= size) return;
    uint width = 6u + free_count;
    uint k = row_column[row];
    real acc = real(0.0), sq = real(0.0);
    for (uint i = row_ptr[row]; i < row_ptr[row + 1]; i++)
    {
        uint q = row_parts[i];
        acc += partial[2 * q * width + 2 * k];
        sq += partial[2 * q * width + 2 * k + 1];
    }
    if (mode == 0u)
    {
        g_y[row] = acc;
        diag_y[row] = float(sq);
    }
    else
        rhs[row] = -g_y[row] + acc;
}

// --- the reduced camera system --------------------------------------------------------------

// Row scale and damping of the camera rows: damp = lm_diagonal(diag) / radius.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void rowScale(
    uint3 tid: SV_DispatchThreadID,
    StructuredBuffer<float> diag_y,
    RWStructuredBuffer<float> damp_y,
    RWStructuredBuffer<float> scale,
    uniform float inv_radius,
    uniform uint size)
{
    uint i = tid.x;
    if (i >= size) return;
    real damp = lmDiagonal(real(diag_y[i])) * real(inv_radius);
    damp_y[i] = float(damp);
    scale[i] = rsqrt(float(real(diag_y[i]) + damp));
}

// Per point: V^-1 of the damped V (by the adjugate, as Keystone), and y = V^-1 g_x; zero for
// points without observations.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void pointSolve(
    uint3 tid: SV_DispatchThreadID,
    StructuredBuffer<real> v,
    StructuredBuffer<real> g_x,
    RWStructuredBuffer<real> v_inv,
    RWStructuredBuffer<real> y,
    RWStructuredBuffer<uint> flags,
    uniform float inv_radius,
    uniform uint count)
{
    uint p = tid.x;
    if (p >= count) return;
    real3x3 m = symmetric(v, p);
    if (rmat_at(m, 0, 0) == real(0.0) && rmat_at(m, 1, 1) == real(0.0) && rmat_at(m, 2, 2) == real(0.0))
    {
        [ForceUnroll]
        for (uint k = 0; k < 9; k++)
            v_inv[9 * p + k] = real(0.0);
        y[3 * p] = real(0.0);
        y[3 * p + 1] = real(0.0);
        y[3 * p + 2] = real(0.0);
        return;
    }
    real damping = real(inv_radius);
    rmat_add(m, 0, 0, lmDiagonal(rmat_at(m, 0, 0)) * damping);
    rmat_add(m, 1, 1, lmDiagonal(rmat_at(m, 1, 1)) * damping);
    rmat_add(m, 2, 2, lmDiagonal(rmat_at(m, 2, 2)) * damping);
    real a = rmat_at(m, 0, 0), b = rmat_at(m, 0, 1), c = rmat_at(m, 0, 2), d = rmat_at(m, 1, 1), e = rmat_at(m, 1, 2), f = rmat_at(m, 2, 2);
    real c00 = d * f - e * e, c01 = c * e - b * f, c02 = b * e - c * d;
    real c11 = a * f - c * c, c12 = b * c - a * e, c22 = a * d - b * b;
    real det = a * c00 + b * c01 + c * c02;
    real3x3 inv = rmat_div(rmat3(c00, c01, c02, c01, c11, c12, c02, c12, c22), det);
    bool finite = true;
    [ForceUnroll]
    for (uint k = 0; k < 9; k++)
    {
        finite = finite && isfinite(float(rmat_at(inv, k / 3, k % 3)));
        v_inv[9 * p + k] = rmat_at(inv, k / 3, k % 3);
    }
    if (!finite || det == real(0.0))
        flags[0] = 1u;
    real3 yp = rmul(inv, loadVector(g_x, p));
    y[3 * p] = yp.x;
    y[3 * p + 1] = yp.y;
    y[3 * p + 2] = yp.z;
}

[shader("compute")]
[numthreads(GROUP, 1, 1)]
void clearDense(uint3 tid: SV_DispatchThreadID, RWStructuredBuffer<uint> dense, uniform uint count,
                uniform uint stride)
{
    for (uint k = tid.x; k < count; k += stride)
        dense[k] = 0u;
}

real3x3 loadInverse(StructuredBuffer<real> v_inv, uint p)
{
    return rmat3(v_inv[9 * p], v_inv[9 * p + 1], v_inv[9 * p + 2], v_inv[9 * p + 3], v_inv[9 * p + 4],
                 v_inv[9 * p + 5], v_inv[9 * p + 6], v_inv[9 * p + 7], v_inv[9 * p + 8]);
}

// An exact 64-bit fixed-point add from two 32-bit atomics: the low word's carry goes to the high
// word, so no 64-bit atomics are needed and the sum does not depend on the order.
void addDense(RWStructuredBuffer<uint> dense, uint size, int i, int j, real value)
{
    real scaled = value * real(DENSE_SCALE);
    int64_t v = rtoi64(scaled + (scaled < real(0.0) ? real(-0.5) : real(0.5)));
    uint lo = uint(v & 0xffffffffLL);
    uint hi = uint(v >> 32);
    uint k = 2u * (uint(i) * size + uint(j));
    uint old;
    InterlockedAdd(dense[k], lo, old);
    InterlockedAdd(dense[k + 1], hi + (old + lo < old ? 1u : 0u));
}

int64_t denseValue(StructuredBuffer<uint> dense, uint k)
{
    return int64_t((uint64_t(dense[2 * k + 1]) << 32) | uint64_t(dense[2 * k]));
}

static const uint SLOT_GROUP = 256;
static const uint SLOT_BATCH = 8;
groupshared real3 _wa[SLOT_BATCH][MAX_D];
groupshared real3 _xa[SLOT_BATCH][MAX_D];
groupshared real3 _wb[SLOT_BATCH][MAX_D];
groupshared real2 _ja[SLOT_BATCH][MAX_D];
groupshared uint _same[SLOT_BATCH];

// One workgroup per image pair (i, j): G[rows i, rows j] += sum of its terms, Jacobi-scaled. A term
// (a, a) is half of U_a - W_a V^-1 W_a^T, a term (a, b) of two observations of one point is
// -W_a V^-1 W_b^T, with W = Jc^T Jp; S = G + G^T.
[shader("compute")]
[numthreads(SLOT_GROUP, 1, 1)]
void assembleSlots(
    uint3 gid: SV_GroupID,
    uint lid: SV_GroupIndex,
    StructuredBuffer<uint> slot_ptr,
    StructuredBuffer<uint2> terms,
    StructuredBuffer<int> pose_rows,
    StructuredBuffer<int> camera_rows,
    StructuredBuffer<uint> obs_index,
    StructuredBuffer<uint> image_camera,
    StructuredBuffer<float> jc,
    StructuredBuffer<float> jp,
    StructuredBuffer<real> v_inv,
    StructuredBuffer<float> scale,
    RWStructuredBuffer<uint> dense,
    uniform uint free_count,
    uniform uint size,
    uniform uint num_slots,
    uniform uint groups_x)
{
    uint slot = gid.y * groups_x + gid.x;
    if (slot >= num_slots) return;
    uint width = 6u + free_count;
    uint first = slot_ptr[slot], last = slot_ptr[slot + 1];
    real acc[2] = { real(0.0), real(0.0) };
    for (uint start = first; start < last; start += SLOT_BATCH)
    {
        GroupMemoryBarrierWithGroupSync();
        for (uint t = lid; t < SLOT_BATCH * width; t += SLOT_GROUP)
        {
            uint term = t / width, k = t % width;
            if (start + term >= last) continue;
            uint2 ab = terms[start + term];
            uint a = ab.x, b = ab.y;
            real3 pa0 = real3(real(jp[6 * a]), real(jp[6 * a + 1]), real(jp[6 * a + 2]));
            real3 pa1 = real3(real(jp[6 * a + 3]), real(jp[6 * a + 4]), real(jp[6 * a + 5]));
            real2 ja = real2(real(jc[2 * a * width + k]), real(jc[(2 * a + 1) * width + k]));
            real3 wa = pa0 * ja.x + pa1 * ja.y;
            real3 pb0 = real3(real(jp[6 * b]), real(jp[6 * b + 1]), real(jp[6 * b + 2]));
            real3 pb1 = real3(real(jp[6 * b + 3]), real(jp[6 * b + 4]), real(jp[6 * b + 5]));
            real3 wb = pb0 * real(jc[2 * b * width + k]) + pb1 * real(jc[(2 * b + 1) * width + k]);
            _wa[term][k] = wa;
            _xa[term][k] = rmul(loadInverse(v_inv, obs_index[2 * a + 1]), wa);
            _wb[term][k] = wb;
            _ja[term][k] = ja;
            if (k == 0)
                _same[term] = a == b ? 1u : 0u;
        }
        GroupMemoryBarrierWithGroupSync();
        uint count = min(SLOT_BATCH, last - start);
        [ForceUnroll]
        for (uint e = 0; e < 2; e++)
        {
            uint entry = lid + e * SLOT_GROUP;
            if (entry >= width * width) continue;
            uint k = entry / width, l = entry % width;
            for (uint term = 0; term < count; term++)
            {
                if (_same[term] != 0u)
                    acc[e] += real(0.5) * (rdot(_ja[term][k], _ja[term][l]) - rdot(_xa[term][k], _wa[term][l]));
                else
                    acc[e] -= rdot(_xa[term][k], _wb[term][l]);
            }
        }
    }
    uint2 ab = terms[first];
    Columns ca = columnsOf(pose_rows, camera_rows, obs_index, image_camera, ab.x, free_count);
    Columns cb = columnsOf(pose_rows, camera_rows, obs_index, image_camera, ab.y, free_count);
    [ForceUnroll]
    for (uint e = 0; e < 2; e++)
    {
        uint entry = lid + e * SLOT_GROUP;
        if (entry >= width * width) continue;
        uint k = entry / width, l = entry % width;
        int i = ca.rows[k], j = cb.rows[l];
        if (i >= 0 && j >= 0)
            addDense(dense, size, i, j, acc[e] * real(scale[i]) * real(scale[j]));
    }
}

// S~ = G + G^T + scaled damping.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void convertDense(
    uint3 tid: SV_DispatchThreadID,
    StructuredBuffer<uint> dense,
    StructuredBuffer<float> damp_y,
    StructuredBuffer<float> scale,
    RWStructuredBuffer<real> s,
    uniform uint size,
    uniform uint stride)
{
    for (uint k = tid.x; k < size * size; k += stride)
    {
        uint i = k / size, j = k % size;
        real value = rfromi64(denseValue(dense, k) + denseValue(dense, j * size + i)) / real(DENSE_SCALE);
        if (i == j)
            value += real(damp_y[i]) * real(scale[i]) * real(scale[i]);
        s[k] = value;
    }
}

// --- shared helpers of the conjugate gradients ----------------------------------------------

static const uint PCG_GROUP = 1024;
static const uint SHARED_SOLVE = 4096;
groupshared real _red[PCG_GROUP];

real groupSum(real value, uint lid)
{
    GroupMemoryBarrierWithGroupSync();
    _red[lid] = value;
    for (uint step = PCG_GROUP / 2; step > 0; step >>= 1)
    {
        GroupMemoryBarrierWithGroupSync();
        if (lid < step)
            _red[lid] += _red[lid + step];
    }
    GroupMemoryBarrierWithGroupSync();
    return _red[0];
}

int blockRow(StructuredBuffer<int> pose_rows, StructuredBuffer<int> camera_rows, uint b, uint k,
             uint num_images, uint free_count)
{
    if (b < num_images)
        return k < 6u ? pose_rows[b * 6 + k] : -1;
    return k < free_count ? camera_rows[(b - num_images) * free_count + k] : -1;
}

void applyPreconditioner(StructuredBuffer<int> pose_rows, StructuredBuffer<int> camera_rows,
                         StructuredBuffer<real> blocks, RWStructuredBuffer<real> from,
                         RWStructuredBuffer<real> to, uint lid, uint num_blocks, uint num_images,
                         uint free_count)
{
    for (uint b = lid; b < num_blocks; b += PCG_GROUP)
    {
        real vin[MAX_BLOCK];
        for (uint k = 0; k < MAX_BLOCK; k++)
        {
            int row = blockRow(pose_rows, camera_rows, b, k, num_images, free_count);
            vin[k] = row >= 0 ? from[row] : real(0.0);
        }
        for (uint k = 0; k < MAX_BLOCK; k++)
        {
            int row = blockRow(pose_rows, camera_rows, b, k, num_images, free_count);
            if (row < 0) continue;
            real acc = real(0.0);
            for (uint l = 0; l < MAX_BLOCK; l++)
                acc += blocks[(b * MAX_BLOCK + k) * MAX_BLOCK + l] * vin[l];
            to[row] = acc;
        }
    }
}

// --- conjugate gradients on the implicit Schur complement (Keystone's _solve_iterative) -------
// S x = (U + D) x - W V^-1 W^T x, never formed: per point t = sum Jp^T (Jc x), z = V^-1 t, and per
// observation f = Jc x - Jp z, so that S x = sum Jc^T f + D x (summed by partReduce mode 2 over the
// image parts, then per row in pcgStep, in a fixed order). Unscaled, as Keystone.

// Per point: f of its observations for the vector `vec`.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void schurPoint(
    uint3 tid: SV_DispatchThreadID,
    StructuredBuffer<uint> point_ptr,
    StructuredBuffer<int> pose_rows,
    StructuredBuffer<int> camera_rows,
    StructuredBuffer<uint> obs_index,
    StructuredBuffer<uint> image_camera,
    StructuredBuffer<float> jc,
    StructuredBuffer<float> jp,
    StructuredBuffer<real> v_inv,
    StructuredBuffer<real> vec,
    RWStructuredBuffer<real> f,
    StructuredBuffer<uint> flags,
    uniform uint free_count,
    uniform uint count)
{
    uint p = tid.x;
    if (p >= count || flags[2] != 0u) return;
    uint width = 6u + free_count;
    real3 t = rsplat3(0.0);
    for (uint o = point_ptr[p]; o < point_ptr[p + 1]; o++)
    {
        Columns c = columnsOf(pose_rows, camera_rows, obs_index, image_camera, o, free_count);
        real2 e = rsplat2(0.0);
        for (uint k = 0; k < width; k++)
            if (c.rows[k] >= 0)
                e += real2(real(jc[2 * o * width + k]), real(jc[(2 * o + 1) * width + k])) * vec[c.rows[k]];
        f[2 * o] = e.x;
        f[2 * o + 1] = e.y;
        t += real3(real(jp[6 * o]), real(jp[6 * o + 1]), real(jp[6 * o + 2])) * e.x
           + real3(real(jp[6 * o + 3]), real(jp[6 * o + 4]), real(jp[6 * o + 5])) * e.y;
    }
    real3 z = rmul(loadInverse(v_inv, p), t);
    for (uint o = point_ptr[p]; o < point_ptr[p + 1]; o++)
    {
        f[2 * o] -= rdot(real3(real(jp[6 * o]), real(jp[6 * o + 1]), real(jp[6 * o + 2])), z);
        f[2 * o + 1] -= rdot(real3(real(jp[6 * o + 3]), real(jp[6 * o + 4]), real(jp[6 * o + 5])), z);
    }
}

// Diagonal blocks of S (Ceres' SCHUR_JACOBI, as Keystone's _block_jacobi): a pose block per image
// and an intrinsics block per camera. Each block's observations, sorted by point, are cut into
// parts at point boundaries; workgroup q sums over part q, one thread per block entry, the U terms
// and -Wagg_k^T V^-1 Wagg_l with W summed over the observations of one point in the block.
static const uint BLOCK_ENTRIES = MAX_BLOCK * MAX_BLOCK;

[shader("compute")]
[numthreads(BLOCK_ENTRIES, 1, 1)]
void blockPart(
    uint3 gid: SV_GroupID,
    uint lid: SV_GroupIndex,
    StructuredBuffer<uint> bpart_ptr,
    StructuredBuffer<uint> bpart_block,
    StructuredBuffer<uint> block_obs,
    StructuredBuffer<uint> obs_index,
    StructuredBuffer<float> jc,
    StructuredBuffer<float> jp,
    StructuredBuffer<real> v_inv,
    RWStructuredBuffer<real> bpartial,
    uniform uint num_images,
    uniform uint free_count)
{
    uint q = gid.x;
    uint b = bpart_block[q];
    uint k = lid / MAX_BLOCK, l = lid % MAX_BLOCK;
    uint bw = b < num_images ? 6u : free_count;
    uint offset = b < num_images ? 0u : 6u;
    uint width = 6u + free_count;
    real acc = real(0.0);
    if (k < bw && l < bw)
    {
        uint ck = offset + k, cl = offset + l;
        real3 wk = rsplat3(0.0), wl = rsplat3(0.0);
        uint last = bpart_ptr[q + 1];
        for (uint i = bpart_ptr[q]; i < last; i++)
        {
            uint o = block_obs[i];
            real3 p0 = real3(real(jp[6 * o]), real(jp[6 * o + 1]), real(jp[6 * o + 2]));
            real3 p1 = real3(real(jp[6 * o + 3]), real(jp[6 * o + 4]), real(jp[6 * o + 5]));
            real2 jk = real2(real(jc[2 * o * width + ck]), real(jc[(2 * o + 1) * width + ck]));
            real2 jl = real2(real(jc[2 * o * width + cl]), real(jc[(2 * o + 1) * width + cl]));
            acc += rdot(jk, jl);
            wk += p0 * jk.x + p1 * jk.y;
            wl += p0 * jl.x + p1 * jl.y;
            uint point = obs_index[2 * o + 1];
            if (i + 1 == last || obs_index[2 * block_obs[i + 1] + 1] != point)
            {
                acc -= rdot(wk, rmul(loadInverse(v_inv, point), wl));
                wk = rsplat3(0.0);
                wl = rsplat3(0.0);
            }
        }
    }
    bpartial[q * BLOCK_ENTRIES + lid] = acc;
}

// Per block: the sum of its parts in order, the damping on the diagonal, then its inverse (rows
// that are constant stay identity).
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void blockInvert(
    uint3 tid: SV_DispatchThreadID,
    StructuredBuffer<uint> block_part_ptr,
    StructuredBuffer<real> bpartial,
    StructuredBuffer<int> pose_rows,
    StructuredBuffer<int> camera_rows,
    StructuredBuffer<float> damp_y,
    RWStructuredBuffer<real> blocks,
    uniform uint num_blocks,
    uniform uint num_images,
    uniform uint free_count)
{
    uint b = tid.x;
    if (b >= num_blocks) return;
    real m[MAX_BLOCK][MAX_BLOCK], inv[MAX_BLOCK][MAX_BLOCK];
    int rows[MAX_BLOCK];
    for (uint k = 0; k < MAX_BLOCK; k++)
        rows[k] = blockRow(pose_rows, camera_rows, b, k, num_images, free_count);
    for (uint k = 0; k < MAX_BLOCK; k++)
        for (uint l = 0; l < MAX_BLOCK; l++)
        {
            real value = real(0.0);
            for (uint q = block_part_ptr[b]; q < block_part_ptr[b + 1]; q++)
                value += bpartial[q * BLOCK_ENTRIES + k * MAX_BLOCK + l];
            if (k == l && rows[k] >= 0)
                value += real(damp_y[rows[k]]);
            bool valid = rows[k] >= 0 && rows[l] >= 0;
            m[k][l] = valid ? value : real(k == l ? 1.0 : 0.0);
            inv[k][l] = real(k == l ? 1.0 : 0.0);
        }
    for (uint k = 0; k < MAX_BLOCK; k++)
    {
        real d = real(1.0) / m[k][k];
        for (uint l = 0; l < MAX_BLOCK; l++)
        {
            m[k][l] *= d;
            inv[k][l] *= d;
        }
        for (uint i = 0; i < MAX_BLOCK; i++)
        {
            if (i == k) continue;
            real g = m[i][k];
            for (uint l = 0; l < MAX_BLOCK; l++)
            {
                m[i][l] -= g * m[k][l];
                inv[i][l] -= g * inv[k][l];
            }
        }
    }
    for (uint k = 0; k < MAX_BLOCK; k++)
        for (uint l = 0; l < MAX_BLOCK; l++)
            blocks[(b * MAX_BLOCK + k) * MAX_BLOCK + l] = rows[k] >= 0 && rows[l] >= 0 ? inv[k][l] : real(0.0);
}

// cg: rz, q_previous. flags: [0] invalid, [1] iterations, [2] done.
[shader("compute")]
[numthreads(PCG_GROUP, 1, 1)]
void pcgStart(
    uint lid: SV_GroupIndex,
    StructuredBuffer<real> rhs,
    StructuredBuffer<int> pose_rows,
    StructuredBuffer<int> camera_rows,
    StructuredBuffer<real> blocks,
    RWStructuredBuffer<real> x,
    RWStructuredBuffer<real> r,
    RWStructuredBuffer<real> z,
    RWStructuredBuffer<real> p,
    RWStructuredBuffer<real> cg,
    RWStructuredBuffer<uint> flags,
    uniform uint size,
    uniform uint num_images,
    uniform uint num_blocks,
    uniform uint free_count)
{
    for (uint i = lid; i < size; i += PCG_GROUP)
    {
        x[i] = real(0.0);
        r[i] = rhs[i];
        z[i] = real(0.0);
    }
    AllMemoryBarrierWithGroupSync();
    applyPreconditioner(pose_rows, camera_rows, blocks, r, z, lid, num_blocks, num_images, free_count);
    AllMemoryBarrierWithGroupSync();
    real partial = real(0.0);
    for (uint i = lid; i < size; i += PCG_GROUP)
    {
        p[i] = z[i];
        partial += r[i] * z[i];
    }
    real rz = groupSum(partial, lid);
    if (lid == 0)
    {
        cg[0] = rz;
        cg[1] = real(0.0);
        flags[1] = 0u;
        flags[2] = 0u;
    }
}

// One iteration after schurPoint(p) and partReduce mode 2: ap = S p, then Keystone's update with
// Ceres' Q-ratio test.
[shader("compute")]
[numthreads(PCG_GROUP, 1, 1)]
void pcgStep(
    uint lid: SV_GroupIndex,
    StructuredBuffer<uint> row_ptr,
    StructuredBuffer<uint> row_parts,
    StructuredBuffer<uint> row_column,
    StructuredBuffer<real> partial,
    StructuredBuffer<float> damp_y,
    StructuredBuffer<real> rhs,
    StructuredBuffer<int> pose_rows,
    StructuredBuffer<int> camera_rows,
    StructuredBuffer<real> blocks,
    RWStructuredBuffer<real> x,
    RWStructuredBuffer<real> r,
    RWStructuredBuffer<real> z,
    RWStructuredBuffer<real> p,
    RWStructuredBuffer<real> ap,
    RWStructuredBuffer<real> cg,
    RWStructuredBuffer<uint> flags,
    uniform uint size,
    uniform uint num_images,
    uniform uint num_blocks,
    uniform uint free_count,
    uniform uint iteration,
    uniform float eta)
{
    if (flags[2] != 0u) return;
    uint width = 6u + free_count;
    real rz = cg[0], q_previous = cg[1];
    real pap = real(0.0);
    for (uint row = lid; row < size; row += PCG_GROUP)
    {
        uint k = row_column[row];
        real acc = real(0.0);
        for (uint i = row_ptr[row]; i < row_ptr[row + 1]; i++)
            acc += partial[2 * row_parts[i] * width + 2 * k];
        acc += real(damp_y[row]) * p[row];
        ap[row] = acc;
        pap += p[row] * acc;
    }
    real alpha = rz / groupSum(pap, lid);
    real qpart = real(0.0);
    for (uint i = lid; i < size; i += PCG_GROUP)
    {
        x[i] += alpha * p[i];
        r[i] -= alpha * ap[i];
        qpart += x[i] * (rhs[i] + r[i]);
    }
    real q = -groupSum(qpart, lid);
    if (!isfinite(float(q)) || !isfinite(float(alpha)))
    {
        if (lid == 0)
        {
            flags[0] = 1u;
            flags[2] = 1u;
        }
        return;
    }
    if (lid == 0)
        flags[1] = iteration;
    if (q != real(0.0) && real(iteration) * (q - q_previous) / q < real(eta))
    {
        if (lid == 0)
            flags[2] = 1u;
        return;
    }
    AllMemoryBarrierWithGroupSync();
    applyPreconditioner(pose_rows, camera_rows, blocks, r, z, lid, num_blocks, num_images, free_count);
    AllMemoryBarrierWithGroupSync();
    real partial_rz = real(0.0);
    for (uint i = lid; i < size; i += PCG_GROUP)
        partial_rz += r[i] * z[i];
    real rz_new = groupSum(partial_rz, lid);
    real beta = rz_new / rz;
    for (uint i = lid; i < size; i += PCG_GROUP)
        p[i] = z[i] + beta * p[i];
    if (lid == 0)
    {
        cg[0] = rz_new;
        cg[1] = q;
    }
}

// --- dense Cholesky of S~, right-looking in BLOCK x BLOCK panels -----------------------------
// L goes to the lower triangle and L^T to the upper one, so both solves read rows.

static const uint BLOCK = 32;
static const uint SOLVE_GROUP = 1024;

// 1 / sqrt(a) to double precision from the float estimate, without double sqrt (absent in DXIL).
real inverseSqrt(real a)
{
    real y = real(rsqrt(float(a)));
    [ForceUnroll]
    for (uint k = 0; k < 3; k++)
        y = y * (real(1.5) - real(0.5) * a * y * y);
    return y;
}

groupshared real _block[BLOCK][BLOCK + 1];
groupshared real _pivot[2];

[shader("compute")]
[numthreads(BLOCK, BLOCK, 1)]
void cholDiagonal(
    uint3 lid: SV_GroupThreadID,
    RWStructuredBuffer<real> s,
    RWStructuredBuffer<real> inv_diag,
    RWStructuredBuffer<uint> flags,
    uniform uint size,
    uniform uint start)
{
    uint i = lid.y, j = lid.x;
    uint count = min(BLOCK, size - start);
    bool inside = i < count && j < count;
    _block[i][j] = inside ? s[(start + i) * size + start + j] : real(i == j ? 1.0 : 0.0);
    for (uint k = 0; k < BLOCK; k++)
    {
        GroupMemoryBarrierWithGroupSync();
        if (i == k && j == k)
        {
            real pivot = _block[k][k];
            if (!(pivot > real(0.0)))
            {
                flags[0] = 1u;
                pivot = real(1.0);
            }
            real inv = inverseSqrt(pivot);
            _block[k][k] = pivot * inv;
            _pivot[0] = inv;
            if (k < count)
                inv_diag[start + k] = inv;
        }
        GroupMemoryBarrierWithGroupSync();
        if (j == k && i > k)
            _block[i][k] *= _pivot[0];
        GroupMemoryBarrierWithGroupSync();
        if (i > k && j > k && j <= i)
            _block[i][j] -= _block[i][k] * _block[j][k];
    }
    GroupMemoryBarrierWithGroupSync();
    if (inside && j <= i)
    {
        s[(start + i) * size + start + j] = _block[i][j];
        s[(start + j) * size + start + i] = _block[i][j];
    }
}

// Rows below the diagonal block: L_r = A_r L_kk^-T.
static const uint PANEL_GROUP = 32;

[shader("compute")]
[numthreads(PANEL_GROUP, 1, 1)]
void cholPanel(
    uint3 tid: SV_DispatchThreadID,
    uint lid: SV_GroupIndex,
    RWStructuredBuffer<real> s,
    StructuredBuffer<real> inv_diag,
    uniform uint size,
    uniform uint start)
{
    for (uint t = lid; t < BLOCK * BLOCK; t += PANEL_GROUP)
        _block[t / BLOCK][t % BLOCK] = s[(start + t / BLOCK) * size + start + t % BLOCK];
    GroupMemoryBarrierWithGroupSync();
    uint r = start + BLOCK + tid.x;
    if (r >= size) return;
    real row[BLOCK];
    for (uint j = 0; j < BLOCK; j++)
    {
        real value = s[r * size + start + j];
        for (uint l = 0; l < j; l++)
            value -= row[l] * _block[j][l];
        row[j] = value * inv_diag[start + j];
        s[r * size + start + j] = row[j];
        s[(start + j) * size + r] = row[j];
    }
}

static const uint TILE = 16;
groupshared real _rows[TILE][BLOCK + 1];
groupshared real _cols[TILE][BLOCK + 1];

// Trailing lower triangle: A_ij -= L_i . L_j over the panel's columns.
[shader("compute")]
[numthreads(TILE, TILE, 1)]
void cholUpdate(
    uint3 group: SV_GroupID,
    uint3 lid: SV_GroupThreadID,
    uint index: SV_GroupIndex,
    RWStructuredBuffer<real> s,
    uniform uint size,
    uniform uint start)
{
    if (group.x > group.y) return;
    uint first = start + BLOCK;
    uint row0 = first + group.y * TILE, col0 = first + group.x * TILE;
    for (uint t = index; t < TILE * BLOCK; t += TILE * TILE)
    {
        uint a = t / BLOCK, l = t % BLOCK;
        _rows[a][l] = row0 + a < size ? s[(row0 + a) * size + start + l] : real(0.0);
        _cols[a][l] = col0 + a < size ? s[(col0 + a) * size + start + l] : real(0.0);
    }
    GroupMemoryBarrierWithGroupSync();
    uint r = row0 + lid.y, c = col0 + lid.x;
    if (r >= size || c > r) return;
    real acc = real(0.0);
    [ForceUnroll]
    for (uint l = 0; l < BLOCK; l++)
        acc += _rows[lid.y][l] * _cols[lid.x][l];
    s[r * size + c] -= acc;
}

groupshared real _z[SHARED_SOLVE];

// L L^T x = scale * rhs by forward and back substitution; writes delta_y = scale * x.
[shader("compute")]
[numthreads(SOLVE_GROUP, 1, 1)]
void cholSolve(
    uint lid: SV_GroupIndex,
    StructuredBuffer<real> s,
    StructuredBuffer<real> inv_diag,
    StructuredBuffer<real> rhs,
    StructuredBuffer<float> scale,
    RWStructuredBuffer<real> x,
    RWStructuredBuffer<real> delta_y,
    StructuredBuffer<uint> flags,
    uniform uint size)
{
    if (flags[0] != 0u) return;
    for (uint i = lid; i < size; i += SOLVE_GROUP)
        _z[i] = rhs[i] * real(scale[i]);
    GroupMemoryBarrierWithGroupSync();
    for (uint k = 0; k < size; k++)
    {
        real value = _z[k] * inv_diag[k];
        GroupMemoryBarrierWithGroupSync();
        if (lid == 0)
            _z[k] = value;
        for (uint i = k + 1 + lid; i < size; i += SOLVE_GROUP)
            _z[i] -= s[k * size + i] * value;
        GroupMemoryBarrierWithGroupSync();
    }
    for (uint k = size; k-- > 0;)
    {
        real value = _z[k] * inv_diag[k];
        GroupMemoryBarrierWithGroupSync();
        if (lid == 0)
            _z[k] = value;
        for (uint i = lid; i < k; i += SOLVE_GROUP)
            _z[i] -= s[k * size + i] * value;
        GroupMemoryBarrierWithGroupSync();
    }
    for (uint i = lid; i < size; i += SOLVE_GROUP)
    {
        x[i] = _z[i];
        delta_y[i] = _z[i] * real(scale[i]);
    }
}

// cholSolve for systems above SHARED_SOLVE rows: the vector in x (global memory) instead.
[shader("compute")]
[numthreads(SOLVE_GROUP, 1, 1)]
void cholSolveGlobal(
    uint lid: SV_GroupIndex,
    StructuredBuffer<real> s,
    StructuredBuffer<real> inv_diag,
    StructuredBuffer<real> rhs,
    StructuredBuffer<float> scale,
    RWStructuredBuffer<real> x,
    RWStructuredBuffer<real> delta_y,
    StructuredBuffer<uint> flags,
    uniform uint size)
{
    if (flags[0] != 0u) return;
    for (uint i = lid; i < size; i += SOLVE_GROUP)
        x[i] = rhs[i] * real(scale[i]);
    AllMemoryBarrierWithGroupSync();
    for (uint k = 0; k < size; k++)
    {
        real value = x[k] * inv_diag[k];
        AllMemoryBarrierWithGroupSync();
        if (lid == 0)
            x[k] = value;
        for (uint i = k + 1 + lid; i < size; i += SOLVE_GROUP)
            x[i] -= s[k * size + i] * value;
        AllMemoryBarrierWithGroupSync();
    }
    for (uint k = size; k-- > 0;)
    {
        real value = x[k] * inv_diag[k];
        AllMemoryBarrierWithGroupSync();
        if (lid == 0)
            x[k] = value;
        for (uint i = lid; i < k; i += SOLVE_GROUP)
            x[i] -= s[k * size + i] * value;
        AllMemoryBarrierWithGroupSync();
    }
    for (uint i = lid; i < size; i += SOLVE_GROUP)
        delta_y[i] = x[i] * real(scale[i]);
}

// --- back substitution and the step ---------------------------------------------------------

// Per point: delta_x = V^-1 (-g_x - sum W^T delta_y), and its share of the model change
// r . J delta + |J delta|^2 / 2.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void pointBack(
    uint3 tid: SV_DispatchThreadID,
    StructuredBuffer<uint> point_ptr,
    StructuredBuffer<int> pose_rows,
    StructuredBuffer<int> camera_rows,
    StructuredBuffer<uint> obs_index,
    StructuredBuffer<uint> image_camera,
    StructuredBuffer<float2> res,
    StructuredBuffer<float> jc,
    StructuredBuffer<float> jp,
    StructuredBuffer<real> v_inv,
    StructuredBuffer<real> g_x,
    StructuredBuffer<real> delta_y,
    RWStructuredBuffer<float> delta_x,
    RWStructuredBuffer<real> change,
    uniform uint free_count,
    uniform uint count)
{
    uint p = tid.x;
    if (p >= count) return;
    uint width = 6u + free_count;
    real3 acc = rsplat3(0.0);
    for (uint o = point_ptr[p]; o < point_ptr[p + 1]; o++)
    {
        Columns c = columnsOf(pose_rows, camera_rows, obs_index, image_camera, o, free_count);
        real2 u = rsplat2(0.0);
        for (uint k = 0; k < width; k++)
            if (c.rows[k] >= 0)
                u += real2(real(jc[2 * o * width + k]), real(jc[(2 * o + 1) * width + k])) * delta_y[c.rows[k]];
        acc += real3(real(jp[6 * o]), real(jp[6 * o + 1]), real(jp[6 * o + 2])) * u.x
             + real3(real(jp[6 * o + 3]), real(jp[6 * o + 4]), real(jp[6 * o + 5])) * u.y;
    }
    real3 dx = rmul(loadInverse(v_inv, p), -loadVector(g_x, p) - acc);
    delta_x[3 * p] = float(dx.x);
    delta_x[3 * p + 1] = float(dx.y);
    delta_x[3 * p + 2] = float(dx.z);
    real total = real(0.0);
    for (uint o = point_ptr[p]; o < point_ptr[p + 1]; o++)
    {
        Columns c = columnsOf(pose_rows, camera_rows, obs_index, image_camera, o, free_count);
        real2 jd = real2(rdot(real3(real(jp[6 * o]), real(jp[6 * o + 1]), real(jp[6 * o + 2])), dx),
                         rdot(real3(real(jp[6 * o + 3]), real(jp[6 * o + 4]), real(jp[6 * o + 5])), dx));
        for (uint k = 0; k < width; k++)
            if (c.rows[k] >= 0)
                jd += real2(real(jc[2 * o * width + k]), real(jc[(2 * o + 1) * width + k])) * delta_y[c.rows[k]];
        total += rdot(real2(real(res[o].x), real(res[o].y)), jd) + real(0.5) * rdot(jd, jd);
    }
    change[p] = total;
}

float2 twoSum(float a, float b)
{
    float s = a + b;
    float bb = s - a;
    return float2(s, (a - (s - bb)) + (b - bb));
}

// Candidate points: (hi, lo) + delta_x, kept as a normalized float pair.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void applyPoints(
    uint3 tid: SV_DispatchThreadID,
    StructuredBuffer<float> points,
    StructuredBuffer<float> delta_x,
    RWStructuredBuffer<float> candidate,
    uniform uint count)
{
    uint p = tid.x;
    if (p >= count) return;
    [ForceUnroll]
    for (uint k = 0; k < 3; k++)
    {
        float2 s = twoSum(points[6 * p + k], delta_x[3 * p + k]);
        float lo = points[6 * p + 3 + k] + s.y;
        float hi = s.x + lo;
        candidate[6 * p + k] = hi;
        candidate[6 * p + 3 + k] = lo - (hi - s.x);
    }
}

// --- reductions to scalars ------------------------------------------------------------------


groupshared real _realTotal[PCG_GROUP];

// scalars[slot] = sum (mode 0) or max |.| (mode 1) of values[0, count), in one workgroup.
[shader("compute")]
[numthreads(PCG_GROUP, 1, 1)]
void reduceReal(
    uint lid: SV_GroupIndex,
    StructuredBuffer<real> values,
    RWStructuredBuffer<float> scalars,
    uniform uint count,
    uniform uint slot,
    uniform uint mode)
{
    real acc = real(0.0);
    for (uint i = lid; i < count; i += PCG_GROUP)
        acc = mode == 0u ? acc + values[i] : rmax(acc, rabs(values[i]));
    _realTotal[lid] = acc;
    for (uint step = PCG_GROUP / 2; step > 0; step >>= 1)
    {
        GroupMemoryBarrierWithGroupSync();
        if (lid < step)
            _realTotal[lid] = mode == 0u ? _realTotal[lid] + _realTotal[lid + step]
                                         : rmax(_realTotal[lid], _realTotal[lid + step]);
    }
    if (lid == 0)
        scalars[slot] = float(_realTotal[0]);
}

groupshared float _total[PCG_GROUP];

// scalars[slot] = sum (mode 0) or max |.| (mode 1) of float values[0, count), in one workgroup.
[shader("compute")]
[numthreads(PCG_GROUP, 1, 1)]
void reduceTo(
    uint lid: SV_GroupIndex,
    StructuredBuffer<float> values,
    RWStructuredBuffer<float> scalars,
    uniform uint count,
    uniform uint slot,
    uniform uint mode)
{
    float acc = 0.0;
    for (uint i = lid; i < count; i += PCG_GROUP)
        acc = mode == 0u ? acc + values[i] : max(acc, abs(values[i]));
    _total[lid] = acc;
    for (uint step = PCG_GROUP / 2; step > 0; step >>= 1)
    {
        GroupMemoryBarrierWithGroupSync();
        if (lid < step)
            _total[lid] = mode == 0u ? _total[lid] + _total[lid + step] : max(_total[lid], _total[lid + step]);
    }
    if (lid == 0)
        scalars[slot] = _total[0];
}
