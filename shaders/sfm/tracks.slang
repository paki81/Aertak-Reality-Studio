// Track maintenance after Keystone (keystone_sfm.gpu.tracks, MIT), itself COLMAP's incremental
// triangulator and point filters, batched in waves as Keystone runs them.
//
// Keypoints of all images have global ids; corr_ptr / corr_target is the correspondence graph
// (both directions, sorted by source, in Keystone's order). point_of is the point of every
// keypoint (-1: none); points are xyz (real, world) and alive. Choices among candidates (the
// smallest error, ties by order) use lexicographic atomic minima of (error high bits, error low
// bits, index), which are exact as errors are non-negative doubles.

#include "sfm/triangulate.slang"

static const uint GROUP = 128;  // Kernels take the group grid's width as _groups_x.

// counters
static const uint CHANGED = 0;
static const uint PENDING = 1;
static const uint ACCEPTED = 2;
static const uint STEP = 3;

// --- small kernels ------------------------------------------------------------------------------

[shader("compute")]
[numthreads(GROUP, 1, 1)]
void fillUint(uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex, RWStructuredBuffer<uint> values, uniform uint value,
              uniform uint offset, uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    if (tid.x < count) values[offset + tid.x] = value;
}

[shader("compute")]
[numthreads(GROUP, 1, 1)]
void copyDouble(uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex, StructuredBuffer<real> source, RWStructuredBuffer<real> target,
                uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    if (tid.x < count) target[tid.x] = source[tid.x];
}

// Points ids[i] as SceneState's float pairs (hi, lo) about origin, and back.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void exportPoints(uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex, StructuredBuffer<real> xyz, StructuredBuffer<uint> ids,
                  StructuredBuffer<real> origin, RWStructuredBuffer<float> points, uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint i = tid.x;
    if (i >= count) return;
    for (uint c = 0; c < 3; c++)
    {
        real v = xyz[3 * ids[i] + c] - origin[c];
#ifdef SFM_DF64
        points[6 * i + c] = v.hi;
        points[6 * i + 3 + c] = v.lo;
#else
        // float -> double by hand: Mesa's compiler (AMD, Intel) takes double(float(v)) for v, and the rest would be 0.
        float hi32 = float(v);
        uint f = asuint(hi32);
        double hi = (f & 0x7F800000u) == 0u ? 0.0
            : asdouble(f << 29, (f & 0x80000000u) | (((f >> 23 & 0xFFu) + 896u) << 20) | (f >> 3 & 0xFFFFFu));
        points[6 * i + c] = hi32;
        points[6 * i + 3 + c] = float(v - hi);
#endif
    }
}

[shader("compute")]
[numthreads(GROUP, 1, 1)]
void importPoints(uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex, StructuredBuffer<float> points, StructuredBuffer<uint> ids,
                  StructuredBuffer<real> origin, RWStructuredBuffer<real> xyz, uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint i = tid.x;
    if (i >= count) return;
    for (uint c = 0; c < 3; c++)
        xyz[3 * ids[i] + c] = real(points[6 * i + c]) + real(points[6 * i + 3 + c]) + origin[c];
}

[shader("compute")]
[numthreads(GROUP, 1, 1)]
void copyUint(uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex, StructuredBuffer<uint> source, RWStructuredBuffer<uint> target,
              uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    if (tid.x < count) target[tid.x] = source[tid.x];
}

[shader("compute")]
[numthreads(1, 1, 1)]
void storeTotal(uint3 tid: SV_DispatchThreadID, StructuredBuffer<uint> total, RWStructuredBuffer<uint> counters,
                uniform uint slot)
{
    counters[slot] = total[0];
}

[shader("compute")]
[numthreads(GROUP, 1, 1)]
void observedFlag(uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex, StructuredBuffer<int> point_of, RWStructuredBuffer<uint> flag,
                  uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    if (tid.x < count) flag[tid.x] = point_of[tid.x] >= 0 ? 1u : 0u;
}

// --- cameras in real --------------------------------------------------------------------------

struct Lens64
{
    real2 f;
    real2 c;
    real k[8];
};

Lens64 loadLens64(StructuredBuffer<real> params, uint camera, uint model)
{
    Lens64 lens;
    uint base = camera * PARAM_STRIDE;
    uint nf = numFocal(model);
    real fx = params[base];
    lens.f = real2(fx, nf == 2u ? params[base + 1u] : fx);
    lens.c = real2(params[base + nf], params[base + nf + 1u]);
    uint ne = numExtra(model);
    [ForceUnroll]
    for (uint i = 0; i < 8; i++)
        lens.k[i] = i < ne ? params[base + nf + 2u + i] : real(0.0);
    return lens;
}

// FULL_OPENCV distortion m of normalized ab, and dm / d(a, b) (row-major).
real2 distort64(Lens64 lens, real2 ab, out real4 dm)
{
    real a = ab.x, b = ab.y;
    real k1 = lens.k[0], k2 = lens.k[1], p1 = lens.k[2], p2 = lens.k[3];
    real k3 = lens.k[4], k4 = lens.k[5], k5 = lens.k[6], k6 = lens.k[7];
    real r2 = a * a + b * b;
    real num = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
    real den = 1.0 + r2 * (k4 + r2 * (k5 + r2 * k6));
    real radial = num / den;
    real g = ((k1 + 2.0 * k2 * r2 + 3.0 * k3 * r2 * r2) - radial * (k4 + 2.0 * k5 * r2 + 3.0 * k6 * r2 * r2)) / den;
    real cross_ = 2.0 * g * a * b + 2.0 * p1 * a + 2.0 * p2 * b;
    dm = real4(radial + 2.0 * g * a * a + 2.0 * p1 * b + 6.0 * p2 * a, cross_,
                 cross_, radial + 2.0 * g * b * b + 2.0 * p2 * a + 6.0 * p1 * b);
    return real2(a * radial + 2.0 * p1 * a * b + p2 * (r2 + 2.0 * a * a),
                   b * radial + 2.0 * p2 * a * b + p1 * (r2 + 2.0 * b * b));
}

// Squared reprojection error in pixels (COLMAP's CalculateSquaredReprojectionError as Keystone
// runs it: infinite unless the depth exceeds the real epsilon).
real squaredError(StructuredBuffer<real> params, StructuredBuffer<real> poses, StructuredBuffer<uint> image_camera,
                    uint model, uint image, real2 xy, real3 x)
{
    real3 p = toCamera(loadPose64(poses, image), x);
    if (!(p.z > 2.220446049250313e-16))
        return 1.0e30;
    Lens64 lens = loadLens64(params, image_camera[image], model);
    real4 dm;
    real2 m = distort64(lens, p.xy / p.z, dm);
    real2 d = lens.f * m + lens.c - xy;
    return d.x * d.x + d.y * d.y;
}

#ifdef SFM_DF64
// Canonical df64 pairs compare lexicographically in (hi, lo). hi is non-negative for
// the non-negative errors here, so its bits are monotonic as-is; signed lo needs the
// total-ordering flip (sign set: complement, else set the sign bit).
void splitBits(real value, out uint lo, out uint hi)
{
    hi = asuint(value.hi);
    uint u = asuint(value.lo);
    lo = (u & 0x80000000u) != 0u ? ~u : u | 0x80000000u;
}
#else
void splitBits(real value, out uint lo, out uint hi) { asuint(value, lo, hi); }
#endif

real2 loadXY(StructuredBuffer<real> kp_xy, uint k) { return real2(kp_xy[2 * k], kp_xy[2 * k + 1]); }

// Unit camera-frame rays of keypoints (COLMAP's CamRayFromImg): float undistortion, then Newton
// steps in real; (0, 0, 1) and not valid where the undistortion fails.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void computeRays(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<float> params,
    StructuredBuffer<real> params64,
    StructuredBuffer<uint> kp_image,
    StructuredBuffer<uint> image_camera,
    StructuredBuffer<real> kp_xy,
    RWStructuredBuffer<real> rays,
    RWStructuredBuffer<uint> ray_valid,
    uniform uint model,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint k = tid.x;
    if (k >= count) return;
    uint camera = image_camera[kp_image[k]];
    Lens64 lens = loadLens64(params64, camera, model);
    real2 m0 = (loadXY(kp_xy, k) - lens.c) / lens.f;
    real2 x = m0;
    bool ok = true;
    if (numExtra(model) != 0u)
    {
        Lens lens32 = loadLens(params, camera, model);
        // Component-wise narrowing and widening: valid for double and df64 alike.
        float2 u32 = undistort(lens32, float2(float(m0.x), float(m0.y)), ok);
        x = real2(u32.x, u32.y);
        [ForceUnroll]
        for (uint it = 0; it < 3; it++)
        {
            real4 dm;
            real2 r = distort64(lens, x, dm) - m0;
            real det = dm.x * dm.w - dm.y * dm.z;
            x -= real2(dm.w * r.x - dm.y * r.y, dm.x * r.y - dm.z * r.x) / det;
        }
        ok = ok && dfinite(x.x) && dfinite(x.y);
    }
    real3 ray = real3(0.0, 0.0, 1.0);
    if (ok)
        ray = real3(x, 1.0) * invSqrt(x.x * x.x + x.y * x.y + 1.0);
    rays[3 * k] = ray.x;
    rays[3 * k + 1] = ray.y;
    rays[3 * k + 2] = ray.z;
    ray_valid[k] = ok ? 1u : 0u;
}

// Keystone's state.angular_errors, squared: huge where the ray is not valid.
real keypointAngularSq(StructuredBuffer<real> poses, StructuredBuffer<real> rays, StructuredBuffer<uint> ray_valid,
                         StructuredBuffer<uint> kp_image, uint k, real3 x)
{
    if (ray_valid[k] == 0)
        return 1.0e30;
    return angularSq(loadD3(rays, k), toCamera(loadPose64(poses, kp_image[k]), x));
}

// --- triangulate_images: waves of reference keypoints -----------------------------------------

bool usableKeypoint(StructuredBuffer<uint> usable, StructuredBuffer<uint> kp_image, uint k)
{
    return usable[kp_image[k]] != 0;
}

// pending: references (images selected and usable) with a correspondence in a usable image.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void referenceInit(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint> selected,
    StructuredBuffer<uint> usable,
    StructuredBuffer<uint> kp_image,
    StructuredBuffer<uint> corr_ptr,
    StructuredBuffer<uint> corr_target,
    RWStructuredBuffer<uint> pending,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint k = tid.x;
    if (k >= count) return;
    uint image = kp_image[k];
    bool any = false;
    if (selected[image] != 0 && usable[image] != 0)
    {
        for (uint e = corr_ptr[k]; e < corr_ptr[k + 1] && !any; e++)
            any = usableKeypoint(usable, kp_image, corr_target[e]);
    }
    pending[k] = any ? 1u : 0u;
}

// A pending reference keeps going if it is untriangulated or has two untriangulated members, and
// claims its set (untriangulated usable correspondences and itself) for the lowest reference.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void waveClaim(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint> usable,
    StructuredBuffer<uint> kp_image,
    StructuredBuffer<uint> corr_ptr,
    StructuredBuffer<uint> corr_target,
    StructuredBuffer<int> point_of,
    RWStructuredBuffer<uint> pending,
    RWStructuredBuffer<uint> owner,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint k = tid.x;
    if (k >= count || pending[k] == 0) return;
    bool own = point_of[k] < 0;
    uint size = own ? 1u : 0u;
    for (uint e = corr_ptr[k]; e < corr_ptr[k + 1]; e++)
    {
        uint t = corr_target[e];
        if (usableKeypoint(usable, kp_image, t) && point_of[t] < 0)
            size++;
    }
    if (!own && size < 2)
    {
        pending[k] = 0;
        return;
    }
    for (uint e = corr_ptr[k]; e < corr_ptr[k + 1]; e++)
    {
        uint t = corr_target[e];
        if (usableKeypoint(usable, kp_image, t) && point_of[t] < 0)
            InterlockedMin(owner[t], k);
    }
    if (own)
        InterlockedMin(owner[k], k);
}

// A pending reference wins when it owns its whole set; the others wait for the next wave.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void waveWinners(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint> usable,
    StructuredBuffer<uint> kp_image,
    StructuredBuffer<uint> corr_ptr,
    StructuredBuffer<uint> corr_target,
    StructuredBuffer<int> point_of,
    StructuredBuffer<uint> owner,
    RWStructuredBuffer<uint> pending,
    RWStructuredBuffer<uint> winner,
    RWStructuredBuffer<uint> counters,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint k = tid.x;
    if (k >= count) return;
    if (pending[k] == 0)
    {
        winner[k] = 0;
        return;
    }
    bool lost = point_of[k] < 0 && owner[k] != k;
    for (uint e = corr_ptr[k]; e < corr_ptr[k + 1] && !lost; e++)
    {
        uint t = corr_target[e];
        lost = usableKeypoint(usable, kp_image, t) && point_of[t] < 0 && owner[t] != k;
    }
    winner[k] = lost ? 0u : 1u;
    pending[k] = lost ? 1u : 0u;
    if (lost)
        InterlockedAdd(counters[PENDING], 1u);
}

// Winners: an untriangulated reference continues the best point of its correspondences (smallest
// angular error, ties by order, within max_sq); then its untriangulated members form a set to
// create, if at least two.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void waveContinue(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint> usable,
    StructuredBuffer<uint> kp_image,
    StructuredBuffer<uint> corr_ptr,
    StructuredBuffer<uint> corr_target,
    StructuredBuffer<real> poses,
    StructuredBuffer<real> rays,
    StructuredBuffer<uint> ray_valid,
    StructuredBuffer<real> xyz,
    StructuredBuffer<uint> winner,
    RWStructuredBuffer<int> point_of,
    RWStructuredBuffer<uint> set_size,
    RWStructuredBuffer<uint> set_flag,
    RWStructuredBuffer<uint> counters,
    uniform real max_sq,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint k = tid.x;
    if (k >= count) return;
    if (winner[k] == 0)
    {
        set_size[k] = 0;
        set_flag[k] = 0;
        return;
    }
    if (point_of[k] < 0)
    {
        real best = 0.0;
        int best_point = -1;
        for (uint e = corr_ptr[k]; e < corr_ptr[k + 1]; e++)
        {
            uint t = corr_target[e];
            int p = point_of[t];
            if (p < 0 || !usableKeypoint(usable, kp_image, t))
                continue;
            real err = keypointAngularSq(poses, rays, ray_valid, kp_image, k, loadD3(xyz, uint(p)));
            if (err <= max_sq && (best_point < 0 || err < best))
            {
                best = err;
                best_point = p;
            }
        }
        if (best_point >= 0)
        {
            point_of[k] = best_point;
            InterlockedAdd(counters[CHANGED], 1u);
        }
    }
    uint size = point_of[k] < 0 ? 1u : 0u;
    for (uint e = corr_ptr[k]; e < corr_ptr[k + 1]; e++)
    {
        uint t = corr_target[e];
        if (usableKeypoint(usable, kp_image, t) && point_of[t] < 0)
            size++;
    }
    size = size >= 2 ? size : 0u;
    set_size[k] = size;
    set_flag[k] = size > 0 ? 1u : 0u;
}

// The sets of the winners, in reference order: correspondences (in order), then the reference.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void waveFill(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint> usable,
    StructuredBuffer<uint> kp_image,
    StructuredBuffer<uint> corr_ptr,
    StructuredBuffer<uint> corr_target,
    StructuredBuffer<int> point_of,
    StructuredBuffer<uint> set_size,
    StructuredBuffer<uint> member_offset,
    StructuredBuffer<uint> set_rank,
    RWStructuredBuffer<uint> set_ptr,
    RWStructuredBuffer<uint> members,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint k = tid.x;
    if (k >= count || set_size[k] == 0) return;
    uint at = member_offset[k];
    uint rank = set_rank[k];
    set_ptr[rank] = at;
    set_ptr[rank + 1] = at + set_size[k];
    for (uint e = corr_ptr[k]; e < corr_ptr[k + 1]; e++)
    {
        uint t = corr_target[e];
        if (usableKeypoint(usable, kp_image, t) && point_of[t] < 0)
            members[at++] = t;
    }
    if (point_of[k] < 0)
        members[at] = k;
}

// --- sets: new points and the recursion on outliers ---------------------------------------------

// Successful sets become points base + rank; their inliers join them.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void addPoints(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint> set_ptr,
    StructuredBuffer<uint> members,
    StructuredBuffer<uint> inlier,
    StructuredBuffer<uint> set_success,
    StructuredBuffer<uint> set_rank,
    StructuredBuffer<real> set_point,
    RWStructuredBuffer<real> xyz,
    RWStructuredBuffer<uint> alive,
    RWStructuredBuffer<int> point_of,
    RWStructuredBuffer<uint> remaining,
    RWStructuredBuffer<uint> counters,
    uniform uint base,
    uniform uint min_remaining,
    uniform uint num_sets, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint s = tid.x;
    if (s >= num_sets) return;
    uint start = set_ptr[s], end = set_ptr[s + 1];
    if (set_success[s] == 0)
    {
        remaining[s] = 0;
        return;
    }
    uint id = base + set_rank[s];
    xyz[3 * id] = set_point[3 * s];
    xyz[3 * id + 1] = set_point[3 * s + 1];
    xyz[3 * id + 2] = set_point[3 * s + 2];
    alive[id] = 1;
    uint joined = 0;
    for (uint m = start; m < end; m++)
    {
        if (inlier[m] != 0)
        {
            point_of[members[m]] = int(id);
            joined++;
        }
    }
    InterlockedAdd(counters[CHANGED], joined);
    uint left = end - start - joined;
    remaining[s] = left >= min_remaining ? left : 0u;
}

// The outliers of the sets that go again, same set indices.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void keepOutliers(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint> set_ptr,
    StructuredBuffer<uint> members,
    StructuredBuffer<uint> inlier,
    StructuredBuffer<uint> remaining,
    StructuredBuffer<uint> offset,
    RWStructuredBuffer<uint> next_ptr,
    RWStructuredBuffer<uint> next_members,
    uniform uint num_sets, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint s = tid.x;
    if (s >= num_sets) return;
    uint at = offset[s];
    next_ptr[s] = at;
    next_ptr[s + 1] = at + remaining[s];
    if (remaining[s] == 0) return;
    for (uint m = set_ptr[s]; m < set_ptr[s + 1]; m++)
    {
        if (inlier[m] == 0)
            next_members[at++] = members[m];
    }
}

// --- choosing the best candidate per keypoint ----------------------------------------------------

// Pass 0, 1, 2 of the lexicographic minimum of (error, index) at best[3 key + ...].
void offerBest(RWStructuredBuffer<uint> best, uint key, real error, uint index, uint phase)
{
    uint lo, hi;
    splitBits(error, lo, hi);
    if (phase == 0)
        InterlockedMin(best[3 * key], hi);
    else if (phase == 1)
    {
        if (best[3 * key] == hi)
            InterlockedMin(best[3 * key + 1], lo);
    }
    else if (best[3 * key] == hi && best[3 * key + 1] == lo)
        InterlockedMin(best[3 * key + 2], index);
}

// --- retriangulate ----------------------------------------------------------------------------

[shader("compute")]
[numthreads(GROUP, 1, 1)]
void pairTriangulated(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint2> matches,
    StructuredBuffer<uint> match_pair,
    StructuredBuffer<int> point_of,
    RWStructuredBuffer<uint> triangulated,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint m = tid.x;
    if (m >= count) return;
    int a = point_of[matches[m].x], b = point_of[matches[m].y];
    if (a >= 0 && a == b)
        InterlockedAdd(triangulated[match_pair[m]], 1u);
}

// Matches of under-reconstructed pairs of usable images (fewer than 0.2 of them on one point,
// compared in float32 as torch does).
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void retriangulateInit(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint> match_pair,
    StructuredBuffer<uint> triangulated,
    StructuredBuffer<uint> pair_total,
    StructuredBuffer<uint> pair_usable,
    RWStructuredBuffer<uint> pending,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint m = tid.x;
    if (m >= count) return;
    uint pair = match_pair[m];
    bool low = float(triangulated[pair]) < 0.2f * float(pair_total[pair]);
    pending[m] = low && pair_usable[pair] != 0 ? 1u : 0u;
}

// One wave over pending matches (at the point_of of the wave's start): both triangulated, done;
// one, its other keypoint is offered the point (within max_sq); none, both keypoints are claimed
// for the lowest match. phase 0..2 run the offers' lexicographic minimum, phase 0 also the rest.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void retriangulateWave(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint2> matches,
    StructuredBuffer<int> point_of,
    StructuredBuffer<real> poses,
    StructuredBuffer<real> rays,
    StructuredBuffer<uint> ray_valid,
    StructuredBuffer<uint> kp_image,
    StructuredBuffer<real> xyz,
    RWStructuredBuffer<uint> pending,
    RWStructuredBuffer<uint> state,
    RWStructuredBuffer<uint> owner,
    RWStructuredBuffer<uint> best,
    uniform real max_sq,
    uniform uint phase,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint m = tid.x;
    if (m >= count) return;
    if (phase == 0)
    {
        state[m] = 0;
        if (pending[m] == 0) return;
    }
    else if (state[m] != 1 && state[m] != 3)
        return;
    uint2 ab = matches[m];
    int pa = point_of[ab.x], pb = point_of[ab.y];
    if (pa >= 0 && pb >= 0)
    {
        pending[m] = 0;
        return;
    }
    if (pa < 0 && pb < 0)
    {
        state[m] = 2;
        InterlockedMin(owner[ab.x], m);
        InterlockedMin(owner[ab.y], m);
        return;
    }
    uint k = pa >= 0 ? ab.y : ab.x;
    int p = pa >= 0 ? pa : pb;
    if (phase == 0)
        pending[m] = 0;
    real err = keypointAngularSq(poses, rays, ray_valid, kp_image, k, loadD3(xyz, uint(p)));
    if (err <= max_sq)
    {
        if (phase == 0)
            state[m] = pa >= 0 ? 3u : 1u;
        offerBest(best, k, err, m, phase);
    }
}

// Offers that won join their point; two-view matches that own both keypoints become sets.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void retriangulateResolve(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint2> matches,
    StructuredBuffer<uint> state,
    StructuredBuffer<uint> owner,
    StructuredBuffer<uint> best,
    RWStructuredBuffer<int> point_of,
    RWStructuredBuffer<uint> pending,
    RWStructuredBuffer<uint> win,
    RWStructuredBuffer<uint> counters,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint m = tid.x;
    if (m >= count) return;
    uint2 ab = matches[m];
    win[m] = 0;
    if (state[m] == 1 || state[m] == 3)
    {
        // 1: the first keypoint is offered the second's point; 3: the other way round.
        uint k = state[m] == 1 ? ab.x : ab.y;
        if (best[3 * k + 2] == m)
        {
            point_of[k] = state[m] == 1 ? point_of[ab.y] : point_of[ab.x];
            InterlockedAdd(counters[CHANGED], 1u);
        }
    }
    else if (state[m] == 2)
    {
        if (owner[ab.x] == m && owner[ab.y] == m)
        {
            win[m] = 1;
            pending[m] = 0;
        }
        else
            InterlockedAdd(counters[PENDING], 1u);
    }
}

// The two-view sets of the winning matches, in match order.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void retriangulateSets(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint2> matches,
    StructuredBuffer<uint> win,
    StructuredBuffer<uint> rank,
    RWStructuredBuffer<uint> set_ptr,
    RWStructuredBuffer<uint> members,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint m = tid.x;
    if (m >= count || win[m] == 0) return;
    uint r = rank[m];
    set_ptr[r] = 2 * r;
    set_ptr[r + 1] = 2 * r + 2;
    members[2 * r] = matches[m].x;
    members[2 * r + 1] = matches[m].y;
}

// --- complete_tracks ---------------------------------------------------------------------------

// The frontier's points are offered to their untriangulated usable correspondences (squared
// reprojection error within max_sq; ties to the lower point id).
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void completeOffer(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint> frontier,
    StructuredBuffer<uint> usable,
    StructuredBuffer<uint> kp_image,
    StructuredBuffer<real> kp_xy,
    StructuredBuffer<uint> corr_ptr,
    StructuredBuffer<uint> corr_target,
    StructuredBuffer<int> point_of,
    StructuredBuffer<real> params64,
    StructuredBuffer<real> poses,
    StructuredBuffer<uint> image_camera,
    StructuredBuffer<real> xyz,
    RWStructuredBuffer<uint> best,
    uniform real max_sq,
    uniform uint model,
    uniform uint phase,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint k = tid.x;
    if (k >= count || frontier[k] == 0) return;
    int p = point_of[k];
    real3 x = loadD3(xyz, uint(p));
    for (uint e = corr_ptr[k]; e < corr_ptr[k + 1]; e++)
    {
        uint t = corr_target[e];
        if (point_of[t] >= 0 || !usableKeypoint(usable, kp_image, t))
            continue;
        real err = squaredError(params64, poses, image_camera, model, kp_image[t], loadXY(kp_xy, t), x);
        if (err <= max_sq)
            offerBest(best, t, err, uint(p), phase);
    }
}

[shader("compute")]
[numthreads(GROUP, 1, 1)]
void completeAssign(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint> best,
    RWStructuredBuffer<int> point_of,
    RWStructuredBuffer<uint> frontier,
    RWStructuredBuffer<uint> counters,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint k = tid.x;
    if (k >= count) return;
    uint p = best[3 * k + 2];
    frontier[k] = p != NONE ? 1u : 0u;
    if (p != NONE)
    {
        point_of[k] = int(p);
        InterlockedAdd(counters[STEP], 1u);
    }
}

// --- points: lengths, observation lists, filters ---------------------------------------------

[shader("compute")]
[numthreads(GROUP, 1, 1)]
void pointCount(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<int> point_of,
    RWStructuredBuffer<uint> length,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint k = tid.x;
    if (k >= count || point_of[k] < 0) return;
    InterlockedAdd(length[point_of[k]], 1u);
}

// Observations by point (point_ptr from the scan of lengths; cursor zeroed).
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void pointFill(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<int> point_of,
    StructuredBuffer<uint> point_ptr,
    RWStructuredBuffer<uint> cursor,
    RWStructuredBuffer<uint> observed,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint k = tid.x;
    if (k >= count || point_of[k] < 0) return;
    uint p = uint(point_of[k]);
    uint at;
    InterlockedAdd(cursor[p], 1u, at);
    observed[point_ptr[p] + at] = k;
}

// mode 0: reprojection error above max_sq (filter_points); 1: depth below epsilon
// (filter_negative_depth). Marks bad observations and counts them per point.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void markBad(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<int> point_of,
    StructuredBuffer<uint> kp_image,
    StructuredBuffer<real> kp_xy,
    StructuredBuffer<real> params64,
    StructuredBuffer<real> poses,
    StructuredBuffer<uint> image_camera,
    StructuredBuffer<real> xyz,
    RWStructuredBuffer<uint> bad,
    RWStructuredBuffer<uint> length,
    RWStructuredBuffer<uint> num_bad,
    RWStructuredBuffer<uint> counters,
    uniform real max_sq,
    uniform uint model,
    uniform uint mode,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint k = tid.x;
    if (k >= count) return;
    int p = point_of[k];
    if (p < 0)
    {
        bad[k] = 0;
        return;
    }
    real3 x = loadD3(xyz, uint(p));
    uint image = kp_image[k];
    bool is_bad;
    if (mode == 0)
        is_bad = squaredError(params64, poses, image_camera, model, image, loadXY(kp_xy, k), x) > max_sq;
    else
        is_bad = !positiveDepth(loadPose64(poses, image), x);
    bad[k] = is_bad ? 1u : 0u;
    InterlockedAdd(length[p], 1u);
    if (is_bad)
    {
        InterlockedAdd(num_bad[p], 1u);
        if (mode == 1)
            InterlockedAdd(counters[CHANGED], 1u);
    }
}

// mode 0: kill points with fewer than two observations, or at most one good one (counting the
// removed observations); 1: kill points with a bad observation and at most one good one;
// 2: kill points with fewer than two observations (remove_dead).
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void killPoints(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint> length,
    StructuredBuffer<uint> num_bad,
    RWStructuredBuffer<uint> alive,
    RWStructuredBuffer<uint> counters,
    uniform uint mode,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint p = tid.x;
    if (p >= count || alive[p] == 0) return;
    int n = int(length[p]), b = mode == 2 ? 0 : int(num_bad[p]);
    bool kill;
    if (mode == 0)
        kill = n < 2 || b >= n - 1;
    else if (mode == 1)
        kill = b > 0 && n - b <= 1;
    else
        kill = n < 2;
    if (!kill) return;
    alive[p] = 0;
    if (mode == 0)
        InterlockedAdd(counters[CHANGED], uint(n));
}

// Observations of dead points go; with use_bad, also the marked ones (counted with count_bad).
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void removeObservations(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint> alive,
    StructuredBuffer<uint> bad,
    RWStructuredBuffer<int> point_of,
    RWStructuredBuffer<uint> counters,
    uniform uint use_bad,
    uniform uint count_bad,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint k = tid.x;
    if (k >= count) return;
    int p = point_of[k];
    if (p < 0) return;
    if (alive[p] == 0)
        point_of[k] = -1;
    else if (use_bad != 0 && bad[k] != 0)
    {
        point_of[k] = -1;
        if (count_bad != 0)
            InterlockedAdd(counters[CHANGED], 1u);
    }
}

// Points none of whose observation pairs reach min_angle (cosine test) die; their observations
// count as removed.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void angleKill(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint> point_ptr,
    StructuredBuffer<uint> observed,
    StructuredBuffer<uint> kp_image,
    StructuredBuffer<real> poses,
    StructuredBuffer<real> xyz,
    RWStructuredBuffer<uint> alive,
    RWStructuredBuffer<uint> counters,
    uniform real cos2_min,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint p = tid.x;
    if (p >= count || alive[p] == 0) return;
    real3 x = loadD3(xyz, p);
    uint start = point_ptr[p], end = point_ptr[p + 1];
    for (uint i = start; i < end; i++)
    {
        real3 ci = centreOf(loadPose64(poses, kp_image[observed[i]]));
        for (uint j = i + 1; j < end; j++)
        {
            if (angleOk(ci, centreOf(loadPose64(poses, kp_image[observed[j]])), x, cos2_min))
                return;
        }
    }
    alive[p] = 0;
    InterlockedAdd(counters[CHANGED], end - start);
}

// Keystone's max_track_angle (float precision, for checks): the largest min(angle, pi - angle).
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void trackAngle(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint> point_ptr,
    StructuredBuffer<uint> observed,
    StructuredBuffer<uint> kp_image,
    StructuredBuffer<real> poses,
    StructuredBuffer<real> xyz,
    RWStructuredBuffer<float> angle,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint p = tid.x;
    if (p >= count) return;
    real3 x = loadD3(xyz, p);
    uint start = point_ptr[p], end = point_ptr[p + 1];
    float largest = 0.0;
    for (uint i = start; i < end; i++)
    {
        real3 a = x - centreOf(loadPose64(poses, kp_image[observed[i]]));
        for (uint j = i + 1; j < end; j++)
        {
            real3 b = x - centreOf(loadPose64(poses, kp_image[observed[j]]));
            real3 c = cross3(a, b);
            float theta = atan2(float(dsqrt(dot3(c, c))), float(dot3(a, b)));
            largest = max(largest, min(theta, 3.14159265f - theta));
        }
    }
    angle[p] = largest;
}

// --- merge_tracks ---------------------------------------------------------------------------

real3 mergedPosition(real3 xa, real3 xb, uint length_a, uint length_b)
{
    real la = real(length_a), lb = real(length_b);
    return (la * xa + lb * xb) / (la + lb);
}

bool allWithin(StructuredBuffer<uint> point_ptr, StructuredBuffer<uint> observed, StructuredBuffer<uint> kp_image,
               StructuredBuffer<real> kp_xy, StructuredBuffer<real> params64, StructuredBuffer<real> poses,
               StructuredBuffer<uint> image_camera, uint model, uint p, real3 x, real max_sq)
{
    for (uint i = point_ptr[p]; i < point_ptr[p + 1]; i++)
    {
        uint k = observed[i];
        if (!(squaredError(params64, poses, image_camera, model, kp_image[k], loadXY(kp_xy, k), x) <= max_sq))
            return false;
    }
    return true;
}

// Pairs of points joined by a correspondence, from the keypoints of active points (each pair of
// two active points once per edge, from its lower point): accepted if every observation of both
// reprojects within max_sq at the length-weighted position. Accepted pairs are listed and offer
// themselves (lower id) to both points.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void mergeCandidates(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint> active,
    StructuredBuffer<uint> corr_ptr,
    StructuredBuffer<uint> corr_target,
    StructuredBuffer<int> point_of,
    StructuredBuffer<uint> point_ptr,
    StructuredBuffer<uint> observed,
    StructuredBuffer<uint> length,
    StructuredBuffer<uint> kp_image,
    StructuredBuffer<real> kp_xy,
    StructuredBuffer<real> params64,
    StructuredBuffer<real> poses,
    StructuredBuffer<uint> image_camera,
    StructuredBuffer<real> xyz,
    RWStructuredBuffer<uint2> accepted,
    RWStructuredBuffer<uint> first,
    RWStructuredBuffer<uint> counters,
    uniform real max_sq,
    uniform uint model,
    uniform uint capacity,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint k = tid.x;
    if (k >= count) return;
    int pa = point_of[k];
    if (pa < 0 || active[pa] == 0) return;
    uint a = uint(pa);
    for (uint e = corr_ptr[k]; e < corr_ptr[k + 1]; e++)
    {
        int pb = point_of[corr_target[e]];
        if (pb < 0 || pb == pa)
            continue;
        uint b = uint(pb);
        if (active[b] != 0 && b < a)
            continue;
        real3 x = mergedPosition(loadD3(xyz, min(a, b)), loadD3(xyz, max(a, b)), length[min(a, b)], length[max(a, b)]);
        if (!allWithin(point_ptr, observed, kp_image, kp_xy, params64, poses, image_camera, model, a, x, max_sq)
            || !allWithin(point_ptr, observed, kp_image, kp_xy, params64, poses, image_camera, model, b, x, max_sq))
            continue;
        uint at;
        InterlockedAdd(counters[ACCEPTED], 1u, at);
        if (at < capacity)
            accepted[at] = uint2(min(a, b), max(a, b));
        InterlockedMin(first[2 * a], min(a, b));
        InterlockedMin(first[2 * b], min(a, b));
    }
}

[shader("compute")]
[numthreads(GROUP, 1, 1)]
void mergeFirst(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint2> accepted,
    RWStructuredBuffer<uint> first,
    StructuredBuffer<uint> counters,
    uniform uint capacity, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint i = tid.x;
    if (i >= min(counters[ACCEPTED], capacity)) return;
    uint2 ab = accepted[i];
    if (first[2 * ab.x] == ab.x)
        InterlockedMin(first[2 * ab.x + 1], ab.y);
    if (first[2 * ab.y] == ab.x)
        InterlockedMin(first[2 * ab.y + 1], ab.y);
}

// A pair merges when it is the first accepted pair (in key order) of both its points; the
// others wait, and their points stay active.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void mergeChoose(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint2> accepted,
    StructuredBuffer<uint> first,
    RWStructuredBuffer<uint> partner,
    RWStructuredBuffer<uint> next_active,
    StructuredBuffer<uint> counters,
    uniform uint capacity, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint i = tid.x;
    if (i >= min(counters[ACCEPTED], capacity)) return;
    uint2 ab = accepted[i];
    if (first[2 * ab.x] == ab.x && first[2 * ab.x + 1] == ab.y && first[2 * ab.y] == ab.x
        && first[2 * ab.y + 1] == ab.y)
    {
        partner[ab.x] = ab.y;
        partner[ab.y] = ab.x;
    }
    else
    {
        next_active[ab.x] = 1;
        next_active[ab.y] = 1;
    }
}

[shader("compute")]
[numthreads(GROUP, 1, 1)]
void mergeFlag(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint> partner,
    RWStructuredBuffer<uint> flag,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint p = tid.x;
    if (p >= count) return;
    flag[p] = partner[p] != NONE && p < partner[p] ? 1u : 0u;
}

// Merged pairs (lower point x, rank r) become point base + r.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void mergeApply(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint> partner,
    StructuredBuffer<uint> flag,
    StructuredBuffer<uint> rank,
    StructuredBuffer<uint> length,
    RWStructuredBuffer<real> xyz,
    RWStructuredBuffer<uint> alive,
    RWStructuredBuffer<uint> chain,
    RWStructuredBuffer<uint> new_id,
    RWStructuredBuffer<uint> next_active,
    uniform uint base,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint a = tid.x;
    if (a >= count || flag[a] == 0) return;
    uint b = partner[a];
    uint id = base + rank[a];
    real3 x = mergedPosition(real3(xyz[3 * a], xyz[3 * a + 1], xyz[3 * a + 2]),
                               real3(xyz[3 * b], xyz[3 * b + 1], xyz[3 * b + 2]), length[a], length[b]);
    xyz[3 * id] = x.x;
    xyz[3 * id + 1] = x.y;
    xyz[3 * id + 2] = x.z;
    alive[id] = 1;
    alive[a] = 0;
    alive[b] = 0;
    chain[id] = length[a] + length[b];
    chain[a] = 0;
    chain[b] = 0;
    new_id[a] = id;
    new_id[b] = id;
    next_active[id] = 1;
}

[shader("compute")]
[numthreads(GROUP, 1, 1)]
void relabel(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint> new_id,
    RWStructuredBuffer<int> point_of,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint k = tid.x;
    if (k >= count) return;
    int p = point_of[k];
    if (p >= 0 && new_id[p] != NONE)
        point_of[k] = int(new_id[p]);
}

// Sum of chain over alive points into counters[CHANGED].
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void chainSum(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint> chain,
    StructuredBuffer<uint> alive,
    RWStructuredBuffer<uint> counters,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint p = tid.x;
    if (p >= count || alive[p] == 0 || chain[p] == 0) return;
    InterlockedAdd(counters[CHANGED], chain[p]);
}

// --- compact ---------------------------------------------------------------------------------

[shader("compute")]
[numthreads(GROUP, 1, 1)]
void compactPoints(
    uint3 _group: SV_GroupID, uint _lane: SV_GroupIndex,
    StructuredBuffer<uint> alive,
    StructuredBuffer<uint> rank,
    StructuredBuffer<real> xyz,
    RWStructuredBuffer<real> next_xyz,
    RWStructuredBuffer<uint> new_id,
    uniform uint count, uniform uint _groups_x)
{
    uint3 tid = uint3((_group.y * _groups_x + _group.x) * GROUP + _lane, 0, 0);
    uint p = tid.x;
    if (p >= count) return;
    if (alive[p] == 0)
    {
        new_id[p] = NONE;
        return;
    }
    uint r = rank[p];
    new_id[p] = r;
    next_xyz[3 * r] = xyz[3 * p];
    next_xyz[3 * r + 1] = xyz[3 * p + 1];
    next_xyz[3 * r + 2] = xyz[3 * p + 2];
}
