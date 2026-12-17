// Feature matching and two-view geometry with COLMAP's settings: brute-force nearest
// neighbours of byte descriptors (dot products by DP4A or by hand) with the ratio test 0.8, the distance
// 0.7 (angles, acos of the normalised dot product) and the cross check; then per pair RANSAC
// for the fundamental matrix (7 points, Sampson error) and the homography (4 points, transfer
// error), 4 px, confidence 0.999, 100 to 10,000 trials, each refined on its inliers (LO-RANSAC).
// Points are normalised per image: (x - centre) * scale, scale 2 / max(width, height).
// With SFM_RAYS (pairs with a panorama, whose points lie all around) they are directions instead,
// and the errors are the same ones measured on the sphere, in pixels.

#include "common/df64.slang"

#if defined(SFM_DF64)
typedef df64 real;
#elif defined(SFM_NO_DOUBLE)
typedef float real;
#else
typedef double real;
#endif

// sqrt/abs through comparisons and a Newton-refined rsqrt, valid in every real mode
// (DXIL and Metal have no fp64 transcendentals; df64 has none either).
real dabs_m(real a) { return a < real(0.0) ? -a : a; }
real invSqrtM(real a)
{
    real y = real(rsqrt(float(a)));
    [ForceUnroll]
    for (uint k = 0; k < 3; k++)
        y = y * (real(1.5) - real(0.5) * a * y * y);
    return y;
}
#if defined(SFM_NO_DOUBLE)
real dsqrt_m(real a) { return sqrt(a); }  // Right for inf too, which a * rsqrt(a) turns into NaN.
#else
real dsqrt_m(real a) { return a > real(0.0) ? a * invSqrtM(a) : real(0.0); }
#endif
real dsign_m(real a) { return real(a < real(0.0) ? -1.0 : 1.0); }

static const uint ROWS = 64;
static const uint WORDS = 32;
static const uint MATCH_GROUP = 256;
static const uint NONE = 0xFFFFFFFFu;
static const float DIST_NORM = 1.0 / (512.0 * 512.0);

// --- nearest neighbours -------------------------------------------------------------------------

// The dot product of 4 bytes, plus acc. SFM_BYTE_DOT: by hand, for drivers whose DP4A is
// emulated slowly (Intel on D3D12: 10x slower); the matcher times both and keeps the faster.
uint dot4(uint x, uint y, uint acc)
{
#ifdef SFM_BYTE_DOT
    return acc + (x & 255u) * (y & 255u) + ((x >> 8) & 255u) * ((y >> 8) & 255u)
           + ((x >> 16) & 255u) * ((y >> 16) & 255u) + (x >> 24) * (y >> 24);
#else
    return dot4add_u8packed(x, y, acc);
#endif
}

groupshared uint _q[ROWS][WORDS + 1];
groupshared uint _t[ROWS][WORDS + 1];
// uint3 would be 12 bytes on Vulkan/D3D12 but 16 on Metal (vector alignment), pushing the
// workgroup 512 bytes past Metal's 32KB threadgroup limit; uint2 + uint is 12 everywhere.
groupshared uint2 _part_ab[ROWS][16];
groupshared uint _part_i[ROWS][16];

// For each of the n query descriptors, its nearest of the m train descriptors when it passes the
// distance and ratio tests (else NONE), to best[offset + row]. Workgroup: 64 rows; thread: 4 rows
// by 4 columns of each 64-column tile.
[shader("compute")]
[numthreads(MATCH_GROUP, 1, 1)]
void nearest(uint3 gid: SV_GroupID, uint lid: SV_GroupIndex, StructuredBuffer<uint> query,
             StructuredBuffer<uint> train, RWStructuredBuffer<uint> best, uniform uint n, uniform uint m,
             uniform uint offset, uniform float max_ratio, uniform float max_distance)
{
    uint row0 = gid.x * ROWS;
    uint tr = lid / 16, tc = lid % 16;
    for (uint k = lid; k < ROWS * WORDS; k += MATCH_GROUP)
    {
        uint r = k / WORDS, w = k % WORDS;
        _q[r][w] = row0 + r < n ? query[(row0 + r) * WORDS + w] : 0u;
    }
    int b1[4], b2[4];
    uint bi[4];
    for (uint i = 0; i < 4; i++) { b1[i] = -1; b2[i] = -1; bi[i] = NONE; }
    for (uint col0 = 0; col0 < m; col0 += ROWS)
    {
        GroupMemoryBarrierWithGroupSync();
        for (uint k = lid; k < ROWS * WORDS; k += MATCH_GROUP)
        {
            uint c = k / WORDS, w = k % WORDS;
            _t[c][w] = col0 + c < m ? train[(col0 + c) * WORDS + w] : 0u;
        }
        GroupMemoryBarrierWithGroupSync();
        uint acc[4][4];
        for (uint i = 0; i < 4; i++)
            for (uint j = 0; j < 4; j++) acc[i][j] = 0u;
        for (uint w = 0; w < WORDS; w++)
        {
            uint q[4], t[4];
            for (uint i = 0; i < 4; i++) { q[i] = _q[tr * 4 + i][w]; t[i] = _t[tc * 4 + i][w]; }
            for (uint i = 0; i < 4; i++)
                for (uint j = 0; j < 4; j++) acc[i][j] = dot4(q[i], t[j], acc[i][j]);
        }
        for (uint j = 0; j < 4; j++)
        {
            uint col = col0 + tc * 4 + j;
            if (col >= m) continue;
            for (uint i = 0; i < 4; i++)
            {
                int d = int(acc[i][j]);
                if (d > b1[i]) { b2[i] = b1[i]; b1[i] = d; bi[i] = col; }
                else if (d > b2[i]) b2[i] = d;
            }
        }
    }
    for (uint i = 0; i < 4; i++)
    {
        _part_ab[tr * 4 + i][tc] = uint2(asuint(b1[i]), asuint(b2[i]));
        _part_i[tr * 4 + i][tc] = bi[i];
    }
    GroupMemoryBarrierWithGroupSync();
    if (lid >= ROWS || row0 + lid >= n) return;
    int best1 = -1, best2 = -1;
    uint index = NONE;
    for (uint c = 0; c < 16; c++)
    {
        uint2 p = _part_ab[lid][c];
        uint pi = _part_i[lid][c];
        int d1 = asint(p.x), d2 = asint(p.y);
        if (d1 > best1 || (d1 == best1 && pi < index))
        {
            best2 = max(best1, d2);
            best1 = d1;
            index = pi;
        }
        else best2 = max(best2, d1);
    }
    uint result = NONE;
    if (best1 >= 0)
    {
        float d1 = acos(min(float(best1) * DIST_NORM, 1.0));
        float d2 = acos(min(float(max(best2, 0)) * DIST_NORM, 1.0));
        if (d1 <= max_distance && d1 < max_ratio * d2) result = index;
    }
    best[offset + row0 + lid] = result;
}

// --- cross check --------------------------------------------------------------------------------

groupshared uint _scan[MATCH_GROUP];

// pairs: (best12 offset, n, best21 offset, m); place: (matches offset). Matches i -> j kept when
// j's nearest is i, in the order of i; counts[pair] their number. Mode 0 only counts.
[shader("compute")]
[numthreads(MATCH_GROUP, 1, 1)]
void crossCheck(uint3 gid: SV_GroupID, uint lid: SV_GroupIndex, StructuredBuffer<uint> best,
                StructuredBuffer<uint4> pairs, StructuredBuffer<uint> place, RWStructuredBuffer<uint2> matches,
                RWStructuredBuffer<uint> counts, uniform uint first, uniform uint mode)
{
    uint pair = first + gid.x;
    uint4 p = pairs[pair];
    uint out = mode != 0u ? place[pair] : 0u;
    uint total = 0;
    for (uint i0 = 0; i0 < p.y; i0 += MATCH_GROUP)
    {
        uint i = i0 + lid;
        uint j = i < p.y ? best[p.x + i] : NONE;
        uint keep = j != NONE && best[p.z + j] == i ? 1u : 0u;
        _scan[lid] = keep;
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = 1; stride < MATCH_GROUP; stride *= 2)
        {
            uint v = lid >= stride ? _scan[lid - stride] : 0u;
            GroupMemoryBarrierWithGroupSync();
            _scan[lid] += v;
            GroupMemoryBarrierWithGroupSync();
        }
        if (keep != 0u && mode != 0u) matches[out + total + _scan[lid] - 1] = uint2(i, j);
        total += _scan[MATCH_GROUP - 1];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lid == 0) counts[pair] = total;
}

// --- two-view geometry --------------------------------------------------------------------------

static const uint VERIFY_GROUP = 128;
static const uint MAX_TRIALS = 10000;
static const uint MIN_TRIALS = 100;
static const uint LO_STEPS = 4;

uint hash(uint x)
{
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}

struct Points
{
#ifdef SFM_RAYS
    StructuredBuffer<float4> rays;
#else
    StructuredBuffer<float2> kp;
#endif
    StructuredBuffer<uint2> matches;
    uint first, kp_a, kp_b;
    float4 norm;  // centre a, centre b
    float2 scale; // scale a, scale b

#ifdef SFM_RAYS
    float4 a(uint k) { return rays[kp_a + matches[first + k].x]; }
    float4 b(uint k) { return rays[kp_b + matches[first + k].y]; }
#else
    float2 a(uint k) { return (kp[kp_a + matches[first + k].x] - norm.xy) * scale.x; }
    float2 b(uint k) { return (kp[kp_b + matches[first + k].y] - norm.zw) * scale.y; }
#endif
};

typealias Mat3 = float3x3;

#ifdef SFM_RAYS
// xyz a direction. w > 0: of unit length, w radians a pixel. w < 0: an ordinary photo's normalised
// point (x, y, 1), -w units a pixel.
typealias Point = float4;

// The squared length of the gradient, per pixel of p, of dot(line, p.xyz).
float slope2(float3 l, Point p, float e)
{
    return (p.w > 0.0 ? max(dot(l, l) - e * e, 0.0) : dot(l.xy, l.xy)) * p.w * p.w;
}

float sampson(Mat3 f, Point p, Point q)
{
    float3 fx = mul(f, p.xyz), fty = mul(q.xyz, f);
    float e = dot(q.xyz, fx);
    float d = slope2(fx, q, e) + slope2(fty, p, e);
    return d > 0.0 ? e * e / d : 1e30;
}

float transfer(Mat3 h, Point p, Point q)
{
    float3 x = mul(h, p.xyz);
    if (q.w > 0.0)
    {
        float3 off = cross(x, q.xyz);  // The sine of the angle, times the length of x.
        float n = dot(x, x);
        return n > 0.0 ? dot(off, off) / (n * q.w * q.w) : 1e30;
    }
    if (abs(x.z) < 1e-12) return 1e30;
    float2 d = (x.xy / x.z - q.xy) / q.w;
    return dot(d, d);
}

// Two directions t across q: t . (H p) = 0 says that H p points to q.
float3 across(Point q, uint half)
{
    if (q.w < 0.0) return half == 0 ? float3(0.0, -1.0, q.y) : float3(1.0, 0.0, -q.x);
    float3 t = normalize(cross(q.xyz, abs(q.x) < 0.6 ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0)));
    return half == 0 ? t : cross(q.xyz, t);
}
#else
typealias Point = float2;

float sampson(Mat3 f, float2 p, float2 q)
{
    float3 x = float3(p, 1.0), y = float3(q, 1.0);
    float3 fx = mul(f, x), fty = mul(y, f);
    float e = dot(y, fx);
    float d = fx.x * fx.x + fx.y * fx.y + fty.x * fty.x + fty.y * fty.y;
    return d > 0.0 ? e * e / d : 1e30;
}

float transfer(Mat3 h, float2 p, float2 q)
{
    float3 x = mul(h, float3(p, 1.0));
    if (abs(x.z) < 1e-12) return 1e30;
    float2 d = x.xy / x.z - q;
    return dot(d, d);
}
#endif

// Null space of the r x 9 system a (r = 7: two vectors; r = 8: one) by Gauss-Jordan with
// partial pivoting. False when the rank is short.
bool nullSpace(inout float a[8][9], uint r, out float v0[9], out float v1[9])
{
    uint pivot_col[8];
    uint row = 0;
    for (uint c = 0; c < 9 && row < r; c++)
    {
        uint best = row;
        for (uint i = row + 1; i < r; i++)
            if (abs(a[i][c]) > abs(a[best][c])) best = i;
        if (abs(a[best][c]) < 1e-9) continue;
        for (uint j = 0; j < 9; j++) { float t = a[row][j]; a[row][j] = a[best][j]; a[best][j] = t; }
        float inv = 1.0 / a[row][c];
        for (uint j = 0; j < 9; j++) a[row][j] *= inv;
        for (uint i = 0; i < r; i++)
        {
            if (i == row) continue;
            float g = a[i][c];
            if (g != 0.0)
                for (uint j = 0; j < 9; j++) a[i][j] -= g * a[row][j];
        }
        pivot_col[row] = c;
        row++;
    }
    for (uint j = 0; j < 9; j++) { v0[j] = 0.0; v1[j] = 0.0; }
    if (row < r) return false;
    uint free_cols[2];
    uint nfree = 0, next = 0;
    for (uint c = 0; c < 9; c++)
    {
        if (next < r && pivot_col[next] == c) { next++; continue; }
        if (nfree < 2) free_cols[nfree] = c;
        nfree++;
    }
    v0[free_cols[0]] = 1.0;
    for (uint i = 0; i < r; i++) v0[pivot_col[i]] = -a[i][free_cols[0]];
    if (nfree > 1)
    {
        v1[free_cols[1]] = 1.0;
        for (uint i = 0; i < r; i++) v1[pivot_col[i]] = -a[i][free_cols[1]];
    }
    return true;
}

Mat3 toMat(float v[9]) { return Mat3(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]); }

// Real roots of c3 x^3 + c2 x^2 + c1 x + c0.
uint cubicRoots(float c3, float c2, float c1, float c0, out float roots[3])
{
    roots[0] = roots[1] = roots[2] = 0.0;
    if (abs(c3) < 1e-12 * (abs(c2) + abs(c1) + abs(c0)))
    {
        if (abs(c2) < 1e-12) { if (abs(c1) < 1e-12) return 0; roots[0] = -c0 / c1; return 1; }
        float disc = c1 * c1 - 4.0 * c2 * c0;
        if (disc < 0.0) return 0;
        float s = sqrt(disc);
        roots[0] = (-c1 + s) / (2.0 * c2);
        roots[1] = (-c1 - s) / (2.0 * c2);
        return 2;
    }
    float a = c2 / c3, b = c1 / c3, c = c0 / c3;
    float q = (a * a - 3.0 * b) / 9.0, r = (2.0 * a * a * a - 9.0 * a * b + 27.0 * c) / 54.0;
    float q3 = q * q * q;
    if (r * r < q3)
    {
        float t = acos(clamp(r / sqrt(q3), -1.0, 1.0));
        float m = -2.0 * sqrt(q);
        roots[0] = m * cos(t / 3.0) - a / 3.0;
        roots[1] = m * cos((t + 2.0 * 3.14159265358979) / 3.0) - a / 3.0;
        roots[2] = m * cos((t - 2.0 * 3.14159265358979) / 3.0) - a / 3.0;
        return 3;
    }
    float big = -sign(r) * pow(abs(r) + sqrt(r * r - q3), 1.0 / 3.0);
    float small = big != 0.0 ? q / big : 0.0;
    roots[0] = big + small - a / 3.0;
    return 1;
}

struct Score
{
    uint count;
    float cost;
};

bool better(Score s, Score t) { return s.count > t.count || (s.count == t.count && s.cost < t.cost); }

Score scoreF(Points pts, uint n, Mat3 f, float thr2)
{
    Score s = { 0u, 0.0 };
    for (uint k = 0; k < n; k++)
    {
        float r = sampson(f, pts.a(k), pts.b(k));
        if (r <= thr2) { s.count++; s.cost += r; }
        else s.cost += thr2;
    }
    return s;
}

Score scoreH(Points pts, uint n, Mat3 h, float thr2)
{
    Score s = { 0u, 0.0 };
    for (uint k = 0; k < n; k++)
    {
        float r = transfer(h, pts.a(k), pts.b(k));
        if (r <= thr2) { s.count++; s.cost += r; }
        else s.cost += thr2;
    }
    return s;
}

void sample(uint seed, uint n, uint count, out uint idx[8])
{
    for (uint i = 0; i < 8; i++) idx[i] = 0;
    for (uint i = 0; i < count; i++)
    {
        uint attempt = 0;
        while (true)
        {
            uint v = hash(seed * 16u + i * 977u + attempt * 7919u) % n;
            bool seen = false;
            for (uint j = 0; j < i; j++) seen = seen || idx[j] == v;
            attempt++;
            if (!seen || attempt > 64) { idx[i] = v; break; }
        }
    }
}

// --- least squares fits on the inliers (real, the 9 x 9 normal matrix's smallest eigenvector) --

void jacobiSmallest(inout real m[9][9], out real v[9])
{
    real e[9][9];
    for (uint i = 0; i < 9; i++)
        for (uint j = 0; j < 9; j++) e[i][j] = i == j ? real(1.0) : real(0.0);
    for (uint sweep = 0; sweep < 12; sweep++)
        for (uint p = 0; p < 8; p++)
            for (uint q = p + 1; q < 9; q++)
            {
                real apq = m[p][q];
                if (dabs_m(apq) < real(1e-30)) continue;
                real theta = (m[q][q] - m[p][p]) / (real(2.0) * apq);
                real t = dsign_m(theta) / (dabs_m(theta) + dsqrt_m(theta * theta + real(1.0)));
                if (theta == real(0.0)) t = real(1.0);
                real c = real(1.0) / dsqrt_m(t * t + real(1.0)), s = t * c;
                for (uint k = 0; k < 9; k++)
                {
                    real mkp = m[k][p], mkq = m[k][q];
                    m[k][p] = c * mkp - s * mkq;
                    m[k][q] = s * mkp + c * mkq;
                }
                for (uint k = 0; k < 9; k++)
                {
                    real mpk = m[p][k], mqk = m[q][k];
                    m[p][k] = c * mpk - s * mqk;
                    m[q][k] = s * mpk + c * mqk;
                }
                for (uint k = 0; k < 9; k++)
                {
                    real ekp = e[k][p], ekq = e[k][q];
                    e[k][p] = c * ekp - s * ekq;
                    e[k][q] = s * ekp + c * ekq;
                }
            }
    uint smallest = 0;
    for (uint i = 1; i < 9; i++)
        if (m[i][i] < m[smallest][smallest]) smallest = i;
    for (uint i = 0; i < 9; i++) v[i] = e[i][smallest];
}

void rowOf(bool homography, uint half, Point p, Point q, out real r[9])
{
#ifdef SFM_RAYS
    float3 l = homography ? across(q, half) : q.xyz;
    for (uint i = 0; i < 3; i++)
        for (uint j = 0; j < 3; j++) r[3 * i + j] = real(l[i]) * real(p[j]);
#else
    real x1 = real(p.x), y1 = real(p.y), x2 = real(q.x), y2 = real(q.y);
    if (!homography)
    {
        r[0] = x2 * x1; r[1] = x2 * y1; r[2] = x2; r[3] = y2 * x1; r[4] = y2 * y1; r[5] = y2;
        r[6] = x1; r[7] = y1; r[8] = real(1.0);
    }
    else if (half == 0)
    {
        r[0] = 0; r[1] = 0; r[2] = 0; r[3] = -x1; r[4] = -y1; r[5] = -1;
        r[6] = y2 * x1; r[7] = y2 * y1; r[8] = y2;
    }
    else
    {
        r[0] = x1; r[1] = y1; r[2] = 1; r[3] = 0; r[4] = 0; r[5] = 0;
        r[6] = -x2 * x1; r[7] = -x2 * y1; r[8] = -x2;
    }
#endif
}

groupshared real _sum[VERIFY_GROUP][15];
groupshared real _normal[45];
groupshared Score _score[VERIFY_GROUP];
groupshared float _model[VERIFY_GROUP][9];
groupshared float _best[9];
groupshared uint _flag[2];

// The model fitted by least squares to the inliers of `model` (in _best), into _best when it has
// more inliers. All threads.
void refine(Points pts, uint n, bool homography, float thr2, uint lid, inout Score best)
{
    for (uint step = 0; step < LO_STEPS; step++)
    {
        Mat3 current = Mat3(_best[0], _best[1], _best[2], _best[3], _best[4], _best[5], _best[6], _best[7], _best[8]);
        for (uint part = 0; part < 3; part++)
        {
            real acc[15];
            for (uint e = 0; e < 15; e++) acc[e] = real(0.0);
            for (uint k = lid; k < n; k += VERIFY_GROUP)
            {
                Point p = pts.a(k), q = pts.b(k);
                float r = homography ? transfer(current, p, q) : sampson(current, p, q);
                if (r > thr2) continue;
                for (uint half = 0; half < (homography ? 2u : 1u); half++)
                {
                    real row[9];
                    rowOf(homography, half, p, q, row);
                    uint e = 0, index = 0;
                    for (uint i = 0; i < 9; i++)
                        for (uint j = i; j < 9; j++, index++)
                            if (index / 15 == part) acc[index % 15] += row[i] * row[j];
                }
            }
            for (uint e = 0; e < 15; e++) _sum[lid][e] = acc[e];
            GroupMemoryBarrierWithGroupSync();
            for (uint stride = VERIFY_GROUP / 2; stride > 0; stride /= 2)
            {
                if (lid < stride)
                    for (uint e = 0; e < 15; e++) _sum[lid][e] += _sum[lid + stride][e];
                GroupMemoryBarrierWithGroupSync();
            }
            if (lid < 15) _normal[part * 15 + lid] = _sum[0][lid];
            GroupMemoryBarrierWithGroupSync();
        }
        if (lid == 0)
        {
            real m[9][9];
            uint index = 0;
            for (uint i = 0; i < 9; i++)
                for (uint j = i; j < 9; j++, index++) { m[i][j] = _normal[index]; m[j][i] = _normal[index]; }
            real v[9];
            jacobiSmallest(m, v);
            for (uint i = 0; i < 9; i++) _model[0][i] = float(v[i]);
            if (!homography)
            {
                // Rank two: remove the component along the smallest right singular vector.
                Mat3 f = toMat(_model[0]);
                Mat3 ftf = mul(transpose(f), f);
                float3 w = normalize(float3(1.0, 1.0, 1.0));
                // Inverse iteration for the smallest eigenvector of F^T F.
                Mat3 inv = inverse3x3(ftf + Mat3(1e-12, 0, 0, 0, 1e-12, 0, 0, 0, 1e-12));
                for (uint it = 0; it < 30; it++) w = normalize(mul(inv, w));
                float3 fw = mul(f, w);
                for (uint i = 0; i < 3; i++)
                    for (uint j = 0; j < 3; j++) _model[0][i * 3 + j] -= fw[i] * w[j];
            }
        }
        GroupMemoryBarrierWithGroupSync();
        Mat3 fitted = toMat(_model[0]);
        Score partial = { 0u, 0.0 };
        for (uint k = lid; k < n; k += VERIFY_GROUP)
        {
            Point p = pts.a(k), q = pts.b(k);
            float r = homography ? transfer(fitted, p, q) : sampson(fitted, p, q);
            if (r <= thr2) { partial.count++; partial.cost += r; }
            else partial.cost += thr2;
        }
        _score[lid] = partial;
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = VERIFY_GROUP / 2; stride > 0; stride /= 2)
        {
            if (lid < stride)
            {
                _score[lid].count += _score[lid + stride].count;
                _score[lid].cost += _score[lid + stride].cost;
            }
            GroupMemoryBarrierWithGroupSync();
        }
        Score s = _score[0];
        GroupMemoryBarrierWithGroupSync();
        if (!better(s, best)) break;
        best = s;
        if (lid < 9) _best[lid] = _model[0][lid];
        GroupMemoryBarrierWithGroupSync();
    }
}

Mat3 inverse3x3(Mat3 m)
{
    float det = determinant(m);
    Mat3 c;
    c[0][0] = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    c[0][1] = m[0][2] * m[2][1] - m[0][1] * m[2][2];
    c[0][2] = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    c[1][0] = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    c[1][1] = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    c[1][2] = m[0][2] * m[1][0] - m[0][0] * m[1][2];
    c[2][0] = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    c[2][1] = m[0][1] * m[2][0] - m[0][0] * m[2][1];
    c[2][2] = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    return c * (1.0 / det);
}

// One RANSAC (fundamental matrix or homography) of one pair with all threads; the best model
// in _best, its score returned.
Score ransac(Points pts, uint n, bool homography, float thr2, uint seed, uint lid)
{
    uint sample_size = homography ? 4u : 7u;
    Score best = { 0u, 1e30 };
    if (lid < 9) _best[lid] = 0.0;
    uint trials = 0, needed = MAX_TRIALS;
    while (trials < max(MIN_TRIALS, min(needed, MAX_TRIALS)))
    {
        Score mine = { 0u, 1e30 };
        float model[9];
        for (uint i = 0; i < 9; i++) model[i] = 0.0;
        uint idx[8];
        sample(hash(seed ^ (trials + lid) * 0x9E3779B9u), n, sample_size, idx);
        float a[8][9];
        for (uint i = 0; i < 8; i++)
            for (uint j = 0; j < 9; j++) a[i][j] = 0.0;
        if (homography)
        {
            for (uint i = 0; i < 4; i++)
            {
                Point p = pts.a(idx[i]), q = pts.b(idx[i]);
#ifdef SFM_RAYS
                float3 l0 = across(q, 0), l1 = across(q, 1);
                for (uint j = 0; j < 9; j++)
                {
                    a[2 * i][j] = l0[j / 3] * p[j % 3];
                    a[2 * i + 1][j] = l1[j / 3] * p[j % 3];
                }
#else
                a[2 * i][3] = -p.x; a[2 * i][4] = -p.y; a[2 * i][5] = -1.0;
                a[2 * i][6] = q.y * p.x; a[2 * i][7] = q.y * p.y; a[2 * i][8] = q.y;
                a[2 * i + 1][0] = p.x; a[2 * i + 1][1] = p.y; a[2 * i + 1][2] = 1.0;
                a[2 * i + 1][6] = -q.x * p.x; a[2 * i + 1][7] = -q.x * p.y; a[2 * i + 1][8] = -q.x;
#endif
            }
            float v0[9], v1[9];
            if (nullSpace(a, 8, v0, v1))
            {
                Score s = scoreH(pts, n, toMat(v0), thr2);
                if (better(s, mine)) { mine = s; model = v0; }
            }
        }
        else
        {
            for (uint i = 0; i < 7; i++)
            {
                Point p = pts.a(idx[i]), q = pts.b(idx[i]);
#ifdef SFM_RAYS
                for (uint j = 0; j < 9; j++) a[i][j] = q[j / 3] * p[j % 3];
#else
                a[i][0] = q.x * p.x; a[i][1] = q.x * p.y; a[i][2] = q.x;
                a[i][3] = q.y * p.x; a[i][4] = q.y * p.y; a[i][5] = q.y;
                a[i][6] = p.x; a[i][7] = p.y; a[i][8] = 1.0;
#endif
            }
            float v0[9], v1[9];
            if (nullSpace(a, 7, v0, v1))
            {
                Mat3 f1 = toMat(v0), f2 = toMat(v1);
                float d0 = determinant(f2), d1 = determinant(f1), dm1 = determinant(-f1 + 2.0 * f2);
                float d2 = determinant(2.0 * f1 - f2);
                float c0 = d0, c2 = 0.5 * (d1 + dm1) - c0;
                float c3 = (d2 - 4.0 * c2 - c0 - (d1 - dm1)) / 6.0;
                float c1 = 0.5 * (d1 - dm1) - c3;
                float roots[3];
                uint count = cubicRoots(c3, c2, c1, c0, roots);
                for (uint r = 0; r < count; r++)
                {
                    Mat3 f = roots[r] * f1 + (1.0 - roots[r]) * f2;
                    Score s = scoreF(pts, n, f, thr2);
                    if (better(s, mine))
                    {
                        mine = s;
                        for (uint i = 0; i < 3; i++)
                            for (uint j = 0; j < 3; j++) model[i * 3 + j] = f[i][j];
                    }
                }
            }
        }
        _score[lid] = mine;
        for (uint i = 0; i < 9; i++) _model[lid][i] = model[i];
        GroupMemoryBarrierWithGroupSync();
        if (lid == 0)
        {
            uint winner = NONE;
            for (uint t = 0; t < VERIFY_GROUP; t++)
                if (better(_score[t], best)) { best = _score[t]; winner = t; }
            _flag[0] = winner;
        }
        GroupMemoryBarrierWithGroupSync();
        uint winner = _flag[0];
        if (winner != NONE)
        {
            best = _score[winner];
            if (lid < 9) _best[lid] = _model[winner][lid];
            GroupMemoryBarrierWithGroupSync();
            if (best.count >= sample_size + 1)
                refine(pts, n, homography, thr2, lid, best);
        }
        GroupMemoryBarrierWithGroupSync();
        trials += VERIFY_GROUP;
        float ratio = float(best.count) / float(n);
        float fail = 1.0 - pow(ratio, float(sample_size));
        if (ratio >= 1.0) needed = 0;
        else if (fail < 1.0 && fail > 0.0) needed = uint(min(log(1.0 - 0.999) / log(fail), float(MAX_TRIALS)));
    }
    return best;
}

// pairs: (matches offset, count, keypoint offset a, keypoint offset b); norms: (centre a, centre
// b), scales: (scale a, scale b). Results per pair: F (9), H (9), F inliers, H inliers (as
// floats); flags per match: bit 0 an F inlier, bit 1 an H inlier. keys: each pair's own seed, so
// that its result does not depend on the other pairs.
[shader("compute")]
[numthreads(VERIFY_GROUP, 1, 1)]
void verify(uint3 gid: SV_GroupID, uint lid: SV_GroupIndex,
#ifdef SFM_RAYS
            StructuredBuffer<float4> kp,
#else
            StructuredBuffer<float2> kp,
#endif
            StructuredBuffer<uint2> matches, StructuredBuffer<uint4> pairs, StructuredBuffer<float4> norms,
            StructuredBuffer<float2> scales, StructuredBuffer<uint> counts, StructuredBuffer<uint> keys,
            RWStructuredBuffer<float> results,
            RWStructuredBuffer<uint> flags, uniform uint first, uniform float max_error, uniform uint min_inliers,
            uniform uint seed)
{
    uint pair = first + gid.x;
    uint4 p = pairs[pair];
    uint n = counts[pair];
    Points pts = { kp, matches, p.x, p.z, p.w, norms[pair], scales[pair] };
    float scale = sqrt(scales[pair].x * scales[pair].y);
    float thr2 = (max_error * scale) * (max_error * scale);
#ifdef SFM_RAYS
    thr2 = max_error * max_error;
#endif
    Score sf = { 0u, 0.0 }, sh = { 0u, 0.0 };
    float f[9], h[9];
    for (uint i = 0; i < 9; i++) { f[i] = 0.0; h[i] = 0.0; }
    if (n >= min_inliers && n >= 8)
    {
        sf = ransac(pts, n, false, thr2, hash(seed + keys[pair] * 2u), lid);
        for (uint i = 0; i < 9; i++) f[i] = _best[i];
        GroupMemoryBarrierWithGroupSync();
        sh = ransac(pts, n, true, thr2, hash(seed + keys[pair] * 2u + 1u), lid);
        for (uint i = 0; i < 9; i++) h[i] = _best[i];
    }
    Mat3 fm = toMat(f), hm = toMat(h);
    for (uint k = lid; k < n; k += VERIFY_GROUP)
    {
        uint bits = 0;
        if (sf.count > 0 && sampson(fm, pts.a(k), pts.b(k)) <= thr2) bits |= 1u;
        if (sh.count > 0 && transfer(hm, pts.a(k), pts.b(k)) <= thr2) bits |= 2u;
        flags[p.x + k] = bits;
    }
    if (lid == 0)
    {
        for (uint i = 0; i < 9; i++) { results[pair * 20 + i] = f[i]; results[pair * 20 + 9 + i] = h[i]; }
        results[pair * 20 + 18] = float(sf.count);
        results[pair * 20 + 19] = float(sh.count);
    }
}
