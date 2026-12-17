// Point triangulation after Keystone (keystone_sfm.gpu.triangulation, MIT), itself COLMAP's:
// two-view DLT, LO-RANSAC per set of observations with the angular error, the multi-view
// triangulation of the inliers, cheirality and triangulation-angle checks.
//
// All in real, in world coordinates, as Keystone. DXIL here has no real sqrt and no real
// transcendental functions: square roots go through a Newton-refined float rsqrt, the angular
// error is atan(|r x x| / r.x) by its series (exact for errors up to 0.24 rad, beyond which no
// threshold applies) and the triangulation angle test compares cosines without an angle.

#ifndef SFM_TRIANGULATE_SLANG
#define SFM_TRIANGULATE_SLANG

#include "sfm/camera.slang"
#include "common/df64.slang"

// Triangulation numerics follow the device's fp64 support: native real where it
// exists, df64 emulation (fp32 pairs, same 8-byte layout) under SFM_DF64. Buffers of
// real keep one indexing on both paths; hosts pack fp64 bits or hi/lo float pairs.
#ifdef SFM_DF64
typealias real = df64;
typealias real2 = df64_2;
typealias real3 = df64_3;
typealias real4 = df64_4;
#else
typealias real = double;
typealias real2 = double2;
typealias real3 = double3;
typealias real4 = double4;
#endif

static const uint POSE64 = 12;          // R row-major, then t (cam_from_world), real
static const uint SET_GROUP = 32;
static const uint MAX_EXHAUSTIVE = 15;
static const uint SAMPLED_PAIRS = 256;
static const uint LOCAL_ITERATIONS = 10;
static const uint JACOBI_SWEEPS = 12;
static const uint NONE = 0xFFFFFFFFu;

// --- real helpers ---------------------------------------------------------------------------

real dot3(real3 a, real3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
real3 cross3(real3 a, real3 b)
{
    return real3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
real dabs(real a) { return a < 0.0 ? -a : a; }
bool dfinite(real a) { return a - a == 0.0; }

// 1 / sqrt(a), a > 0, to real precision.
real invSqrt(real a)
{
    real y = real(rsqrt(float(a)));
    [ForceUnroll]
    for (uint k = 0; k < 3; k++)
        y = y * (real(1.5) - real(0.5) * a * y * y);
    return y;
}
real dsqrt(real a) { return a > 0.0 ? a * invSqrt(a) : real(0.0); }

// atan(t) for 0 <= t <= 0.25 by its series (t^29 / 29 < 1e-19 t).
real atanSmall(real t)
{
    real t2 = t * t;
    real sum = 0.0;
    for (int k = 14; k >= 0; k--)
    {
        real term = real(1) / real(2 * k + 1);
        sum = (k & 1) != 0 ? sum * t2 - term : sum * t2 + term;
    }
    // sum = 1 - t2/3 + t2^2/5 - ...; the loop builds it from the inside with alternating signs.
    return t * sum;
}

struct Pose64
{
    real3 r0, r1, r2;
    real3 t;
};

Pose64 loadPose64(StructuredBuffer<real> poses, uint image)
{
    uint b = image * POSE64;
    Pose64 p;
    p.r0 = real3(poses[b + 0], poses[b + 1], poses[b + 2]);
    p.r1 = real3(poses[b + 3], poses[b + 4], poses[b + 5]);
    p.r2 = real3(poses[b + 6], poses[b + 7], poses[b + 8]);
    p.t = real3(poses[b + 9], poses[b + 10], poses[b + 11]);
    return p;
}

real3 toCamera(Pose64 p, real3 x) { return real3(dot3(p.r0, x), dot3(p.r1, x), dot3(p.r2, x)) + p.t; }
real3 centreOf(Pose64 p) { return -(p.r0 * p.t.x + p.r1 * p.t.y + p.r2 * p.t.z); }

real3 loadD3(StructuredBuffer<real> b, uint i) { return real3(b[3 * i], b[3 * i + 1], b[3 * i + 2]); }

// COLMAP's HasPointPositiveDepth.
bool positiveDepth(Pose64 p, real3 x) { return dot3(p.r2, x) + p.t.z >= 2.220446049250313e-16; }

// Squared angular error between a unit ray and the camera-frame point; huge beyond 0.24 rad.
real angularSq(real3 ray, real3 x)
{
    real d = dot3(ray, x);
    real3 c = cross3(ray, x);
    real s = dsqrt(dot3(c, c));
    if (!(d > 0.0) || s > 0.25 * d)
        return 1.0e30;
    real a = atanSmall(s / d);
    return a * a;
}

// min(angle, pi - angle) >= min_angle between the rays from two centres to x, without the angle:
// |cos| <= cos(min_angle).
bool angleOk(real3 c1, real3 c2, real3 x, real cos2_min)
{
    real3 a = x - c1, b = x - c2;
    real ab = dot3(a, b);
    real norms = dot3(a, a) * dot3(b, b);
    return norms > 0.0 && ab * ab <= cos2_min * norms;
}

// --- 4x4 symmetric eigen problem ---------------------------------------------------------------

typealias Sym4 = real[10];  // 00 01 02 03 11 12 13 22 23 33

uint symIndex(uint i, uint j)
{
    uint a = min(i, j), b = max(i, j);
    return a * 4u - a * (a + 1u) / 2u + b;
}

void addOuter(inout Sym4 m, real4 r)
{
    m[0] += r.x * r.x; m[1] += r.x * r.y; m[2] += r.x * r.z; m[3] += r.x * r.w;
    m[4] += r.y * r.y; m[5] += r.y * r.z; m[6] += r.y * r.w;
    m[7] += r.z * r.z; m[8] += r.z * r.w;
    m[9] += r.w * r.w;
}

void rotate(inout real a[16], inout real v[16], uint p, uint q)
{
    real apq = a[p * 4 + q];
    if (apq == 0.0)
        return;
#ifdef SFM_DF64
    // Converged: the angle is far below df64's precision. Dividing by a smaller apq still
    // overflows fp32's range, and the NaN drops the whole hypothesis.
    if (dabs(apq) <= 1.0e-20 * (dabs(a[p * 4 + p]) + dabs(a[q * 4 + q])))
        return;
#endif
    real theta = (a[q * 4 + q] - a[p * 4 + p]) / (2.0 * apq);
    real at = dabs(theta);
    // theta * theta overflows the fp32 limbs from |theta| ~ 1.8e19, so in df64 the guard
    // must trip far earlier than in fp64 (1e10 squared is 1e20, still inside fp32 range).
#ifdef SFM_DF64
#define ROTATE_GUARD 1.0e10
#else
#define ROTATE_GUARD 1.0e30
#endif
    real t = at > ROTATE_GUARD ? 0.5 / theta
                               : real(theta < 0.0 ? -1.0 : 1.0) / (at + dsqrt(theta * theta + 1.0));
    real c = invSqrt(t * t + 1.0);
    real s = t * c;
    [ForceUnroll]
    for (uint k = 0; k < 4; k++)
    {
        real akp = a[k * 4 + p], akq = a[k * 4 + q];
        a[k * 4 + p] = c * akp - s * akq;
        a[k * 4 + q] = s * akp + c * akq;
        real vkp = v[k * 4 + p], vkq = v[k * 4 + q];
        v[k * 4 + p] = c * vkp - s * vkq;
        v[k * 4 + q] = s * vkp + c * vkq;
    }
    [ForceUnroll]
    for (uint k = 0; k < 4; k++)
    {
        real apk = a[p * 4 + k], aqk = a[q * 4 + k];
        a[p * 4 + k] = c * apk - s * aqk;
        a[q * 4 + k] = s * apk + c * aqk;
    }
}

// Eigenvector of the smallest eigenvalue of m (cyclic Jacobi), dehomogenized; ok as Keystone's
// smallest_eigenvector (finite matrix, w != 0).
real3 smallestEigenvector(Sym4 m, out bool ok)
{
    real a[16], v[16];
    bool finite = true;
    [ForceUnroll]
    for (uint i = 0; i < 4; i++)
    {
        [ForceUnroll]
        for (uint j = 0; j < 4; j++)
        {
            real x = m[symIndex(i, j)];
            finite = finite && dfinite(x);
            a[i * 4 + j] = x;
            v[i * 4 + j] = i == j ? 1.0 : 0.0;
        }
    }
    ok = false;
    if (!finite)
        return real3(0.0, 0.0, 0.0);
    for (uint sweep = 0; sweep < JACOBI_SWEEPS; sweep++)
    {
        real off = 0.0, total = 0.0;
        [ForceUnroll]
        for (uint i = 0; i < 16; i++)
        {
            real sq = a[i] * a[i];
            total += sq;
            if (i % 5 != 0)
                off += sq;
        }
        if (!(off > 1.0e-30 * total))
            break;
        rotate(a, v, 0, 1); rotate(a, v, 2, 3);
        rotate(a, v, 0, 2); rotate(a, v, 1, 3);
        rotate(a, v, 0, 3); rotate(a, v, 1, 2);
    }
    uint k = 0;
    real best = a[0];
    [ForceUnroll]
    for (uint i = 1; i < 4; i++)
    {
        if (a[i * 5] < best)
        {
            best = a[i * 5];
            k = i;
        }
    }
    real w = v[12 + k];
    ok = w != 0.0;
    return ok ? real3(v[k], v[4 + k], v[8 + k]) / w : real3(0.0, 0.0, 0.0);
}

// COLMAP's TriangulatePoint (DLT on normalized points).
real3 triangulateTwo(Pose64 p1, Pose64 p2, real3 ray1, real3 ray2, out bool ok)
{
    real2 x1 = ray1.xy / ray1.z, x2 = ray2.xy / ray2.z;
    Sym4 m;
    [ForceUnroll]
    for (uint i = 0; i < 10; i++)
        m[i] = 0.0;
    real4 row2 = real4(p1.r2, p1.t.z);
    addOuter(m, x1.x * row2 - real4(p1.r0, p1.t.x));
    addOuter(m, x1.y * row2 - real4(p1.r1, p1.t.y));
    row2 = real4(p2.r2, p2.t.z);
    addOuter(m, x2.x * row2 - real4(p2.r0, p2.t.x));
    addOuter(m, x2.y * row2 - real4(p2.r1, p2.t.y));
    return smallestEigenvector(m, ok);
}

// The rows (I - r r^T) P of a member's multi-view term, added as their outer products.
void addMultiView(inout Sym4 m, Pose64 p, real3 r)
{
    real4 q0 = real4(p.r0, p.t.x), q1 = real4(p.r1, p.t.y), q2 = real4(p.r2, p.t.z);
    real4 proj = r.x * q0 + r.y * q1 + r.z * q2;
    addOuter(m, q0 - r.x * proj);
    addOuter(m, q1 - r.y * proj);
    addOuter(m, q2 - r.z * proj);
}

// --- random pairs ------------------------------------------------------------------------------

uint pcgHash(uint v)
{
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Uniform in [0, 1) of (seed, stream, set, counter); engine.sfm.reference.uniform is the same.
real uniform01(uint seed, uint stream, uint set, uint counter)
{
    uint h = pcgHash(pcgHash(pcgHash(seed + stream) ^ set) ^ counter);
    return real(h) / 4294967296.0;
}

// Members (i, j) of hypothesis h of a set of n: all pairs (by j, then i) up to MAX_EXHAUSTIVE
// members, random distinct pairs above.
uint2 hypothesisPair(uint h, uint n, uint seed, uint stream, uint set)
{
    if (n <= MAX_EXHAUSTIVE)
    {
        uint j = 1;
        while ((j + 1) * j / 2 <= h)
            j++;
        return uint2(h - j * (j - 1) / 2, j);
    }
    uint first = uint(uniform01(seed, stream, set, 2 * h) * real(n));
    uint second = uint(uniform01(seed, stream, set, 2 * h + 1) * real(n - 1));
    second += second >= first ? 1u : 0u;
    return uint2(first, second);
}

// --- LO-RANSAC, one group per set --------------------------------------------------------------

// Better support: more inliers, then a smaller error sum, then a lower index.
bool strictlyBetter(uint c1, real e1, uint c2, real e2) { return c1 > c2 || (c1 == c2 && e1 < e2); }

bool better(uint c1, real e1, uint h1, uint c2, real e2, uint h2)
{
    if (c1 != c2) return c1 > c2;
    if (e1 != e2) return e1 < e2;
    return h1 < h2;
}

groupshared uint gs_count[SET_GROUP];
groupshared real gs_error[SET_GROUP];
groupshared uint gs_index[SET_GROUP];
groupshared real gs_matrix[SET_GROUP][10];

// Group-wide best of (count, error, index); index NONE for none.
void groupBest(uint lid, inout uint count, inout real error, inout uint index)
{
    gs_count[lid] = count;
    gs_error[lid] = error;
    gs_index[lid] = index;
    GroupMemoryBarrierWithGroupSync();
    for (uint i = 0; i < SET_GROUP; i++)
    {
        uint h = gs_index[i];
        if (h != NONE && (index == NONE || better(gs_count[i], gs_error[i], h, count, error, index)))
        {
            count = gs_count[i];
            error = gs_error[i];
            index = h;
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

void groupSum(uint lid, inout uint count, inout real error)
{
    gs_count[lid] = count;
    gs_error[lid] = error;
    GroupMemoryBarrierWithGroupSync();
    count = 0;
    error = 0.0;
    for (uint i = 0; i < SET_GROUP; i++)
    {
        count += gs_count[i];
        error += gs_error[i];
    }
    GroupMemoryBarrierWithGroupSync();
}

// Sets of observations (members, keypoint ids, sorted by set; set_ptr (S + 1)): the point,
// success, and the inlier flag of every member. Members of n <= 1 sets fail.
[shader("compute")]
[numthreads(SET_GROUP, 1, 1)]
void estimateSets(
    uint3 gid: SV_GroupID,
    uint lid: SV_GroupIndex,
    StructuredBuffer<uint> set_ptr,
    StructuredBuffer<uint> members,
    StructuredBuffer<real> poses,
    StructuredBuffer<real> rays,
    StructuredBuffer<uint> kp_image,
    RWStructuredBuffer<real> set_point,
    RWStructuredBuffer<uint> set_success,
    RWStructuredBuffer<uint> inlier,
    RWStructuredBuffer<uint> local_inlier,
    uniform real max_sq,
    uniform real cos2_min,
    uniform uint seed,
    uniform uint stream,
    uniform uint groups_x,
    uniform uint num_sets)
{
    uint s = gid.y * groups_x + gid.x;
    if (s >= num_sets)
        return;
    uint start = set_ptr[s];
    uint n = set_ptr[s + 1] - start;
    if (n < 2)
    {
        for (uint m = lid; m < n; m += SET_GROUP)
            inlier[start + m] = 0;
        if (lid == 0)
            set_success[s] = 0;
        return;
    }

    // Two-view hypotheses, scored over all members.
    uint hypotheses = n <= MAX_EXHAUSTIVE ? n * (n - 1) / 2 : SAMPLED_PAIRS;
    uint best_count = 0, best_h = NONE;
    real best_error = 0.0;
    for (uint h = lid; h < hypotheses; h += SET_GROUP)
    {
        uint2 ij = hypothesisPair(h, n, seed, stream, s);
        uint k1 = members[start + ij.x], k2 = members[start + ij.y];
        Pose64 p1 = loadPose64(poses, kp_image[k1]), p2 = loadPose64(poses, kp_image[k2]);
        bool ok;
        real3 x = triangulateTwo(p1, p2, loadD3(rays, k1), loadD3(rays, k2), ok);
        if (!ok || !positiveDepth(p1, x) || !positiveDepth(p2, x)
            || !angleOk(centreOf(p1), centreOf(p2), x, cos2_min))
            continue;
        uint count = 0;
        real error = 0.0;
        for (uint m = 0; m < n; m++)
        {
            uint k = members[start + m];
            real e = angularSq(loadD3(rays, k), toCamera(loadPose64(poses, kp_image[k]), x));
            if (e <= max_sq)
            {
                count++;
                error += e;
            }
        }
        if (best_h == NONE || better(count, error, h, best_count, best_error, best_h))
        {
            best_count = count;
            best_error = error;
            best_h = h;
        }
    }
    groupBest(lid, best_count, best_error, best_h);
    if (best_h == NONE)
    {
        for (uint m = lid; m < n; m += SET_GROUP)
            inlier[start + m] = 0;
        if (lid == 0)
            set_success[s] = 0;
        return;
    }
    real3 point;
    {
        uint2 ij = hypothesisPair(best_h, n, seed, stream, s);
        uint k1 = members[start + ij.x], k2 = members[start + ij.y];
        bool ok;
        point = triangulateTwo(loadPose64(poses, kp_image[k1]), loadPose64(poses, kp_image[k2]), loadD3(rays, k1), loadD3(rays, k2), ok);
    }
    for (uint m = lid; m < n; m += SET_GROUP)
    {
        uint k = members[start + m];
        inlier[start + m] = angularSq(loadD3(rays, k), toCamera(loadPose64(poses, kp_image[k]), point)) <= max_sq ? 1u : 0u;
    }
    uint score_count = best_count;
    real score_error = best_error;

    // Local optimization: the multi-view triangulation of the inliers while the support improves.
    bool active = score_count > 2;
    for (uint it = 0; it < LOCAL_ITERATIONS && active; it++)
    {
        AllMemoryBarrierWithGroupSync();
        Sym4 part;
        [ForceUnroll]
        for (uint i = 0; i < 10; i++)
            part[i] = 0.0;
        for (uint m = lid; m < n; m += SET_GROUP)
        {
            if (inlier[start + m] != 0)
            {
                uint k = members[start + m];
                addMultiView(part, loadPose64(poses, kp_image[k]), loadD3(rays, k));
            }
        }
        [ForceUnroll]
        for (uint i = 0; i < 10; i++)
            gs_matrix[lid][i] = part[i];
        GroupMemoryBarrierWithGroupSync();
        Sym4 matrix;
        [ForceUnroll]
        for (uint i = 0; i < 10; i++)
        {
            real sum = 0.0;
            for (uint l = 0; l < SET_GROUP; l++)
                sum += gs_matrix[l][i];
            matrix[i] = sum;
        }
        GroupMemoryBarrierWithGroupSync();
        bool ok;
        real3 local = smallestEigenvector(matrix, ok);

        // Cheirality of every inlier, and some inlier pair with a large enough angle.
        uint bad = 0;
        for (uint m = lid; m < n; m += SET_GROUP)
        {
            if (inlier[start + m] != 0 && !positiveDepth(loadPose64(poses, kp_image[members[start + m]]), local))
                bad++;
        }
        uint pairs = n * (n - 1) / 2;
        uint wide = 0;
        for (uint h = lid; h < pairs && wide == 0; h += SET_GROUP)
        {
            uint j = 1;
            while ((j + 1) * j / 2 <= h)
                j++;
            uint i = h - j * (j - 1) / 2;
            if (inlier[start + i] != 0 && inlier[start + j] != 0
                && angleOk(centreOf(loadPose64(poses, kp_image[members[start + i]])),
                           centreOf(loadPose64(poses, kp_image[members[start + j]])), local, cos2_min))
                wide = 1;
        }
        uint count = 0;
        real error = 0.0;
        for (uint m = lid; m < n; m += SET_GROUP)
        {
            uint k = members[start + m];
            real e = angularSq(loadD3(rays, k), toCamera(loadPose64(poses, kp_image[k]), local));
            bool in_ = e <= max_sq;
            local_inlier[start + m] = in_ ? 1u : 0u;
            if (in_)
            {
                count++;
                error += e;
            }
        }
        groupSum(lid, count, error);
        real flags_error = real(wide);
        groupSum(lid, bad, flags_error);
        bool improved = ok && bad == 0 && flags_error > 0.0 && strictlyBetter(count, error, score_count, score_error);
        if (improved)
        {
            for (uint m = lid; m < n; m += SET_GROUP)
                inlier[start + m] = local_inlier[start + m];
            point = local;
            score_count = count;
            score_error = error;
        }
        active = improved && score_count >= 2;
    }
    bool success = score_count >= 2;
    if (!success)
    {
        for (uint m = lid; m < n; m += SET_GROUP)
            inlier[start + m] = 0;
    }
    if (lid == 0)
    {
        set_success[s] = success ? 1u : 0u;
        set_point[3 * s] = point.x;
        set_point[3 * s + 1] = point.y;
        set_point[3 * s + 2] = point.z;
    }
}

#endif
