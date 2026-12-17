// The pose of the second photo of each pair from the directions of their matched points, which may
// lie all around as a panorama's do: one workgroup a pair. engine.sfm.rays.pose_from_rays is the
// same on the CPU. Starts: the essential matrix by reweighted least squares, and the rotation that
// turns the directions best into each other with each of WAYS directions of travel (least squares
// alone cannot tell when all points lie on one plane, as flat ground does). Each is refined in its
// five degrees of freedom on the epipolar error in pixels, under the robust cost log(1 + (e/px)^2);
// the cheapest is refined on. Of the four poses with the same errors, the one with most points in
// front of both photos is kept.

static const uint GROUP = 64;
static const uint SUMS = 45;
static const uint WAYS = 7;
static const uint LINEAR_STEPS = 3;
static const uint START_STEPS = 15;
static const uint STEPS = 15;

struct Pose
{
    float3x3 R;
    float3 t;
};

struct Sight
{
    float3 a, b;
};

struct Pairs
{
    StructuredBuffer<float4> rays;
    StructuredBuffer<uint2> matches;
    uint first, kp_a, kp_b;
    float2 scale;  // pixels per radian of each photo
    float px;

    Sight at(uint k)
    {
        uint2 m = matches[first + k];
        return { rays[kp_a + m.x].xyz, rays[kp_b + m.y].xyz };
    }
};

groupshared float _part[GROUP][SUMS];
groupshared float _sum[SUMS];
groupshared Pose _pose;
groupshared uint _stop;

// _sum = the sum of the threads' `mine`. All threads.
void reduce(uint lid, uint count, float mine[SUMS])
{
    for (uint i = 0; i < count; i++) _part[lid][i] = mine[i];
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = GROUP / 2; stride > 0; stride /= 2)
    {
        if (lid < stride)
            for (uint i = 0; i < count; i++) _part[lid][i] += _part[lid + stride][i];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lid < count) _sum[lid] = _part[0][lid];
    if (lid == 0)
        for (uint i = GROUP; i < count; i++) _sum[i] = _part[0][i];
    GroupMemoryBarrierWithGroupSync();
}

// The error of one match in pixels; what its derivatives need.
float errorOf(Pairs pts, Pose p, Sight s, out float3 turned, out float3 side, out float over)
{
    turned = mul(p.R, s.a);
    side = cross(s.b, p.t);
    float3 epi = cross(p.t, turned);
    float e = dot(s.b, epi);
    float grad = max(dot(epi, epi) - e * e, 0.0) / (pts.scale.y * pts.scale.y)
               + max(dot(side, side) - e * e, 0.0) / (pts.scale.x * pts.scale.x);
    over = 1.0 / sqrt(max(grad, 1e-24));
    return e * over;
}

float errorOf(Pairs pts, Pose p, Sight s)
{
    float3 turned, side;
    float over;
    return errorOf(pts, p, s, turned, side, over);
}

bool inFront(Pose p, Sight s)
{
    float3 turned = mul(p.R, s.a);
    float3 plane = cross(turned, s.b);
    return dot(cross(s.b, p.t), plane) > 0.0 && dot(cross(turned, p.t), plane) > 0.0;
}

float3x3 cofactor(float3x3 m) { return float3x3(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])); }

// The rotation nearest to m (its determinant positive), by Newton's iteration.
float3x3 nearestRotation(float3x3 m)
{
    for (uint i = 0; i < 20; i++)
    {
        float3x3 c = cofactor(m);
        float d = dot(m[0], c[0]);
        if (abs(d) < 1e-20) return float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
        float g = pow(abs(d), -1.0 / 3.0);
        m = 0.5 * (g * m + c * (1.0 / (d * g)));
    }
    return m;
}

float3x3 turnBy(float3 w)
{
    float angle = length(w);
    float3 k = angle > 1e-12 ? w / angle : float3(0.0, 0.0, 0.0);
    float s = sin(angle), h = sin(0.5 * angle), c = 2.0 * h * h;
    return float3x3(1.0 - c * (k.y * k.y + k.z * k.z), c * k.x * k.y - s * k.z, c * k.x * k.z + s * k.y,
                    c * k.x * k.y + s * k.z, 1.0 - c * (k.x * k.x + k.z * k.z), c * k.y * k.z - s * k.x,
                    c * k.x * k.z - s * k.y, c * k.y * k.z + s * k.x, 1.0 - c * (k.x * k.x + k.y * k.y));
}

void tangents(float3 t, out float3 u, out float3 v)
{
    u = normalize(cross(t, abs(t.x) < 0.6 ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0)));
    v = cross(t, u);
}

// The eigenvector of the smallest eigenvalue of the symmetric matrix whose upper half is _sum.
void smallest(out float v[9])
{
    float m[9][9], e[9][9];
    uint at = 0;
    for (uint i = 0; i < 9; i++)
        for (uint j = i; j < 9; j++, at++) { m[i][j] = _sum[at]; m[j][i] = _sum[at]; }
    for (uint i = 0; i < 9; i++)
        for (uint j = 0; j < 9; j++) e[i][j] = i == j ? 1.0 : 0.0;
    for (uint sweep = 0; sweep < 10; sweep++)
        for (uint p = 0; p < 8; p++)
            for (uint q = p + 1; q < 9; q++)
            {
                float apq = m[p][q];
                if (abs(apq) < 1e-20) continue;
                float theta = (m[q][q] - m[p][p]) / (2.0 * apq);
                float t = (theta >= 0.0 ? 1.0 : -1.0) / (abs(theta) + sqrt(theta * theta + 1.0));
                float c = 1.0 / sqrt(t * t + 1.0), s = t * c;
                for (uint k = 0; k < 9; k++)
                {
                    float x = m[k][p], y = m[k][q];
                    m[k][p] = c * x - s * y;
                    m[k][q] = s * x + c * y;
                }
                for (uint k = 0; k < 9; k++)
                {
                    float x = m[p][k], y = m[q][k];
                    m[p][k] = c * x - s * y;
                    m[q][k] = s * x + c * y;
                }
                for (uint k = 0; k < 9; k++)
                {
                    float x = e[k][p], y = e[k][q];
                    e[k][p] = c * x - s * y;
                    e[k][q] = s * x + c * y;
                }
            }
    uint least = 0;
    for (uint i = 1; i < 9; i++)
        if (m[i][i] < m[least][least]) least = i;
    for (uint i = 0; i < 9; i++) v[i] = e[i][least];
}

// One of the poses of the essential matrix v: t from its columns, R by Horn's formula.
Pose poseOf(float v[9])
{
    float3x3 E = float3x3(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]);
    float3x3 columns = transpose(E);
    float3 x = cross(columns[0], columns[1]), y = cross(columns[1], columns[2]), z = cross(columns[2], columns[0]);
    float3 t = dot(x, x) > dot(y, y) ? x : y;
    t = normalize(dot(z, z) > dot(t, t) ? z : t);
    E = E * sqrt(2.0 / max(dot(E[0], E[0]) + dot(E[1], E[1]) + dot(E[2], E[2]), 1e-30));
    float3x3 tE = float3x3(t.y * E[2] - t.z * E[1], t.z * E[0] - t.x * E[2], t.x * E[1] - t.y * E[0]);
    return { nearestRotation(cofactor(E) - tE), t };
}

// Solves the symmetric 5 x 5 system in _sum (its upper half, then the right side).
void solve5(out float x[5])
{
    float a[5][6];
    uint at = 0;
    for (uint i = 0; i < 5; i++)
        for (uint j = i; j < 5; j++, at++) { a[i][j] = _sum[at]; a[j][i] = _sum[at]; }
    for (uint i = 0; i < 5; i++) a[i][5] = -_sum[15 + i];
    for (uint c = 0; c < 5; c++)
    {
        uint best = c;
        for (uint i = c + 1; i < 5; i++)
            if (abs(a[i][c]) > abs(a[best][c])) best = i;
        for (uint j = 0; j < 6; j++) { float s = a[c][j]; a[c][j] = a[best][j]; a[best][j] = s; }
        if (abs(a[c][c]) < 1e-20) { a[c][5] = 0.0; a[c][c] = 1.0; }
        for (uint i = 0; i < 5; i++)
        {
            if (i == c) continue;
            float g = a[i][c] / a[c][c];
            for (uint j = c; j < 6; j++) a[i][j] -= g * a[c][j];
        }
    }
    for (uint i = 0; i < 5; i++) x[i] = a[i][5] / a[i][i];
}

// The cost of a pose over every stride-th match. All threads.
float costOf(Pairs pts, uint n, uint stride, Pose p, uint lid)
{
    float mine[SUMS];
    mine[0] = 0.0;
    for (uint k = lid * stride; k < n; k += GROUP * stride)
    {
        float e = errorOf(pts, p, pts.at(k)) / pts.px;
        mine[0] += log(1.0 + e * e);
    }
    reduce(lid, 1, mine);
    return _sum[0];
}

// Refines a pose by Gauss-Newton on every stride-th match while its cost falls. All threads.
void refine(Pairs pts, uint n, uint stride, uint steps, inout Pose p, inout float cost, uint lid)
{
    for (uint step = 0; step < steps; step++)
    {
        float3 u, v;
        tangents(p.t, u, v);
        float mine[SUMS];
        for (uint i = 0; i < 20; i++) mine[i] = 0.0;
        for (uint k = lid * stride; k < n; k += GROUP * stride)
        {
            Sight s = pts.at(k);
            float3 turned, side;
            float over;
            float e = errorOf(pts, p, s, turned, side, over);
            float w = 1.0 / (1.0 + (e / pts.px) * (e / pts.px));
            float3 dw = cross(turned, side) * over, dt = cross(turned, s.b) * over;
            float J[5] = { dw.x, dw.y, dw.z, dot(dt, u), dot(dt, v) };
            uint at = 0;
            for (uint i = 0; i < 5; i++)
                for (uint j = i; j < 5; j++, at++) mine[at] += w * J[i] * J[j];
            for (uint i = 0; i < 5; i++) mine[15 + i] += w * J[i] * e;
        }
        reduce(lid, 20, mine);
        if (lid == 0)
        {
            float x[5];
            solve5(x);
            Pose next = { mul(turnBy(float3(x[0], x[1], x[2])), p.R), normalize(p.t + x[3] * u + x[4] * v) };
            _pose = next;
        }
        GroupMemoryBarrierWithGroupSync();
        Pose next = _pose;
        float after = costOf(pts, n, stride, next, lid);
        if (!(after < cost)) break;
        bool settled = cost - after < 1e-6 * cost;
        p = next;
        cost = after;
        if (settled) break;
    }
}

static const float3 TRAVEL[WAYS] = {
    float3(1, 0, 0), float3(0, 1, 0), float3(0, 0, 1), float3(0.57735, 0.57735, 0.57735),
    float3(-0.57735, 0.57735, 0.57735), float3(0.57735, -0.57735, 0.57735), float3(0.57735, 0.57735, -0.57735)
};

// pairs: (first match, matches, first keypoint of each photo). results: R by rows, t, how many fit.
[shader("compute")]
[numthreads(64, 1, 1)]
void relativePose(uint3 gid: SV_GroupID, uint lid: SV_GroupIndex, StructuredBuffer<float4> rays,
                  StructuredBuffer<uint2> matches, StructuredBuffer<uint4> pairs, StructuredBuffer<float2> scales,
                  RWStructuredBuffer<float> results, RWStructuredBuffer<uint> fits, uniform uint first,
                  uniform float max_error)
{
    uint pair = first + gid.x, n = pairs[pair].y;
    Pairs pts = { rays, matches, pairs[pair].x, pairs[pair].z, pairs[pair].w, scales[pair], max_error };
    uint stride = max(1u, n / 256u);
    Pose best = { float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1), float3(1, 0, 0) };
    float mine[SUMS];

    // The essential matrix.
    Pose linear = best;
    float least = 1e30;
    for (uint step = 0; step < LINEAR_STEPS; step++)
    {
        for (uint i = 0; i < SUMS; i++) mine[i] = 0.0;
        for (uint k = lid; k < n; k += GROUP)
        {
            Sight s = pts.at(k);
            float w = 1.0;
            if (step > 0)
            {
                float e = errorOf(pts, linear, s) / pts.px;
                w = 1.0 / (1.0 + e * e);
            }
            float row[9];
            for (uint i = 0; i < 9; i++) row[i] = s.b[i / 3] * s.a[i % 3];
            uint at = 0;
            for (uint i = 0; i < 9; i++)
                for (uint j = i; j < 9; j++, at++) mine[at] += w * row[i] * row[j];
        }
        reduce(lid, SUMS, mine);
        if (lid == 0)
        {
            float v[9];
            smallest(v);
            _pose = poseOf(v);
        }
        GroupMemoryBarrierWithGroupSync();
        linear = _pose;
        float cost = costOf(pts, n, stride, linear, lid);
        if (cost < least) { least = cost; best = linear; }
    }
    refine(pts, n, stride, START_STEPS, best, least, lid);

    // The rotation alone, with each direction of travel.
    for (uint i = 0; i < 9; i++) mine[i] = 0.0;
    for (uint k = lid; k < n; k += GROUP)
    {
        Sight s = pts.at(k);
        for (uint i = 0; i < 9; i++) mine[i] += s.b[i / 3] * s.a[i % 3];
    }
    reduce(lid, 9, mine);
    float3x3 turn = nearestRotation(float3x3(_sum[0], _sum[1], _sum[2], _sum[3], _sum[4], _sum[5], _sum[6], _sum[7], _sum[8]));
    GroupMemoryBarrierWithGroupSync();
    for (uint way = 0; way < WAYS; way++)
    {
        Pose p = { turn, TRAVEL[way] };
        float cost = costOf(pts, n, stride, p, lid);
        refine(pts, n, stride, START_STEPS, p, cost, lid);
        if (cost < least) { least = cost; best = p; }
    }
    least = costOf(pts, n, 1, best, lid);
    refine(pts, n, 1, STEPS, best, least, lid);

    // Which of the four.
    float3x3 tt = float3x3(best.t.x * best.t, best.t.y * best.t, best.t.z * best.t);
    float3x3 other = 2.0 * mul(tt, best.R) - best.R;
    Pose four[4] = { best, { best.R, -best.t }, { other, best.t }, { other, -best.t } };
    for (uint i = 0; i < 4; i++) mine[i] = 0.0;
    for (uint k = lid; k < n; k += GROUP)
    {
        Sight s = pts.at(k);
        for (uint i = 0; i < 4; i++) mine[i] += inFront(four[i], s) ? 1.0 : 0.0;
    }
    reduce(lid, 4, mine);
    uint most = 0;
    for (uint i = 1; i < 4; i++)
        if (_sum[i] > _sum[most]) most = i;
    GroupMemoryBarrierWithGroupSync();
    best = four[most];
    mine[0] = 0.0;
    for (uint k = lid; k < n; k += GROUP)
    {
        Sight s = pts.at(k);
        bool ok = abs(errorOf(pts, best, s)) <= pts.px && inFront(best, s);
        fits[pts.first + k] = ok ? 1u : 0u;
        mine[0] += ok ? 1.0 : 0.0;
    }
    reduce(lid, 1, mine);
    if (lid == 0)
    {
        for (uint i = 0; i < 9; i++) results[13 * pair + i] = best.R[i / 3][i % 3];
        for (uint i = 0; i < 3; i++) results[13 * pair + 9 + i] = best.t[i];
        results[13 * pair + 12] = _sum[0];
    }
}
