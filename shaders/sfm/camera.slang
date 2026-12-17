// COLMAP camera models after Keystone (MIT, keystone_sfm.gpu.camera_models): projection of
// camera-frame points, undistortion of pixels, and the Jacobians of the reprojection residual.
//
// Every supported model is a special case of FULL_OPENCV: focal, principal point, then the
// first n of (k1, k2, p1, p2, k3, k4, k5, k6). Parameters are stored in the model's own order,
// PARAM_STRIDE floats per camera. Poses are cam_from_world rotations with centres, points and
// centres as float pairs (hi + lo) relative to the state origin, so that X - C keeps float32
// precision whatever the size of the scene. The pose Jacobian is Keystone's parametrisation:
// left update exp(w) R of the rotation and the translation t = -R C, both about the origin.

#ifndef SFM_CAMERA_SLANG
#define SFM_CAMERA_SLANG

static const uint PARAM_STRIDE = 12;
static const uint POSE_STRIDE = 16;
static const uint POINT_STRIDE = 6;
static const uint MAX_PARAMS = 12;

static const uint SIMPLE_PINHOLE = 0;
static const uint PINHOLE = 1;
static const uint SIMPLE_RADIAL = 2;
static const uint RADIAL = 3;
static const uint OPENCV = 4;
static const uint FULL_OPENCV = 6;

static const float MIN_DEPTH = 1.1920929e-7;

uint numFocal(uint model)
{
    return (model == SIMPLE_PINHOLE || model == SIMPLE_RADIAL || model == RADIAL) ? 1u : 2u;
}

uint numExtra(uint model)
{
    switch (model)
    {
    case SIMPLE_RADIAL: return 1u;
    case RADIAL: return 2u;
    case OPENCV: return 4u;
    case FULL_OPENCV: return 8u;
    default: return 0u;
    }
}

uint numParams(uint model) { return numFocal(model) + 2u + numExtra(model); }

struct Lens
{
    float2 f;
    float2 c;
    float k[8];
};

Lens loadLens(StructuredBuffer<float> params, uint camera, uint model)
{
    Lens lens;
    uint base = camera * PARAM_STRIDE;
    uint nf = numFocal(model);
    float fx = params[base];
    lens.f = float2(fx, nf == 2u ? params[base + 1u] : fx);
    lens.c = float2(params[base + nf], params[base + nf + 1u]);
    uint ne = numExtra(model);
    [ForceUnroll]
    for (uint i = 0; i < 8; i++)
        lens.k[i] = i < ne ? params[base + nf + 2u + i] : 0.0;
    return lens;
}

struct Distortion
{
    float2 m;
    float2x2 dm;   // d m / d(a, b)
    float2 dk[8];  // d m / d k_i
};

Distortion distort(Lens lens, float2 ab)
{
    float a = ab.x, b = ab.y;
    float k1 = lens.k[0], k2 = lens.k[1], p1 = lens.k[2], p2 = lens.k[3];
    float k3 = lens.k[4], k4 = lens.k[5], k5 = lens.k[6], k6 = lens.k[7];
    float r2 = a * a + b * b;
    float r4 = r2 * r2, r6 = r4 * r2;
    float num = 1.0 + (k1 + (k2 + k3 * r2) * r2) * r2;
    float den = 1.0 + (k4 + (k5 + k6 * r2) * r2) * r2;
    float inv = 1.0 / den;
    float radial = num * inv;
    float dnum = k1 + (2.0 * k2 + 3.0 * k3 * r2) * r2;
    float dden = k4 + (2.0 * k5 + 3.0 * k6 * r2) * r2;
    float g = (dnum - radial * dden) * inv;
    float ab2 = 2.0 * a * b;

    Distortion d;
    d.m = float2(a * radial + p1 * ab2 + p2 * (r2 + 2.0 * a * a),
                 b * radial + p2 * ab2 + p1 * (r2 + 2.0 * b * b));
    float cross = 2.0 * g * a * b + 2.0 * p1 * a + 2.0 * p2 * b;
    d.dm = float2x2(radial + 2.0 * g * a * a + 2.0 * p1 * b + 6.0 * p2 * a, cross,
                    cross, radial + 2.0 * g * b * b + 2.0 * p2 * a + 6.0 * p1 * b);
    float2 v = float2(a, b) * inv;
    float2 w = -float2(a, b) * radial * inv;
    d.dk[0] = v * r2;
    d.dk[1] = v * r4;
    d.dk[2] = float2(ab2, r2 + 2.0 * b * b);
    d.dk[3] = float2(r2 + 2.0 * a * a, ab2);
    d.dk[4] = v * r6;
    d.dk[5] = w * r2;
    d.dk[6] = w * r4;
    d.dk[7] = w * r6;
    return d;
}

struct Projection
{
    float2 fm;                    // pixel - principal point
    bool valid;
    float2x3 dp;                  // d pixel / d camera-frame point
    float2 dparams[MAX_PARAMS];   // d pixel / d parameter, in the model's order
};

Projection project(Lens lens, uint model, float3 p)
{
    Projection out;
    out.valid = p.z > MIN_DEPTH;
    float3 q = out.valid ? p : float3(0.0, 0.0, 1.0);
    float iz = 1.0 / q.z;
    float2 ab = q.xy * iz;
    Distortion d = distort(lens, ab);
    out.fm = lens.f * d.m;

    float2 j0 = lens.f.x * d.dm[0] * iz, j1 = lens.f.y * d.dm[1] * iz;
    out.dp = float2x3(j0.x, j0.y, -dot(j0, ab), j1.x, j1.y, -dot(j1, ab));

    uint nf = numFocal(model);
    uint n = numParams(model);
    [ForceUnroll]
    for (uint i = 0; i < MAX_PARAMS; i++)
        out.dparams[i] = float2(0.0);
    if (nf == 1u)
        out.dparams[0] = d.m;
    else
    {
        out.dparams[0] = float2(d.m.x, 0.0);
        out.dparams[1] = float2(0.0, d.m.y);
    }
    out.dparams[nf] = float2(1.0, 0.0);
    out.dparams[nf + 1u] = float2(0.0, 1.0);
    [ForceUnroll]
    for (uint i = 0; i < 8; i++)
        if (nf + 2u + i < n)
            out.dparams[nf + 2u + i] = lens.f * d.dk[i];
    if (!out.valid)
    {
        out.dp = float2x3(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        [ForceUnroll]
        for (uint i = 0; i < MAX_PARAMS; i++)
            out.dparams[i] = float2(0.0);
    }
    return out;
}

// COLMAP's IterativeUndistortion as Keystone runs it: Newton steps inside a trust radius of
// max(0.1 |x|, 0.1), converged when the squared step is below 1e-10.
float2 undistort(Lens lens, float2 m0, out bool valid)
{
    float2 x = m0;
    valid = false;
    for (uint it = 0; it < 100u; it++)
    {
        Distortion d = distort(lens, x);
        float2 r = d.m - m0;
        float det = d.dm[0][0] * d.dm[1][1] - d.dm[0][1] * d.dm[1][0];
        float2 step = float2(d.dm[1][1] * r.x - d.dm[0][1] * r.y,
                             d.dm[0][0] * r.y - d.dm[1][0] * r.x) / det;
        float radius2 = max(dot(x, x) * 0.01, 0.01);
        float norm2 = dot(step, step);
        if (norm2 > radius2)
            step *= sqrt(radius2 / norm2);
        if (!all(isfinite(step)))
            break;
        x -= step;
        if (dot(step, step) < 1e-10)
        {
            valid = true;
            break;
        }
    }
    valid = valid && all(isfinite(x));
    return valid ? x : float2(0.0);
}

float3x3 loadRotation(StructuredBuffer<float> poses, uint image)
{
    uint b = image * POSE_STRIDE;
    return float3x3(poses[b + 0], poses[b + 1], poses[b + 2],
                    poses[b + 3], poses[b + 4], poses[b + 5],
                    poses[b + 6], poses[b + 7], poses[b + 8]);
}

float3 loadPair(StructuredBuffer<float> buffer, uint base, out float3 lo)
{
    lo = float3(buffer[base + 3], buffer[base + 4], buffer[base + 5]);
    return float3(buffer[base], buffer[base + 1], buffer[base + 2]);
}

// A panorama has one pose and six faces: the rotation from its frame to each (engine.sfm.cube holds
// the same table). Other photos are all face 0, and their scenes have no faces buffer (faces = 0).
static const float3x3 FACES[6] = {
    float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1),
    float3x3(0, 0, -1, 0, 1, 0, 1, 0, 0),
    float3x3(-1, 0, 0, 0, 1, 0, 0, 0, -1),
    float3x3(0, 0, 1, 0, 1, 0, -1, 0, 0),
    float3x3(1, 0, 0, 0, 0, 1, 0, -1, 0),
    float3x3(1, 0, 0, 0, 0, -1, 0, 1, 0)
};

float3x3 skew(float3 v)
{
    return float3x3(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0);
}

struct Observation
{
    float2 residual;
    bool valid;
    float3x3 rotation;
    float3 lever;  // R X about the origin: the rotation's lever arm
    Projection projection;
};

Observation observe(StructuredBuffer<float> params, StructuredBuffer<float> poses,
                    StructuredBuffer<float> points, StructuredBuffer<uint> obs_index,
                    StructuredBuffer<float2> obs_xy, StructuredBuffer<uint> obs_face,
                    StructuredBuffer<uint> image_camera, uint faces, uint model, uint o)
{
    uint image = obs_index[2 * o], point = obs_index[2 * o + 1];
    Observation ob;
    ob.rotation = loadRotation(poses, image);
    float3 c_lo, x_lo;
    float3 c_hi = loadPair(poses, image * POSE_STRIDE + 9u, c_lo);
    float3 x_hi = loadPair(points, point * POINT_STRIDE, x_lo);
    float3 rel = (x_hi - c_hi) + (x_lo - c_lo);
    float3 p = mul(ob.rotation, rel);
    ob.lever = mul(ob.rotation, x_hi);
    Lens lens = loadLens(params, image_camera[image], model);
    uint face = faces != 0u ? obs_face[o] : 0u;
    if (face != 0u)
        p = mul(FACES[face], p);
    ob.projection = project(lens, model, p);
    if (face != 0u)  // Back to the photo's frame: every derivative below starts from dp.
        ob.projection.dp = mul(ob.projection.dp, FACES[face]);
    ob.valid = ob.projection.valid;
    ob.residual = ob.valid ? ob.projection.fm + (lens.c - obs_xy[o]) : float2(0.0);
    return ob;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void residuals(
    uint3 tid: SV_DispatchThreadID,
    StructuredBuffer<float> params,
    StructuredBuffer<float> poses,
    StructuredBuffer<float> points,
    StructuredBuffer<uint> obs_index,
    StructuredBuffer<float2> obs_xy,
    StructuredBuffer<uint> obs_face,
    StructuredBuffer<uint> image_camera,
    RWStructuredBuffer<float2> residual,
    RWStructuredBuffer<uint> valid,
    uniform uint faces,
    uniform uint model,
    uniform uint count)
{
    uint o = tid.x;
    if (o >= count) return;
    Observation ob = observe(params, poses, points, obs_index, obs_xy, obs_face, image_camera, faces, model, o);
    residual[o] = ob.residual;
    valid[o] = ob.valid ? 1u : 0u;
}

// j_camera: (count, 2, 6 + P) d residual / (w, t, params); j_point: (count, 2, 3).
[shader("compute")]
[numthreads(128, 1, 1)]
void jacobians(
    uint3 tid: SV_DispatchThreadID,
    StructuredBuffer<float> params,
    StructuredBuffer<float> poses,
    StructuredBuffer<float> points,
    StructuredBuffer<uint> obs_index,
    StructuredBuffer<float2> obs_xy,
    StructuredBuffer<uint> obs_face,
    StructuredBuffer<uint> image_camera,
    RWStructuredBuffer<float2> residual,
    RWStructuredBuffer<uint> valid,
    RWStructuredBuffer<float> j_camera,
    RWStructuredBuffer<float> j_point,
    uniform uint faces,
    uniform uint model,
    uniform uint count)
{
    uint o = tid.x;
    if (o >= count) return;
    Observation ob = observe(params, poses, points, obs_index, obs_xy, obs_face, image_camera, faces, model, o);
    residual[o] = ob.residual;
    valid[o] = ob.valid ? 1u : 0u;

    float2x3 dp = ob.projection.dp;
    float2x3 dpoint = mul(dp, ob.rotation);
    float2x3 drot = mul(dp, -skew(ob.lever));
    uint n = numParams(model);
    uint width = 6u + n;
    [ForceUnroll]
    for (uint row = 0; row < 2; row++)
    {
        uint base = (2u * o + row) * width;
        [ForceUnroll]
        for (uint j = 0; j < 3; j++)
        {
            j_camera[base + j] = drot[row][j];
            j_camera[base + 3u + j] = dp[row][j];
            j_point[(2u * o + row) * 3u + j] = dpoint[row][j];
        }
        for (uint j = 0; j < n; j++)
            j_camera[base + 6u + j] = ob.projection.dparams[j][row];
    }
}

// Pixels of camera-frame points (count, 3) of cameras camera[i], with d pixel / d point
// (count, 2, 3) and d pixel / d params (count, 2, P).
[shader("compute")]
[numthreads(128, 1, 1)]
void projectPoints(
    uint3 tid: SV_DispatchThreadID,
    StructuredBuffer<float> params,
    StructuredBuffer<float> camera_points,
    StructuredBuffer<uint> camera,
    RWStructuredBuffer<float2> pixels,
    RWStructuredBuffer<uint> valid,
    RWStructuredBuffer<float> d_point,
    RWStructuredBuffer<float> d_params,
    uniform uint model,
    uniform uint count)
{
    uint i = tid.x;
    if (i >= count) return;
    float3 p = float3(camera_points[3 * i], camera_points[3 * i + 1], camera_points[3 * i + 2]);
    Lens lens = loadLens(params, camera[i], model);
    Projection pr = project(lens, model, p);
    pixels[i] = pr.fm + lens.c;
    valid[i] = pr.valid ? 1u : 0u;
    uint n = numParams(model);
    [ForceUnroll]
    for (uint row = 0; row < 2; row++)
    {
        [ForceUnroll]
        for (uint j = 0; j < 3; j++)
            d_point[(2u * i + row) * 3u + j] = pr.dp[row][j];
        for (uint j = 0; j < n; j++)
            d_params[(2u * i + row) * n + j] = pr.dparams[j][row];
    }
}

// Normalized camera coordinates (x / z, y / z) of pixels, and whether undistortion converged.
[shader("compute")]
[numthreads(128, 1, 1)]
void unprojectPixels(
    uint3 tid: SV_DispatchThreadID,
    StructuredBuffer<float> params,
    StructuredBuffer<float2> pixels,
    StructuredBuffer<uint> camera,
    RWStructuredBuffer<float2> normalized,
    RWStructuredBuffer<uint> valid,
    uniform uint model,
    uniform uint count)
{
    uint i = tid.x;
    if (i >= count) return;
    Lens lens = loadLens(params, camera[i], model);
    float2 m0 = (pixels[i] - lens.c) / lens.f;
    bool ok = true;
    float2 x = numExtra(model) == 0u ? m0 : undistort(lens, m0, ok);
    normalized[i] = x;
    valid[i] = ok ? 1u : 0u;
}

#endif
