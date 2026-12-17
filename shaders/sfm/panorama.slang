// A panorama (equirectangular, BGRX bytes) cut into the six faces of a cube, as engine.sfm.cube.cut
// does on the CPU: `reduce` averages it down to the sharpness of the faces, `cutFaces` samples it
// with OpenCV's bicubic weights. Its left and right edges are the same place, so columns wrap.

#include "sfm/camera.slang"

static const float PI = 3.14159265358979;

float3 unpack(uint v) { return float3(float(v & 255u), float((v >> 8) & 255u), float((v >> 16) & 255u)); }

uint pack(float3 v)
{
    uint3 b = uint3(clamp(v + 0.5, 0.0, 255.0));
    return b.x | (b.y << 8) | (b.z << 16) | 0xFF000000u;
}

// Each pixel of the target is the mean of the part of the source it covers.
[shader("compute")]
[numthreads(8, 8, 1)]
void reduce(uint3 tid: SV_DispatchThreadID, StructuredBuffer<uint> source, RWStructuredBuffer<uint> target,
            uniform uint2 from, uniform uint2 to)
{
    if (any(tid.xy >= to)) return;
    float2 step = float2(from) / float2(to);
    float2 low = float2(tid.xy) * step, high = low + step;
    uint2 first = uint2(low), last = min(uint2(ceil(high)), from);
    float3 sum = 0.0;
    float weights = 0.0;
    for (uint y = first.y; y < last.y; y++)
    {
        float wy = min(high.y, float(y + 1)) - max(low.y, float(y));
        for (uint x = first.x; x < last.x; x++)
        {
            float w = wy * (min(high.x, float(x + 1)) - max(low.x, float(x)));
            if (w <= 0.0) continue;
            sum += w * unpack(source[y * from.x + x]);
            weights += w;
        }
    }
    target[tid.y * to.x + tid.x] = pack(sum / weights);
}

// The drivers' atan2 may be off by a pixel of a large panorama (Vulkan allows 4096 ulp).
float arctan(float y, float x)
{
    float a = abs(y), b = abs(x);
    float r = min(a, b) / max(max(a, b), 1e-30);
    float base = 0.0;
    if (r > 0.4142135623730950) { r = (r - 1.0) / (r + 1.0); base = 0.25 * PI; }
    float z = r * r;
    r = base + r + r * z * (((8.05374449538e-2 * z - 1.38776856032e-1) * z + 1.99777106478e-1) * z - 3.33329491539e-1);
    if (a > b) r = 0.5 * PI - r;
    if (x < 0.0) r = PI - r;
    return y < 0.0 ? -r : r;
}

float4 cubic(float t)
{
    static const float A = -0.75;
    float s = 1.0 - t;
    float4 w;
    w.x = ((A * (t + 1.0) - 5.0 * A) * (t + 1.0) + 8.0 * A) * (t + 1.0) - 4.0 * A;
    w.y = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
    w.z = ((A + 2.0) * s - (A + 3.0)) * s * s + 1.0;
    w.w = 1.0 - w.x - w.y - w.z;
    return w;
}

// faces: size x size pixels each, one after the other.
[shader("compute")]
[numthreads(8, 8, 1)]
void cutFaces(uint3 tid: SV_DispatchThreadID, StructuredBuffer<uint> source, RWStructuredBuffer<uint> faces,
              uniform uint2 from, uniform uint size, uniform float focal)
{
    if (any(tid.xy >= size)) return;
    float3 d = float3((float2(tid.xy) + 0.5 - 0.5 * float(size)) / focal, 1.0);
    d = mul(d, FACES[tid.z]);  // Back to the panorama's frame.
    float u = (arctan(d.x, d.z) / (2.0 * PI) + 0.5) * float(from.x) - 0.5;
    float v = (arctan(d.y, length(d.xz)) / PI + 0.5) * float(from.y) - 0.5;
    int x = int(floor(u)), y = int(floor(v));
    float4 wx = cubic(u - float(x)), wy = cubic(v - float(y));
    int wide = int(from.x), high = int(from.y);
    float3 sum = 0.0;
    for (int j = 0; j < 4; j++)
    {
        uint row = uint(clamp(y + j - 1, 0, high - 1) * wide);
        float3 line = 0.0;
        for (int i = 0; i < 4; i++)
            line += wx[i] * unpack(source[row + uint((x + i - 1 + wide) % wide)]);
        sum += wy[j] * line;
    }
    faces[(tid.z * size + tid.y) * size + tid.x] = pack(sum);
}
