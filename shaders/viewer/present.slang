// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.


float3 backgroundAt(float2 uv, float3 top, float3 bottom, float vignette)
{
    float3 c = lerp(top, bottom, saturate(uv.y));
    float2 d = uv - 0.5;
    c *= 1.0 - vignette * dot(d, d);
    return c;
}

float4 loadClamped(Texture2D<float4> image, int2 p, int2 size)
{
    return image.Load(int3(clamp(p, int2(0, 0), size - 1), 0));
}

// The sky in a direction (east, north, up), from an equirectangular picture: north in the middle, up at the top.
float3 skyAt(Texture2D<float4> sky, float3 dir)
{
    uint w, h;
    sky.GetDimensions(w, h);
    dir = normalize(dir);
    float turn = dot(dir.xy, dir.xy) > 1e-12 ? atan2(dir.x, dir.y) : 0.0;
    float2 s = float2(turn / 6.28318530718 + 0.5, acos(clamp(dir.z, -1.0, 1.0)) / 3.14159265359)
             * float2(w, h) - 0.5;
    int2 i0 = int2(floor(s));
    float2 f = s - float2(i0);
    int x0 = (i0.x + int(w)) % int(w), x1 = (x0 + 1) % int(w);
    int y0 = clamp(i0.y, 0, int(h) - 1), y1 = clamp(i0.y + 1, 0, int(h) - 1);
    return lerp(lerp(sky.Load(int3(x0, y0, 0)).rgb, sky.Load(int3(x1, y0, 0)).rgb, f.x),
                lerp(sky.Load(int3(x0, y1, 0)).rgb, sky.Load(int3(x1, y1, 0)).rgb, f.x), f.y);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void presentViewport(
    uint3 dtid: SV_DispatchThreadID,
    Texture2D<float4> output_image,
    Texture2D<float4> compare_image,
    Texture2D<float4> sky_image,
    RWTexture2D<float4> present_image,
    uniform uint2 dst_size,
    uniform int4 viewport,
    uniform uint2 src_size,
    uniform uint has_scene,
    uniform float3 bg_top,
    uniform float3 bg_bottom,
    uniform float3 chrome,
    uniform float vignette,
    uniform float compare_split,
    uniform uint2 compare_size,
    uniform uint has_sky,
    uniform float3 sky_corner,
    uniform float3 sky_right,
    uniform float3 sky_down)
{
    uint2 p = dtid.xy;
    if (p.x >= dst_size.x || p.y >= dst_size.y) return;

    int2 local = int2(p) - viewport.xy;
    if (local.x < 0 || local.y < 0 || local.x >= viewport.z || local.y >= viewport.w)
    {
        present_image[p] = float4(chrome, 1.0);
        return;
    }

    float2 uv = (float2(local) + 0.5) / float2(viewport.zw);
    float3 bg = backgroundAt(uv, bg_top, bg_bottom, vignette);
    if (has_scene == 0)
    {
        present_image[p] = float4(bg, 1.0);
        return;
    }

    if (has_sky != 0)
        bg = skyAt(sky_image, sky_corner + uv.x * sky_right + uv.y * sky_down);

    bool other = compare_split >= 0.0 && uv.x < compare_split;
    int2 size = other ? int2(compare_size) : int2(src_size);
    float2 s = uv * float2(size) - 0.5;
    int2 i0 = int2(floor(s));
    float2 f = s - float2(i0);
    float4 c;
    if (other)
    {
        float4 c00 = loadClamped(compare_image, i0, size);
        float4 c10 = loadClamped(compare_image, i0 + int2(1, 0), size);
        float4 c01 = loadClamped(compare_image, i0 + int2(0, 1), size);
        float4 c11 = loadClamped(compare_image, i0 + int2(1, 1), size);
        c = lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
    }
    else
    {
        float4 c00 = loadClamped(output_image, i0, size);
        float4 c10 = loadClamped(output_image, i0 + int2(1, 0), size);
        float4 c01 = loadClamped(output_image, i0 + int2(0, 1), size);
        float4 c11 = loadClamped(output_image, i0 + int2(1, 1), size);
        c = lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
    }

    float3 rgb = saturate(c.rgb + (1.0 - saturate(c.a)) * bg);
    if (compare_split >= 0.0 && abs(float(local.x) - compare_split * float(viewport.z)) < 1.0)
        rgb = float3(1.0, 1.0, 1.0);
    present_image[p] = float4(rgb, 1.0);
}
