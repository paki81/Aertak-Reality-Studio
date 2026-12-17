// Whether a splat may grow (split or clone): only those in the reconstruction region, a box turned about z
// by turn = (cos, sin), so that the detail goes there. Without a region the box holds everything.
#pragma once

bool inFocus(float3 mean, float3 center, float3 half, float2 turn)
{
    float3 d = mean - center;
    return all(abs(float3(turn.x * d.x + turn.y * d.y, turn.x * d.y - turn.y * d.x, d.z)) <= half);
}
