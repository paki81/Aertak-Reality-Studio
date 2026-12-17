// The two-view refinement's eigensolver on 9x9 symmetric matrices, in the mode's real type.
#include "sfm/match.slang"

[shader("compute")]
[numthreads(32, 1, 1)]
void match_eigen(uint3 id: SV_DispatchThreadID, StructuredBuffer<real> input, RWStructuredBuffer<real> output,
                 uniform uint count)
{
    if (id.x >= count)
        return;
    real m[9][9];
    for (uint i = 0; i < 9; i++)
        for (uint j = 0; j < 9; j++) m[i][j] = input[id.x * 81 + i * 9 + j];
    real v[9];
    jacobiSmallest(m, v);
    for (uint i = 0; i < 9; i++) output[id.x * 9 + i] = v[i];
}
