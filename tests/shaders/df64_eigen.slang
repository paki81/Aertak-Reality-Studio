// The triangulation's eigensolver on packed 4x4 symmetric matrices (upper triangle, 10 values).
#define SFM_DF64 1
#include "sfm/triangulate.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void df64_eigen(uint3 id: SV_DispatchThreadID, StructuredBuffer<float> input, RWStructuredBuffer<float> output,
                uniform uint count)
{
    uint i = id.x;
    if (i >= count)
        return;
    Sym4 m;
    for (uint k = 0; k < 10; k++)
        m[k] = df64_load(input, 10u * i + k);
    bool ok;
    real3 x = smallestEigenvector(m, ok);
    df64_store(output, 4u * i + 0u, x.x);
    df64_store(output, 4u * i + 1u, x.y);
    df64_store(output, 4u * i + 2u, x.z);
    df64_store(output, 4u * i + 3u, real(ok ? 1.0f : 0.0f));
}
