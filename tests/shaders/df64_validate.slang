// Validation harness for common/df64.slang: five ops per thread against host fp64.
#include "common/df64.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void df64_validate(uint3 dtid: SV_DispatchThreadID,
                   StructuredBuffer<float> input,
                   RWStructuredBuffer<float> output)
{
    uint i = dtid.x;
    df64 a = df64_load(input, 2u * i);
    df64 b = df64_load(input, 2u * i + 1u);
    df64_store(output, 5u * i + 0u, df64_add(a, b));
    df64_store(output, 5u * i + 1u, df64_mul(a, b));
    df64_store(output, 5u * i + 2u, df64_div(a, b));
    df64_store(output, 5u * i + 3u, df64_sub(a, b));
    df64_store(output, 5u * i + 4u, df64_sqrt(a));
}
