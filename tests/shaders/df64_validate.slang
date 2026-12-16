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

// Semantics validation: constructors of small whole numbers, comparisons against NaN,
// truncating int conversions — the regressions found in review. Pairs 0-4 are df64
// results; floats 10+ are boolean/int outcomes as 0.0/1.0 or the converted value.
[shader("compute")]
[numthreads(1, 1, 1)]
void df64_validate_semantics(StructuredBuffer<float> input,
                             RWStructuredBuffer<float> output)
{
    df64 nan = df64_load(input, 0u);   // the host packs a NaN pair here
    df64 one = df64(1);
    df64 three = df64(3);

    // Small whole numbers: integer construction must split hi/lo exactly, or
    // 1/3 divides a zero high limb into a NaN (the regression this guards).
    df64_store(output, 0u, one / three);          // 1/3
    df64_store(output, 1u, df64(2) + df64(2));    // 4
    df64_store(output, 2u, df64(7) * df64(6));    // 42
    df64_store(output, 3u, one / df64(1000000));  // 1e-6
    df64_store(output, 4u, df64(3) - df64(11));   // -8, exact

    // Comparisons with a NaN operand are all false, as in fp64.
    output[10] = (nan <= one) ? 1.0f : 0.0f;   // false
    output[11] = (nan >= one) ? 1.0f : 0.0f;   // false
    output[12] = (one <= nan) ? 1.0f : 0.0f;   // false
    output[13] = (one >= nan) ? 1.0f : 0.0f;   // false
    output[14] = (one <= one) ? 1.0f : 0.0f;   // true
    output[15] = (one >= one) ? 1.0f : 0.0f;   // true
    output[16] = (nan < one) ? 1.0f : 0.0f;    // false
    output[17] = (nan > one) ? 1.0f : 0.0f;    // false
    output[18] = (nan == nan) ? 1.0f : 0.0f;   // false in fp64 semantics

    // Truncating conversions toward zero, as double->int.
    output[19] = float(int(df64(11) / three));    // 3
    output[20] = float(int(df64(-11) / three));   // -3
    output[21] = float(uint(df64(11) / three));   // 3
    output[22] = float(int(df64(5) / df64(2)));   // 2
    output[23] = float(int(-(df64(5) / df64(2)))); // -2
}
