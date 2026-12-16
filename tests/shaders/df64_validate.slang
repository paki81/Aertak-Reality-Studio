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
// truncating int conversions — the regressions found in review. The operands arrive in
// buffers: compile-time constants would be folded by the compiler (in fp64, or worse),
// testing nothing. Pairs 0-4 of the output are df64 results; floats 10+ are boolean/int
// outcomes as 0.0/1.0 or the converted value.
[shader("compute")]
[numthreads(1, 1, 1)]
void df64_validate_semantics(StructuredBuffer<float> input,
                             StructuredBuffer<uint> ints,
                             RWStructuredBuffer<float> output)
{
    df64 nan = df64_load(input, 0u);   // the host packs a NaN pair here
    // Runtime integer construction: hi/lo must split exactly, or 1/3 divides a zero
    // high limb into a NaN (the regression this guards).
    df64 one = df64(int(ints[0]));     // 1
    df64 three = df64(int(ints[1]));   // 3
    df64 two = df64(int(ints[2]));     // 2
    df64 seven = df64(int(ints[3]));   // 7
    df64 six = df64(int(ints[4]));     // 6
    df64 million = df64(int(ints[5])); // 1000000
    df64 eleven = df64(int(ints[6]));  // 11
    df64 five = df64(int(ints[7]));    // 5

    df64_store(output, 0u, one / three);       // 1/3
    df64_store(output, 1u, two + two);         // 4
    df64_store(output, 2u, seven * six);       // 42
    df64_store(output, 3u, one / million);     // 1e-6
    df64_store(output, 4u, three - eleven);    // -8, exact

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
    output[19] = float(int(eleven / three));    // 3
    output[20] = float(int(-eleven / three));   // -3
    output[21] = float(uint(eleven / three));   // 3
    output[22] = float(int(five / two));        // 2
    output[23] = float(int(-(five / two)));     // -2
}
