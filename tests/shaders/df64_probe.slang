[shader("compute")]
[numthreads(64, 1, 1)]
void df64_probe(uint3 dtid: SV_DispatchThreadID,
                StructuredBuffer<float> input, RWStructuredBuffer<float> output)
{
    uint i = dtid.x;
    float a = input[2u * i];
    float b = input[2u * i + 1u];

    // classic two_sum (vulnerable)
    float s = a + b;
    float bp = s - a;
    float err_classic = (a - (s - bp)) + (b - bp);

    // fma-opaque variant: fma(a,-1,s) is s-a numerically but opaque to algebraic folding
    float bp2 = fma(a, -1.0f, s);
    float err_fma = (a - (s - bp2)) + (b - bp2);

    output[4u * i] = s;
    output[4u * i + 1u] = err_classic;
    output[4u * i + 2u] = err_fma;
    output[4u * i + 3u] = bp2;
}
