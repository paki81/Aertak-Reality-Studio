// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#ifndef TRAINER_DF64_SLANG
#define TRAINER_DF64_SLANG

// Double-float arithmetic: a double-precision value as the unevaluated sum of two
// floats, hi + lo with |lo| <= half an ulp of hi, giving ~48 significant bits on
// GPUs without fp64 hardware (Apple Metal has none). Operations use Dekker/Knuth
// error-free transformations; they are only exact if the compiler does not
// reassociate them, so translation units using this must compile in slang's
// precise floating-point mode (no fast-math contraction).
//
// Not IEEE fp64: the exponent range is fp32's (values below ~2^-126 lose the low
// limb and flush) and there is no bit-exact agreement with host doubles. For SfM
// residuals, poses and triangulation this is far inside the noise floor.

struct df64
{
    float hi;
    float lo;

    __init(float h, float l) { hi = h; lo = l; }
};

df64 df64_make(float hi, float lo) { return df64(hi, lo); }
df64 df64_from_float(float x) { return df64(x, 0.0f); }

// Implicit scalar conversions let ported expressions keep their literals and mixed
// float/df64 operands: slang rewrites `x + 2.5f` as `x + df64(2.5f)`. The double
// constructor is only sound for compile-time constants (folded by the compiler in
// real fp64); at runtime Metal has no fp64 arithmetic to split a runtime double.
extension df64
{
    __implicit_conversion(100)
    __init(float h) { hi = h; lo = 0.0f; }
    // Integer construction is exact at every width: the high part keeps at most 20
    // significant bits (multiples of 4096 up to 2^32 fit fp32 exactly), the low part
    // is below 4096. Values the fp32 mantissa already covers lose nothing either way.
    __implicit_conversion(100)
    __init(int h)
    {
        uint m = uint(h < 0 ? -h : h);
        uint hp = m & 0xFFFFF000u;
        hi = float(hp);
        lo = float(m - hp);
        if (h < 0) { hi = -hi; lo = -lo; }
    }
    __implicit_conversion(100)
    __init(uint h)
    {
        uint hp = h & 0xFFFFF000u;
        hi = float(hp);
        lo = float(h - hp);
    }
    __implicit_conversion(300)
    __init(double h) { hi = float(h); lo = float(h - double(float(h))); }
}

// Explicit narrowing back to float, as float(x) in ported code, keeps the high limb.
extension float
{
    __init(df64 x) { this = x.hi; }
}

// Truncating conversions, matching double->int semantics up to the high limb's rounding:
// exact unless the value sits within half an fp32 ulp of an integer boundary, where the
// low limb decides. Ported code uses these for hash-driven index selection only.
extension uint
{
    __init(df64 x) { this = uint(x.hi); }
}
extension int
{
    __init(df64 x) { this = int(x.hi); }
}

// Host doubles are packed as hi = float(x), lo = float(x - double(hi)); this joins them.
df64 df64_join(float hi, float lo) { return df64_make(hi, lo); }

float df64_to_float(df64 x) { return x.hi; }

// --- error-free transforms ---------------------------------------------------

// Knuth's TwoSum: s = fl(a + b) exactly, err recovers the roundoff. 6 flops.
float2 df64_two_sum(float a, float b)
{
    float s = a + b;
    float bp = s - a;
    float err = (a - (s - bp)) + (b - bp);
    return float2(s, err);
}

// FastTwoSum, valid when |a| >= |b|. 3 flops.
float2 df64_fast_two_sum(float a, float b)
{
    float s = a + b;
    float err = b - (s - a);
    return float2(s, err);
}

// TwoProd via FMA: p = fl(a * b) exactly, err recovers the roundoff.
float2 df64_two_prod(float a, float b)
{
    float p = a * b;
    float err = fma(a, b, -p);
    return float2(p, err);
}

// Renormalize an overlapping pair into canonical hi/lo form.
df64 df64_renorm(float hi, float lo)
{
    float2 s = df64_fast_two_sum(hi, lo);
    return df64_make(s.x, s.y);
}

// --- arithmetic ----------------------------------------------------------------

df64 df64_add(df64 x, df64 y)
{
    float2 s = df64_two_sum(x.hi, y.hi);
    float2 t = df64_two_sum(x.lo, y.lo);
    float c = s.y + t.x;
    float2 v = df64_fast_two_sum(s.x, c);
    float w = t.y + v.y;
    return df64_renorm(v.x, w);
}

df64 df64_add_f(df64 x, float y)
{
    float2 s = df64_two_sum(x.hi, y);
    float c = s.y + x.lo;
    return df64_renorm(s.x, c);
}

df64 df64_neg(df64 x) { return df64_make(-x.hi, -x.lo); }

df64 df64_sub(df64 x, df64 y) { return df64_add(x, df64_neg(y)); }

df64 df64_sub_f(df64 x, float y) { return df64_add_f(x, -y); }

df64 df64_mul(df64 x, df64 y)
{
    float2 p = df64_two_prod(x.hi, y.hi);
    float err = p.y + fma(x.hi, y.lo, fma(x.lo, y.hi, x.lo * y.lo));
    return df64_renorm(p.x, err);
}

df64 df64_mul_f(df64 x, float y)
{
    float2 p = df64_two_prod(x.hi, y);
    float err = p.y + x.lo * y;
    return df64_renorm(p.x, err);
}

df64 df64_div(df64 x, df64 y)
{
    float q = x.hi / y.hi;
    // r = x - q * y, then correct q by r / y.
    df64 qy = df64_mul_f(y, q);
    df64 r = df64_sub(x, qy);
    float dq = r.hi / y.hi;
    return df64_add(df64_add_f(df64_make(q, 0.0f), dq), df64_make(0.0f, r.lo / y.hi));
}

df64 df64_div_f(df64 x, float y)
{
    float q = x.hi / y;
    df64 qy = df64_mul_f(df64_from_float(y), q);
    df64 r = df64_sub(x, qy);
    return df64_add_f(df64_make(q, 0.0f), r.hi / y);
}

df64 df64_sqrt(df64 x)
{
    if (x.hi <= 0.0f)
        return df64_from_float(0.0f);
    float s = sqrt(x.hi);
    // One Newton step in df64: s += (x - s^2) / (2s).
    df64 sd = df64_from_float(s);
    df64 r = df64_sub(x, df64_mul(sd, sd));
    return df64_add_f(sd, r.hi / (2.0f * s));
}

// --- comparisons ---------------------------------------------------------------

bool df64_lt(df64 x, df64 y) { return x.hi < y.hi || (x.hi == y.hi && x.lo < y.lo); }
bool df64_gt(df64 x, df64 y) { return x.hi > y.hi || (x.hi == y.hi && x.lo > y.lo); }
bool df64_le(df64 x, df64 y) { return !df64_gt(x, y); }
bool df64_ge(df64 x, df64 y) { return !df64_lt(x, y); }
bool df64_eq(df64 x, df64 y) { return x.hi == y.hi && x.lo == y.lo; }

// --- operator overloads ---------------------------------------------------------
// With these, ported double arithmetic keeps its expression shape: only type
// declarations change. Mixed float/df64 operands resolve through the single-limb
// constructor, which is exact.

df64 operator+(df64 x, df64 y) { return df64_add(x, y); }
df64 operator-(df64 x, df64 y) { return df64_sub(x, y); }
__prefix df64 operator-(df64 x) { return df64_neg(x); }
df64 operator*(df64 x, df64 y) { return df64_mul(x, y); }
df64 operator/(df64 x, df64 y) { return df64_div(x, y); }
bool operator<(df64 x, df64 y) { return df64_lt(x, y); }
bool operator>(df64 x, df64 y) { return df64_gt(x, y); }
bool operator<=(df64 x, df64 y) { return df64_le(x, y); }
bool operator>=(df64 x, df64 y) { return df64_ge(x, y); }
bool operator==(df64 x, df64 y) { return df64_eq(x, y); }
bool operator!=(df64 x, df64 y) { return !df64_eq(x, y); }

// Compound assignments do not derive from the binary operators in slang.
void operator+=(inout df64 x, df64 y) { x = x + y; }
void operator-=(inout df64 x, df64 y) { x = x - y; }
void operator*=(inout df64 x, df64 y) { x = x * y; }
void operator/=(inout df64 x, df64 y) { x = x / y; }

// --- vector forms ---------------------------------------------------------------
// Component-wise arithmetic through operator overloads, so ported doubleN code keeps
// its expression shape under `typealias realN = df64_N`. Scalar operands convert
// implicitly through df64's constructors.

struct df64_2 { df64 x; df64 y; __init(df64 x_, df64 y_) { x = x_; y = y_; } };
struct df64_3
{
    df64 x; df64 y; df64 z;
    __init(df64 x_, df64 y_, df64 z_) { x = x_; y = y_; z = z_; }
    __init(df64_2 xy_, df64 z_) { x = xy_.x; y = xy_.y; z = z_; }
    property df64_2 xy { get { return df64_2(x, y); } }
};
struct df64_4
{
    df64 x; df64 y; df64 z; df64 w;
    __init(df64 x_, df64 y_, df64 z_, df64 w_) { x = x_; y = y_; z = z_; w = w_; }
    __init(df64_3 xyz, df64 w_) { x = xyz.x; y = xyz.y; z = xyz.z; w = w_; }
};

#define DF64_VECOP(N, X) \
    df64_##N operator+(df64_##N a, df64_##N b) { return X(+); } \
    df64_##N operator-(df64_##N a, df64_##N b) { return X(-); } \
    df64_##N operator*(df64_##N a, df64_##N b) { return X(*); } \
    df64_##N operator/(df64_##N a, df64_##N b) { return X(/); }

// slang's preprocessor cannot splice operators, so write the four vectors out.
df64_2 operator+(df64_2 a, df64_2 b) { return df64_2(a.x + b.x, a.y + b.y); }
df64_2 operator-(df64_2 a, df64_2 b) { return df64_2(a.x - b.x, a.y - b.y); }
__prefix df64_2 operator-(df64_2 a) { return df64_2(-a.x, -a.y); }
df64_2 operator*(df64_2 a, df64_2 b) { return df64_2(a.x * b.x, a.y * b.y); }
df64_2 operator/(df64_2 a, df64_2 b) { return df64_2(a.x / b.x, a.y / b.y); }
df64_2 operator*(df64_2 a, df64 s) { return df64_2(a.x * s, a.y * s); }
df64_2 operator*(df64 s, df64_2 a) { return df64_2(a.x * s, a.y * s); }
df64_2 operator/(df64_2 a, df64 s) { return df64_2(a.x / s, a.y / s); }

df64_3 operator+(df64_3 a, df64_3 b) { return df64_3(a.x + b.x, a.y + b.y, a.z + b.z); }
df64_3 operator-(df64_3 a, df64_3 b) { return df64_3(a.x - b.x, a.y - b.y, a.z - b.z); }
__prefix df64_3 operator-(df64_3 a) { return df64_3(-a.x, -a.y, -a.z); }
df64_3 operator*(df64_3 a, df64_3 b) { return df64_3(a.x * b.x, a.y * b.y, a.z * b.z); }
df64_3 operator/(df64_3 a, df64_3 b) { return df64_3(a.x / b.x, a.y / b.y, a.z / b.z); }
df64_3 operator*(df64_3 a, df64 s) { return df64_3(a.x * s, a.y * s, a.z * s); }
df64_3 operator*(df64 s, df64_3 a) { return df64_3(a.x * s, a.y * s, a.z * s); }
df64_3 operator/(df64_3 a, df64 s) { return df64_3(a.x / s, a.y / s, a.z / s); }

df64_4 operator+(df64_4 a, df64_4 b) { return df64_4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
df64_4 operator-(df64_4 a, df64_4 b) { return df64_4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
__prefix df64_4 operator-(df64_4 a) { return df64_4(-a.x, -a.y, -a.z, -a.w); }
df64_4 operator*(df64_4 a, df64_4 b) { return df64_4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
df64_4 operator/(df64_4 a, df64_4 b) { return df64_4(a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w); }
df64_4 operator*(df64_4 a, df64 s) { return df64_4(a.x * s, a.y * s, a.z * s, a.w * s); }
df64_4 operator*(df64 s, df64_4 a) { return df64_4(a.x * s, a.y * s, a.z * s, a.w * s); }
df64_4 operator/(df64_4 a, df64 s) { return df64_4(a.x / s, a.y / s, a.z / s, a.w / s); }

void operator+=(inout df64_2 a, df64_2 b) { a = a + b; }
void operator-=(inout df64_2 a, df64_2 b) { a = a - b; }
void operator+=(inout df64_3 a, df64_3 b) { a = a + b; }
void operator-=(inout df64_3 a, df64_3 b) { a = a - b; }
void operator+=(inout df64_4 a, df64_4 b) { a = a + b; }
void operator-=(inout df64_4 a, df64_4 b) { a = a - b; }

df64 df64_2_dot(df64_2 a, df64_2 b) { return a.x * b.x + a.y * b.y; }
df64 df64_3_dot(df64_3 a, df64_3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

// --- host packing ---------------------------------------------------------------
// A host float64 x is stored as two consecutive floats: hi = float(x) at the even
// index, lo = float(x - double(hi)) at the odd one. StructuredBuffer<float> views
// replace StructuredBuffer<double> at twice the element count.

df64 df64_load(StructuredBuffer<float> buf, uint i)
{
    return df64_make(buf[2u * i], buf[2u * i + 1u]);
}

void df64_store(RWStructuredBuffer<float> buf, uint i, df64 x)
{
    buf[2u * i] = x.hi;
    buf[2u * i + 1u] = x.lo;
}

#endif // TRAINER_DF64_SLANG
