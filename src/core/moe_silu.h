#pragma once
// Mixed-device expert ranks use the same single-precision SiLU on both sides.
// Round to nearest even; do not substitute a reciprocal approximation.
#include <bit>
#include <cmath>
#include <cstdint>
#if (defined(__FMA__) || (defined(_MSC_VER) && defined(__AVX2__))) && !defined(__CUDACC__)
#include <immintrin.h>
#endif
#if defined(__CUDACC__)
#define FRT_MOE_INLINE __host__ __device__ __forceinline__
#else
#define FRT_MOE_INLINE inline
#endif

namespace fusionrt::moe_math {

FRT_MOE_INLINE float from_bits(uint32_t x) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(x);
#else
    return std::bit_cast<float>(x);
#endif
}
FRT_MOE_INLINE float madd(float x, float y, float z) {
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(x, y, z);
#elif (defined(__FMA__) || (defined(_MSC_VER) && defined(__AVX2__))) && !defined(__CUDACC__)
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(x), _mm_set_ss(y), _mm_set_ss(z)));
#else
    return std::fma(x, y, z);
#endif
}

// Evaluate exp(-g) / 2^shift. The caller selects a shift that keeps
// the reconstructed power of two normal throughout the supported range.
FRT_MOE_INLINE float denominator_term(float g, int shift) {
    const float bias = 0x1.8p+23f;
    const float k = madd(-g, 0x1.715476p+0f, bias) - bias;
    float r = madd(k, -0x1.62e43p-1f, -g);
    r = madd(k, 0x1.05c61p-29f, r);
    // Taylor on [-log(2)/2, log(2)/2], coefficients rounded to binary32.
    float p = madd(r, 0x1.a01a02p-16f, 0x1.a01a02p-13f);
    p = madd(r, p, 0x1.6c16c2p-10f);
    p = madd(r, p, 0x1.111112p-7f);
    p = madd(r, p, 0x1.555556p-5f);
    p = madd(r, p, 0x1.555556p-3f);
    p = madd(r, p, 0.5f);
    p = madd(r, p, 1.f);
    p = madd(r, p, 1.f);
    const int exponent = static_cast<int>(k) + 127 - shift;
    return p * from_bits(static_cast<uint32_t>(exponent) << 23);
}

FRT_MOE_INLINE float silu_up(float g, float u) {
    // RN32(1 + exp(-18)) == 1. Preserve non-finite inputs.
    if (g >= 18.0f) return g * u;
    if (!(g > -200.0f)) return (g * 0.0f) * u;
    if (g < -80.0f) {
        // exp(-g) alone can overflow even with a representable result.
        // At this magnitude the additive one cannot affect the denominator.
        const bool large_magnitude = g < -160.0f;
        const float scale = large_magnitude ? 0x1p-96f : 0x1p-64f;
        const float denom = denominator_term(g, large_magnitude ? 192 : 128);
#if defined(__CUDA_ARCH__)
        return __fdiv_rn(__fmul_rn(__fmul_rn(g, scale), __fmul_rn(u, scale)), denom);
#else
        return ((g * scale) * (u * scale)) / denom;
#endif
    }
    const float e = denominator_term(g, 0);
#if defined(__CUDA_ARCH__)
    return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.f, e)), u);
#else
    return (g / (1.f + e)) * u;
#endif
}
} // namespace fusionrt::moe_math
#undef FRT_MOE_INLINE
