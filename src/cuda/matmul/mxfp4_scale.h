#pragma once

#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace fusionrt::cuda_ops::mxfp4_sm120 {

struct ActivationScale {
    unsigned exponent;
    float multiplier;
};

#if defined(__CUDACC__)
__host__ __device__ __forceinline__
#else
inline
#endif
ActivationScale activation_scale(float d, int maxq) {
    const float magnitude = fabsf(d);
    if (!maxq || !(magnitude > 0.f && magnitude <= FLT_MAX)) return {127, 0.f};

    // Choose the smallest UE8M0 scale S for which maxq * |d| <= 6*S.
    // Clamp to the finite exponent range; the E2M1 conversion saturates at the top.
    const float amax = maxq * magnitude;
    int e;
    if (amax < 0x1p-124f) {
        // Exponent 0 is a valid scale (2^-127), not a reserved zero.
        e = maxq * static_cast<double>(magnitude) > 0x1.8p-125 ? 1 : 0;
    } else if (amax > FLT_MAX) {
        // FP32 amax can overflow even though all operands and a scaled dot are finite.
        e = maxq * static_cast<double>(magnitude) > 0x1.8p128 ? 254 : 253;
    } else {
#if defined(__CUDA_ARCH__)
        e = static_cast<int>(__float_as_uint(amax) >> 23) - 2;
        const float cutoff = 6.f * __uint_as_float(static_cast<unsigned>(e) << 23);
#else
        e = static_cast<int>(std::bit_cast<uint32_t>(amax) >> 23) - 2;
        const float cutoff = 6.f * std::bit_cast<float>(static_cast<uint32_t>(e) << 23);
#endif
        if (amax > cutoff || (amax == cutoff && maxq * static_cast<double>(magnitude) > cutoff)) ++e;
    }
    // Scale d directly so the reciprocal of the least UE8M0 scale never needs
    // to be materialized. This multiplier is finite even for finite d near FLT_MAX.
    return {static_cast<unsigned>(e), ldexpf(d, 127 - e)};
}

}  // namespace fusionrt::cuda_ops::mxfp4_sm120
