#pragma once

#include "fusionrt/types.h"

namespace fusionrt::cuda_ops {
namespace {

// Eight lanes write one activation block; each lane supplies four columns.
template <bool ExactReciprocal = false, bool DivideScale = false, bool GuardTiny = false>
__device__ __forceinline__ void store_q8_1x4(float4 v, BlockQ8_1* out) {
    const int lane = threadIdx.x & 31;
    const unsigned group = 0xffu << (lane & ~7);
    const int local = max(max(__float_as_int(fabsf(v.x)), __float_as_int(fabsf(v.y))),
                          max(__float_as_int(fabsf(v.z)), __float_as_int(fabsf(v.w))));
    const float amax = __int_as_float(__reduce_max_sync(group, local));
    const float mul = amax > 0.0f
        ? (ExactReciprocal ? __fdiv_rn(127.0f, amax) : __fdividef(127.0f, amax))
        : 0.0f;
    const auto quantize = [=](float a) {
        // Match the host Q8_1 rule when 127 / peak overflows for a tiny finite block.
        if constexpr (GuardTiny) {
            if (!isfinite(mul)) return __float2int_rn(__fdiv_rn(a, amax) * 127.0f);
        }
        return __float2int_rn(a * mul);
    };
    const int x = quantize(v.x), y = quantize(v.y);
    const int z = quantize(v.z), w = quantize(v.w);
    out->qs[lane & 7] = (x & 255u) | ((y & 255u) << 8) | ((z & 255u) << 16) | ((w & 255u) << 24);
    const int sum = __reduce_add_sync(0xfu << (lane & ~3), x + y + z + w);
    const int hi = __shfl_sync(group, sum, (lane & ~7) + 4);
    if ((lane & 7) == 0) {
        const float d = DivideScale ? amax / 127.0f : amax * (1.0f / 127.0f);
        *reinterpret_cast<float4*>(&out->d) = make_float4(d, d * sum, d * hi, d * (sum + hi));
    }
}

}  // namespace
}  // namespace fusionrt::cuda_ops
