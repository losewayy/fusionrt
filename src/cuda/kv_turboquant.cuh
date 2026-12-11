#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace fusionrt::cuda_ops {

// TurboQuant-inspired 3-bit Hadamard-rotated Gaussian Lloyd-Max KV block:
// 32 elements -> 3 x uint32_t bit-planes (12 B payload) + 1 x half RMS scale (2 B) = 14 B (3.50 bit/elem).
struct KvTq3 {
    uint8_t packed;
};

namespace tq3_detail {

// Balanced 32-lane Rademacher sign mask (16 x +1, 16 x -1).
inline constexpr uint32_t kSignMask = 0x96A5C35Au;
inline constexpr float kInvSqrt32 = 0.17677669529663688f;

// Exact 3-bit (8-level) Lloyd-Max optimal centroids for N(0, 1).
// Branchless register-only selection avoids constant/local memory serialization.
__device__ __forceinline__ float centroid(int q) {
    const int pos = q & 4;
    const int idx = pos ? (q & 3) : (3 - (q & 3));
    const float mag = (idx == 0) ? 0.245094f :
                      (idx == 1) ? 0.756005f :
                      (idx == 2) ? 1.343909f : 2.151946f;
    return pos ? mag : -mag;
}

__device__ __forceinline__ float lane_sign(int lane) {
    return ((kSignMask >> lane) & 1u) ? 1.0f : -1.0f;
}

__device__ __forceinline__ void fwht32_inplace(float v[32]) {
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        #pragma unroll
        for (int base = 0; base < 32; base += 2 * step) {
            #pragma unroll
            for (int j = 0; j < step; ++j) {
                const float a = v[base + j];
                const float b = v[base + j + step];
                v[base + j] = a + b;
                v[base + j + step] = a - b;
            }
        }
    }
}

__device__ __forceinline__ void dequantize_block32(uint32_t w0, uint32_t w1, uint32_t w2,
                                                   float rms, float out[32]) {
    const float s = rms * kInvSqrt32;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int q = static_cast<int>(((w0 >> j) & 1u) | (((w1 >> j) & 1u) << 1) | (((w2 >> j) & 1u) << 2));
        out[j] = centroid(q) * s;
    }
    fwht32_inplace(out);
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        out[j] *= lane_sign(j);
    }
}

}  // namespace tq3_detail

// Warp-level 32-element Hadamard rotation + 3-bit Lloyd-Max quantization.
// All 32 lanes of the warp must participate on a contiguous 32-element group.
__device__ __forceinline__ void kv_quantize_tq3(float value, uint8_t* bytes, half* scales, int i) {
    constexpr unsigned mask = 0xffffffffu;
    const int lane = i & 31;
    float y = value * tq3_detail::lane_sign(lane);
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float other = __shfl_xor_sync(mask, y, step);
        y = (lane & step) ? (other - y) : (y + other);
    }
    y *= tq3_detail::kInvSqrt32;

    float sum_sq = y * y;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(mask, sum_sq, off);
    }
    const float rms = sqrtf(sum_sq * (1.0f / 32.0f));
    const float z = rms > 1e-12f ? __fdividef(y, rms) : 0.0f;

    const int q = (z >= -1.747927f) + (z >= -1.049957f) + (z >= -0.500550f) + (z >= 0.0f) +
                  (z >=  0.500550f) + (z >=  1.049957f) + (z >=  1.747927f);
    const uint32_t w0 = __ballot_sync(mask, (q & 1) != 0);
    const uint32_t w1 = __ballot_sync(mask, (q & 2) != 0);
    const uint32_t w2 = __ballot_sync(mask, (q & 4) != 0);
    if (lane == 0) {
        auto* dst = reinterpret_cast<uint32_t*>(bytes + (i / 32) * 12);
        dst[0] = w0;
        dst[1] = w1;
        dst[2] = w2;
        scales[i / 32] = __float2half_rn(rms);
    }
}

__device__ __forceinline__ void kv_dequantize_tq3_block(const uint8_t* blk12, half scale_h,
                                                        float out[32], bool from_shared) {
    uint32_t w0, w1, w2;
    const auto* src = reinterpret_cast<const uint32_t*>(blk12);
    if (from_shared) {
        w0 = src[0];
        w1 = src[1];
        w2 = src[2];
    } else {
        w0 = __ldg(src);
        w1 = __ldg(src + 1);
        w2 = __ldg(src + 2);
    }
    tq3_detail::dequantize_block32(w0, w1, w2, __half2float(scale_h), out);
}

// Warp-level 32-element inverse FWHT + 3-bit Lloyd-Max dequantization.
// All 32 lanes of the warp must participate on a contiguous 32-element block (d = blk * 32 + lane).
template <bool FromShared = false>
__device__ __forceinline__ float kv_dequantize_tq3_warp(const uint8_t* row_bytes, half scale_h, int d) {
    constexpr unsigned mask = 0xffffffffu;
    const int blk = d >> 5;
    const int lane = d & 31;
    const auto* src = reinterpret_cast<const uint32_t*>(row_bytes + blk * 12);
    const uint32_t w0 = FromShared ? src[0] : __ldg(src);
    const uint32_t w1 = FromShared ? src[1] : __ldg(src + 1);
    const uint32_t w2 = FromShared ? src[2] : __ldg(src + 2);
    const int q = static_cast<int>(((w0 >> lane) & 1u) | (((w1 >> lane) & 1u) << 1) | (((w2 >> lane) & 1u) << 2));
    float y = tq3_detail::centroid(q) * __half2float(scale_h) * tq3_detail::kInvSqrt32;
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float other = __shfl_xor_sync(mask, y, step);
        y = (lane & step) ? (other - y) : (y + other);
    }
    return y * tq3_detail::lane_sign(lane);
}

// Scalar fallback (used only by non-tiled kernels): exact single-coordinate inverse FWHT.
__device__ __forceinline__ float kv_dequantize_tq3_elem(const uint8_t* row_bytes, half scale_h, int d) {
    const int blk = d >> 5;
    const int lane = d & 31;
    const auto* src = reinterpret_cast<const uint32_t*>(row_bytes + blk * 12);
    const uint32_t w0 = __ldg(src);
    const uint32_t w1 = __ldg(src + 1);
    const uint32_t w2 = __ldg(src + 2);
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int q = static_cast<int>(((w0 >> j) & 1u) | (((w1 >> j) & 1u) << 1) | (((w2 >> j) & 1u) << 2));
        const float h_sign = (__popc(static_cast<unsigned>(lane & j)) & 1) ? -1.0f : 1.0f;
        acc = fmaf(tq3_detail::centroid(q), h_sign, acc);
    }
    return acc * __half2float(scale_h) * tq3_detail::kInvSqrt32 * tq3_detail::lane_sign(lane);
}

}  // namespace fusionrt::cuda_ops
