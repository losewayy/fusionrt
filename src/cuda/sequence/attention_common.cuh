#pragma once

#include "../cuda_common.cuh"
#include "fusionrt/cuda/sequence_kernels.h"

namespace fusionrt::cuda_ops {
namespace {

template <bool BypassL1 = false>
__device__ __forceinline__ void attention_copy_16(void* dst, const void* src, int bytes = 16) {
    const auto addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    if constexpr (BypassL1) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
            :: "r"(addr), "l"(src), "r"(bytes) : "memory");
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
            :: "r"(addr), "l"(src), "r"(bytes) : "memory");
    }
}

__device__ __forceinline__ void attention_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void attention_wait() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}

// The inputs to this reduction are ordered floats (including infinities).
// Reverse the negative encodings so an integer warp reduction preserves order.
__device__ __forceinline__ float attention_warp_max(float value) {
    const int bits = __float_as_int(value);
    const int ordered = bits < 0 ? bits ^ 0x7fffffff : bits;
    const int peak = __reduce_max_sync(0xffffffffu, ordered);
    return __int_as_float(peak < 0 ? peak ^ 0x7fffffff : peak);
}

template <int Tile>
__device__ __forceinline__ int attention_split_tile(int first, int last, int split, int splits) {
    const int tiles = last > first ? (last - 1) / Tile - first / Tile + 1 : 0;
    return (first / Tile + static_cast<int>(static_cast<int64_t>(tiles) * split / splits)) * Tile;
}

// Positive window_spec selects sliding window [max(0, kv_len - W), kv_len).
// Negative window_spec encodes chunked attention with chunk = -window_spec.
__device__ __host__ __forceinline__ int attention_first_key(int kv_len, int window_spec) {
    if (window_spec > 0) return kv_len > window_spec ? kv_len - window_spec : 0;
    if (window_spec < 0) {
        const int chunk = -window_spec;
        return kv_len > 0 ? ((kv_len - 1) / chunk) * chunk : 0;
    }
    return 0;
}

// One lane per split evaluates its weight. The whole warp shares those weights
// while each lane accumulates a different output channel.
__device__ __forceinline__ float attention_merge_splits(const float* out, const float* ml,
                                                         int col, int width, int splits,
                                                         float sink = -INFINITY) {
    constexpr unsigned mask = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    float peak = sink;
    for (int s = lane; s < splits; s += 32) {
        if (ml[2 * s + 1] > 0.0f) peak = fmaxf(peak, ml[2 * s]);
    }
    for (int step = 16; step > 0; step >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(mask, peak, step));
    float mass = 0.0f, acc = 0.0f;
    for (int base = 0; base < splits; base += 32) {
        const int s = base + lane;
        const float local_mass = s < splits ? ml[2 * s + 1] : 0.0f;
        const float w = local_mass > 0.0f ? expf(ml[2 * s] - peak) : 0.0f;
        mass = fmaf(local_mass, w, mass);
        const int count = min(32, splits - base);
        #pragma unroll 4
        for (int i = 0; i < count; ++i) {
            const float weight = __shfl_sync(mask, w, i);
            if (weight > 0.0f && col < width)
                acc = fmaf(weight, out[static_cast<int64_t>(base + i) * width + col], acc);
        }
    }
    mass = __shfl_sync(mask, warp_reduce_sum(mass), 0);
    if (isfinite(sink)) mass += expf(sink - peak);
    return mass > 0.0f ? acc / mass : 0.0f;
}

}  // namespace
}  // namespace fusionrt::cuda_ops
