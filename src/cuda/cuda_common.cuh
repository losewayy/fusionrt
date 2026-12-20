#pragma once

#include "fusionrt/cuda_context.h"
#include "fusionrt/quant_basis.h"
#include "fusionrt/tensor.h"
#include "kv_turboquant.cuh"
#include "kv_nvfp4.cuh"

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <type_traits>
#include <utility>

namespace fusionrt::cuda_ops {

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float total = 0.0f;
    if (wid == 0) {
        total = (tid < num_warps) ? smem[tid] : 0.0f;
        total = warp_reduce_sum(total);
        if (tid == 0) smem[0] = total;
    }
    __syncthreads();
    total = smem[0];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float half_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

// Packed pages are head-major, with payload followed by 16-bit scales in each plane.
__device__ __forceinline__ int kv_packed_row(int token, int head) {
    return head * kKvPageTokens + token % kKvPageTokens;
}

struct KvQ4 { uint8_t packed; };

template<class T>
inline constexpr bool kv_tq3_plane = std::is_same_v<std::remove_cv_t<T>, KvTq3>;

template<class T>
inline constexpr bool kv_nvfp4_plane = std::is_same_v<std::remove_cv_t<T>, KvNvfp4>;

template<class T>
inline constexpr bool kv_block_packed = std::is_same_v<std::remove_cv_t<T>, int8_t> ||
    std::is_same_v<std::remove_cv_t<T>, uint8_t> || std::is_same_v<std::remove_cv_t<T>, KvQ4> ||
    kv_nvfp4_plane<T> || kv_tq3_plane<T>;

template<bool Value, class T>
inline constexpr bool kv_q4_plane = std::is_same_v<std::remove_cv_t<T>, KvQ4> ||
    (Value && std::is_same_v<std::remove_cv_t<T>, uint8_t>);

template <bool Value, typename T>
__device__ __forceinline__ int64_t kv_payload_bytes(int64_t elements) {
    if constexpr (kv_tq3_plane<T>) return (elements / 32) * 12;
    else if constexpr (kv_q4_plane<Value, T> || kv_nvfp4_plane<T>) return elements / 2;
    else return elements;
}

template <bool Value, typename T>
__device__ __forceinline__ T* kv_row(T* contiguous, CudaKvView cache, int token, int head, int heads, int dim) {
    if (!cache.pages) return contiguous + (static_cast<int64_t>(token) * heads + head) * dim;
    auto* page = cache.pages[token / kKvPageTokens];
    if constexpr (kv_block_packed<T>) {
        return reinterpret_cast<T*>(page + (Value ? cache.plane_bytes : 0)) +
               kv_packed_row(token, head) * kv_payload_bytes<Value, T>(dim);
    } else {
        return reinterpret_cast<T*>(page + (Value ? cache.plane_bytes : 0)) +
               ((token % kKvPageTokens) * heads + head) * dim;
    }
}

template <bool Value, bool Q4 = false, bool TQ3 = false>
__device__ __forceinline__ half* kv_scales(CudaKvView cache, int token, int head, int dim) {
    auto* page = cache.pages[token / kKvPageTokens];
    const int64_t payload = TQ3 ? (cache.elements / 32) * 12 : cache.elements / (Q4 ? 2 : 1);
    return reinterpret_cast<half*>(page + (Value ? cache.plane_bytes : 0) + payload) +
           kv_packed_row(token, head) * (dim / 32);
}

__device__ __forceinline__ int kv_q4_nibble(const uint8_t* row, int d) {
    return ((row[d / 32 * 16 + d % 16] >> ((d & 16) / 4)) & 15) - 8;
}

template <bool Value, typename Cache>
__device__ __forceinline__ float kv_value(const Cache* row, CudaKvView cache,
                                         int token, int head, int dim, int d) {
    if constexpr (kv_tq3_plane<Cache>) {
        return kv_dequantize_tq3_elem(reinterpret_cast<const uint8_t*>(row),
                                      kv_scales<Value, false, true>(cache, token, head, dim)[d / 32], d);
    } else if constexpr (kv_nvfp4_plane<Cache>) {
        return kv_dequantize_nvfp4_elem(reinterpret_cast<const uint8_t*>(row),
                                        kv_scales<Value, true>(cache, token, head, dim)[d / 32], d);
    } else if constexpr (kv_block_packed<Cache>) {
        constexpr bool q4 = kv_q4_plane<Value, Cache>;
        int q;
        if constexpr (q4) q = kv_q4_nibble(reinterpret_cast<const uint8_t*>(row), d);
        else q = static_cast<int8_t>(row[d]);
        return float(q) * __half2float(kv_scales<Value, q4>(cache, token, head, dim)[d / 32]);
    } else {
        return static_cast<float>(row[d]);
    }
}

template <bool Value, typename Cache>
__device__ __forceinline__ float kv_value_warp(const Cache* row, CudaKvView cache,
                                               int token, int head, int dim, int d) {
    if constexpr (kv_tq3_plane<Cache>) {
        return kv_dequantize_tq3_warp(reinterpret_cast<const uint8_t*>(row),
                                      __ldg(kv_scales<Value, false, true>(cache, token, head, dim) + (d >> 5)), d);
    } else {
        return kv_value<Value>(row, cache, token, head, dim, d);
    }
}

__device__ __forceinline__ void kv_quantize(float value, int8_t* bytes, half* scales, int i) {
    const float amax = __int_as_float(__reduce_max_sync(0xffffffffu, __float_as_int(fabsf(value))));
    const float d = amax * (1.0f / 127.0f);
    bytes[i] = static_cast<int8_t>(__float2int_rn(value * (amax > 0.0f ? __fdividef(127.0f, amax) : 0.0f)));
    if ((i & 31) == 0) scales[i / 32] = __float2half_rn(d);
}

__device__ __forceinline__ int quantize_q8_1_lane(float v, float& d) {
    const float amax = __int_as_float(__reduce_max_sync(0xffffffffu, __float_as_int(fabsf(v))));
    d = amax * (1.0f / 127.0f);
    return __float2int_rn(v * (amax > 0.0f ? __fdividef(127.0f, amax) : 0.0f));
}

__device__ __forceinline__ unsigned pack_q8_1_word(int q) {
    constexpr unsigned mask = 0xffffffffu;
    unsigned q0 = static_cast<unsigned>(q) & 255;
    unsigned q1 = __shfl_down_sync(mask, q0, 1);
    unsigned q2 = __shfl_down_sync(mask, q0, 2);
    unsigned q3 = __shfl_down_sync(mask, q0, 3);
    return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
}

__device__ __forceinline__ void store_q8_1(float v, BlockQ8_1* out) {
    constexpr unsigned mask = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    float d;
    const int q = quantize_q8_1_lane(v, d);
    const unsigned word = pack_q8_1_word(q);
    if ((lane & 3) == 0) out->qs[lane >> 2] = word;
    unsigned half_warp = 0xffffu << (lane & 16);
    int sum = __reduce_add_sync(half_warp, q);
    int sum_hi = __shfl_sync(mask, sum, 16);
    if (lane == 0) {
        *reinterpret_cast<float4*>(&out->d) = make_float4(d, d * sum, d * sum_hi, d * (sum + sum_hi));
    }
}

}  // namespace

}  // namespace fusionrt::cuda_ops
