#pragma once

#include <math_constants.h>

#include "qsa_attention.h"
#include "../tf32_mma.cuh"

namespace fusionrt::cuda_ops {
namespace {

constexpr int kQsaMmaQueries = 16;
constexpr int kQsaMmaKeys = 32;
constexpr int kQsaMmaThreads = 128;

template <int Heads, int Dim>
__global__ void __launch_bounds__(kQsaMmaThreads)
k_qsa_score_mma(const float* __restrict__ queries, const float* __restrict__ keys,
                float* __restrict__ scores, int rows, int stride, int start_pos,
                int blocks, int top_k, float scale, bool relu) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(Dim % 32 == 0);
    constexpr int kTile = 32;
    constexpr int row_stride = kTile + 4;
    __shared__ __align__(16) float query_tile[Heads][kQsaMmaQueries][row_stride];
    __shared__ __align__(16) float key_tile[kQsaMmaKeys][row_stride];
    const int row0 = blockIdx.y * kQsaMmaQueries;
    const int key0 = blockIdx.x * kQsaMmaKeys;
    const int reach = min((start_pos + min(row0 + kQsaMmaQueries, rows) - 1) / kQsaBlockTokens, blocks);
    if (reach <= top_k || key0 >= reach) return;
    const int thread = threadIdx.x;
    const int lane = thread & 31;
    const int warp = thread >> 5;
    const int group = lane >> 2;
    const int sub = lane & 3;
    float4 dot[Heads] = {};
    for (int k0 = 0; k0 < Dim; k0 += kTile) {
        constexpr int vecs = kTile / 4;
        for (int i = thread; i < kQsaMmaQueries * Heads * vecs; i += kQsaMmaThreads) {
            const int row = i / (Heads * vecs);
            const int head = (i / vecs) % Heads;
            const int col = (i % vecs) * 4;
            float4 v{};
            if (row0 + row < rows) {
                v = *reinterpret_cast<const float4*>(queries + (static_cast<size_t>(row0 + row) * Heads + head) * Dim + k0 + col);
            }
            *reinterpret_cast<float4*>(&query_tile[head][row][col]) = v;
        }
        for (int i = thread; i < kQsaMmaKeys * vecs; i += kQsaMmaThreads) {
            const int key = i / vecs;
            const int col = (i % vecs) * 4;
            float4 v{};
            if (key0 + key < reach) {
                v = *reinterpret_cast<const float4*>(keys + static_cast<size_t>(key0 + key) * Dim + k0 + col);
            }
            *reinterpret_cast<float4*>(&key_tile[key][col]) = v;
        }
        __syncthreads();
        #pragma unroll 4
        for (int k = 0; k < kTile; k += 8) {
            const float* b = &key_tile[warp * 8 + group][k + sub];
            const uint2 b_hi = make_uint2(tf32_rounded(b[0]), tf32_rounded(b[4]));
            const uint2 b_lo = make_uint2(tf32_rounded(b[0] - __uint_as_float(b_hi.x)),
                                          tf32_rounded(b[4] - __uint_as_float(b_hi.y)));
            #pragma unroll
            for (int h = 0; h < Heads; ++h) {
                const float* a = &query_tile[h][group][k + sub];
                const float* a8 = &query_tile[h][group + 8][k + sub];
                const uint4 a_hi = make_uint4(tf32_rounded(a[0]), tf32_rounded(a8[0]), tf32_rounded(a[4]), tf32_rounded(a8[4]));
                const uint4 a_lo = make_uint4(tf32_rounded(a[0] - __uint_as_float(a_hi.x)),
                                              tf32_rounded(a8[0] - __uint_as_float(a_hi.y)),
                                              tf32_rounded(a[4] - __uint_as_float(a_hi.z)),
                                              tf32_rounded(a8[4] - __uint_as_float(a_hi.w)));
                // Keep the FP32 significand across the two cross products; the
                // low-low product is within the subsequent selection's error band.
                mma_tf32(dot[h], a_lo, b_hi);
                mma_tf32(dot[h], a_hi, b_lo);
                mma_tf32(dot[h], a_hi, b_hi);
            }
        }
        __syncthreads();
    }
    float4 sum{};
    #pragma unroll
    for (int h = 0; h < Heads; ++h) {
        sum.x += relu ? fmaxf(dot[h].x, 0.0f) : dot[h].x;
        sum.y += relu ? fmaxf(dot[h].y, 0.0f) : dot[h].y;
        sum.z += relu ? fmaxf(dot[h].z, 0.0f) : dot[h].z;
        sum.w += relu ? fmaxf(dot[h].w, 0.0f) : dot[h].w;
    }
    const int key = key0 + warp * 8 + sub * 2;
    for (int half = 0; half < 2; ++half) {
        const int row = row0 + group + half * 8;
        if (row >= rows) continue;
        const int eligible = min((start_pos + row) / kQsaBlockTokens, blocks);
        if (eligible <= top_k || key >= eligible) continue;
        float* dst = scores + static_cast<size_t>(row) * stride + key;
        dst[0] = (half == 0 ? sum.x : sum.z) * scale;
        if (key + 1 < eligible) dst[1] = (half == 0 ? sum.y : sum.w) * scale;
    }
#endif
}

__global__ void k_qsa_max_magnitude(const float* queries, const float* keys,
                                     size_t query_count, size_t key_count, unsigned* magnitude) {
    const bool is_key = blockIdx.y != 0;
    const float* values = is_key ? keys : queries;
    const size_t count = is_key ? key_count : query_count;
    unsigned peak = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const float value = fabsf(values[i]);
        peak = max(peak, __float_as_uint(isfinite(value) ? value : CUDART_INF_F));
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) peak = max(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    __shared__ unsigned warps[8];
    if ((threadIdx.x & 31) == 0) warps[threadIdx.x >> 5] = peak;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 0; w < 8; ++w) peak = max(peak, warps[w]);
        atomicMax(magnitude + static_cast<int>(is_key), peak);
    }
}

}  // namespace
}  // namespace fusionrt::cuda_ops
