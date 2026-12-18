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
    // magnitude[0]: global max |q| (checked for non-finite inputs).
    // magnitude[1]: max Euclidean L2 norm across key rows (padded to next 128-dim block).
    const bool is_key = blockIdx.y != 0;
    unsigned peak = 0;
    if (!is_key) {
        for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < query_count; i += gridDim.x * blockDim.x) {
            const float value = fabsf(queries[i]);
            peak = max(peak, __float_as_uint(isfinite(value) ? value : CUDART_INF_F));
        }
    } else {
        constexpr int kDim = 128;
        const size_t num_keys = key_count / kDim;
        const int lane = threadIdx.x & 31;
        const int warp_in_block = threadIdx.x >> 5;
        const int warps_per_block = blockDim.x >> 5;
        const size_t total_warps = static_cast<size_t>(gridDim.x) * warps_per_block;
        const size_t start_warp = static_cast<size_t>(blockIdx.x) * warps_per_block + warp_in_block;
        for (size_t b = start_warp; b < num_keys; b += total_warps) {
            const float4 v = *reinterpret_cast<const float4*>(keys + b * kDim + lane * 4);
            const float check = v.x + v.y + v.z + v.w;
            float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
            const bool bad = __any_sync(0xffffffffu, !isfinite(check) || !isfinite(sq));
            const float norm = bad ? CUDART_INF_F : (sqrtf(sq) * (1.0f + 0x1p-20f));
            peak = max(peak, __float_as_uint(norm));
        }
        // Scalar tail if key_count is not a multiple of 128.
        for (size_t i = num_keys * kDim + blockIdx.x * blockDim.x + threadIdx.x;
             i < key_count; i += gridDim.x * blockDim.x) {
            const float v = fabsf(keys[i]) * static_cast<float>(kDim);
            peak = max(peak, __float_as_uint(isfinite(v) ? v : CUDART_INF_F));
        }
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

// Fast BF16 Tensor Core indexer scorer for long-context prefill (4 heads, dim 128).
// Each CTA holds 32 queries (8 warps x 4 queries x 4 heads) permanently as BF16 A-fragments
// in registers and streams 64-block key stages through double-buffered SMEM.
// Adapted from NInfer (Apache-2.0) / Basalt (MIT) indexer_score_tile design.
constexpr int kQsaBfQt = 32;
constexpr int kQsaBfNb = 64;
constexpr int kQsaBfDim = 128;
constexpr int kQsaBfHeads = 4;
constexpr int kQsaBfKs = kQsaBfDim + 8;  // 136 BF16 stride avoids SMEM bank conflicts
constexpr int kQsaBfSmemBytes = 2 * kQsaBfNb * kQsaBfKs * static_cast<int>(sizeof(uint16_t));

__device__ __forceinline__ uint32_t qsa_cvt_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
#else
    (void)lo; (void)hi;
    return 0u;
#endif
}

__device__ __forceinline__ void qsa_mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)c; (void)a; (void)b0; (void)b1;
#endif
}

__global__ void __launch_bounds__(256, 2)
k_qsa_score_bf16(const float* __restrict__ queries, const float* __restrict__ keys,
                 float* __restrict__ scores, int rows, int stride, int start_pos,
                 int blocks, int top_k, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint16_t ksm[2 * kQsaBfNb * kQsaBfKs];
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int gid = lane >> 2;
    const int lid = lane & 3;

    const int q0 = static_cast<int>(blockIdx.y) * kQsaBfQt;
    const int q_last = min(q0 + kQsaBfQt, rows) - 1;
    if (q_last < q0) return;
    const int hi = min((start_pos + q_last) / kQsaBlockTokens, blocks);
    const int first = static_cast<int>(blockIdx.x) * kQsaBfNb;
    const int step = static_cast<int>(gridDim.x) * kQsaBfNb;
    if (hi <= top_k || first >= hi) return;

    // Load A fragments once per CTA: rows r = warp*16 + gid (+ 8) -> (query = q0 + r/4, head = r%4).
    uint32_t qa[kQsaBfDim / 16][4];
    int qrow[2];
    int qelig[2];
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = warp * 16 + gid + half * 8;
        const int qr = q0 + (r >> 2);
        qrow[half] = qr;
        qelig[half] = qr < rows ? min((start_pos + qr) / kQsaBlockTokens, blocks) : 0;
        const float* qp = queries + (static_cast<size_t>(qr < rows ? qr : 0) * kQsaBfHeads + (r & 3)) * kQsaBfDim;
        #pragma unroll
        for (int k = 0; k < kQsaBfDim / 16; ++k) {
            #pragma unroll
            for (int col = 0; col < 2; ++col) {
                float2 v = make_float2(0.0f, 0.0f);
                if (qr < rows) {
                    v = *reinterpret_cast<const float2*>(qp + k * 16 + lid * 2 + col * 8);
                }
                qa[k][half + 2 * col] = qsa_cvt_bf16x2(v.x, v.y);
            }
        }
    }

    constexpr int kPf = (kQsaBfNb * kQsaBfDim / 4) / 256;  // 8 float4 per thread per stage
    float4 pf[kPf];
    auto load_stage = [&](int b0) {
        #pragma unroll
        for (int i = 0; i < kPf; ++i) {
            const int e = i * 256 + t;
            const int row = e / (kQsaBfDim / 4);
            const int col = (e % (kQsaBfDim / 4)) * 4;
            pf[i] = (b0 + row < hi)
                ? __ldg(reinterpret_cast<const float4*>(keys + static_cast<size_t>(b0 + row) * kQsaBfDim + col))
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    auto store_stage = [&](int buf) {
        uint16_t* dst = ksm + buf * kQsaBfNb * kQsaBfKs;
        #pragma unroll
        for (int i = 0; i < kPf; ++i) {
            const int e = i * 256 + t;
            const int row = e / (kQsaBfDim / 4);
            const int col = (e % (kQsaBfDim / 4)) * 4;
            *reinterpret_cast<uint2*>(dst + row * kQsaBfKs + col) =
                make_uint2(qsa_cvt_bf16x2(pf[i].x, pf[i].y), qsa_cvt_bf16x2(pf[i].z, pf[i].w));
        }
    };

    load_stage(first);
    store_stage(0);
    __syncthreads();
    int buf = 0;
    for (int b0 = first; b0 < hi; b0 += step) {
        const bool more = (b0 + step < hi);
        if (more) load_stage(b0 + step);
        const uint16_t* kbuf = ksm + buf * kQsaBfNb * kQsaBfKs;
        float acc[kQsaBfNb / 8][4];
        #pragma unroll
        for (int n = 0; n < kQsaBfNb / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
        #pragma unroll
        for (int k = 0; k < kQsaBfDim / 16; ++k) {
            #pragma unroll
            for (int n = 0; n < kQsaBfNb / 8; ++n) {
                const uint16_t* kr = kbuf + (n * 8 + gid) * kQsaBfKs + k * 16 + lid * 2;
                qsa_mma_bf16(acc[n], qa[k],
                             *reinterpret_cast<const uint32_t*>(kr),
                             *reinterpret_cast<const uint32_t*>(kr + 8));
            }
        }
        #pragma unroll
        for (int n = 0; n < kQsaBfNb / 8; ++n) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v = fmaxf(acc[n][j], 0.0f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                const int half = j >> 1;
                const int b = b0 + n * 8 + lid * 2 + (j & 1);
                if ((gid & 3) == 0 && qrow[half] < rows && qelig[half] > top_k && b < qelig[half]) {
                    scores[static_cast<size_t>(qrow[half]) * stride + b] = v * scale;
                }
            }
        }
        if (more) store_stage(1 - buf);
        __syncthreads();
        buf = 1 - buf;
    }
#endif
}

}  // namespace
}  // namespace fusionrt::cuda_ops
