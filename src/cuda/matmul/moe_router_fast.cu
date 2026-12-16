// Vectorized BF16/FP32 MoE router GEMV + warp-register Top-K selection.
// Adapted from Basalt (MIT License, Copyright (c) 2026 Jesús Gulfo, src/kernels/cuda/router.cu).

#include "moe_router_fast.cuh"
#include "fusionrt/cuda_pdl.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace fusionrt::cuda_ops {
namespace {

constexpr int kMaxTok = 8;
constexpr int kLogitThreads = 256;
constexpr int kMaxVec = 8;  // up to hidden = 4 * 8 * 256 = 8192

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float4 load_w4(const float* __restrict__ p, int i) {
    return reinterpret_cast<const float4*>(p)[i];
}

__device__ __forceinline__ float4 load_w4(const uint16_t* __restrict__ p, int i) {
    const uint2 u = reinterpret_cast<const uint2*>(p)[i];
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                       __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
}

template <typename W, int NV>
__global__ void __launch_bounds__(kLogitThreads)
k_router_logits_fast(const float* __restrict__ x, const W* __restrict__ gate,
                     int n_embd, int n_expert, int n_tokens, float* __restrict__ logits) {
    __shared__ float red[kMaxTok * (kLogitThreads / 32)];
    const int row = blockIdx.x;
    const int t0 = blockIdx.y * kMaxTok;
    const int nt = min(kMaxTok, n_tokens - t0);
    const int n4 = n_embd >> 2;
    const W* gate_row = gate + static_cast<size_t>(row) * n_embd;

    float4 w[NV];
#pragma unroll
    for (int c = 0; c < NV; ++c) {
        const int i = threadIdx.x + c * kLogitThreads;
        if (i < n4) w[c] = load_w4(gate_row, i);
    }

    pdl_wait();
    pdl_launch_dependents();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const float* x_base = x + static_cast<size_t>(t0) * n_embd;

#pragma unroll
    for (int t = 0; t < kMaxTok; ++t) {
        if (t >= nt) break;
        const float4* xv = reinterpret_cast<const float4*>(x_base + static_cast<size_t>(t) * n_embd);
        float acc = 0.0f;
#pragma unroll
        for (int c = 0; c < NV; ++c) {
            const int i = threadIdx.x + c * kLogitThreads;
            if (i < n4) {
                const float4 v = xv[i];
                acc = fmaf(w[c].x, v.x, acc);
                acc = fmaf(w[c].y, v.y, acc);
                acc = fmaf(w[c].z, v.z, acc);
                acc = fmaf(w[c].w, v.w, acc);
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) red[t * (kLogitThreads / 32) + warp] = acc;
    }
    __syncthreads();

    if (threadIdx.x < nt) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < kLogitThreads / 32; ++i) s += red[threadIdx.x * (kLogitThreads / 32) + i];
        logits[static_cast<size_t>(t0 + threadIdx.x) * n_expert + row] = s;
    }
}

// Warp-register Top-K router for NE in {128, 256}: 4 warps = 4 tokens per CTA, 0 shared memory.
template <int NE, bool WarpReduce = false>
__global__ void __launch_bounds__(128)
k_router_topk_warp(const float* __restrict__ logits, const float* __restrict__ bias,
                   const float* __restrict__ down_scale, int n_tokens, int k,
                   bool norm_topk, bool sigmoid_router, float scale,
                   int32_t* __restrict__ ids, float* __restrict__ weights) {
    constexpr int EP = NE / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int t = blockIdx.x * 4 + warp;

    float bias_reg[EP];
#pragma unroll
    for (int j = 0; j < EP; ++j) bias_reg[j] = bias ? bias[lane + 32 * j] : 0.0f;

    pdl_wait();
    pdl_launch_dependents();

    if (t >= n_tokens) return;
    const float* tl = logits + static_cast<size_t>(t) * NE;

    float s[EP];
    if (sigmoid_router) {
#pragma unroll
        for (int j = 0; j < EP; ++j) {
            s[j] = 1.0f / (1.0f + expf(-tl[lane + 32 * j]));
        }
    } else {
        float lmax = -INFINITY;
#pragma unroll
        for (int j = 0; j < EP; ++j) {
            const float v = tl[lane + 32 * j];
            s[j] = v;
            lmax = fmaxf(lmax, v);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
        float lsum = 0.0f;
#pragma unroll
        for (int j = 0; j < EP; ++j) {
            s[j] = expf(s[j] - lmax);
            lsum += s[j];
        }
        lsum = warp_sum(lsum);
        const float inv_sum = 1.0f / lsum;
#pragma unroll
        for (int j = 0; j < EP; ++j) s[j] *= inv_sum;
    }

    float b[EP];
#pragma unroll
    for (int j = 0; j < EP; ++j) {
        b[j] = bias ? (s[j] + bias_reg[j]) : s[j];
        if (isnan(b[j])) {
            b[j] = -INFINITY;
            s[j] = 0.0f;
        }
    }

    int sel_id = 0;
    float sel_s = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (WarpReduce) {
        // Preserve exactly the float ordering after the original NaN handling.
        // Both zeros compare equal. The key for -inf is 0x007fffff, so zero
        // can safely represent a lane entry already selected.
        unsigned key[EP];
#pragma unroll
        for (int j = 0; j < EP; ++j) {
            const unsigned raw = b[j] == 0.f ? 0u : __float_as_uint(b[j]);
            key[j] = raw & 0x80000000u ? ~raw : raw ^ 0x80000000u;
        }
        for (int r = 0; r < k; ++r) {
            unsigned best = 0;
#pragma unroll
            for (int j = 0; j < EP; ++j) best = max(best, key[j]);
            const unsigned winner = __reduce_max_sync(0xffffffffu, best);
            int local = NE;
#pragma unroll
            for (int j = 0; j < EP; ++j)
                local = min(local, key[j] == winner ? lane + 32 * j : NE);
            const int id = __reduce_min_sync(0xffffffffu, local);
            float value = 0.f;
#pragma unroll
            for (int j = 0; j < EP; ++j) {
                if (id == lane + 32 * j) {
                    key[j] = 0;
                    value = s[j];
                }
            }
            const float score = __shfl_sync(0xffffffffu, value, id & 31);
            if (lane == r) {
                sel_id = id;
                sel_s = score;
            }
        }
    } else
#endif
    {
        unsigned used = 0u;
        for (int r = 0; r < k; ++r) {
            float bv = -INFINITY, bs = 0.0f;
            int bi = NE;
#pragma unroll
            for (int j = 0; j < EP; ++j) {
                if (used & (1u << j)) continue;
                const int idx = lane + 32 * j;
                if (b[j] > bv || (b[j] == bv && idx < bi)) {
                    bv = b[j];
                    bi = idx;
                    bs = s[j];
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                const float os = __shfl_xor_sync(0xffffffffu, bs, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                    bs = os;
                }
            }
            if (lane == r) {
                sel_id = bi;
                sel_s = bs;
            }
            if ((bi & 31) == lane) used |= (1u << (bi >> 5));
        }
    }

    float wsum = 0.0f;
    if (norm_topk) {
        for (int r = 0; r < k; ++r) wsum += __shfl_sync(0xffffffffu, sel_s, r);
        wsum = fmaxf(wsum, 0x1p-14f);
    }

    if (lane < k) {
        float w = norm_topk ? (sel_s / wsum) : sel_s;
        if (scale != 1.0f) w *= scale;
        if (down_scale) w *= down_scale[sel_id];
        ids[static_cast<size_t>(t) * k + lane] = sel_id;
        weights[static_cast<size_t>(t) * k + lane] = w;
    }
}

}  // namespace

bool try_grouped_moe_router_f32(
    const float* x, const void* router_w, DType router_dtype,
    float* logits, int32_t* topk_idx, float* topk_weight,
    int rows, int num_experts, int hidden, int top_k,
    bool norm_topk, const float* selection_bias, bool sigmoid_router,
    float scale, const float* down_scale, cudaStream_t stream)
{
    if (rows < 1 || (rows > kMaxTok && rows % kMaxTok) || top_k < 1 || top_k > 32) return false;
    if (num_experts != 128 && num_experts != 256) return false;
    if (hidden <= 0 || (hidden & 3) != 0 || hidden > 4 * kMaxVec * kLogitThreads) return false;
    if (router_dtype != DType::BF16 && router_dtype != DType::F32) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0) return false;
    if (router_dtype == DType::BF16 && (reinterpret_cast<uintptr_t>(router_w) & 7u) != 0) return false;
    if (router_dtype == DType::F32 && (reinterpret_cast<uintptr_t>(router_w) & 15u) != 0) return false;

    PdlScope pdl(true, /*first_plain=*/true);
    const dim3 lg_grid(static_cast<unsigned>(num_experts), static_cast<unsigned>((rows + kMaxTok - 1) / kMaxTok));
    auto launch_logits = [&]<typename W>(const W* w_ptr) {
        if (hidden <= 4 * 2 * kLogitThreads) {
            launch_pdl(k_router_logits_fast<W, 2>, lg_grid, dim3(kLogitThreads), 0, stream,
                       x, w_ptr, hidden, num_experts, rows, logits);
        } else {
            launch_pdl(k_router_logits_fast<W, kMaxVec>, lg_grid, dim3(kLogitThreads), 0, stream,
                       x, w_ptr, hidden, num_experts, rows, logits);
        }
    };
    if (router_dtype == DType::BF16) launch_logits(static_cast<const uint16_t*>(router_w));
    else launch_logits(static_cast<const float*>(router_w));

    const unsigned tk_blocks = static_cast<unsigned>((rows + 3) / 4);
    if (rows <= kMaxTok && num_experts == 256) {
        launch_pdl(k_router_topk_warp<256, true>, dim3(tk_blocks), dim3(128), 0, stream,
                   logits, selection_bias, down_scale, rows, top_k, norm_topk, sigmoid_router, scale,
                   topk_idx, topk_weight);
    } else if (num_experts == 256) {
        launch_pdl(k_router_topk_warp<256>, dim3(tk_blocks), dim3(128), 0, stream,
                   logits, selection_bias, down_scale, rows, top_k, norm_topk, sigmoid_router, scale,
                   topk_idx, topk_weight);
    } else {
        launch_pdl(k_router_topk_warp<128>, dim3(tk_blocks), dim3(128), 0, stream,
                   logits, selection_bias, down_scale, rows, top_k, norm_topk, sigmoid_router, scale,
                   topk_idx, topk_weight);
    }
    return true;
}

bool try_fast_moe_router_f32(
    const float* x, const void* router_w, DType router_dtype,
    float* logits, int32_t* topk_idx, float* topk_weight,
    int rows, int num_experts, int hidden, int top_k,
    bool norm_topk, const float* selection_bias, bool sigmoid_router,
    float scale, const float* down_scale, cudaStream_t stream)
{
    return rows <= kMaxTok && try_grouped_moe_router_f32(x, router_w, router_dtype, logits, topk_idx, topk_weight,
        rows, num_experts, hidden, top_k, norm_topk, selection_bias, sigmoid_router, scale, down_scale, stream);
}

}  // namespace fusionrt::cuda_ops
