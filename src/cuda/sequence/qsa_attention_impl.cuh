#pragma once

#include <climits>
#include "qsa_attention.h"
#include "../qwen4_prefill_policy.h"
#include "../cuda_common.cuh"
#include "attention_common.cuh"
#include "attention_mma.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace fusionrt::cuda_ops::qsa_detail {

constexpr int kQsaLargeTopKMax = 512;
constexpr int kQsaSparseChunkCells = 64;
constexpr int kQsaSparseMaxGroup = 16;
constexpr int kQsaSparseMaxHeadDim = 256;

inline int qsa_round_threads(int dim) {
    const int rounded = ((dim + 31) / 32) * 32;
    return std::min(256, std::max(32, rounded));
}

// -----------------------------------------------------------------------------
// Sparse GQA over selected micro-blocks plus the query's incomplete tail block
// -----------------------------------------------------------------------------
__device__ __forceinline__ float2 qsa_softmax_update(float score, bool first, float& peak, float& mass) {
    const float next = fmaxf(peak, score);
    const float keep = first ? 0.0f : expf(peak - next);
    const float weight = expf(score - next);
    mass = mass * keep + weight;
    peak = next;
    return {keep, weight};
}

template <typename Cache>
__global__ void k_qsa_sparse_gqa(const float* __restrict__ q, const Cache* __restrict__ k_src,
                                 const Cache* __restrict__ v_src, CudaKvView cache,
                                 const int32_t* __restrict__ topk_blocks, float* __restrict__ out,
                                 int q_heads, int kv_heads, int head_dim,
                                 int top_k, int start_pos, float attn_scale, const int* __restrict__ pos_dev, int q_stride) {
    extern __shared__ float smem[];
    float* red = smem;             // [32]
    float* q_sh = red + 32;        // [head_dim]

    const int qh = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    if (qh >= q_heads) return;

    const int group = q_heads / kv_heads;
    const int kvh = qh / group;
    const int64_t row_base = (static_cast<int64_t>(m) * q_heads + qh) * head_dim;

    const int64_t query = static_cast<int64_t>(m) * q_stride + qh * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) q_sh[d] = q[query + d];
    __syncthreads();

    const int q_pos = (pos_dev ? *pos_dev : start_pos) + m;
    const int cur_block = q_pos / kQsaBlockTokens;

    constexpr int kQsaMaxElemsPerThread = 4;  // Supports head_dim up to 4 * 256 = 1024.
    float m_i = -1e30f;
    float l_i = 0.0f;
    float o_j[kQsaMaxElemsPerThread] = {};
    bool first = true;

    auto process = [&](int t) {
        const auto* keys = kv_row<false>(k_src, cache, t, kvh, kv_heads, head_dim);
        const auto* values = kv_row<true>(v_src, cache, t, kvh, kv_heads, head_dim);
        float qk_part = 0.0f;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            qk_part += q_sh[d] * kv_value<false>(keys, cache, t, kvh, head_dim, d);
        }
        const float score = block_reduce_sum(qk_part, red) * attn_scale;
        const float2 upd = qsa_softmax_update(score, first, m_i, l_i);
        #pragma unroll
        for (int elem = 0; elem < kQsaMaxElemsPerThread; ++elem) {
            const int d = tid + elem * blockDim.x;
            if (d < head_dim) {
                o_j[elem] = o_j[elem] * upd.x + upd.y * kv_value<true>(values, cache, t, kvh, head_dim, d);
            }
        }
        first = false;
        __syncthreads();
    };

    const int32_t* rows = topk_blocks + static_cast<int64_t>(m) * top_k;
    for (int i = 0; i < top_k; ++i) {
        const int b = rows[i];
        if (b < 0) continue;
        const int base = b * kQsaBlockTokens;
        #pragma unroll
        for (int j = 0; j < kQsaBlockTokens; ++j) {
            const int t = base + j;
            if (t <= q_pos) process(t);
        }
    }
    const int tail_start = cur_block * kQsaBlockTokens;
    for (int t = tail_start; t <= q_pos; ++t) process(t);

    #pragma unroll
    for (int elem = 0; elem < kQsaMaxElemsPerThread; ++elem) {
        const int d = tid + elem * blockDim.x;
        if (d < head_dim) out[row_base + d] = l_i > 0.0f ? o_j[elem] / l_i : 0.0f;
    }
}

__device__ __forceinline__ float qsa_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float qsa_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

template <typename Cache, int MAX_GROUP>
__global__ void __launch_bounds__(256)
k_qsa_sparse_gqa_grouped(const float* __restrict__ q, const Cache* __restrict__ k_src,
                         const Cache* __restrict__ v_src, CudaKvView cache,
                         const int32_t* __restrict__ topk_blocks, float* __restrict__ out,
                         float* __restrict__ part_out, float* __restrict__ part_m, float* __restrict__ part_l,
                         int q_heads, int kv_heads, int head_dim, int top_k, int start_pos,
                         float attn_scale, int n_splits, const int* __restrict__ pos_dev, int q_stride) {
    extern __shared__ float smem[];
    const int group = q_heads / kv_heads;
    float* sq = smem;                                       // [group * head_dim]
    float* sp = sq + group * head_dim;                      // [group * kQsaSparseChunkCells]
    float* sm_acc = sp + group * kQsaSparseChunkCells;      // [group]
    float* sl_acc = sm_acc + group;                         // [group]
    float* s_keep = sl_acc + group;                         // [group]
    int* s_t = reinterpret_cast<int*>(s_keep + group);      // [kQsaSparseChunkCells]

    const int split = blockIdx.x;
    const int kvh = blockIdx.y;
    const int m = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (tid < group) {
        sm_acc[tid] = -1e30f;
        sl_acc[tid] = 0.0f;
        s_keep[tid] = 1.0f;
    }
    const int q_base_head = kvh * group;
    for (int i = tid; i < group * head_dim; i += 256) {
        const int h = i / head_dim;
        const int d = i - h * head_dim;
        sq[i] = q[static_cast<int64_t>(m) * q_stride + (q_base_head + h) * head_dim + d];
    }

    float acc[MAX_GROUP] = {};
    const int q_pos = (pos_dev ? *pos_dev : start_pos) + m;
    const int cur_block = q_pos / kQsaBlockTokens;
    const int tail_start = cur_block * kQsaBlockTokens;
    const int tail_len = q_pos - tail_start + 1;
    const int block_slots = top_k * kQsaBlockTokens;
    const int total_slots = block_slots + tail_len;
    const int n_tiles = (total_slots + kQsaSparseChunkCells - 1) / kQsaSparseChunkCells;
    const int32_t* rows = topk_blocks + static_cast<int64_t>(m) * top_k;
    __syncthreads();

    for (int tile = split; tile < n_tiles; tile += n_splits) {
        const int c0 = tile * kQsaSparseChunkCells;
        const int n_here = min(kQsaSparseChunkCells, total_slots - c0);
        if (tid < kQsaSparseChunkCells) {
            int tok = -1;
            if (tid < n_here) {
                const int idx = c0 + tid;
                if (idx < block_slots) {
                    const int b = rows[idx >> 2];
                    if (b >= 0) {
                        const int cand = (b << 2) + (idx & 3);
                        if (cand <= q_pos) tok = cand;
                    }
                } else {
                    tok = tail_start + (idx - block_slots);
                }
            }
            s_t[tid] = tok;
        }
        __syncthreads();

        for (int c = warp; c < n_here; c += 8) {
            const int tok = s_t[c];
            if (tok < 0) {
                if (lane < group) sp[lane * kQsaSparseChunkCells + c] = -1e30f;
                continue;
            }
            const auto* keys = kv_row<false>(k_src, cache, tok, kvh, kv_heads, head_dim);
            float k_reg[8];
            int nr = 0;
            const bool warp_tq3 = (head_dim & 31) == 0;
            for (int d = lane; d < head_dim; d += 32, ++nr) {
                k_reg[nr] = warp_tq3 ? kv_value_warp<false>(keys, cache, tok, kvh, head_dim, d)
                                     : kv_value<false>(keys, cache, tok, kvh, head_dim, d);
            }
            for (int h = 0; h < group; ++h) {
                const float* qh = sq + h * head_dim;
                float dot = 0.0f;
                int r = 0;
                for (int d = lane; d < head_dim; d += 32, ++r) {
                    dot = fmaf(qh[d], k_reg[r], dot);
                }
                dot = qsa_warp_sum(dot);
                if (lane == 0) sp[h * kQsaSparseChunkCells + c] = dot * attn_scale;
            }
        }
        __syncthreads();

        for (int h = warp; h < group; h += 8) {
            const bool va = (lane < n_here && s_t[lane] >= 0);
            const bool vb = (lane + 32 < n_here && s_t[lane + 32] >= 0);
            const float a = va ? sp[h * kQsaSparseChunkCells + lane] : -1e30f;
            const float b = vb ? sp[h * kQsaSparseChunkCells + lane + 32] : -1e30f;
            const float mt = qsa_warp_max(fmaxf(a, b));
            const bool has_any = (mt > -1e29f);
            const float m_old = sm_acc[h];
            const float l_old = sl_acc[h];
            const float m_new = has_any ? ((l_old > 0.0f) ? fmaxf(m_old, mt) : mt) : m_old;
            const float keep = (has_any && l_old > 0.0f) ? expf(m_old - m_new) : 1.0f;
            const float ea = (has_any && va) ? expf(a - m_new) : 0.0f;
            const float eb = (has_any && vb) ? expf(b - m_new) : 0.0f;
            sp[h * kQsaSparseChunkCells + lane] = ea;
            sp[h * kQsaSparseChunkCells + lane + 32] = eb;
            const float lt = qsa_warp_sum(ea + eb);
            if (lane == 0) {
                s_keep[h] = (l_old > 0.0f) ? keep : 0.0f;
                if (has_any) {
                    sm_acc[h] = m_new;
                    sl_acc[h] = l_old * keep + lt;
                }
            }
        }
        __syncthreads();

        if (tid < head_dim) {
            for (int h = 0; h < group; ++h) acc[h] *= s_keep[h];
            const bool warp_tq3 = (head_dim & 31) == 0;
            for (int c = 0; c < n_here; ++c) {
                const int tok = s_t[c];
                if (tok < 0) continue;
                const auto* values = kv_row<true>(v_src, cache, tok, kvh, kv_heads, head_dim);
                const float v = warp_tq3 ? kv_value_warp<true>(values, cache, tok, kvh, head_dim, tid)
                                         : kv_value<true>(values, cache, tok, kvh, head_dim, tid);
                for (int h = 0; h < group; ++h) {
                    acc[h] = fmaf(sp[h * kQsaSparseChunkCells + c], v, acc[h]);
                }
            }
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        if (tid < head_dim) {
            for (int h = 0; h < group; ++h) {
                const int qh = q_base_head + h;
                const float l = sl_acc[h];
                out[(static_cast<int64_t>(m) * q_heads + qh) * head_dim + tid] = (l > 0.0f) ? (acc[h] / l) : 0.0f;
            }
        }
    } else {
        if (tid < group) {
            const int qh = q_base_head + tid;
            const int64_t slot = (static_cast<int64_t>(m) * q_heads + qh) * n_splits + split;
            part_m[slot] = sm_acc[tid];
            part_l[slot] = sl_acc[tid];
        }
        if (tid < head_dim) {
            for (int h = 0; h < group; ++h) {
                const int qh = q_base_head + h;
                const int64_t slot = (static_cast<int64_t>(m) * q_heads + qh) * n_splits + split;
                part_out[slot * head_dim + tid] = acc[h];
            }
        }
    }
}


template <typename Cache, int HD, int Bc, bool IsValue>
__device__ __forceinline__ void qsa_load_kv_half_tile(
    const Cache* __restrict__ src, CudaKvView cache, const int* __restrict__ s_t,
    half* __restrict__ dst, int kvh, int kv_heads) {
    if constexpr (std::is_same_v<Cache, KvTq3>) {
        constexpr int kBlocksPerRow = HD / 32;
        constexpr int kTotalBlocks = Bc * kBlocksPerRow;
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        for (int bi = warp; bi < kTotalBlocks; bi += 4) {
            const int c = bi / kBlocksPerRow;
            const int blk = bi % kBlocksPerRow;
            const int tok = s_t[c];
            float v = 0.0f;
            if (tok >= 0) {
                const auto* row_ptr = kv_row<IsValue>(src, cache, tok, kvh, kv_heads, HD);
                const half scale = __ldg(kv_scales<IsValue, false, true>(cache, tok, kvh, HD) + blk);
                v = kv_dequantize_tq3_warp(reinterpret_cast<const uint8_t*>(row_ptr), scale, blk * 32 + lane);
            }
            const float v_next = __shfl_down_sync(0xffffffffu, v, 1);
            if ((lane & 1) == 0) {
                *reinterpret_cast<half2*>(dst + attention_offset<HD>(c, blk * 32 + lane)) =
                    __floats2half2_rn(v, v_next);
            }
        }
        return;
    }
    constexpr int kRowThreads = HD / 8;
    constexpr int kRowsPerPass = 128 / kRowThreads;
    const int tid = threadIdx.x;
    const int col8 = (tid % kRowThreads) * 8;
    for (int c = tid / kRowThreads; c < Bc; c += kRowsPerPass) {
        const int tok = s_t[c];
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (tok >= 0) {
            const auto* row_ptr = kv_row<IsValue>(src, cache, tok, kvh, kv_heads, HD);
            if constexpr (std::is_same_v<Cache, half>) {
                val = *reinterpret_cast<const uint4*>(row_ptr + col8);
            } else if constexpr (std::is_same_v<Cache, __nv_bfloat16>) {
                const uint4 bf = *reinterpret_cast<const uint4*>(row_ptr + col8);
                const auto cvt = [](unsigned u) -> unsigned {
                    __nv_bfloat162 b2;
                    std::memcpy(&b2, &u, sizeof(u));
                    const half2 h2 = __float22half2_rn(__bfloat1622float2(b2));
                    unsigned out = 0u;
                    std::memcpy(&out, &h2, sizeof(out));
                    return out;
                };
                val = make_uint4(cvt(bf.x), cvt(bf.y), cvt(bf.z), cvt(bf.w));
            } else if constexpr (std::is_same_v<Cache, float>) {
                const float4 f0 = *reinterpret_cast<const float4*>(row_ptr + col8);
                const float4 f1 = *reinterpret_cast<const float4*>(row_ptr + col8 + 4);
                auto pack2 = [](float a, float b) -> unsigned {
                    const half2 h2 = __floats2half2_rn(a, b);
                    unsigned out = 0u;
                    std::memcpy(&out, &h2, sizeof(out));
                    return out;
                };
                val = make_uint4(pack2(f0.x, f0.y), pack2(f0.z, f0.w),
                                 pack2(f1.x, f1.y), pack2(f1.z, f1.w));
            } else if constexpr (std::is_same_v<Cache, int8_t> ||
                                 (std::is_same_v<Cache, uint8_t> && !IsValue)) {
                const half scale = __ldg(kv_scales<IsValue, false>(cache, tok, kvh, HD) + (col8 >> 5));
                const uint2 q8 = *reinterpret_cast<const uint2*>(row_ptr + col8);
                const auto pack = [scale](unsigned bytes, unsigned selector) -> unsigned {
                    // Combine two biased int8s with the FP16 exponent of 1024, then
                    // subtract 1152 to recover the signed values exactly in half2.
                    const unsigned word = __byte_perm(bytes ^ 0x80808080u, 0x64646464u, selector);
                    __half2_raw biased;
                    biased.x = static_cast<unsigned short>(word);
                    biased.y = static_cast<unsigned short>(word >> 16);
                    const half2 bias = __half2half2(__ushort_as_half(0x6480u));
                    const __half2_raw value = __hmul2(__hsub2(half2(biased), bias), __half2half2(scale));
                    return static_cast<unsigned>(value.x) | (static_cast<unsigned>(value.y) << 16);
                };
                val = make_uint4(pack(q8.x, 0x5150u), pack(q8.x, 0x5352u),
                                 pack(q8.y, 0x5150u), pack(q8.y, 0x5352u));
            } else if constexpr (kv_nvfp4_plane<Cache>) {
                const half raw_scale = __ldg(kv_scales<IsValue, true>(cache, tok, kvh, HD) + (col8 >> 5));
                const half2 sc = kv_nvfp4_unpack_scales(raw_scale);
                const half2 s2 = (col8 & 16) ? __high2half2(sc) : __low2half2(sc);
                const uint32_t raw_w = *reinterpret_cast<const uint32_t*>(
                    reinterpret_cast<const uint8_t*>(row_ptr) + (col8 >> 1));
                uint32_t out4[4];
                kv_nvfp4_unpack8_half2(raw_w, s2, out4);
                val = make_uint4(out4[0], out4[1], out4[2], out4[3]);
            } else if constexpr (kv_q4_plane<IsValue, Cache>) {
                const half scale = __ldg(kv_scales<IsValue, true>(cache, tok, kvh, HD) + (col8 >> 5));
                const int byte_off = (col8 >> 5) * 16 + (col8 & 15);
                const int shift = (col8 & 16) ? 4 : 0;
                const uint2 raw = *reinterpret_cast<const uint2*>(
                    reinterpret_cast<const uint8_t*>(row_ptr) + byte_off);
                const unsigned q0 = (raw.x >> shift) & 0x0f0f0f0fu;
                const unsigned q1 = (raw.y >> shift) & 0x0f0f0f0fu;
                const auto pack = [scale](unsigned nibs, unsigned selector) -> unsigned {
                    // Combine two 4-bit unsigned nibbles [0..15] with FP16 exponent 1024,
                    // then subtract 1032 (0x6408) to recover signed [-8..7] in half2.
                    const unsigned word = __byte_perm(nibs, 0x64646464u, selector);
                    __half2_raw biased;
                    biased.x = static_cast<unsigned short>(word);
                    biased.y = static_cast<unsigned short>(word >> 16);
                    const half2 bias = __half2half2(__ushort_as_half(0x6408u));
                    const __half2_raw value = __hmul2(__hsub2(half2(biased), bias), __half2half2(scale));
                    return static_cast<unsigned>(value.x) | (static_cast<unsigned>(value.y) << 16);
                };
                val = make_uint4(pack(q0, 0x5150u), pack(q0, 0x5352u),
                                 pack(q1, 0x5150u), pack(q1, 0x5352u));
            }
        }
        *reinterpret_cast<uint4*>(dst + attention_offset<HD>(c, col8)) = val;
    }
}



template <typename Cache, int HD>
__global__ void __launch_bounds__(128)
k_qsa_sparse_gqa_mma(const float* __restrict__ q,
                     const Cache* __restrict__ k_src, const Cache* __restrict__ v_src,
                     CudaKvView cache, const int32_t* __restrict__ topk_blocks,
                     float* __restrict__ out,
                     float* __restrict__ part_out, float* __restrict__ part_m, float* __restrict__ part_l,
                     int q_heads, int kv_heads, int top_k, int start_pos,
                     float attn_scale, int n_splits, const int* __restrict__ pos_dev, int q_stride) {
    static_assert(HD == 128 || HD == 256);
    constexpr int kRows = 16;
    constexpr int kBc = 32;
    constexpr int kSpStride = kBc + 8;  // 80 bytes = 5 * 16B: 16B aligned & bank-conflict-free for ldmatrix.
    constexpr int kNOutTiles = HD / 32; // 4 warps each compute HD / 4 cols in slices of 8.

    struct Smem {
        alignas(16) half sq[kRows * HD];
        alignas(16) half skv[kBc * HD];
        alignas(16) float sp_f[kRows * kBc];
        alignas(16) half sp_h[kRows * kSpStride];
        float sm_acc[kRows];
        float sl_acc[kRows];
        float s_keep[kRows];
        int s_t[kBc];
    };
    __shared__ Smem sm;

    const int group = q_heads / kv_heads;
    const int split = blockIdx.x;
    const int kvh = blockIdx.y;
    const int m = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < kRows) {
        sm.sm_acc[tid] = -1e30f;
        sm.sl_acc[tid] = 0.0f;
        sm.s_keep[tid] = 1.0f;
    }

    const int q_base_head = kvh * group;
    const float* q_ptr = q + static_cast<int64_t>(m) * q_stride + q_base_head * HD;
    {
        constexpr int kRowThreads = HD / 8;
        constexpr int kRowsPerPass = 128 / kRowThreads;
        const int col8 = (tid % kRowThreads) * 8;
        for (int h = tid / kRowThreads; h < kRows; h += kRowsPerPass) {
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (h < group) {
                const float4 f0 = *reinterpret_cast<const float4*>(q_ptr + h * HD + col8);
                const float4 f1 = *reinterpret_cast<const float4*>(q_ptr + h * HD + col8 + 4);
                auto pack2 = [](float a, float b) -> unsigned {
                    const half2 h2 = __floats2half2_rn(a, b);
                    unsigned u = 0u;
                    std::memcpy(&u, &h2, sizeof(u));
                    return u;
                };
                val = make_uint4(pack2(f0.x, f0.y), pack2(f0.z, f0.w),
                                 pack2(f1.x, f1.y), pack2(f1.z, f1.w));
            }
            *reinterpret_cast<uint4*>(sm.sq + attention_offset<HD>(h, col8)) = val;
        }
    }

    float4 o_acc[kNOutTiles] = {};
    const int q_pos = (pos_dev ? *pos_dev : start_pos) + m;
    const int cur_block = q_pos / kQsaBlockTokens;
    const int tail_start = cur_block * kQsaBlockTokens;
    const int tail_len = q_pos - tail_start + 1;
    const int block_slots = top_k * kQsaBlockTokens;
    const int total_slots = block_slots + tail_len;
    const int n_tiles = (total_slots + kBc - 1) / kBc;
    const int32_t* rows = topk_blocks + static_cast<int64_t>(m) * top_k;
    __syncthreads();

    const int grp_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int n0_k = warp * 8;

    for (int tile = split; tile < n_tiles; tile += n_splits) {
        const int c0 = tile * kBc;
        const int n_here = min(kBc, total_slots - c0);
        if (tid < kBc) {
            int tok = -1;
            if (tid < n_here) {
                const int idx = c0 + tid;
                if (idx < block_slots) {
                    const int b = rows[idx >> 2];
                    if (b >= 0) {
                        const int cand = (b << 2) + (idx & 3);
                        if (cand <= q_pos) tok = cand;
                    }
                } else {
                    tok = tail_start + (idx - block_slots);
                }
            }
            sm.s_t[tid] = tok;
        }
        __syncthreads();

        qsa_load_kv_half_tile<Cache, HD, kBc, false>(k_src, cache, sm.s_t, sm.skv, kvh, kv_heads);
        __syncthreads();

        float4 s_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int k0 = 0; k0 < HD; k0 += 16) {
            const uint4 a = attention_load_x4(sm.sq + attention_offset<HD>(lane & 15, k0 + ((lane >> 4) & 1) * 8));
            const uint2 b = attention_load_b<false>(sm.skv + attention_offset<HD>(n0_k + (lane & 7), k0 + ((lane >> 3) & 1) * 8));
            attention_mma(s_acc, a, b);
        }
        sm.sp_f[grp_id * kBc + n0_k + tid_in_grp * 2] = s_acc.x;
        sm.sp_f[grp_id * kBc + n0_k + tid_in_grp * 2 + 1] = s_acc.y;
        sm.sp_f[(grp_id + 8) * kBc + n0_k + tid_in_grp * 2] = s_acc.z;
        sm.sp_f[(grp_id + 8) * kBc + n0_k + tid_in_grp * 2 + 1] = s_acc.w;
        __syncthreads();

        const bool va = (lane < n_here && sm.s_t[lane] >= 0);
        const bool any_valid = __any_sync(0xffffffffu, va);
        for (int h = warp; h < group; h += 4) {
            const float a = va ? (sm.sp_f[h * kBc + lane] * attn_scale) : -1e30f;
            const float mt = attention_warp_max(a);
            const float m_old = sm.sm_acc[h];
            const float l_old = sm.sl_acc[h];
            const float m_new = any_valid ? ((l_old > 0.0f) ? fmaxf(m_old, mt) : mt) : m_old;
            const float keep = (any_valid && l_old > 0.0f) ? expf(m_old - m_new) : 1.0f;
            const float ea = (any_valid && va) ? expf(a - m_new) : 0.0f;
            sm.sp_h[h * kSpStride + lane] = __float2half(ea);
            const float lt = warp_reduce_sum(ea);
            if (lane == 0) {
                sm.s_keep[h] = (l_old > 0.0f) ? keep : 0.0f;
                if (any_valid) {
                    sm.sm_acc[h] = m_new;
                    sm.sl_acc[h] = l_old * keep + lt;
                }
            }
        }
        __syncthreads();

        if (!any_valid) continue;

        qsa_load_kv_half_tile<Cache, HD, kBc, true>(v_src, cache, sm.s_t, sm.skv, kvh, kv_heads);
        __syncthreads();

        const float keep0 = sm.s_keep[grp_id];
        const float keep1 = sm.s_keep[grp_id + 8];
        #pragma unroll
        for (int ni = 0; ni < kNOutTiles; ++ni) {
            o_acc[ni].x *= keep0;
            o_acc[ni].y *= keep0;
            o_acc[ni].z *= keep1;
            o_acc[ni].w *= keep1;
        }
        #pragma unroll
        for (int kp = 0; kp < kBc; kp += 16) {
            const uint4 a = attention_load_x4(sm.sp_h + (lane & 15) * kSpStride + kp + ((lane >> 4) & 1) * 8);
            #pragma unroll
            for (int ni = 0; ni < kNOutTiles; ++ni) {
                const int d0 = (warp + ni * 4) * 8;
                const uint2 b = attention_load_b<true>(sm.skv + attention_offset<HD>(kp + (lane & 15), d0));
                attention_mma(o_acc[ni], a, b);
            }
        }
        __syncthreads();
    }

    const int r0 = grp_id, r1 = grp_id + 8;
    if (n_splits == 1) {
        const float inv0 = (r0 < group && sm.sl_acc[r0] > 0.0f) ? (1.0f / sm.sl_acc[r0]) : 0.0f;
        const float inv1 = (r1 < group && sm.sl_acc[r1] > 0.0f) ? (1.0f / sm.sl_acc[r1]) : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < kNOutTiles; ++ni) {
            const int col = (warp + ni * 4) * 8 + tid_in_grp * 2;
            if (r0 < group) {
                *reinterpret_cast<float2*>(
                    out + (static_cast<int64_t>(m) * q_heads + q_base_head + r0) * HD + col) =
                    make_float2(o_acc[ni].x * inv0, o_acc[ni].y * inv0);
            }
            if (r1 < group) {
                *reinterpret_cast<float2*>(
                    out + (static_cast<int64_t>(m) * q_heads + q_base_head + r1) * HD + col) =
                    make_float2(o_acc[ni].z * inv1, o_acc[ni].w * inv1);
            }
        }
    } else {
        if (tid < group) {
            const int qh = q_base_head + tid;
            const int64_t slot = (static_cast<int64_t>(m) * q_heads + qh) * n_splits + split;
            part_m[slot] = sm.sm_acc[tid];
            part_l[slot] = sm.sl_acc[tid];
        }
        #pragma unroll
        for (int ni = 0; ni < kNOutTiles; ++ni) {
            const int col = (warp + ni * 4) * 8 + tid_in_grp * 2;
            if (r0 < group) {
                const int64_t slot0 = (static_cast<int64_t>(m) * q_heads + q_base_head + r0) * n_splits + split;
                *reinterpret_cast<float2*>(part_out + slot0 * HD + col) =
                    make_float2(o_acc[ni].x, o_acc[ni].y);
            }
            if (r1 < group) {
                const int64_t slot1 = (static_cast<int64_t>(m) * q_heads + q_base_head + r1) * n_splits + split;
                *reinterpret_cast<float2*>(part_out + slot1 * HD + col) =
                    make_float2(o_acc[ni].z, o_acc[ni].w);
            }
        }
    }
}


template <typename Cache>
__global__ void __launch_bounds__(128)
k_qsa_dequant_kv_to_f16(CudaKvView cache, half* __restrict__ k_out, half* __restrict__ v_out,
                        int num_tokens, int kv_heads, int head_dim) {
    const int blocks_per_row = head_dim >> 5;
    const int total_rows = num_tokens * kv_heads;
    const int total_blocks = total_rows * blocks_per_row;
    const int warp_global = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp_global >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const int row = warp_global / blocks_per_row;
    const int blk = warp_global % blocks_per_row;
    const int tok = row / kv_heads;
    const int kvh = row % kv_heads;
    const int d = blk * 32 + lane;
    const auto* kr = kv_row<false>(static_cast<const Cache*>(nullptr), cache, tok, kvh, kv_heads, head_dim);
    const auto* vr = kv_row<true>(static_cast<const Cache*>(nullptr), cache, tok, kvh, kv_heads, head_dim);
    const float kv = kv_value_warp<false>(kr, cache, tok, kvh, head_dim, d);
    const float vv = kv_value_warp<true>(vr, cache, tok, kvh, head_dim, d);
    const float kv_next = __shfl_down_sync(0xffffffffu, kv, 1);
    const float vv_next = __shfl_down_sync(0xffffffffu, vv, 1);
    if ((lane & 1) == 0) {
        const int64_t out_off = static_cast<int64_t>(row) * head_dim + d;
        *reinterpret_cast<half2*>(k_out + out_off) = __floats2half2_rn(kv, kv_next);
        *reinterpret_cast<half2*>(v_out + out_off) = __floats2half2_rn(vv, vv_next);
    }
}


template <typename Cache>
inline void launch_qsa_dequant_typed(CudaKvView kv_view, half* ko, half* vo,
                                     int num_tokens, int kv_heads, int head_dim,
                                     int grid, cudaStream_t stream) {
    k_qsa_dequant_kv_to_f16<Cache><<<grid, 128, 0, stream>>>(kv_view, ko, vo, num_tokens, kv_heads, head_dim);
}

template <typename Cache>
inline void launch_qsa_mma_typed(const float* q, const void* k_contig, const void* v_contig, bool contig_f16,
                                 CudaKvView kv_view, const int32_t* topk_blocks, float* out,
                                 float* part_out, float* part_m, float* part_l,
                                 int q_heads, int kv_heads, int head_dim, int top_k, int start_pos,
                                 float attn_scale, int splits, const int* pos_dev, int q_stride,
                                 dim3 grid, cudaStream_t stream) {
    const Cache* kc = contig_f16 ? reinterpret_cast<const Cache*>(k_contig) : nullptr;
    const Cache* vc = contig_f16 ? reinterpret_cast<const Cache*>(v_contig) : nullptr;
    if (head_dim == 128) {
        k_qsa_sparse_gqa_mma<Cache, 128><<<grid, 128, 0, stream>>>(
            q, kc, vc, kv_view, topk_blocks, out, part_out, part_m, part_l,
            q_heads, kv_heads, top_k, start_pos, attn_scale, splits, pos_dev, q_stride);
    } else {
        k_qsa_sparse_gqa_mma<Cache, 256><<<grid, 128, 0, stream>>>(
            q, kc, vc, kv_view, topk_blocks, out, part_out, part_m, part_l,
            q_heads, kv_heads, top_k, start_pos, attn_scale, splits, pos_dev, q_stride);
    }
}

template <typename Cache>
inline void launch_qsa_grouped_typed(const float* q, const void* k_contig, const void* v_contig,
                                     CudaKvView kv_view, const int32_t* topk_blocks, float* out,
                                     float* part_out, float* part_m, float* part_l,
                                     int q_heads, int kv_heads, int head_dim, int group, int top_k, int start_pos,
                                     float attn_scale, int splits, const int* pos_dev, int q_stride,
                                     dim3 grid, size_t smem_bytes, cudaStream_t stream) {
    const Cache* kc = kv_view.pages ? nullptr : reinterpret_cast<const Cache*>(k_contig);
    const Cache* vc = kv_view.pages ? nullptr : reinterpret_cast<const Cache*>(v_contig);
    auto run = [&]<int MAX_G>() {
        k_qsa_sparse_gqa_grouped<Cache, MAX_G><<<grid, 256, smem_bytes, stream>>>(
            q, kc, vc, kv_view, topk_blocks, out, part_out, part_m, part_l,
            q_heads, kv_heads, head_dim, top_k, start_pos, attn_scale, splits, pos_dev, q_stride);
    };
    if (group <= 1) run.template operator()<1>();
    else if (group <= 2) run.template operator()<2>();
    else if (group <= 4) run.template operator()<4>();
    else if (group <= 8) run.template operator()<8>();
    else run.template operator()<kQsaSparseMaxGroup>();
}

template <typename Cache>
inline void launch_qsa_scalar_typed(const float* q, const void* k_contig, const void* v_contig,
                                    CudaKvView kv_view, const int32_t* topk_blocks, float* out,
                                    int q_heads, int kv_heads, int head_dim, int top_k, int start_pos,
                                    float attn_scale, const int* pos_dev, int q_stride,
                                    dim3 grid, int threads, size_t smem_bytes, cudaStream_t stream) {
    const Cache* kc = kv_view.pages ? nullptr : reinterpret_cast<const Cache*>(k_contig);
    const Cache* vc = kv_view.pages ? nullptr : reinterpret_cast<const Cache*>(v_contig);
    k_qsa_sparse_gqa<Cache><<<grid, threads, smem_bytes, stream>>>(
        q, kc, vc, kv_view, topk_blocks, out, q_heads, kv_heads, head_dim, top_k, start_pos, attn_scale, pos_dev, q_stride);
}

#define FUSIONRT_DECLARE_QSA_BUCKET(NAME) \
    void qsa_dequant_kv_to_f16_##NAME(CudaKvView kv_view, half* ko, half* vo, \
                                      int num_tokens, int kv_heads, int head_dim, int grid, cudaStream_t stream); \
    void qsa_sparse_gqa_mma_##NAME(DType dtype, const float* q, CudaKvView kv_view, \
                                   const int32_t* topk_blocks, float* out, \
                                   float* part_out, float* part_m, float* part_l, \
                                   int q_heads, int kv_heads, int head_dim, int top_k, int start_pos, \
                                   float attn_scale, int splits, const int* pos_dev, int q_stride, \
                                   dim3 grid, cudaStream_t stream); \
    void qsa_sparse_gqa_grouped_##NAME(DType dtype, const float* q, CudaKvView kv_view, \
                                       const int32_t* topk_blocks, float* out, \
                                       float* part_out, float* part_m, float* part_l, \
                                       int q_heads, int kv_heads, int head_dim, int group, int top_k, int start_pos, \
                                       float attn_scale, int splits, const int* pos_dev, int q_stride, \
                                       dim3 grid, size_t smem_bytes, cudaStream_t stream); \
    void qsa_sparse_gqa_scalar_##NAME(DType dtype, const float* q, CudaKvView kv_view, \
                                      const int32_t* topk_blocks, float* out, \
                                      int q_heads, int kv_heads, int head_dim, int top_k, int start_pos, \
                                      float attn_scale, const int* pos_dev, int q_stride, \
                                      dim3 grid, int threads, size_t smem_bytes, cudaStream_t stream);

FUSIONRT_DECLARE_QSA_BUCKET(quant8)
FUSIONRT_DECLARE_QSA_BUCKET(quant4)
FUSIONRT_DECLARE_QSA_BUCKET(tq3)

#undef FUSIONRT_DECLARE_QSA_BUCKET

}  // namespace fusionrt::cuda_ops::qsa_detail
