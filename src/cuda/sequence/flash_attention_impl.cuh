#pragma once

#include "flash_attention.h"
#include "fusionrt/cost_model.h"
#include "attention_mma.cuh"
#include "flash_attention_decode.cuh"

#include "../context_id.h"

#include <algorithm>
#include <stdexcept>
#include <type_traits>

namespace fusionrt::cuda_ops::flash_detail {

__device__ __forceinline__ float2 scalar_softmax_update(float score, bool first, float& peak, float& mass) {
    const float next = fmaxf(peak, score);
    const float keep = first ? 0.0f : expf(peak - next);
    const float weight = expf(score - next);
    mass = mass * keep + weight;
    peak = next;
    return {keep, weight};
}

inline bool gqa_long_paged_f16(int group, int head_dim, int visible, int max_splits, DType dtype, CudaKvView cache) {
    return dtype == DType::F16 && cache.pages && head_dim == 128 && group == 4 &&
           visible >= 4096 && max_splits > 1;
}

template <typename Cache, bool Batched>
__global__ void k_gqa_splitk_part1(
    const float* __restrict__ q,
    const Cache* __restrict__ k_cache,
    const Cache* __restrict__ v_cache,
    float* __restrict__ partial_out,
    float* __restrict__ partial_ml,
    int num_q_heads, int num_kv_heads, int head_dim,
    const int* __restrict__ kv_len_dev, int kv_len_host,
    float scale, int num_splits, CudaKvView cache, int sliding_window, CudaPagedDecodeBatch batch)
{
    extern __shared__ float smem[];
    float* red_buf = smem;       // [32]
    float* q_sh = red_buf + 32;  // [head_dim]

    const bool shared_verify = Batched && !batch.rows && batch.count > 1;
    const int row_idx = Batched ? (shared_verify ? (blockIdx.x % batch.count) : blockIdx.z) : 0;
    const int qh = shared_verify ? (blockIdx.x / batch.count) : blockIdx.x;
    int split_id = blockIdx.y;
    int tid = threadIdx.x;
    int split_count = num_splits;
    int kv_len;
    if constexpr (Batched) {
        if (batch.rows) {
            const auto row = batch.rows[row_idx];
            if (split_id >= row.splits) return;
            split_count = row.splits;
            kv_len = row.length;
            cache.pages = row.pages;
        } else {
            kv_len = kv_len_dev ? kv_len_dev[row_idx] : (kv_len_host - (batch.count - 1 - row_idx));
        }
        q += static_cast<int64_t>(row_idx) * batch.q_stride;
    } else kv_len = kv_len_dev ? *kv_len_dev : kv_len_host;
    if (qh >= num_q_heads) return;
    const int64_t row = static_cast<int64_t>(row_idx) * num_q_heads + qh;

    int group_size = num_q_heads / num_kv_heads;
    int kvh = qh / group_size;

    if (tid < head_dim) {
        q_sh[tid] = q[qh * head_dim + tid] * scale;
    }
    __syncthreads();

    const int first_key = attention_first_key(kv_len, sliding_window);
    const int visible = kv_len - first_key;
    const int t_start = first_key + static_cast<int>(static_cast<int64_t>(visible) * split_id / split_count);
    const int t_end = first_key + static_cast<int>(static_cast<int64_t>(visible) * (split_id + 1) / split_count);

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o_j = 0.0f;

    for (int t = t_start; t < t_end; ++t) {
        const auto* keys = kv_row<false>(k_cache, cache, t, kvh, num_kv_heads, head_dim);
        const auto* values = kv_row<true>(v_cache, cache, t, kvh, num_kv_heads, head_dim);
        const float qk_part = tid < head_dim
            ? q_sh[tid] * kv_value<false>(keys, cache, t, kvh, head_dim, tid) : 0.0f;
        float score = block_reduce_sum(qk_part, red_buf);

        const float2 update = scalar_softmax_update(score, t == t_start, m_i, l_i);
        if (tid < head_dim) {
            o_j = o_j * update.x + update.y * kv_value<true>(values, cache, t, kvh, head_dim, tid);
        }
        __syncthreads();
    }

    if (!partial_ml) {
        if (tid < head_dim) {
            partial_out[qh * head_dim + tid] = (l_i > 0.0f) ? (o_j / l_i) : 0.0f;
        }
        return;
    }

    if (tid == 0) {
        int64_t ml_off = (row * num_splits + split_id) * 2;
        partial_ml[ml_off + 0] = m_i;
        partial_ml[ml_off + 1] = l_i;
    }
    if (tid < head_dim) {
        int64_t o_off = (row * num_splits + split_id) * head_dim + tid;
        partial_out[o_off] = o_j;
    }
}


template <typename Cache, bool ImageMask = false>
__global__ void k_gqa_prefill_causal(
    const float* __restrict__ q, int q_stride,
    const Cache* __restrict__ k_cache,
    const Cache* __restrict__ v_cache,
    float* __restrict__ out,
    int M, int num_q_heads, int num_kv_heads, int head_dim,
    int start_pos, float scale, CudaKvView cache, int sliding_window, bool causal, const int* image_bounds,
    const float* attn_sinks = nullptr)
{
    extern __shared__ float smem[];
    float* red_buf = smem;
    float* q_sh = red_buf + 32;

    int qh = blockIdx.x;
    int m = blockIdx.y;
    int tid = threadIdx.x;
    if (qh >= num_q_heads || m >= M) return;

    int group_size = num_q_heads / num_kv_heads;
    int kvh = qh / group_size;
    int q_off = m * q_stride + qh * head_dim;
    int out_off = (m * num_q_heads + qh) * head_dim;

    if (tid < head_dim) {
        q_sh[tid] = q[q_off + tid] * scale;
    }
    __syncthreads();

    int kv_end = start_pos + (causal ? m + 1 : M);
    int first_key = attention_first_key(kv_end, sliding_window);
    if constexpr (ImageMask) {
        if (image_bounds[2 * m] >= 0) {
            kv_end = image_bounds[2 * m + 1];
            first_key = min(first_key, image_bounds[2 * m]);
        }
    }
    float m_i = -1e30f;
    float l_i = 0.0f;
    float o_j = 0.0f;

    for (int t = first_key; t < kv_end; ++t) {
        const auto* keys = kv_row<false>(k_cache, cache, t, kvh, num_kv_heads, head_dim);
        const auto* values = kv_row<true>(v_cache, cache, t, kvh, num_kv_heads, head_dim);
        const float qk_part = tid < head_dim
            ? q_sh[tid] * kv_value<false>(keys, cache, t, kvh, head_dim, tid) : 0.0f;
        float score = block_reduce_sum(qk_part, red_buf);

        const float2 update = scalar_softmax_update(score, t == first_key, m_i, l_i);
        if (tid < head_dim) {
            o_j = o_j * update.x + update.y * kv_value<true>(values, cache, t, kvh, head_dim, tid);
        }
        __syncthreads();
    }

    if (attn_sinks) {
        const float s = attn_sinks[qh];
        const float m_new = fmaxf(m_i, s);
        const float alpha = expf(m_i - m_new);
        o_j *= alpha;
        l_i = l_i * alpha + expf(s - m_new);
    }

    if (tid < head_dim) {
        out[out_off + tid] = (l_i > 0.0f) ? (o_j / l_i) : 0.0f;
    }
}

// The precise/legacy path keeps FP32 Q and the original warp reduction.
template <int HD, typename Cache = float, int Warps = 8, bool FirstPage = false,
          bool Windowed = false, bool Causal = true, bool ImageMask = false, bool AsyncHalf = false>
__global__ void k_gqa_prefill_tiled(
    const float* __restrict__ q, int q_stride,
    const Cache* __restrict__ k_cache, const Cache* __restrict__ v_cache,
    float* __restrict__ out, int M, int num_q_heads, int num_kv_heads,
    int start_pos, float scale, CudaKvView cache, int sliding_window = 0,
    const int* image_bounds = nullptr)
{
    constexpr bool Mixed = std::is_same_v<Cache, uint8_t>;
    constexpr int BKV = HD == 512 || std::is_same_v<Cache, float> ? 8 : 16;
    constexpr int DP = (HD + 31) / 32, Width = DP * 32;
    alignas(16) __shared__ float keys[BKV][Width], values[BKV][Width];
    extern __shared__ __align__(16) half packed[];
    constexpr int Plane = BKV * HD;
    int stage = 0;

    const int kvh = blockIdx.y, group = num_q_heads / num_kv_heads;
    const int first = blockIdx.x * Warps;
    const int query = first + threadIdx.x / 32;
    const int m = query / group, qh = kvh * group + query % group;
    const int lane = threadIdx.x & 31;
    if constexpr (FirstPage) {
        static_assert(!kv_block_packed<Cache>);
        const auto* page = cache.pages[0];
        k_cache = reinterpret_cast<const Cache*>(page);
        v_cache = reinterpret_cast<const Cache*>(page + cache.plane_bytes);
        cache.pages = nullptr;
    }
    int tile_start = 0, first_key = 0;
    int kv_end = start_pos + (Causal ? m + 1 : M);
    if constexpr (Windowed) {
        first_key = max(0, kv_end - sliding_window);
        tile_start = max(0, start_pos + first / group + 1 - sliding_window) / BKV * BKV;
    }
    int tile_end = !Causal ? kv_end : start_pos + min(M, (first + Warps - 1) / group + 1);
    if constexpr (ImageMask) {
        static_assert(Causal && Windowed);
        auto bounds = [&](int row) {
            const int past = start_pos + row + 1;
            int lo = sliding_window > 0 ? max(0, past - sliding_window) : 0;
            if (image_bounds[2 * row] < 0) return make_int2(lo, past);
            return make_int2(min(lo, image_bounds[2 * row]), image_bounds[2 * row + 1]);
        };
        const auto own = bounds(min(m, M - 1));
        first_key = own.x;
        kv_end = own.y;
        const auto first_bounds = bounds(first / group);
        int lo = first_bounds.x;
        tile_end = first_bounds.y;
        for (int row = first / group + 1; row <= min(M - 1, (first + Warps - 1) / group); ++row) {
            const auto b = bounds(row);
            lo = min(lo, b.x);
            tile_end = max(tile_end, b.y);
        }
        tile_start = lo / BKV * BKV;
    }
    const bool valid = m < M;
    const float* qr = q + static_cast<int64_t>(min(m, M - 1)) * q_stride + qh * HD;

    // Keep the physical row stride. Only the final partial warp needs
    // padding; its shared lanes stay zero through every K/V tile.
    if constexpr (Width != HD) {
        static_assert(std::is_same_v<Cache, float>);
        const int col = (DP - 1) * 32 + lane;
        if (col >= HD) {
            for (int t = threadIdx.x / 32; t < BKV; t += Warps)
                keys[t][col] = values[t][col] = 0.f;
        }
    }
    float q_reg[DP], o_reg[DP] = {};
    #pragma unroll
    for (int d = 0; d < DP; ++d)
        q_reg[d] = Width == HD || d * 32 + lane < HD ? qr[d * 32 + lane] * scale : 0.f;

    auto load = [&](int bank, int base) {
        auto* sk = packed + bank * 2 * Plane;
        auto* sv = sk + Plane;
        for (int i = threadIdx.x; i < BKV * (HD / 8); i += 32 * Warps) {
            const int t = i / (HD / 8), d = i % (HD / 8) * 8;
            const int pos = min(base + t, tile_end - 1);
            const auto* kr = kv_row<false>(k_cache, cache, pos, kvh, num_kv_heads, HD);
            const auto* vr = kv_row<true>(v_cache, cache, pos, kvh, num_kv_heads, HD);
            attention_copy_16(sk + t * HD + d, kr + d);
            attention_copy_16(sv + t * HD + d, vr + d);
        }
        attention_commit();
    };
    if constexpr (AsyncHalf) {
        static_assert(std::is_same_v<Cache, half>);
        if (tile_start < tile_end) {
            load(0, tile_start);
            attention_wait();
            __syncthreads();
        }
    }
    float max_score = -INFINITY, sum = 0.0f;
    for (int base = tile_start; base < tile_end; base += BKV) {
        if constexpr (AsyncHalf) {
            if (base + BKV < tile_end) load(stage ^ 1, base + BKV);
        } else if constexpr (std::is_same_v<Cache, KvTq3>) {
            constexpr int BlocksPerRow = HD / 32;
            const int warp = threadIdx.x >> 5;
            for (int bi = warp; bi < BKV * BlocksPerRow; bi += Warps) {
                const int t = bi / BlocksPerRow;
                const int blk = bi % BlocksPerRow;
                const int pos = min(base + t, tile_end - 1);
                const auto* kr = kv_row<false>(k_cache, cache, pos, kvh, num_kv_heads, HD);
                const auto* vr = kv_row<true>(v_cache, cache, pos, kvh, num_kv_heads, HD);
                const int d = blk * 32 + lane;
                keys[t][d] = kv_dequantize_tq3_warp(reinterpret_cast<const uint8_t*>(kr),
                    __ldg(kv_scales<false, false, true>(cache, pos, kvh, HD) + blk), d);
                values[t][d] = kv_dequantize_tq3_warp(reinterpret_cast<const uint8_t*>(vr),
                    __ldg(kv_scales<true, false, true>(cache, pos, kvh, HD) + blk), d);
            }
            __syncthreads();
        } else {
            constexpr int V = Mixed || std::is_same_v<Cache, KvQ4> || std::is_same_v<Cache, KvNvfp4> || std::is_same_v<Cache, KvTq3> ||
                std::is_same_v<Cache, __nv_bfloat16> ? 8 :
                (FirstPage || std::is_same_v<Cache, int8_t>) ? 16 / sizeof(Cache) : 1;
            for (int i = threadIdx.x; i < BKV * HD / V; i += Warps * 32) {
                const int t = (V * i) / HD, d = (V * i) % HD;
                const int pos = min(base + t, tile_end - 1);
                const auto* kr = kv_row<false>(k_cache, cache, pos, kvh, num_kv_heads, HD);
                const auto* vr = kv_row<true>(v_cache, cache, pos, kvh, num_kv_heads, HD);
                if constexpr (Mixed) {
                    const float dk = __half2float(kv_scales<false>(cache, pos, kvh, HD)[d / 32]);
                    const float dv = __half2float(kv_scales<true, true>(cache, pos, kvh, HD)[d / 32]);
                    #pragma unroll
                    for (int j = 0; j < V; ++j) {
                        keys[t][d + j] = static_cast<int8_t>(kr[d + j]) * dk;
                        values[t][d + j] = kv_q4_nibble(vr, d + j) * dv;
                    }
                } else if constexpr (std::is_same_v<Cache, int8_t>) {
                    const uint4 k = *reinterpret_cast<const uint4*>(kr + d);
                    const uint4 v = *reinterpret_cast<const uint4*>(vr + d);
                    const float dk = __half2float(kv_scales<false>(cache, pos, kvh, HD)[d / 32]);
                    const float dv = __half2float(kv_scales<true>(cache, pos, kvh, HD)[d / 32]);
                    #pragma unroll
                    for (int j = 0; j < V; ++j) {
                        keys[t][d+j] = float(reinterpret_cast<const int8_t*>(&k)[j]) * dk;
                        values[t][d+j] = float(reinterpret_cast<const int8_t*>(&v)[j]) * dv;
                    }
                } else if constexpr (std::is_same_v<Cache, __nv_bfloat16>) {
                    const uint4 k = *reinterpret_cast<const uint4*>(kr + d);
                    const uint4 v = *reinterpret_cast<const uint4*>(vr + d);
                    #pragma unroll
                    for (int j = 0; j < V / 2; ++j) {
                        reinterpret_cast<float2*>(keys[t] + d)[j] = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&k)[j]);
                        reinterpret_cast<float2*>(values[t] + d)[j] = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&v)[j]);
                    }
                } else if constexpr (FirstPage && std::is_same_v<Cache, half>) {
                    const uint4 k = *reinterpret_cast<const uint4*>(kr + d);
                    const uint4 v = *reinterpret_cast<const uint4*>(vr + d);
                    #pragma unroll
                    for (int j = 0; j < V / 2; ++j) {
                        reinterpret_cast<float2*>(keys[t] + d)[j] = __half22float2(reinterpret_cast<const half2*>(&k)[j]);
                        reinterpret_cast<float2*>(values[t] + d)[j] = __half22float2(reinterpret_cast<const half2*>(&v)[j]);
                    }
                } else if constexpr (FirstPage && std::is_same_v<Cache, float>) {
                    *reinterpret_cast<float4*>(keys[t] + d) = *reinterpret_cast<const float4*>(kr + d);
                    *reinterpret_cast<float4*>(values[t] + d) = *reinterpret_cast<const float4*>(vr + d);
                } else {
                    #pragma unroll
                    for (int j = 0; j < V; ++j) {
                        keys[t][d + j] = kv_value<false>(kr, cache, pos, kvh, HD, d + j);
                        values[t][d + j] = kv_value<true>(vr, cache, pos, kvh, HD, d + j);
                    }
                }
            }
            __syncthreads();
        }
        auto key_at = [&](int t, int d) {
            if constexpr (AsyncHalf) return __half2float(packed[stage * 2 * Plane + t * HD + d]);
            else return keys[t][d];
        };
        auto value_at = [&](int t, int d) {
            if constexpr (AsyncHalf) return __half2float(packed[(stage * 2 + 1) * Plane + t * HD + d]);
            else return values[t][d];
        };
        if (valid && base < kv_end && (!Windowed || base + BKV > first_key)) {
            float scores[BKV];
            float next_max = max_score;
            #pragma unroll
            for (int t = 0; t < BKV; ++t) {
                float dot = 0.f;
                #pragma unroll
                for (int d = 0; d < DP; ++d) dot = fmaf(q_reg[d], key_at(t, d * 32 + lane), dot);
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
                const int pos = base + t;
                scores[t] = pos < kv_end && (!Windowed || pos >= first_key) ? dot : -INFINITY;
                next_max = fmaxf(next_max, scores[t]);
            }
            const auto exp_fn = [](float x) {
                if constexpr (std::is_same_v<Cache, float>) return expf(x);
                else return __expf(x);
            };
            float rescale = exp_fn(max_score - next_max);
            max_score = next_max;
            sum *= rescale;
            #pragma unroll
            for (int d = 0; d < DP; ++d) o_reg[d] *= rescale;
            #pragma unroll
            for (int t = 0; t < BKV; ++t) {
                float p = exp_fn(scores[t] - max_score);
                sum += p;
                #pragma unroll
                for (int d = 0; d < DP; ++d) o_reg[d] = fmaf(p, value_at(t, d * 32 + lane), o_reg[d]);
            }
        }
        if constexpr (AsyncHalf) {
            attention_wait();
            stage ^= 1;
        }
        __syncthreads();
    }
    if (valid) {
        const int64_t row = static_cast<int64_t>(m) * num_q_heads + qh;
        float* dst = out + row * HD;
        const float inv = 1.f / sum;
        #pragma unroll
        for (int d = 0; d < DP; ++d)
            if (Width == HD || d * 32 + lane < HD) dst[d * 32 + lane] = o_reg[d] * inv;
    }
}


inline bool gqa_tile_shape(int hd) {
    return hd == 64 || hd == 128 || hd == 256 || hd == 512;
}

inline bool gqa_tile_dtype(DType dtype) {
    return dtype == DType::F16 || dtype == DType::BF16 || dtype == DType::F8_E4M3 ||
           dtype == DType::Q8_0 || dtype == DType::K8V4 || dtype == DType::K4V4 ||
           dtype == DType::NVFP4 || dtype == DType::TQ3;
}

inline int gqa_decode_warps(int group, int hd) {
    if (hd >= 256 && group <= 2) return 2;
    // A 256-thread HD512 block with a full-width query per warp limits SM
    // residency. Split large groups into four-head CTAs to expose more work.
    return group <= 4 || hd == 512 ? 4 : 8;
}

inline int gqa_decode_tile(int group, int hd, int visible, int cap, DType dtype, CudaKvView cache) {
    if (gqa_long_paged_f16(group, hd, visible, cap, dtype, cache)) return 32;
    return hd == 512 ? 8 : 16;
}

inline int gqa_effective_decode_splits(int visible, int kv_heads, int max_splits, bool fixed_splits,
                                int tile, int length) {
    if (tile == 32) return select_decode_splits({}, visible, kv_heads, max_splits, true);
    if (fixed_splits) return max_splits;
    const int populated = visible > 0 ? (length - 1) / tile - (length - visible) / tile + 1 : 1;
    return std::min(populated, select_decode_splits({}, visible, kv_heads, max_splits));
}


template <bool Batched, typename Cache>
inline void launch_gqa_splitk_part1_typed(
    bool grouped_kernel, int tile, int num_splits, int threads,
    const float* q, const void* k_cache, const void* v_cache,
    float* dst, float* stats,
    int num_q_heads, int num_kv_heads, int head_dim,
    const int* kv_len_dev, int kv_len_host, float scale,
    CudaKvView cache, const KvTileSource& source, int sliding_window,
    CudaPagedDecodeBatch batch, cudaStream_t stream) {
    const int group = num_q_heads / num_kv_heads;
    if constexpr (!std::is_same_v<Cache, float>) {
        if (grouped_kernel) {
            const bool shared_verify = !batch.rows && batch.count > 1;
            auto tiled = [&]<int HD, int Warps, int Tile>() {
                const int head_blocks = num_kv_heads * ((group + Warps - 1) / Warps);
                // Put verify rows adjacent in blockIdx.x so all M rows of the same
                // (kv_head, split) execute in one wave and share KV pages in L2.
                const dim3 grid(shared_verify ? head_blocks * batch.count : head_blocks,
                                num_splits,
                                shared_verify ? 1 : batch.count);
                k_gqa_decode_tiles<HD, Cache, Warps, Tile><<<grid, Warps * 32, 0, stream>>>(
                    q, dst, stats, num_q_heads, num_kv_heads, kv_len_dev, kv_len_host,
                    scale, num_splits, source, sliding_window, batch);
            };
            auto shaped = [&]<int HD>() {
                constexpr int Tile = HD == 512 ? 8 : 16;
                if constexpr (HD == 128 && std::is_same_v<Cache, half>) {
                    if (tile == 32) return tiled.template operator()<HD, 4, 32>();
                }
                const int warps = gqa_decode_warps(group, HD);
                if constexpr (HD >= 256) {
                    if (warps == 2) return tiled.template operator()<HD, 2, Tile>();
                }
                if constexpr (HD < 512) {
                    if (warps == 8) return tiled.template operator()<HD, 8, Tile>();
                }
                tiled.template operator()<HD, 4, Tile>();
            };
            if (head_dim == 64) shaped.template operator()<64>();
            else if (head_dim == 128) shaped.template operator()<128>();
            else if (head_dim == 256) shaped.template operator()<256>();
            else shaped.template operator()<512>();
            return;
        }
    }
    if constexpr (kv_block_packed<Cache>) {
        if (!cache.pages) throw std::invalid_argument("Contiguous packed KV requires a tiled GQA head dimension");
    }
    const bool shared_verify = Batched && !batch.rows && batch.count > 1;
    const dim3 grid(shared_verify ? num_q_heads * batch.count : num_q_heads,
                    num_splits,
                    shared_verify ? 1 : batch.count);
    const size_t smem_bytes = (32 + static_cast<size_t>(head_dim)) * sizeof(float);
    k_gqa_splitk_part1<Cache, Batched><<<grid, threads, smem_bytes, stream>>>(
        q, static_cast<const Cache*>(k_cache), static_cast<const Cache*>(v_cache), dst, stats,
        num_q_heads, num_kv_heads, head_dim, kv_len_dev, kv_len_host, scale, num_splits, cache, sliding_window, batch);
}

template <typename Cache>
inline void launch_gqa_prefill_causal_typed(
    const float* q, int qs, const void* k_cache, const void* v_cache, float* out,
    int M, int num_q_heads, int num_kv_heads, int head_dim, int start_pos, float scale,
    CudaKvView cache, int sliding_window, bool causal, const int* image_bounds, cudaStream_t stream,
    const float* attn_sinks = nullptr) {
    const auto* keys = static_cast<const Cache*>(k_cache);
    const auto* values = static_cast<const Cache*>(v_cache);
    if (!attn_sinks && sliding_window >= 0) {
        if constexpr (std::is_same_v<Cache, float>) {
            if (head_dim == 72 && !causal && !image_bounds && !cache.pages) {
                const int group = num_q_heads / num_kv_heads;
                const dim3 grid(static_cast<unsigned>((int64_t{M} * group + 7) / 8), num_kv_heads);
                k_gqa_prefill_tiled<72, Cache, 8, false, false, false><<<grid, 256, 0, stream>>>(
                    q, qs, keys, values, out, M, num_q_heads, num_kv_heads, start_pos, scale, cache);
                return;
            }
        }
        if (head_dim == 64 || head_dim == 128 || head_dim == 256 || head_dim == 512) {
            const int group = num_q_heads / num_kv_heads;
            const dim3 grid(static_cast<unsigned>((int64_t{M} * group + 7) / 8), num_kv_heads);
            auto tiled = [&]<int HD>() {
                if (image_bounds) {
                    k_gqa_prefill_tiled<HD, Cache, 8, false, true, true, true><<<grid, 256, 0, stream>>>(
                        q, qs, keys, values, out, M, num_q_heads, num_kv_heads, start_pos, scale,
                        cache, sliding_window, image_bounds);
                    return;
                }
                if (!causal) {
                    k_gqa_prefill_tiled<HD, Cache, 8, false, false, false><<<grid, 256, 0, stream>>>(
                        q, qs, keys, values, out, M, num_q_heads, num_kv_heads, start_pos, scale,
                        cache);
                    return;
                }
                if (sliding_window > 0) {
                    k_gqa_prefill_tiled<HD, Cache, 8, false, true><<<grid, 256, 0, stream>>>(
                        q, qs, keys, values, out, M, num_q_heads, num_kv_heads, start_pos, scale,
                        cache, sliding_window);
                    return;
                }
                if constexpr (std::is_same_v<Cache, float> || std::is_same_v<Cache, half>) {
                    if (cache.pages && start_pos + M <= kKvPageTokens) {
                        k_gqa_prefill_tiled<HD, Cache, 8, true><<<grid, 256, 0, stream>>>(
                            q, qs, keys, values, out, M, num_q_heads, num_kv_heads, start_pos, scale,
                            cache);
                        return;
                    }
                }
                k_gqa_prefill_tiled<HD><<<grid, 256, 0, stream>>>(
                    q, qs, keys, values, out, M, num_q_heads, num_kv_heads, start_pos, scale, cache);
            };
            if (head_dim == 64) tiled.template operator()<64>();
            else if (head_dim == 128) tiled.template operator()<128>();
            else if (head_dim == 256) tiled.template operator()<256>();
            else tiled.template operator()<512>();
            return;
        }
    }
    if constexpr (kv_block_packed<Cache>) {
        if (!cache.pages)
            throw std::invalid_argument("Contiguous block-quantized KV does not support attention sinks or chunked attention; use paged KV");
    }
    const int threads = std::min(1024, std::max(32, ((head_dim + 31) / 32) * 32));
    const size_t smem_bytes = (32 + static_cast<size_t>(head_dim)) * sizeof(float);
    const dim3 grid(num_q_heads, M);
    if (image_bounds) {
        k_gqa_prefill_causal<Cache, true><<<grid, threads, smem_bytes, stream>>>(
            q, qs, keys, values, out, M, num_q_heads, num_kv_heads, head_dim, start_pos, scale,
            cache, sliding_window, true, image_bounds, attn_sinks);
    } else {
        k_gqa_prefill_causal<Cache><<<grid, threads, smem_bytes, stream>>>(
            q, qs, keys, values, out, M, num_q_heads, num_kv_heads, head_dim, start_pos, scale,
            cache, causal ? sliding_window : 0, causal, nullptr, attn_sinks);
    }
}

void gqa_splitk_part1_quant(
    DType kv_dtype, bool batched, bool grouped_kernel, int tile, int num_splits, int threads,
    const float* q, const void* k_cache, const void* v_cache,
    float* dst, float* stats,
    int num_q_heads, int num_kv_heads, int head_dim,
    const int* kv_len_dev, int kv_len_host, float scale,
    CudaKvView cache, int64_t plane_elements, int sliding_window,
    CudaPagedDecodeBatch batch, cudaStream_t stream);

void gqa_prefill_causal_quant(
    DType kv_dtype, const float* q, int qs, const void* k_cache, const void* v_cache, float* out,
    int M, int num_q_heads, int num_kv_heads, int head_dim, int start_pos, float scale,
    CudaKvView cache, int sliding_window, bool causal, const int* image_bounds, cudaStream_t stream,
    const float* attn_sinks = nullptr);

}  // namespace fusionrt::cuda_ops::flash_detail
