#include "flash_attention.h"
#include "attention_mma.cuh"
#include "flash_attention_decode.cuh"

#include "../context_id.h"

#include <algorithm>

namespace fusionrt::cuda_ops {

namespace {

__device__ __forceinline__ float2 scalar_softmax_update(float score, bool first, float& peak, float& mass) {
    const float next = fmaxf(peak, score);
    const float keep = first ? 0.0f : expf(peak - next);
    const float weight = expf(score - next);
    mass = mass * keep + weight;
    peak = next;
    return {keep, weight};
}

bool gqa_long_paged_f16(int group, int head_dim, int visible, int max_splits, DType dtype, CudaKvView cache) {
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

    int qh = blockIdx.x;
    int split_id = blockIdx.y;
    int tid = threadIdx.x;
    int split_count = num_splits;
    int kv_len;
    if constexpr (Batched) {
        const auto row = batch.rows[blockIdx.z];
        if (split_id >= row.splits) return;
        split_count = row.splits;
        kv_len = row.length;
        cache.pages = row.pages;
        q += static_cast<int64_t>(blockIdx.z) * batch.q_stride;
    } else kv_len = kv_len_dev ? *kv_len_dev : kv_len_host;
    if (qh >= num_q_heads) return;
    const int64_t row = static_cast<int64_t>(Batched ? blockIdx.z : 0) * num_q_heads + qh;

    int group_size = num_q_heads / num_kv_heads;
    int kvh = qh / group_size;

    if (tid < head_dim) {
        q_sh[tid] = q[qh * head_dim + tid] * scale;
    }
    __syncthreads();

    const int first_key = sliding_window > 0 ? max(0, kv_len - sliding_window) : 0;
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

template <bool Quantized, bool Batched = false>
__global__ void k_gqa_splitk_reduce(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_ml,
    float* __restrict__ out,
    BlockQ8_1* __restrict__ q8_out, const float* __restrict__ gate,
    int num_q_heads, int head_dim, int num_splits, CudaPagedDecodeBatch batch = {})
{
    const int qh = blockIdx.x, j = threadIdx.x;
    if (qh >= num_q_heads) return;

    const int64_t head = static_cast<int64_t>(Batched ? blockIdx.y : 0) * num_q_heads + qh;
    const int64_t row = head * num_splits;
    const int split_count = Batched ? batch.rows[blockIdx.y].splits : num_splits;
    float value = attention_merge_splits(partial_out + row * head_dim,
        partial_ml + 2 * row, j, head_dim, split_count);
    if (j >= head_dim) return;
    const int64_t col = head * head_dim + j;
    if constexpr (Quantized) {
        if (gate) value *= 1.0f / (1.0f + expf(-gate[col]));
        store_q8_1(value, q8_out + col / 32);
    } else {
        out[col] = value;
    }
}

template <typename Cache, bool ImageMask = false>
__global__ void k_gqa_prefill_causal(
    const float* __restrict__ q, int q_stride,
    const Cache* __restrict__ k_cache,
    const Cache* __restrict__ v_cache,
    float* __restrict__ out,
    int M, int num_q_heads, int num_kv_heads, int head_dim,
    int start_pos, float scale, CudaKvView cache, int sliding_window, bool causal, const int* image_bounds)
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
    int first_key = sliding_window > 0 ? max(0, kv_end - sliding_window) : 0;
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

__device__ __forceinline__ void attention_mma_f16(uint2& c, uint4 a, uint2 b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(c.x), "+r"(c.y)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ unsigned attention_prob(float a, float b) {
    const auto value = __floats2half2_rn(a, b);
    return reinterpret_cast<const unsigned&>(value);
}

__device__ __forceinline__ unsigned attention_prob_residual(float a, float b, unsigned high) {
    const auto rounded = __half22float2(reinterpret_cast<const half2&>(high));
    return attention_prob(a - rounded.x, b - rounded.y);
}

__device__ __forceinline__ float4 attention_unpack(uint2 x) {
    const auto lo = __half22float2(reinterpret_cast<const half2&>(x.x));
    const auto hi = __half22float2(reinterpret_cast<const half2&>(x.y));
    return {lo.x, lo.y, hi.x, hi.y};
}

template <bool Windowed>
__device__ __forceinline__ unsigned attention_mask_pair(unsigned x, int col, int last, int first) {
    constexpr unsigned neg_inf = 0xfc00u;
    if constexpr (Windowed) {
        if (col + 1 < first) return neg_inf | (neg_inf << 16);
        if (col < first) return (x & 0xffff0000u) | neg_inf;
    }
    if (col > last) return neg_inf | (neg_inf << 16);
    if (col == last) return (x & 0xffffu) | (neg_inf << 16);
    return x;
}

template <int HD, int Warps, typename Cache, bool WideSplit = false>
struct OnlineAttentionTile {
    static constexpr bool HalfAsync = std::is_same_v<Cache, half> && HD < 512;
    static constexpr bool PackedAsync = kv_block_packed<Cache> && (HD == 128 || HD == 256);
    // Each wide-head warp pair computes one score tile and holds two disjoint
    // sets of output fragments. No warp needs all 512 FP32 output channels.
    static constexpr int ValueSlices = HD == 512 ? 2 : 1;
    static constexpr int Q = 16 * Warps / ValueSlices, K = std::max(16, 4096 / HD);
    static constexpr int Stage = 2 * K * HD;
    using Loader = KvTileLoader<HD, Cache, K, 32 * Warps>;
    using Packed = KvPackedStage<HD, Cache, K, 32 * Warps>;
    // Borrow the K/V stage for Q's register-backed channel sub-tile. In the
    // regular HD512 kernel this caps shared storage at 48 KiB with 32 queries.
    static constexpr int SharedQ = WideSplit ? HD : HD >= 256 ? HD / 2 : 0;
    static constexpr size_t Bytes = std::max<size_t>(Q * HD * sizeof(half),
        (Q * SharedQ + (HalfAsync ? 2 : 1) * Stage) * sizeof(half) + (PackedAsync ? 2 * Packed::Bytes : 0));
};

__device__ __forceinline__ int2 attention_image_range(const int* bounds, int row, int start, int window) {
    const int last = start + row;
    const int first = window > 0 ? max(0, last + 1 - window) : 0;
    const int image_start = bounds[2 * row];
    return image_start < 0 ? make_int2(first, last) : make_int2(min(first, image_start), bounds[2 * row + 1] - 1);
}

// Keep scores, softmax state and output fragments on chip; K and V are shared
// by all query rows and heads in this KV group.
template <int HD, int Warps, typename Cache, bool Windowed, bool Split = false, bool ImageMask = false>
__device__ __forceinline__ void gqa_prefill_online(const float* q, int q_stride, KvTileSource source, float* out,
                                                  int rows, int nq, int nkv, int start, float scale, half* sh,
                                                  int sliding_window, float2* stats = nullptr,
                                                  const int* image_bounds = nullptr, bool causal = true) {
    using Tile = OnlineAttentionTile<HD, Warps, Cache, Split>;
    constexpr int Q = Tile::Q, K = Tile::K, SharedQ = Tile::SharedQ;
    constexpr int ValueFragments = HD / (8 * Tile::ValueSlices);
    // Wide mixed KV uses the first-order half rounding terms of P times V.
    constexpr bool CompensatePV = HD == 512 && std::is_same_v<Cache, uint8_t>;
    auto* const kv = sh + Q * SharedQ;
    constexpr bool HalfQK = HD == 256;
    constexpr bool PairLoad = HD >= 256;
    constexpr unsigned mask = 0xffffffffu;
    const int tid = threadIdx.x, lane = tid % 32;
    const int warp = tid / (32 * Tile::ValueSlices);
    const int first_value = (tid / 32 % Tile::ValueSlices) * ValueFragments;
    const int quad = lane / 4, col = 2 * (lane % 4);
    const int group = nq / nkv, head = blockIdx.x;
    // Start the longest causal blocks first so they do not form a tail.
    const int q_tile = PairLoad && !Windowed && !ImageMask ? gridDim.y - 1 - blockIdx.y : blockIdx.y;
    const int qr = q_tile * Q;
    const int end = rows * group;
    const int first = start + qr / group, last_query = start + min(qr + Q - 1, end - 1) / group;
    int first_key = Windowed ? max(0, first + 1 - sliding_window) : 0;
    int last = causal ? last_query : start + rows - 1;
    if constexpr (ImageMask) {
        // Image ranges can extend across several query tiles, so endpoints alone are not enough.
        auto* range = reinterpret_cast<int2*>(sh);
        if (tid < 32) {
            int lo = INT_MAX, hi = -1;
            for (int row = qr / group + lane; row <= last_query - start; row += 32) {
                const auto b = attention_image_range(image_bounds, row, start, sliding_window);
                lo = min(lo, b.x);
                hi = max(hi, b.y);
            }
            lo = __reduce_min_sync(mask, lo);
            hi = __reduce_max_sync(mask, hi);
            if (lane == 0) *range = make_int2(lo, hi);
        }
        __syncthreads();
        first_key = range->x;
        last = range->y;
        __syncthreads();
    }
    for (int i = tid; i < Q * HD / 8; i += blockDim.x) {
        const int r = i / (HD / 8), d = (i % (HD / 8)) * 8;
        const int j = min(qr + r, end - 1);
        const float* src = q + static_cast<int64_t>(j / group) * q_stride + (head * group + j % group) * HD + d;
        half* fragment;
        if constexpr (SharedQ == HD) {
            fragment = sh + attention_offset<HD>(r, d);
        } else if constexpr (SharedQ > 0) {
            fragment = d < SharedQ ? sh + attention_offset<SharedQ>(r, d)
                : kv + attention_offset<HD - SharedQ>(r, d - SharedQ);
        } else {
            fragment = sh + attention_offset<HD>(r, d);
        }
        auto* dst = reinterpret_cast<half2*>(fragment);
        #pragma unroll
        for (int e = 0; e < 8; e += 2) {
            if constexpr (HalfQK) dst[e / 2] = __floats2half2_rn(src[e] * scale, src[e + 1] * scale);
            else dst[e / 2] = __floats2half2_rn(src[e], src[e + 1]);
        }
    }
    __syncthreads();
    const int j0 = qr + warp * 16 + quad, j1 = j0 + 8;
    int last0 = causal ? start + min(j0, end - 1) / group : last;
    int last1 = causal ? start + min(j1, end - 1) / group : last;
    const int arow = warp * 16 + lane % 16, acol = 8 * (lane / 16);
    uint4 query[SharedQ == HD ? 1 : (HD - SharedQ) / 16];
    if constexpr (SharedQ < HD) {
        #pragma unroll
        for (int d = 0; d < (HD - SharedQ) / 16; ++d) {
            query[d] = attention_load_x4(kv + attention_offset<HD - SharedQ>(arow, 16 * d + acol));
        }
        __syncthreads();
    }
    float max0 = -INFINITY, max1 = -INFINITY, sum0 = 0.0f, sum1 = 0.0f;
    float4 acc[ValueFragments]{};
    int first0 = Windowed ? max(0, last0 + 1 - sliding_window) : 0;
    int first1 = Windowed ? max(0, last1 + 1 - sliding_window) : 0;
    const int warp_first = qr + warp * 16;
    int warp_last = causal ? start + min(warp_first + 15, end - 1) / group : last;
    int warp_first_key = Windowed ? max(0, start + warp_first / group + 1 - sliding_window) : 0;
    int warp_interior_first = Windowed ? max(0, warp_last + 1 - sliding_window) : 0;
    int warp_interior_last = causal ? start + warp_first / group : last;
    if constexpr (ImageMask) {
        const auto b0 = attention_image_range(image_bounds, min(j0, end - 1) / group, start, sliding_window);
        const auto b1 = attention_image_range(image_bounds, min(j1, end - 1) / group, start, sliding_window);
        first0 = b0.x; last0 = b0.y;
        first1 = b1.x; last1 = b1.y;
        warp_first_key = __reduce_min_sync(mask, min(first0, first1));
        warp_last = __reduce_max_sync(mask, max(last0, last1));
        warp_interior_first = __reduce_max_sync(mask, max(first0, first1));
        warp_interior_last = __reduce_min_sync(mask, min(last0, last1));
    }
    int start_tile = first_key / K * K;
    int through = last;
    if constexpr (Split) {
        const int tiles = (last - start_tile) / K + 1;
        const int begin = static_cast<int>(int64_t{tiles} * blockIdx.z / gridDim.z);
        const int end = static_cast<int>(int64_t{tiles} * (blockIdx.z + 1) / gridDim.z);
        const int64_t row_base = int64_t{blockIdx.z} * rows * nq;
        through = min(last, start_tile + end * K - 1);
        start_tile += begin * K;
        out += row_base * HD;
        stats += row_base;
    }
    using Loader = typename Tile::Loader;
    auto input_tile = [&](int base) { return Loader{source, base, first_key, last + 1, head, nkv}; };
    auto kv_offset = [](int r, int d) {
        // Preserve each eight-half ldmatrix row, but give adjacent unpacking
        // lanes different bank ranges instead of writing the same bank quad.
        if constexpr (Loader::Quantized) d ^= ((d / 32) & 3) * 8;
        return attention_offset<HD>(r, d);
    };
    auto tile_addr = [=](half* plane) {
        return [=](int r, int d) { return plane + kv_offset(r, d); };
    };
    auto load = [&](half* stage, int base) {
        input_tile(base).template stage<half>(tile_addr(stage), tile_addr(stage + K * HD));
    };
    auto* sk = kv;
    using Packed = typename Tile::Packed;
    auto* raw_start = reinterpret_cast<uint8_t*>(kv + Tile::Stage);
    auto* raw = raw_start;
    if constexpr (Tile::PackedAsync) {
        if (!Split || start_tile <= through) Packed::copy(raw, input_tile(start_tile));
    } else if constexpr (Tile::HalfAsync) {
        if (!Split || start_tile <= through) {
            load(sk, start_tile);
            attention_wait();
            __syncthreads();
        }
    }
    for (int base = start_tile; base <= through; base += K) {
        const bool more = base + K <= through;
        half* next = sk == kv ? kv + Tile::Stage : kv;
        if constexpr (Tile::PackedAsync) {
            // The first barrier completes the copy and protects the previous half tile.
            // The second publishes this tile's shared half fragments to the MMA readers.
            attention_wait();
            __syncthreads();
            auto* next_raw = raw == raw_start ? raw_start + Packed::Bytes : raw_start;
            if (more) Packed::copy(next_raw, input_tile(base + K));
            Packed::unpack(raw, tile_addr(sk), tile_addr(sk + K * HD));
            raw = next_raw;
            __syncthreads();
        } else if constexpr (Tile::HalfAsync) {
            if (more) load(next, base + K);
        } else {
            load(sk, base);
            if constexpr (std::is_same_v<Cache, half>) attention_wait();
            __syncthreads();
        }
        // The other warps still reach the stage boundary while this warp has no valid keys.
        const bool consume = warp_first < end && base <= warp_last && base + K > warp_first_key;
        uint4 p[K / 16], p_error[CompensatePV ? K / 16 : 1];
        if (consume) {
            std::conditional_t<HalfQK, uint2, float4> scores[K / 8]{};
            auto qk = [&](int d, uint4 a) {
                if constexpr (PairLoad) {
                    // Each pair of eight-key fragments uses one shared-memory load.
                    static_assert(K == 16);
                    const auto b = attention_load_x4(sk + kv_offset(
                        lane % 8 + (lane & 16) / 2, 16 * d + (lane & 8)));
                    if constexpr (HalfQK) {
                        attention_mma_f16(scores[0], a, make_uint2(b.x, b.y));
                        attention_mma_f16(scores[1], a, make_uint2(b.z, b.w));
                    } else {
                        attention_mma(scores[0], a, make_uint2(b.x, b.y));
                        attention_mma(scores[1], a, make_uint2(b.z, b.w));
                    }
                } else {
                    #pragma unroll
                    for (int t = 0; t < K / 8; ++t) {
                        const auto b = attention_load_b<false>(sk + kv_offset(
                            t * 8 + lane % 8, 16 * d + (lane & 8)));
                        if constexpr (HalfQK) attention_mma_f16(scores[t], a, b);
                        else attention_mma(scores[t], a, b);
                    }
                }
            };
            // The shared and register-backed sub-tiles must be separate:
            // a dynamic index into query[] would put its fragments in local memory.
            if constexpr (SharedQ > 0) {
                #pragma unroll (HD == 512 ? 4 : SharedQ / 16)
                for (int d = 0; d < SharedQ / 16; ++d)
                    qk(d, attention_load_x4(sh + attention_offset<SharedQ>(arow, 16 * d + acol)));
            }
            if constexpr (SharedQ < HD) {
                #pragma unroll
                for (int d = 0; d < (HD - SharedQ) / 16; ++d) qk(d + SharedQ / 16, query[d]);
            }
            auto score = [](auto s) {
                if constexpr (HalfQK) return attention_unpack(s);
                else return s;
            };
            if constexpr (!HalfQK) {
                #pragma unroll
                for (auto& s : scores) s = {s.x * scale, s.y * scale, s.z * scale, s.w * scale};
            }
            if (base + K - 1 > warp_interior_last || base < warp_interior_first) {
                #pragma unroll
                for (int i = 0; i < K / 8; ++i) {
                    const int pos = base + 8 * i + col;
                    auto& s = scores[i];
                    if constexpr (HalfQK) {
                        s = {attention_mask_pair<Windowed || ImageMask>(s.x, pos, last0, first0),
                             attention_mask_pair<Windowed || ImageMask>(s.y, pos, last1, first1)};
                    } else {
                        if (pos > last0 || ((Windowed || ImageMask) && pos < first0)) s.x = -INFINITY;
                        if (pos + 1 > last0 || ((Windowed || ImageMask) && pos + 1 < first0)) s.y = -INFINITY;
                        if (pos > last1 || ((Windowed || ImageMask) && pos < first1)) s.z = -INFINITY;
                        if (pos + 1 > last1 || ((Windowed || ImageMask) && pos + 1 < first1)) s.w = -INFINITY;
                    }
                }
            }
            float next0 = max0, next1 = max1;
            #pragma unroll
            for (int i = 0; i < K / 8; ++i) {
                const auto s = score(scores[i]);
                next0 = fmaxf(next0, fmaxf(s.x, s.y));
                next1 = fmaxf(next1, fmaxf(s.z, s.w));
            }
            #pragma unroll
            for (int x = 1; x <= 2; x *= 2) {
                next0 = fmaxf(next0, __shfl_xor_sync(mask, next0, x));
                next1 = fmaxf(next1, __shfl_xor_sync(mask, next1, x));
            }
            const float alpha0 = max0 == next0 ? 1.0f : attention_exp2(max0 - next0);
            const float alpha1 = max1 == next1 ? 1.0f : attention_exp2(max1 - next1);
            max0 = next0;
            max1 = next1;
            // When a window has yet to reach a query, every score is -inf.
            const float ref0 = max0 == -INFINITY ? 0.0f : max0;
            const float ref1 = max1 == -INFINITY ? 0.0f : max1;
            float tile0 = 0.0f, tile1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < K / 16; ++i) {
                const auto a = score(scores[2 * i]), b = score(scores[2 * i + 1]);
                const float ax = attention_exp2(a.x - ref0), ay = attention_exp2(a.y - ref0);
                const float az = attention_exp2(a.z - ref1), aw = attention_exp2(a.w - ref1);
                const float bx = attention_exp2(b.x - ref0), by = attention_exp2(b.y - ref0);
                const float bz = attention_exp2(b.z - ref1), bw = attention_exp2(b.w - ref1);
                tile0 += ax + ay + bx + by;
                tile1 += az + aw + bz + bw;
                p[i] = {attention_prob(ax, ay), attention_prob(az, aw),
                        attention_prob(bx, by), attention_prob(bz, bw)};
                if constexpr (CompensatePV) {
                    p_error[i] = {attention_prob_residual(ax, ay, p[i].x), attention_prob_residual(az, aw, p[i].y),
                                  attention_prob_residual(bx, by, p[i].z), attention_prob_residual(bz, bw, p[i].w)};
                }
            }
            #pragma unroll
            for (int x = 1; x <= 2; x *= 2) {
                tile0 += __shfl_xor_sync(mask, tile0, x);
                tile1 += __shfl_xor_sync(mask, tile1, x);
            }
            sum0 = fmaf(sum0, alpha0, tile0);
            sum1 = fmaf(sum1, alpha1, tile1);
            if (__any_sync(mask, alpha0 != 1.0f || alpha1 != 1.0f)) {
                #pragma unroll
                for (auto& a : acc) a = {a.x * alpha0, a.y * alpha0, a.z * alpha1, a.w * alpha1};
            }
        }
        auto accumulate_values = [&]<bool CorrectProbability = false>(const half* sv) {
            if constexpr (PairLoad) {
                // Adjacent output-channel fragments also share one transposed load.
                #pragma unroll
                for (int d = 0; d < ValueFragments; d += 2) {
                    const int channel = 8 * (first_value + d);
                    const auto b = attention_load_x4<true>(sv + kv_offset(lane % 16, channel + 8 * (lane / 16)));
                    attention_mma(acc[d], p[0], make_uint2(b.x, b.y));
                    attention_mma(acc[d + 1], p[0], make_uint2(b.z, b.w));
                    if constexpr (CorrectProbability) {
                        // Reuse the same V fragments for the low probability bits.
                        attention_mma(acc[d], p_error[0], make_uint2(b.x, b.y));
                        attention_mma(acc[d + 1], p_error[0], make_uint2(b.z, b.w));
                    }
                }
            } else {
                #pragma unroll
                for (int d = 0; d < ValueFragments; ++d) {
                    #pragma unroll
                    for (int i = 0; i < K / 16; ++i) {
                        const auto b = attention_load_b<true>(sv + kv_offset(16 * i + lane % 16, 8 * (first_value + d)));
                        attention_mma(acc[d], p[i], b);
                    }
                }
            }
        };
        if (consume) accumulate_values.template operator()<CompensatePV>(sk + K * HD);
        if constexpr (CompensatePV) {
            // Reuse the dead K fragments rather than allocating a third half tile.
            __syncthreads();
            const auto in = input_tile(base);
            in.template stage_plane<true, half, true>(in.page(), tile_addr(sk));
            __syncthreads();
            if (consume) accumulate_values(sk);
        }
        if (more && !Tile::PackedAsync) {
            if constexpr (Tile::HalfAsync) {
                attention_wait();
                sk = next;
            }
            __syncthreads();
        }
    }
    if constexpr (Split) {
        if ((tid / 32) % Tile::ValueSlices == 0 && lane % 4 == 0) {
            if (j0 < end) stats[static_cast<int64_t>(j0 / group) * nq + head * group + j0 % group] = {max0, sum0};
            if (j1 < end) stats[static_cast<int64_t>(j1 / group) * nq + head * group + j1 % group] = {max1, sum1};
        }
    }
    const float inv0 = Split ? 1.0f : sum0 > 0.0f ? 1.0f / sum0 : 0.0f;
    const float inv1 = Split ? 1.0f : sum1 > 0.0f ? 1.0f / sum1 : 0.0f;
    #pragma unroll
    for (int d = 0; d < ValueFragments; ++d) {
        const auto a = acc[d];
        const int channel = 8 * (first_value + d) + col;
        if (j0 < end) {
            auto* dst = out + (static_cast<int64_t>(j0 / group) * nq + head * group + j0 % group) * HD + channel;
            *reinterpret_cast<float2*>(dst) = {a.x * inv0, a.y * inv0};
        }
        if (j1 < end) {
            auto* dst = out + (static_cast<int64_t>(j1 / group) * nq + head * group + j1 % group) * HD + channel;
            *reinterpret_cast<float2*>(dst) = {a.z * inv1, a.w * inv1};
        }
    }
}

template <int HD, int Warps, typename Cache, bool Windowed, bool ImageMask = false>
__global__ __launch_bounds__(32 * Warps)
void k_gqa_prefill_online(const float* q, int q_stride, KvTileSource source, float* out,
                           int rows, int nq, int nkv, int start, float scale, int sliding_window,
                           const int* image_bounds, bool causal) {
    extern __shared__ __align__(16) half sh[];
    gqa_prefill_online<HD, Warps, Cache, Windowed, false, ImageMask>(q, q_stride, source, out,
        rows, nq, nkv, start, scale, sh, sliding_window, nullptr, image_bounds, causal);
}

constexpr int kWideF16Warps = 8;
constexpr int kWideF16Splits = 2;
constexpr int kWideF16HeadDim = 512;
using WideF16Tile = OnlineAttentionTile<kWideF16HeadDim, kWideF16Warps, half, true>;

template <bool Windowed, bool ImageMask>
__global__ __launch_bounds__(32 * kWideF16Warps)
void k_gqa_prefill_hd512_f16_parts(const float* q, int q_stride, CudaKvView cache, float* partial, float2* stats,
                                   int rows, int nq, int nkv, int start, float scale, int window, const int* image_bounds) {
    extern __shared__ __align__(16) half sh[];
    gqa_prefill_online<kWideF16HeadDim, kWideF16Warps, half, Windowed, true, ImageMask>(q, q_stride, {cache}, partial,
        rows, nq, nkv, start, scale, sh, window, stats, image_bounds);
}

__global__ void k_gqa_merge_wide_f16_prefill(const float* partial, const float2* stats, float* out, int row_count) {
    __shared__ float weights[kWideF16Splits], inv;
    const int row = blockIdx.x;
    if (threadIdx.x == 0) {
        float max_score = -INFINITY, mass = 0.0f;
        #pragma unroll
        for (int s = 0; s < kWideF16Splits; ++s) {
            const auto v = stats[int64_t{s} * row_count + row];
            if (v.y > 0.0f) max_score = fmaxf(max_score, v.x);
        }
        #pragma unroll
        for (int s = 0; s < kWideF16Splits; ++s) {
            const auto v = stats[int64_t{s} * row_count + row];
            weights[s] = v.y > 0.0f ? attention_exp2(v.x - max_score) : 0.0f;
            mass = fmaf(weights[s], v.y, mass);
        }
        inv = mass > 0.0f ? 1.0f / mass : 0.0f;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < kWideF16HeadDim; d += blockDim.x) {
        float value = 0.0f;
        #pragma unroll
        for (int s = 0; s < kWideF16Splits; ++s) {
            value = fmaf(weights[s], partial[(int64_t{s} * row_count + row) * kWideF16HeadDim + d], value);
        }
        out[int64_t{row} * kWideF16HeadDim + d] = value * inv;
    }
}

// Limit software prefetching so the shared Q tile reduces register use.
template <int HD, int Warps, typename Cache, bool Windowed>
    requires (HD == 256 && std::is_same_v<Cache, half>)
__global__ __maxnreg__(208)
void k_gqa_prefill_online_hd256(const float* q, int q_stride, KvTileSource source, float* out,
                           int rows, int nq, int nkv, int start, float scale, int sliding_window, bool causal) {
    extern __shared__ __align__(16) half sh[];
    gqa_prefill_online<HD, Warps, Cache, Windowed>(q, q_stride, source, out, rows, nq, nkv,
        start, scale, sh, sliding_window, nullptr, nullptr, causal);
}

}  // namespace

namespace {

bool gqa_tile_shape(int hd) {
    return hd == 64 || hd == 128 || hd == 256 || hd == 512;
}

bool gqa_tile_dtype(DType dtype) {
    return dtype == DType::F16 || dtype == DType::BF16 || dtype == DType::F8_E4M3 ||
           dtype == DType::Q8_0 || dtype == DType::K8V4 || dtype == DType::K4V4 ||
           dtype == DType::NVFP4 || dtype == DType::TQ3;
}

int gqa_decode_warps(int group, int hd) {
    if (hd >= 256 && group <= 2) return 2;
    // A 256-thread HD512 block with a full-width query per warp limits SM
    // residency. Split large groups into four-head CTAs to expose more work.
    return group <= 4 || hd == 512 ? 4 : 8;
}

int gqa_decode_tile(int group, int hd, int visible, int cap, DType dtype, CudaKvView cache) {
    if (gqa_long_paged_f16(group, hd, visible, cap, dtype, cache)) return 32;
    return hd == 512 ? 8 : 16;
}

int gqa_effective_decode_splits(int visible, int kv_heads, int max_splits, bool fixed_splits,
                                int tile, int length) {
    if (tile == 32) return select_decode_splits({}, visible, kv_heads, max_splits, true);
    if (fixed_splits) return max_splits;
    const int populated = visible > 0 ? (length - 1) / tile - (length - visible) / tile + 1 : 1;
    return std::min(populated, select_decode_splits({}, visible, kv_heads, max_splits));
}

}  // namespace

int gqa_decode_split_capacity(const CostHardware& hw, int visible, int q_heads, int kv_heads,
                              int head_dim, DType dtype, int max_splits) {
    int blocks = q_heads;
    if (gqa_tile_shape(head_dim) && gqa_tile_dtype(dtype)) {
        const int group = q_heads / kv_heads, warps = gqa_decode_warps(group, head_dim);
        blocks = kv_heads * ((group + warps - 1) / warps);
    }
    return select_decode_splits(hw, visible, blocks, max_splits);
}

int gqa_paged_decode_row_splits(int q_heads, int kv_heads, int head_dim, int length,
                               int split_capacity, CudaKvView cache, int sliding_window) {
    const int visible = sliding_window > 0 ? std::min(length, sliding_window) : length;
    const int tile = gqa_decode_tile(q_heads / kv_heads, head_dim, visible, split_capacity, cache.dtype, cache);
    // A batch uses one tile shape, but has independent lengths and split counts.
    // Use the same capacities as the equivalent standalone launch.
    return gqa_effective_decode_splits(visible, kv_heads, split_capacity, true, tile, length);
}

GqaDecodeLaunch gqa_splitk_decode_f32(
    const float* q, const void* k_cache, const void* v_cache,
    float* out, float* partial_out, float* partial_ml,
    int num_q_heads, int num_kv_heads, int head_dim,
    const int* kv_len_dev, int kv_len_host, int max_seq,
    float scale, int max_splits, cudaStream_t stream, bool fixed_splits, DType kv_dtype,
    BlockQ8_1* q8_out, const float* gate, CudaKvView cache, int sliding_window, CudaPagedDecodeBatch batch)
{
    if (batch.rows && (batch.count < 2 || batch.q_stride < int64_t{num_q_heads} * head_dim || !cache.pages ||
        cache.latent || kv_len_dev || (!q8_out && !out) || !partial_out || !partial_ml || max_splits < 1))
        throw std::invalid_argument("Invalid batched paged GQA decode binding");
    const int group = num_q_heads / num_kv_heads;
    const int visible = sliding_window > 0 ? std::min(kv_len_host, sliding_window) : kv_len_host;
    const bool grouped_kernel = gqa_tile_shape(head_dim) && gqa_tile_dtype(kv_dtype);
    const int tile = grouped_kernel ? gqa_decode_tile(group, head_dim, visible, max_splits, kv_dtype, cache) : 1;
    const int num_splits = batch.rows ? max_splits : gqa_effective_decode_splits(visible, num_kv_heads, max_splits,
        fixed_splits || kv_len_dev || q8_out, tile, kv_len_host);
    if (!batch.rows) batch.count = 1;
    const bool write_partials = num_splits > 1 || q8_out || batch.rows;
    const int threads = std::min(1024, std::max(32, ((head_dim + 31) / 32) * 32));
    const KvTileSource source{cache, k_cache, v_cache, int64_t{max_seq} * num_kv_heads * head_dim};

    auto launch = [&]<bool Batched, typename Cache>() {
        auto* dst = write_partials ? partial_out : out;
        auto* stats = write_partials ? partial_ml : nullptr;
        if constexpr (!std::is_same_v<Cache, float>) {
            if (grouped_kernel) {
                auto tiled = [&]<int HD, int Warps, int Tile>() {
                    const dim3 grid(num_kv_heads * ((group + Warps - 1) / Warps), num_splits, batch.count);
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
        const dim3 grid(num_q_heads, num_splits, batch.count);
        const size_t smem_bytes = (32 + static_cast<size_t>(head_dim)) * sizeof(float);
        k_gqa_splitk_part1<Cache, Batched><<<grid, threads, smem_bytes, stream>>>(
            q, static_cast<const Cache*>(k_cache), static_cast<const Cache*>(v_cache), dst, stats,
            num_q_heads, num_kv_heads, head_dim, kv_len_dev, kv_len_host, scale, num_splits, cache, sliding_window, batch);
    };
    auto dispatch = [&]<bool Batched>() {
        if (kv_dtype == DType::K8V4) launch.template operator()<Batched, uint8_t>();
        else if (kv_dtype == DType::Q8_0) launch.template operator()<Batched, int8_t>();
        else if (kv_dtype == DType::F16) launch.template operator()<Batched, half>();
        else if (kv_dtype == DType::K4V4) launch.template operator()<Batched, KvQ4>();
        else if (kv_dtype == DType::NVFP4) launch.template operator()<Batched, KvNvfp4>();
        else if (kv_dtype == DType::TQ3) launch.template operator()<Batched, KvTq3>();
        else if (kv_dtype == DType::BF16) launch.template operator()<Batched, __nv_bfloat16>();
        else if (kv_dtype == DType::F8_E4M3) launch.template operator()<Batched, __nv_fp8_e4m3>();
        else launch.template operator()<Batched, float>();
    };
    if (batch.rows) dispatch.template operator()<true>();
    else dispatch.template operator()<false>();
    if (batch.rows) {
        const dim3 grid(num_q_heads, batch.count);
        if (q8_out) {
            // Quantize and (optionally) gate each row in the same merge as scalar decode.
            k_gqa_splitk_reduce<true, true><<<grid, threads, 0, stream>>>(
                partial_out, partial_ml, nullptr, q8_out, gate, num_q_heads, head_dim, num_splits, batch);
        } else {
            k_gqa_splitk_reduce<false, true><<<grid, threads, 0, stream>>>(
                partial_out, partial_ml, out, nullptr, nullptr, num_q_heads, head_dim, num_splits, batch);
        }
    } else if (q8_out) {
        k_gqa_splitk_reduce<true><<<num_q_heads, threads, 0, stream>>>(
            partial_out, partial_ml, nullptr, q8_out, gate, num_q_heads, head_dim, num_splits);
    } else if (num_splits > 1) {
        k_gqa_splitk_reduce<false><<<num_q_heads, threads, 0, stream>>>(
            partial_out, partial_ml, out, nullptr, nullptr, num_q_heads, head_dim, num_splits);
    }
    const int first = kv_len_host - visible;
    const int populated = visible > 0 ? std::min(num_splits, (kv_len_host - 1) / tile - first / tile + 1) : 0;
    return {num_splits, populated, tile, grouped_kernel};
}

void gqa_prefill_causal_f32(
    const float* q, const void* k_cache, const void* v_cache, float* out,
    int M, int num_q_heads, int num_kv_heads, int head_dim,
    int start_pos, int max_seq, float scale, cudaStream_t stream,
    int q_row_stride, DType kv_dtype, CudaKvView cache, int sliding_window, bool causal, const int* image_bounds)
{
    if (M == 0) return;
    const int qs = (q_row_stride > 0) ? q_row_stride : (num_q_heads * head_dim);
    if (!cache.pages && kv_is_block_quantized(kv_dtype)) {
        if (!gqa_tile_shape(head_dim))
            throw std::invalid_argument("Contiguous packed KV requires a tiled GQA head dimension");
        cache.dtype = kv_dtype;
        gqa_prefill_online_f32(q, qs, cache, out, M, num_q_heads, num_kv_heads, head_dim, start_pos,
            scale, stream, sliding_window, image_bounds, k_cache, v_cache, max_seq, causal);
        return;
    }
    auto launch = [&]<typename Cache>() {
        const auto* keys = static_cast<const Cache*>(k_cache);
        const auto* values = static_cast<const Cache*>(v_cache);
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
        const int threads = std::min(1024, std::max(32, ((head_dim + 31) / 32) * 32));
        const size_t smem_bytes = (32 + static_cast<size_t>(head_dim)) * sizeof(float);
        const dim3 grid(num_q_heads, M);
        if (image_bounds) {
            k_gqa_prefill_causal<Cache, true><<<grid, threads, smem_bytes, stream>>>(
                q, qs, keys, values, out, M, num_q_heads, num_kv_heads, head_dim, start_pos, scale,
                cache, sliding_window, true, image_bounds);
        } else {
            k_gqa_prefill_causal<Cache><<<grid, threads, smem_bytes, stream>>>(
                q, qs, keys, values, out, M, num_q_heads, num_kv_heads, head_dim, start_pos, scale,
                cache, causal ? sliding_window : 0, causal, nullptr);
        }
    };
    if (kv_dtype == DType::K8V4) launch.template operator()<uint8_t>();
    else if (kv_dtype == DType::Q8_0) launch.template operator()<int8_t>();
    else if (kv_dtype == DType::F16) launch.template operator()<half>();
    else if (kv_dtype == DType::K4V4) launch.template operator()<KvQ4>();
    else if (kv_dtype == DType::NVFP4) launch.template operator()<KvNvfp4>();
    else if (kv_dtype == DType::TQ3) launch.template operator()<KvTq3>();
    else if (kv_dtype == DType::BF16) launch.template operator()<__nv_bfloat16>();
    else if (kv_dtype == DType::F8_E4M3) launch.template operator()<__nv_fp8_e4m3>();
    else launch.template operator()<float>();
}

void gqa_prefill_online_f32(const float* q, int q_stride, CudaKvView cache, float* out,
                            int rows, int q_heads, int kv_heads, int head_dim, int start_pos,
                            float scale, cudaStream_t stream, int sliding_window, const int* image_bounds,
                            const void* k_cache, const void* v_cache, int max_seq, bool causal) {
    if (rows == 0) return;
    if (head_dim != 64 && head_dim != 128 && head_dim != 256 && head_dim != 512)
        throw std::invalid_argument("Online GQA prefill requires head_dim 64, 128, 256, or 512");
    const int64_t q_width = int64_t{q_heads} * head_dim;
    const int64_t page_elements = int64_t{kKvPageTokens} * kv_heads * head_dim;
    const int64_t last = int64_t{start_pos} + rows - 1;
    const bool bad_cache = cache.pages
        ? cache.latent || page_elements != cache.elements ||
          cache.plane_bytes != row_nbytes(kv_key_dtype(cache.dtype), cache.elements) ||
          last / kKvPageTokens >= cache.max_pages
        : !k_cache || !v_cache || last >= max_seq;
    if (rows < 0 || start_pos < 0 || q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0 ||
        q_stride < q_width || !q || !out || bad_cache || last >= INT_MAX - kKvPageTokens)
        throw std::invalid_argument("Invalid online GQA prefill geometry");
    const KvTileSource source{cache, k_cache, v_cache, int64_t{max_seq} * kv_heads * head_dim};
    if (image_bounds) causal = true;
    if (!causal) sliding_window = 0;
    if (reinterpret_cast<uintptr_t>(out) % alignof(float2) != 0)
        throw std::invalid_argument("Online GQA prefill requires an 8-byte-aligned output");
    auto launch = [&]<int HD, int Warps, typename Cache>() {
        if constexpr (std::is_same_v<Cache, half>) {
            if (cache.pages && causal && use_fp32_f16_prefill(cache.dtype, start_pos, rows, image_bounds)) {
                constexpr int staged = 4 * (HD == 512 ? 8 : 16) * HD * sizeof(half);
                const auto grouped_rows = int64_t{rows} * (q_heads / kv_heads);
                const dim3 grid(static_cast<unsigned>((grouped_rows + 7) / 8), kv_heads);
                auto precise = [&]<bool Windowed, bool ImageMask = false>() {
                    k_gqa_prefill_tiled<HD, half, 8, false, Windowed, true, ImageMask, true>
                        <<<grid, 256, staged, stream>>>(q, q_stride, nullptr, nullptr, out, rows, q_heads, kv_heads,
                            start_pos, scale, cache, sliding_window, image_bounds);
                };
                if (image_bounds) precise.template operator()<true, true>();
                else if (sliding_window > 0) precise.template operator()<true>();
                else precise.template operator()<false>();
                return;
            }
        }
        constexpr int Q = OnlineAttentionTile<HD, Warps, Cache>::Q;
        constexpr size_t bytes = OnlineAttentionTile<HD, Warps, Cache>::Bytes;
        const int64_t queries = int64_t{rows} * (q_heads / kv_heads);
        const int64_t tiles = (queries + Q - 1) / Q;
        if (tiles > 65535) throw std::invalid_argument("Online GQA prefill exceeds the CUDA grid Y limit");
        const dim3 grid(kv_heads, static_cast<unsigned>(tiles));
        const float scale2 = scale * 1.4426950408889634f;
        auto run = [&]<bool Windowed, bool ImageMask = false>() {
            if constexpr (HD == 256 && std::is_same_v<Cache, half> && !ImageMask) {
                k_gqa_prefill_online_hd256<HD, Warps, Cache, Windowed><<<grid, 32 * Warps, bytes, stream>>>(
                    q, q_stride, source, out, rows, q_heads, kv_heads, start_pos, scale2, sliding_window, causal);
            } else {
                constexpr auto kernel = k_gqa_prefill_online<HD, Warps, Cache, Windowed, ImageMask>;
                if constexpr (bytes > 48 * 1024) {
                    static thread_local unsigned long long configured_context = 0;
                    const auto context = cuda_context_id();
                    if (configured_context != context) {
                        FUSIONRT_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
                        configured_context = context;
                    }
                }
                kernel<<<grid, 32 * Warps, bytes, stream>>>(
                    q, q_stride, source, out, rows, q_heads, kv_heads, start_pos, scale2, sliding_window, image_bounds, causal);
            }
        };
        if (image_bounds) run.template operator()<false, true>();
        else if (sliding_window > 0) run.template operator()<true>();
        else run.template operator()<false>();
    };
    auto dispatch = [&]<int HD, int Warps>() {
        if (cache.dtype == DType::K8V4) launch.template operator()<HD, Warps, uint8_t>();
        else if (cache.dtype == DType::Q8_0) launch.template operator()<HD, Warps, int8_t>();
        else if (cache.dtype == DType::F16) launch.template operator()<HD, Warps, half>();
        else if (cache.dtype == DType::K4V4) launch.template operator()<HD, Warps, KvQ4>();
        else if (cache.dtype == DType::NVFP4) launch.template operator()<HD, Warps, KvNvfp4>();
        else if (cache.dtype == DType::TQ3) launch.template operator()<HD, Warps, KvTq3>();
        else if (cache.dtype == DType::BF16) launch.template operator()<HD, Warps, __nv_bfloat16>();
        else if (cache.dtype == DType::F8_E4M3) launch.template operator()<HD, Warps, __nv_fp8_e4m3>();
        else if constexpr (HD < 512) launch.template operator()<HD, Warps, float>();
    };
    if (head_dim == 64) dispatch.template operator()<64, 4>();
    else if (head_dim == 128) dispatch.template operator()<128, 4>();
    else if (head_dim == 256) dispatch.template operator()<256, 4>();
    else if (gqa_tile_dtype(cache.dtype)) dispatch.template operator()<512, 4>();
    else gqa_prefill_causal_f32(q, k_cache, v_cache, out, rows, q_heads, kv_heads, head_dim, start_pos, max_seq,
                               scale, stream, q_stride, cache.dtype, cache, sliding_window, causal, image_bounds);
}

int try_gqa_prefill_hd512_f16_split(CudaContext& ctx, const float* q, int q_stride, CudaKvView cache,
                                   float* out, int rows, int nq, int nkv, int start, float scale,
                                   int sliding_window, const int* image_bounds) {
    const auto& device = ctx.info();
    constexpr int HD = kWideF16HeadDim;
    const int64_t last = int64_t{start} + rows - 1;
    const int64_t q_rows = int64_t{rows} * nq;
    if (device.shared_mem_per_block_optin < static_cast<int>(WideF16Tile::Bytes) ||
        rows <= 0 || start < 0 || nq <= 0 || nkv <= 0 || nq % nkv || !q || !out ||
        q_stride < int64_t{nq} * HD || q_rows > INT_MAX || reinterpret_cast<uintptr_t>(out) % alignof(float2) ||
        !cache.pages || cache.latent || cache.dtype != DType::F16 || cache.elements != int64_t{kKvPageTokens} * nkv * HD ||
        cache.plane_bytes != row_nbytes(DType::F16, cache.elements) || last >= INT_MAX - kKvPageTokens ||
        last / kKvPageTokens >= cache.max_pages)
        return 0;
    const int64_t tiles = (int64_t{rows} * (nq / nkv) + WideF16Tile::Q - 1) / WideF16Tile::Q;
    const int shortest = sliding_window > 0 ? std::min(start + 1, sliding_window) : start + 1;
    // Amortize the merge over enough KV tiles and give every SM a wide query tile.
    if (shortest < std::max(rows, 8 * WideF16Tile::K) || tiles > 65535 ||
        tiles * nkv < device.multi_processor_count) return 0;
    auto& scratch = ctx.scratch_arena();
    constexpr size_t alignment_margin = 2 * 256;
    const size_t needed = static_cast<size_t>(q_rows) * kWideF16Splits * (HD + 2) * sizeof(float);
    if (needed + alignment_margin > scratch.capacity() - scratch.used()) return 0;

    auto release = scratch.scoped_rewind();
    auto part = scratch.alloc_tensor({kWideF16Splits, rows, nq, HD}, DType::F32);
    auto stats = scratch.alloc_tensor({kWideF16Splits, rows, nq, 2}, DType::F32);
    const dim3 grid(nkv, static_cast<unsigned>(tiles), kWideF16Splits);
    auto run = [&]<bool Windowed, bool ImageMask = false>() {
        constexpr auto kernel = k_gqa_prefill_hd512_f16_parts<Windowed, ImageMask>;
        static thread_local unsigned long long configured = 0;
        const auto context = cuda_context_id();
        if (configured != context) {
            FUSIONRT_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(WideF16Tile::Bytes)));
            configured = context;
        }
        kernel<<<grid, 32 * kWideF16Warps, WideF16Tile::Bytes, ctx.stream()>>>(q, q_stride, cache,
            part.ptr<float>(), stats.ptr<float2>(), rows, nq, nkv, start, scale * 1.4426950408889634f,
            sliding_window, image_bounds);
    };
    if (image_bounds) run.template operator()<false, true>();
    else if (sliding_window > 0) run.template operator()<true>();
    else run.template operator()<false>();
    k_gqa_merge_wide_f16_prefill<<<static_cast<unsigned>(q_rows), 256, 0, ctx.stream()>>>(part.ptr<float>(),
        stats.ptr<float2>(), out, static_cast<int>(q_rows));
    return kWideF16Splits;
}

cudaError_t load_gqa_module() {
    cudaFuncAttributes attr{};
    return cudaFuncGetAttributes(&attr, k_gqa_prefill_online<256, 4, KvQ4, false, false>);
}

}  // namespace fusionrt::cuda_ops
