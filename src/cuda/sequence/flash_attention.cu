#include "flash_attention.h"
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

template <int HD, int Heads, int Stripes, bool Batched>
__global__ __launch_bounds__(Heads * HD / Stripes, 2)
void k_gqa_decode_ordered_k8(const float* q, float* partial_out, float* partial_ml,
                            int nq, int nkv, const int* kv_len_dev, int kv_len_host, float scale,
                            int splits, CudaKvView cache, int sliding_window, CudaPagedDecodeBatch batch) {
    constexpr int Threads = Heads * HD / Stripes, HeadThreads = HD / Stripes, HeadWarps = HeadThreads / 32;
    constexpr int Tile = 8;
    static_assert(HeadThreads % 32 == 0 && (HD == 128 || HD == 256 || HD == 512));
    alignas(16) __shared__ float keys[Tile][HD], values[Tile][HD];
    __shared__ float scores[Heads][Tile];
    __shared__ float2 weights[Heads][Tile];
    const int group = nq / nkv, blocks_per_group = (group + Heads - 1) / Heads;
    const int h = blockIdx.x / blocks_per_group, split = blockIdx.y;
    const int tid = threadIdx.x, local = tid % HeadThreads, lane = local % 32, warp = local / 32;
    const int slot = tid / HeadThreads, local_head = (blockIdx.x % blocks_per_group) * Heads + slot;
    const bool active = local_head < group;
    const int qh = h * group + local_head;
    int split_count = splits;
    int len;
    if constexpr (Batched) {
        const auto row = batch.rows[blockIdx.z];
        if (split >= row.splits) return;
        split_count = row.splits;
        len = row.length;
        cache.pages = row.pages;
        q += static_cast<int64_t>(blockIdx.z) * batch.q_stride;
    } else len = kv_len_dev ? *kv_len_dev : kv_len_host;
    constexpr int StripeGroups = HD / 128;
    float query[StripeGroups][4], output[Stripes]{};
    if (active) {
        const auto* qr = q + static_cast<int64_t>(qh) * HD + 32 * (lane / 8) + lane % 8;
        #pragma unroll
        for (int g = 0; g < StripeGroups; ++g)
            #pragma unroll
            for (int j = 0; j < 4; ++j) query[g][j] = qr[128 * g + 8 * j] * scale;
    }
    const int first = sliding_window > 0 ? max(0, len - sliding_window) : 0;
    const int visible = len - first;
    const int begin = first + static_cast<int>(static_cast<int64_t>(visible) * split / split_count);
    const int end = first + static_cast<int>(static_cast<int64_t>(visible) * (split + 1) / split_count);
    float peak = -1e30f, mass = 0.0f;
    for (int base = begin; base < end; base += Tile) {
        const int count = min(Tile, end - base);
        stage_decode_packed_wide<HD, Tile, Threads, true, true>(keys, values, cache, base, count, h);
        __syncthreads();
        if (active) {
            for (int r = warp; r < count; r += HeadWarps) {
                // One warp owns a score. Within each 32-channel stripe,
                // the old shuffle steps 16 and 8 are now local adds.
                float parts[StripeGroups];
                #pragma unroll
                for (int g = 0; g < StripeGroups; ++g) {
                    const auto* kr = keys[r] + 128 * g + lane;
                    const float even = __fmul_rn(query[g][0], kr[0]) + __fmul_rn(query[g][2], kr[64]);
                    const float odd = __fmul_rn(query[g][1], kr[32]) + __fmul_rn(query[g][3], kr[96]);
                    float p = even + odd;
                    #pragma unroll
                    for (int step = 4; step > 0; step >>= 1) p += __shfl_down_sync(0xffffffffu, p, step, 8);
                    parts[g] = p;
                }
                float total = 0.0f;
                if constexpr (StripeGroups == 4) total = (parts[0] + parts[2]) + (parts[1] + parts[3]);
                else if constexpr (StripeGroups == 2) total = parts[0] + parts[1];
                else total = parts[0];
                total += __shfl_down_sync(0xffffffffu, total, 16);
                total += __shfl_down_sync(0xffffffffu, total, 8);
                if (lane == 0) scores[slot][r] = total;
            }
        }
        __syncthreads();
        if (active && warp == 0) {
            constexpr unsigned mask = 0xffffffffu;
            const float score = lane < count ? scores[slot][lane] : -INFINITY;
            float next = fmaxf(peak, score);
            // Compute the running max for all eight positions in parallel.
            // Keep the original sequential mass and PV updates below.
            #pragma unroll
            for (int step = 1; step < Tile; step *= 2) {
                const float earlier = __shfl_up_sync(mask, next, step);
                if (lane >= step) next = fmaxf(next, earlier);
            }
            const float prev = __shfl_up_sync(mask, next, 1);
            const float keep = base == begin && lane == 0 ? 0.0f : expf((lane == 0 ? peak : prev) - next);
            const float weight = expf(score - next);
            if (lane < count) weights[slot][lane] = {keep, weight};
            peak = __shfl_sync(mask, next, count - 1);
            for (int r = 0; r < count; ++r) {
                const float k = __shfl_sync(mask, keep, r);
                const float w = __shfl_sync(mask, weight, r);
                mass = mass * k + w;
            }
        }
        __syncthreads();
        if (active) {
            for (int r = 0; r < count; ++r) {
                const auto update = weights[slot][r];
                #pragma unroll
                for (int d = 0; d < Stripes; ++d)
                    output[d] = output[d] * update.x + update.y * values[r][local + d * HeadThreads];
            }
        }
        __syncthreads();
    }
    if (active) {
        const int64_t row = (static_cast<int64_t>(Batched ? blockIdx.z : 0) * nq + qh) * splits + split;
        if (local == 0) {
            partial_ml[2 * row] = peak;
            partial_ml[2 * row + 1] = mass;
        }
        #pragma unroll
        for (int d = 0; d < Stripes; ++d)
            partial_out[row * HD + local + d * HeadThreads] = output[d];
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

template <int HD, typename Cache, bool Decode = false, int Warps = 8, bool FirstPage = false,
          bool Windowed = false, bool Causal = true, bool ImageMask = false, bool AsyncHalf = false,
          bool Batched = false, bool WideQ8Decode = false>
__global__ void k_gqa_prefill_tiled(
    const float* __restrict__ q, int q_stride,
    const Cache* __restrict__ k_cache, const Cache* __restrict__ v_cache,
    float* __restrict__ out, int M, int num_q_heads, int num_kv_heads,
    int start_pos, float scale, const int* kv_len_dev = nullptr, int splits = 1,
    float* partial_ml = nullptr, CudaKvView cache = {}, int sliding_window = 0,
    const int* image_bounds = nullptr, CudaPagedDecodeBatch batch = {})
{
    constexpr bool Mixed = std::is_same_v<Cache, uint8_t>;
    constexpr int BKV = HD == 512 || std::is_same_v<Cache, float> ? 8 : 16, DP = HD / 32;
    constexpr int TokensPerWarp = Decode ? 4 : 1;
    constexpr int ScoreLanes = 32 / TokensPerWarp;
    // Separate the four token rows' shared-memory banks.
    alignas(16) __shared__ float keys[BKV][HD + (Decode ? ScoreLanes : 0)];
    alignas(16) __shared__ float values[BKV][HD];
    extern __shared__ __align__(16) half packed[];
    constexpr int Plane = BKV * HD;
    int stage = 0;

    int kvh = Decode ? blockIdx.x : blockIdx.y;
    int group = num_q_heads / num_kv_heads;
    int first = Decode ? 0 : blockIdx.x * Warps;
    int query = first + threadIdx.x / 32;
    int m = Decode ? 0 : query / group;
    int qh = kvh * group + query % group;
    int lane = threadIdx.x & 31;
    int kv_len = 0;
    int split_count = splits;
    if constexpr (Decode) {
        if constexpr (Batched) {
            const auto row = batch.rows[blockIdx.z];
            if (blockIdx.y >= static_cast<unsigned>(row.splits)) return;
            split_count = row.splits;
            kv_len = row.length;
            cache.pages = row.pages;
            q += static_cast<int64_t>(blockIdx.z) * batch.q_stride;
        } else kv_len = kv_len_dev ? *kv_len_dev : start_pos;
    }
    if constexpr (!kv_block_packed<Cache> && (FirstPage || Decode)) {
        if (FirstPage || (cache.pages && kv_len <= kKvPageTokens)) {
            const auto* page = cache.pages[0];
            k_cache = reinterpret_cast<const Cache*>(page);
            v_cache = reinterpret_cast<const Cache*>(page + cache.plane_bytes);
            cache.pages = nullptr;
        }
    }
    int tile_start = Decode ? (kv_len * blockIdx.y) / split_count : 0;
    int kv_end = Decode ? (kv_len * (blockIdx.y + 1)) / split_count : start_pos + (Causal ? m + 1 : M);
    int first_key = 0;
    if constexpr (Windowed) {
        if constexpr (Decode) {
            first_key = max(0, kv_len - sliding_window);
            const int visible = kv_len - first_key;
            tile_start = first_key + (visible * blockIdx.y) / split_count;
            kv_end = first_key + (visible * (blockIdx.y + 1)) / split_count;
        } else {
            first_key = max(0, kv_end - sliding_window);
            tile_start = max(0, start_pos + first / group + 1 - sliding_window) / BKV * BKV;
        }
    }
    int tile_end = Decode || !Causal ? kv_end : start_pos + min(M, (first + Warps - 1) / group + 1);
    if constexpr (ImageMask) {
        static_assert(!Decode && Causal && Windowed);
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
    const bool valid = Decode ? query < group : m < M;
    const float* qr = q + static_cast<int64_t>(min(m, M - 1)) * q_stride + (Batched && !valid ? 0 : qh) * HD;

    float q_reg[DP][TokensPerWarp], o_reg[DP] = {};
    #pragma unroll
    for (int d = 0; d < DP; ++d) {
        #pragma unroll
        for (int j = 0; j < TokensPerWarp; ++j) {
            q_reg[d][j] = qr[d * 32 + j * ScoreLanes + lane % ScoreLanes] * scale;
        }
    }

    // Load packed half tiles ahead without rounding Q or changing the FP32 reduction.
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
        static_assert(!Decode && std::is_same_v<Cache, half>);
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
        } else if constexpr (WideQ8Decode || (Decode && Mixed)) {
            const int count = min(BKV, tile_end - base);
            if constexpr (HD >= 256)
                stage_decode_packed_wide<HD, BKV, Warps * 32, Mixed>(keys, values, cache, base, count, kvh);
            else
                stage_decode_k8v4<HD, BKV, Warps * 32>(keys, values, cache, base, count, kvh);
            __syncthreads();
        } else {
            constexpr int V = Mixed || std::is_same_v<Cache, KvQ4> ? 8 :
                (Decode || FirstPage || std::is_same_v<Cache, int8_t>) ? 16 / sizeof(Cache) : 1;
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
                } else if constexpr ((Decode || FirstPage) && std::is_same_v<Cache, half>) {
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
            for (int t = 0; t < BKV; t += TokensPerWarp) {
                const int key_t = t + lane / ScoreLanes;
                float parts[TokensPerWarp] = {};
                #pragma unroll
                for (int d = 0; d < DP; ++d) {
                    #pragma unroll
                    for (int j = 0; j < TokensPerWarp; ++j) {
                        const int col = d * 32 + j * ScoreLanes + lane % ScoreLanes;
                        parts[j] = fmaf(q_reg[d][j], key_at(key_t, col), parts[j]);
                    }
                }
                float dot = parts[0];
                if constexpr (Decode) dot = (dot + parts[2]) + (parts[1] + parts[3]);
                for (int off = ScoreLanes / 2; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, off);
                }
                #pragma unroll
                for (int j = 0; j < TokensPerWarp; ++j) {
                    const float score = Decode ? __shfl_sync(0xffffffffu, dot, j * ScoreLanes) : dot;
                    const int pos = base + t + j;
                    scores[t + j] = pos < kv_end && (!Windowed || pos >= first_key) ? score : -INFINITY;
                    next_max = fmaxf(next_max, scores[t + j]);
                }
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
        const int64_t row = Decode ? (static_cast<int64_t>(Batched ? blockIdx.z : 0) * num_q_heads + qh) * splits + blockIdx.y
                                   : static_cast<int64_t>(m) * num_q_heads + qh;
        float* dst = out + row * HD;
        float inv = Decode ? 1.0f : 1.0f / sum;
        if constexpr (Decode) {
            if (lane == 0) {
                partial_ml[2 * row] = max_score;
                partial_ml[2 * row + 1] = sum;
            }
        }
        #pragma unroll
        for (int d = 0; d < DP; ++d) dst[d * 32 + lane] = o_reg[d] * inv;
    }
}

template <bool Transpose>
__device__ __forceinline__ uint2 attention_load_b(const half* ptr) {
    uint2 b;
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    if constexpr (Transpose) {
        asm("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
            : "=r"(b.x), "=r"(b.y) : "r"(addr));
    } else {
        asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
            : "=r"(b.x), "=r"(b.y) : "r"(addr));
    }
    return b;
}

__device__ __forceinline__ void attention_mma(float4& c, uint4 a, uint2 b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ void attention_mma_f16(uint2& c, uint4 a, uint2 b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(c.x), "+r"(c.y)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

template <int HD>
__device__ __forceinline__ int attention_offset(int row, int col) {
    return row * HD + (col ^ ((row & 7) * 8));
}

struct AttentionQ8Pairs {
    half2 lo, hi;
};

template <bool Q4>
__device__ __forceinline__ AttentionQ8Pairs attention_dequantize(unsigned bytes, half2 scale) {
    if constexpr (!Q4) bytes ^= 0x80808080u;
    // 0x6400 is 1024 with unit spacing. Subtract 1024 and the quantization bias.
    const unsigned lo = __byte_perm(bytes, 0x64646464u, 0x5150);
    const unsigned hi = __byte_perm(bytes, 0x64646464u, 0x5352);
    const auto bias = __float2half2_rn(Q4 ? 1032.0f : 1152.0f);
    return {__hmul2(__hsub2(reinterpret_cast<const half2&>(lo), bias), scale),
            __hmul2(__hsub2(reinterpret_cast<const half2&>(hi), bias), scale)};
}

template <int HD, typename Cache, bool Value, bool Residual = false>
__device__ __forceinline__ void attention_stage_kv_row(half* dst, const uint8_t* plane, int elements,
                                                      int row, int d, bool valid) {
    if constexpr (std::is_same_v<Cache, half>) {
        attention_copy_16<HD == 256>(dst, reinterpret_cast<const half*>(plane) + row * HD + d, valid ? 16 : 0);
    } else if (!valid) {
        *reinterpret_cast<uint4*>(dst) = {};
    } else if constexpr (kv_block_packed<Cache>) {
        constexpr bool q4 = kv_q4_plane<Value, Cache>;
        const half scale = reinterpret_cast<const half*>(plane + elements / (q4 ? 2 : 1))[(row * HD + d) / 32];
        const auto scale2 = __halves2half2(scale, scale);
        uint2 packed;
        if constexpr (q4) {
            packed = *reinterpret_cast<const uint2*>(plane + row * (HD / 2) + d / 32 * 16 + d % 16);
            const int shift = (d & 16) / 4;
            packed = {(packed.x >> shift) & 0x0f0f0f0fu, (packed.y >> shift) & 0x0f0f0f0fu};
        } else {
            packed = *reinterpret_cast<const uint2*>(plane + row * HD + d);
        }
        auto unpack = [&](unsigned bits) {
            if constexpr (Residual) {
                static_assert(q4);
                const auto units = attention_dequantize<q4>(bits, __float2half2_rn(1.f));
                const auto rounded = attention_dequantize<q4>(bits, scale2);
                auto diff = [&](half2 q, half2 high) {
                    const auto f = __half22float2(q), h = __half22float2(high);
                    const float s = __half2float(scale);
                    return __floats2half2_rn(__fmul_rn(f.x, s) - h.x, __fmul_rn(f.y, s) - h.y);
                };
                return AttentionQ8Pairs{diff(units.lo, rounded.lo), diff(units.hi, rounded.hi)};
            } else {
                return attention_dequantize<q4>(bits, scale2);
            }
        };
        const auto lo = unpack(packed.x);
        const auto hi = unpack(packed.y);
        *reinterpret_cast<uint4*>(dst) = {
            reinterpret_cast<const unsigned&>(lo.lo), reinterpret_cast<const unsigned&>(lo.hi),
            reinterpret_cast<const unsigned&>(hi.lo), reinterpret_cast<const unsigned&>(hi.hi)};
    } else {
        const auto* src = reinterpret_cast<const Cache*>(plane) + row * HD + d;
        #pragma unroll
        for (int i = 0; i < 8; i += 2)
            reinterpret_cast<half2*>(dst)[i / 2] = __floats2half2_rn(float(src[i]), float(src[i + 1]));
    }
}

template <typename Cache, int HD, int K, int Warps>
__device__ __forceinline__ void attention_stage_kv_tile(half* sk, CudaKvView cache, int base,
                                                       int first, int last, int head, int heads) {
    static_assert(kKvPageTokens % K == 0);
    constexpr int Columns = HD / 8, RowsPerStep = 32 * Warps / Columns;
    // Tiles are page-aligned, so K, V and Q8 scales share one page-table lookup.
    const auto* keys = cache.pages[base / kKvPageTokens];
    const auto* values = keys + cache.plane_bytes;
    const int d = (threadIdx.x % Columns) * 8;
    #pragma unroll 1
    for (int r = threadIdx.x / Columns; r < K; r += RowsPerStep) {
        const int pos = base % kKvPageTokens + r;
        const int row = kv_block_packed<Cache> ? kv_packed_row(pos, head) : pos * heads + head;
        const int offset = attention_offset<HD>(r, d);
        const bool valid = base + r >= first && base + r <= last;
        attention_stage_kv_row<HD, Cache, false>(sk + offset, keys, cache.elements, row, d, valid);
        attention_stage_kv_row<HD, Cache, true>(sk + K * HD + offset, values, cache.elements, row, d, valid);
    }
    if constexpr (std::is_same_v<Cache, half>) attention_commit();
}

template <typename Cache, int HD, int K, int Warps>
struct AttentionPackedTile {
    static constexpr int KWidth = kv_q4_plane<false, Cache> ? HD / 2 : HD;
    static constexpr int VWidth = kv_q4_plane<true, Cache> ? HD / 2 : HD;
    static constexpr int ScaleWidth = HD / 16;
    static constexpr int KeyBytes = K * (KWidth + ScaleWidth);
    static constexpr int Bytes = KeyBytes + K * (VWidth + ScaleWidth);

    template <int Width, bool Tail>
    __device__ static void copy_plane(uint8_t* dst, const uint8_t* src, int elements, int row, int valid_rows) {
        const auto tid = threadIdx.x;
        const auto* payload = src + row * Width;
        #pragma unroll
        for (int i = 0; i < K * Width / 16; i += 32 * Warps) {
            const int at = 16 * (i + tid);
            if (at < K * Width)
                attention_copy_16(dst + at, payload + at, !Tail || at < valid_rows * Width ? 16 : 0);
        }
        const auto* scales = src + elements / (HD / Width) + row * ScaleWidth;
        auto* staged_scales = dst + K * Width;
        if (16 * tid < K * ScaleWidth) {
            // An HD128 scale vector is eight bytes; the final copy can contain one live row.
            const int bytes = Tail ? max(0, min(16, valid_rows * ScaleWidth - 16 * int(tid))) : 16;
            attention_copy_16(staged_scales + 16 * tid, scales + 16 * tid, bytes);
        }
    }

    __device__ static void copy(uint8_t* dst, CudaKvView cache, int base, int first, int last, int head) {
        static_assert(kKvPageTokens % K == 0 && Bytes % 16 == 0);
        const auto* page = cache.pages[base / kKvPageTokens];
        const int row = kv_packed_row(base, head);
        if (base >= first && base + K - 1 <= last) {
            copy_plane<KWidth, false>(dst, page, cache.elements, row, K);
            copy_plane<VWidth, false>(dst + KeyBytes, page + cache.plane_bytes, cache.elements, row, K);
        } else {
            const int count = last - base + 1;
            // Do not read a partially filled page on either edge of a sliding window.
            const int skip = max(0, first - base);
            if (!skip) {
                copy_plane<KWidth, true>(dst, page, cache.elements, row, count);
                copy_plane<VWidth, true>(dst + KeyBytes, page + cache.plane_bytes, cache.elements, row, count);
            } else {
                auto edge = [&]<int Width>(uint8_t* to, const uint8_t* from) {
                    for (int i = threadIdx.x; i < K * Width / 16; i += 32 * Warps) {
                        const int at = i * 16, r = at / Width;
                        attention_copy_16(to + at, from + row * Width + at, r >= skip && r < count ? 16 : 0);
                    }
                    const auto* scales = from + cache.elements / (HD / Width) + row * ScaleWidth;
                    for (int i = threadIdx.x; i < K * ScaleWidth / 8; i += 32 * Warps) {
                        const int at = i * 8, r = at / ScaleWidth;
                        const auto addr = static_cast<unsigned>(__cvta_generic_to_shared(to + K * Width + at));
                        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
                            :: "r"(addr), "l"(scales + at), "r"(r >= skip && r < count ? 8 : 0) : "memory");
                    }
                };
                edge.template operator()<KWidth>(dst, page);
                edge.template operator()<VWidth>(dst + KeyBytes, page + cache.plane_bytes);
            }
        }
        attention_commit();
    }

    __device__ static void unpack(half* dst, const uint8_t* src) {
        constexpr int Elements = K * HD, Columns = HD / 8, RowsPerStep = 32 * Warps / Columns;
        const int d = threadIdx.x % Columns * 8;
        #pragma unroll 1
        for (int r = threadIdx.x / Columns; r < K; r += RowsPerStep) {
            const int offset = attention_offset<HD>(r, d);
            attention_stage_kv_row<HD, Cache, false>(dst + offset, src, Elements, r, d, true);
            attention_stage_kv_row<HD, Cache, true>(dst + Elements + offset, src + KeyBytes, Elements, r, d, true);
        }
    }

    __device__ static void unpack_value_residual(half* dst, const uint8_t* src) {
        constexpr int Elements = K * HD, Columns = HD / 8, RowsPerStep = 32 * Warps / Columns;
        const int d = threadIdx.x % Columns * 8;
        #pragma unroll 1
        for (int r = threadIdx.x / Columns; r < K; r += RowsPerStep) {
            attention_stage_kv_row<HD, Cache, true, true>(dst + attention_offset<HD>(r, d),
                src + KeyBytes, Elements, r, d, true);
        }
    }
};

template <bool Transpose = false>
__device__ __forceinline__ uint4 attention_load_x4(const half* ptr) {
    uint4 a;
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    if constexpr (Transpose) {
        asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr));
    } else {
        asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr));
    }
    return a;
}

__device__ __forceinline__ float attention_exp2(float x) {
    float value;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(value) : "f"(x));
    return value;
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

template <int HD, int Warps, typename Cache>
struct OnlineAttentionTile {
    static constexpr bool HalfAsync = std::is_same_v<Cache, half> && HD != 512;
    static constexpr bool PackedAsync = kv_block_packed<Cache> && HD >= 128;
    // Pair warps for wide heads. Both compute the same scores, but each keeps
    // only half of the FP32 output accumulators and shares the staged K/V.
    static constexpr int ValueSlices = HD == 512 ? 2 : 1;
    static constexpr int Q = 16 * Warps / ValueSlices, K = std::max(16, 4096 / HD);
    static constexpr int Stage = 2 * K * HD;
    using Packed = AttentionPackedTile<Cache, HD, K, Warps>;
    // HD256 borrows the first K/V stage for the register-backed half of Q.
    static constexpr int SharedQ = HD == 512 ? HD : HD == 256 && (HalfAsync || PackedAsync) ? HD / 2 : 0;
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
__device__ __forceinline__ void gqa_prefill_online(const float* q, int q_stride, CudaKvView cache, float* out,
                                                  int rows, int nq, int nkv, int start, float scale, half* sh,
                                                  int sliding_window, float2* stats = nullptr,
                                                  const int* image_bounds = nullptr) {
    using Tile = OnlineAttentionTile<HD, Warps, Cache>;
    constexpr int Q = Tile::Q, K = Tile::K, SharedQ = Tile::SharedQ;
    constexpr int ValueFragments = HD / (8 * Tile::ValueSlices);
    // Wide mixed KV uses the first-order half rounding terms of P times V.
    constexpr bool CompensatePV = HD == 512 && std::is_same_v<Cache, uint8_t>;
    auto* const kv = sh + Q * SharedQ;
    constexpr bool HalfQK = HD == 256;
    constexpr bool PairLoad = (HalfQK && (Tile::HalfAsync || Tile::PackedAsync)) || HD == 512;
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
    int last = last_query;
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
    int last0 = start + min(j0, end - 1) / group, last1 = start + min(j1, end - 1) / group;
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
    int warp_last = start + min(warp_first + 15, end - 1) / group;
    int warp_first_key = Windowed ? max(0, start + warp_first / group + 1 - sliding_window) : 0;
    int warp_interior_first = Windowed ? max(0, warp_last + 1 - sliding_window) : 0;
    int warp_interior_last = start + warp_first / group;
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
    auto load = [&](half* stage, int base) {
        attention_stage_kv_tile<Cache, HD, K, Warps>(stage, cache, base, first_key, last, head, nkv);
    };
    auto* sk = kv;
    using Packed = typename Tile::Packed;
    auto* raw_start = reinterpret_cast<uint8_t*>(kv + Tile::Stage);
    auto* raw = raw_start;
    if constexpr (Tile::PackedAsync) {
        if (!Split || start_tile <= through) Packed::copy(raw, cache, start_tile, first_key, last, head);
    } else if constexpr (Tile::HalfAsync) {
        if (!Split || start_tile <= through) {
            load(sk, start_tile);
            attention_wait();
            __syncthreads();
        }
    }
    for (int base = start_tile; base <= through; base += K) {
        const bool more = base + K <= through;
        const auto* current_raw = raw;
        half* next = sk == kv ? kv + Tile::Stage : kv;
        if constexpr (Tile::PackedAsync) {
            // The first barrier completes the copy and protects the previous half tile.
            // The second publishes this tile's shared half fragments to the MMA readers.
            attention_wait();
            __syncthreads();
            auto* next_raw = raw == raw_start ? raw_start + Packed::Bytes : raw_start;
            if (more) Packed::copy(next_raw, cache, base + K, first_key, last, head);
            Packed::unpack(sk, raw);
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
            #pragma unroll (HD == 512 ? 4 : HD / 16)
            for (int d = 0; d < HD / 16; ++d) {
                uint4 a;
                if constexpr (SharedQ == HD) {
                    a = attention_load_x4(sh + attention_offset<HD>(arow, 16 * d + acol));
                } else if constexpr (SharedQ > 0) {
                    a = d < SharedQ / 16
                        ? attention_load_x4(sh + attention_offset<SharedQ>(arow, 16 * d + acol))
                        : query[d - SharedQ / 16];
                } else {
                    a = query[d];
                }
                if constexpr (PairLoad) {
                    // Each pair of eight-key fragments uses one shared-memory load.
                    static_assert(K == 16);
                    const auto b = attention_load_x4(sk + attention_offset<HD>(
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
                        const auto b = attention_load_b<false>(sk + attention_offset<HD>(
                            t * 8 + lane % 8, 16 * d + (lane & 8)));
                        if constexpr (HalfQK) attention_mma_f16(scores[t], a, b);
                        else attention_mma(scores[t], a, b);
                    }
                }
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
        auto accumulate_values = [&](const half* sv, const uint4* weights) {
            if constexpr (PairLoad) {
                // Adjacent output-channel fragments also share one transposed load.
                #pragma unroll
                for (int d = 0; d < ValueFragments; d += 2) {
                    const int channel = 8 * (first_value + d);
                    const auto b = attention_load_x4<true>(sv + attention_offset<HD>(lane % 16, channel + 8 * (lane / 16)));
                    attention_mma(acc[d], weights[0], make_uint2(b.x, b.y));
                    attention_mma(acc[d + 1], weights[0], make_uint2(b.z, b.w));
                }
            } else {
                #pragma unroll
                for (int d = 0; d < ValueFragments; ++d) {
                    #pragma unroll
                    for (int i = 0; i < K / 16; ++i) {
                        const auto b = attention_load_b<true>(sv + attention_offset<HD>(16 * i + lane % 16, 8 * (first_value + d)));
                        attention_mma(acc[d], weights[i], b);
                    }
                }
            }
        };
        if (consume) {
            accumulate_values(sk + K * HD, p);
            if constexpr (CompensatePV) accumulate_values(sk + K * HD, p_error);
        }
        if constexpr (CompensatePV) {
            // Reuse the dead K fragments rather than allocating a third half tile.
            __syncthreads();
            Packed::unpack_value_residual(sk, current_raw);
            __syncthreads();
            if (consume) accumulate_values(sk, p);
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
void k_gqa_prefill_online(const float* q, int q_stride, CudaKvView cache, float* out,
                           int rows, int nq, int nkv, int start, float scale, int sliding_window, const int* image_bounds) {
    extern __shared__ __align__(16) half sh[];
    gqa_prefill_online<HD, Warps, Cache, Windowed, false, ImageMask>(q, q_stride, cache, out,
        rows, nq, nkv, start, scale, sh, sliding_window, nullptr, image_bounds);
}

constexpr int kWideF16Warps = 8;
constexpr int kWideF16Splits = 2;
constexpr int kWideF16HeadDim = 512;
using WideF16Tile = OnlineAttentionTile<kWideF16HeadDim, kWideF16Warps, half>;

template <bool Windowed, bool ImageMask>
__global__ __launch_bounds__(32 * kWideF16Warps)
void k_gqa_prefill_hd512_f16_parts(const float* q, int q_stride, CudaKvView cache, float* partial, float2* stats,
                                   int rows, int nq, int nkv, int start, float scale, int window, const int* image_bounds) {
    extern __shared__ __align__(16) half sh[];
    gqa_prefill_online<kWideF16HeadDim, kWideF16Warps, half, Windowed, true, ImageMask>(q, q_stride, cache, partial,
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
void k_gqa_prefill_online_hd256(const float* q, int q_stride, CudaKvView cache, float* out,
                           int rows, int nq, int nkv, int start, float scale, int sliding_window) {
    extern __shared__ __align__(16) half sh[];
    gqa_prefill_online<HD, Warps, Cache, Windowed>(q, q_stride, cache, out, rows, nq, nkv, start, scale, sh, sliding_window);
}

}  // namespace

static int gqa_effective_decode_splits(int q_heads, int kv_heads, int head_dim, int kv_len_host,
                                int max_splits, bool fixed_splits, bool device_length, bool q8_out,
                                DType kv_dtype, CudaKvView cache, int sliding_window) {
    const int visible = sliding_window > 0 ? std::min(kv_len_host, sliding_window) : kv_len_host;
    if (gqa_long_paged_f16(q_heads / kv_heads, head_dim, visible, max_splits, kv_dtype, cache))
        return select_decode_splits({}, visible, kv_heads, max_splits, true);
    if (!device_length && !fixed_splits && !q8_out)
        return select_decode_splits({}, kv_len_host, kv_heads, max_splits);
    return max_splits;
}

int gqa_paged_decode_row_splits(int q_heads, int kv_heads, int head_dim, int length,
                               int split_capacity, CudaKvView cache, int sliding_window) {
    return gqa_effective_decode_splits(q_heads, kv_heads, head_dim, length, split_capacity,
                                      true, false, false, cache.dtype, cache, sliding_window);
}

GqaDecodeLaunch gqa_splitk_decode_f32(
    const float* q, const void* k_cache, const void* v_cache,
    float* out, float* partial_out, float* partial_ml,
    int num_q_heads, int num_kv_heads, int head_dim,
    const int* kv_len_dev, int kv_len_host, int /*max_seq*/,
    float scale, int max_splits, cudaStream_t stream, bool fixed_splits, DType kv_dtype,
    BlockQ8_1* q8_out, const float* gate, CudaKvView cache, int sliding_window, CudaPagedDecodeBatch batch)
{
    if (batch.rows && (batch.count < 2 || batch.q_stride < int64_t{num_q_heads} * head_dim || !cache.pages ||
        cache.latent || kv_len_dev || (!q8_out && !out) || !partial_out || !partial_ml || max_splits < 1))
        throw std::invalid_argument("Invalid batched paged GQA decode binding");
    const int group = num_q_heads / num_kv_heads;
    const int visible = sliding_window > 0 ? std::min(kv_len_host, sliding_window) : kv_len_host;
    const bool long_paged_f16 = gqa_long_paged_f16(group, head_dim, visible, max_splits, kv_dtype, cache);
    const int num_splits = batch.rows ? max_splits : gqa_effective_decode_splits(num_q_heads, num_kv_heads,
        head_dim, kv_len_host, max_splits, fixed_splits, kv_len_dev != nullptr, q8_out != nullptr, kv_dtype,
        cache, sliding_window);
    if (!batch.rows) batch.count = 1;
    const bool write_partials = num_splits > 1 || q8_out || batch.rows;
    const bool paged_f16 = kv_dtype == DType::F16 && cache.pages;
    const bool grouped_wide = head_dim == 512 && cache.pages &&
        (paged_f16 || kv_dtype == DType::Q8_0 || kv_dtype == DType::K4V4 ||
         kv_dtype == DType::BF16 || kv_dtype == DType::F8_E4M3);
    const bool grouped_kernel = kv_dtype != DType::F32 && num_splits > 1 && group <= 8 &&
        (head_dim == 64 || head_dim == 128 || head_dim == 256 || grouped_wide);
    const bool ordered_k8 = kv_dtype == DType::K8V4 && cache.pages && head_dim == 512 &&
        (num_splits > 1 || q8_out) && group > 1;
    const bool wide_q8 = kv_dtype == DType::Q8_0 && cache.pages && head_dim >= 256 && visible >= 32 * kKvPageTokens;
    const int tile = paged_f16 && grouped_kernel ? (long_paged_f16 ? 32 : head_dim == 512 ? 8 : 16) : 1;
    int threads = std::min(1024, std::max(32, ((head_dim + 31) / 32) * 32));
    size_t smem_bytes = (32 + static_cast<size_t>(head_dim)) * sizeof(float);

    auto launch = [&]<bool Batched, typename Cache>() {
        const auto* keys = static_cast<const Cache*>(k_cache);
        const auto* values = static_cast<const Cache*>(v_cache);
        if constexpr (std::is_same_v<Cache, uint8_t>) {
            if (ordered_k8) {
                auto run = [&]<int Heads>() {
                    constexpr int HD = 512, Stripes = 4;
                    const dim3 grid(num_kv_heads * ((group + Heads - 1) / Heads), num_splits, batch.count);
                    k_gqa_decode_ordered_k8<HD, Heads, Stripes, Batched><<<grid, Heads * HD / Stripes, 0, stream>>>(
                        q, partial_out, partial_ml, num_q_heads, num_kv_heads, kv_len_dev, kv_len_host,
                        scale, num_splits, cache, sliding_window, batch);
                };
                if (group == 2) run.template operator()<2>();
                else run.template operator()<4>();
                return;
            }
        }
        if constexpr (!std::is_same_v<Cache, float>) {
            if (grouped_kernel) {
                const dim3 grid(num_kv_heads, num_splits, batch.count);
                auto grouped = [&]<int HD>() {
                    auto run = [&]<int Warps>() {
                        if constexpr (std::is_same_v<Cache, half>) {
                            if (paged_f16) {
                                if constexpr (HD == 128 && Warps == 4) {
                                    if (long_paged_f16) {
                                        k_gqa_decode_paged_f16<HD, Warps, Batched, 32><<<grid, Warps * 32, 0, stream>>>(
                                            q, partial_out, partial_ml, num_q_heads, num_kv_heads,
                                            kv_len_dev, kv_len_host, scale, num_splits, cache, sliding_window, batch);
                                        return;
                                    }
                                }
                                k_gqa_decode_paged_f16<HD, Warps, Batched><<<grid, Warps * 32, 0, stream>>>(
                                    q, partial_out, partial_ml, num_q_heads, num_kv_heads,
                                    kv_len_dev, kv_len_host, scale, num_splits, cache, sliding_window, batch);
                                return;
                            }
                        }
                        if constexpr (HD != 512 || !std::is_same_v<Cache, half>) {
                            auto tiled = [&]<bool Windowed, bool WideQ8 = false>() {
                                k_gqa_prefill_tiled<HD, Cache, true, Warps, false, Windowed, true, false, false,
                                                    Batched, WideQ8><<<grid, Warps * 32, 0, stream>>>(
                                    q, 0, keys, values, partial_out, 1, num_q_heads, num_kv_heads,
                                    kv_len_host, scale, kv_len_dev, num_splits, partial_ml, cache, sliding_window, nullptr, batch);
                            };
                            if constexpr (std::is_same_v<Cache, int8_t> && HD >= 256) {
                                if (wide_q8) {
                                    if (sliding_window > 0) return tiled.template operator()<true, true>();
                                    return tiled.template operator()<false, true>();
                                }
                            }
                            if (sliding_window > 0) tiled.template operator()<true>();
                            else tiled.template operator()<false>();
                        }
                    };
                    if (group <= 4) run.template operator()<4>();
                    else run.template operator()<8>();
                };
                if (head_dim == 64) grouped.template operator()<64>();
                else if (head_dim == 128) grouped.template operator()<128>();
                else if (head_dim == 256) grouped.template operator()<256>();
                else if constexpr (!std::is_same_v<Cache, uint8_t>) grouped.template operator()<512>();
                return;
            }
        }
        const dim3 grid(num_q_heads, num_splits, batch.count);
        k_gqa_splitk_part1<Cache, Batched><<<grid, threads, smem_bytes, stream>>>(
            q, keys, values, write_partials ? partial_out : out, write_partials ? partial_ml : nullptr,
            num_q_heads, num_kv_heads, head_dim, kv_len_dev, kv_len_host, scale, num_splits, cache, sliding_window, batch);
    };
    auto dispatch = [&]<bool Batched>() {
        if (kv_dtype == DType::K8V4) launch.template operator()<Batched, uint8_t>();
        else if (kv_dtype == DType::Q8_0) launch.template operator()<Batched, int8_t>();
        else if (kv_dtype == DType::F16) launch.template operator()<Batched, half>();
        else if (kv_dtype == DType::K4V4) launch.template operator()<Batched, KvQ4>();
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
    return {num_splits, populated, tile, grouped_kernel || ordered_k8};
}

void gqa_prefill_causal_f32(
    const float* q, const void* k_cache, const void* v_cache, float* out,
    int M, int num_q_heads, int num_kv_heads, int head_dim,
    int start_pos, int /*max_seq*/, float scale, cudaStream_t stream,
    int q_row_stride, DType kv_dtype, CudaKvView cache, int sliding_window, bool causal, const int* image_bounds)
{
    int qs = (q_row_stride > 0) ? q_row_stride : (num_q_heads * head_dim);
    auto launch = [&]<typename Cache>() {
        const auto* keys = static_cast<const Cache*>(k_cache);
        const auto* values = static_cast<const Cache*>(v_cache);
        if (head_dim == 64 || head_dim == 128 || head_dim == 256 || head_dim == 512) {
            const int group = num_q_heads / num_kv_heads;
            const dim3 grid(static_cast<unsigned>((int64_t{M} * group + 7) / 8), num_kv_heads);
            auto tiled = [&]<int HD>() {
                if (image_bounds) {
                    k_gqa_prefill_tiled<HD, Cache, false, 8, false, true, true, true><<<grid, 256, 0, stream>>>(
                        q, qs, keys, values, out, M, num_q_heads, num_kv_heads, start_pos, scale,
                        nullptr, 1, nullptr, cache, sliding_window, image_bounds);
                    return;
                }
                if (!causal) {
                    k_gqa_prefill_tiled<HD, Cache, false, 8, false, false, false><<<grid, 256, 0, stream>>>(
                        q, qs, keys, values, out, M, num_q_heads, num_kv_heads, start_pos, scale,
                        nullptr, 1, nullptr, cache);
                    return;
                }
                if (sliding_window > 0) {
                    k_gqa_prefill_tiled<HD, Cache, false, 8, false, true><<<grid, 256, 0, stream>>>(
                        q, qs, keys, values, out, M, num_q_heads, num_kv_heads, start_pos, scale,
                        nullptr, 1, nullptr, cache, sliding_window);
                    return;
                }
                if constexpr (std::is_same_v<Cache, float> || std::is_same_v<Cache, half>) {
                    if (cache.pages && start_pos + M <= kKvPageTokens) {
                        k_gqa_prefill_tiled<HD, Cache, false, 8, true><<<grid, 256, 0, stream>>>(
                            q, qs, keys, values, out, M, num_q_heads, num_kv_heads, start_pos, scale,
                            nullptr, 1, nullptr, cache);
                        return;
                    }
                }
                k_gqa_prefill_tiled<HD><<<grid, 256, 0, stream>>>(
                    q, qs, keys, values, out, M, num_q_heads, num_kv_heads, start_pos, scale, nullptr, 1, nullptr, cache);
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
    else if (kv_dtype == DType::BF16) launch.template operator()<__nv_bfloat16>();
    else if (kv_dtype == DType::F8_E4M3) launch.template operator()<__nv_fp8_e4m3>();
    else launch.template operator()<float>();
}

void gqa_prefill_online_f32(const float* q, int q_stride, CudaKvView cache, float* out,
                            int rows, int q_heads, int kv_heads, int head_dim, int start_pos,
                            float scale, cudaStream_t stream, int sliding_window, const int* image_bounds) {
    if (rows == 0) return;
    if (head_dim != 64 && head_dim != 128 && head_dim != 256 && head_dim != 512)
        throw std::invalid_argument("Online GQA prefill requires head_dim 64, 128, 256, or 512");
    const int64_t q_width = int64_t{q_heads} * head_dim;
    const int64_t page_elements = int64_t{kKvPageTokens} * kv_heads * head_dim;
    const int64_t last = int64_t{start_pos} + rows - 1;
    if (rows < 0 || start_pos < 0 || q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0 ||
        head_dim <= 0 || q_stride < q_width || !q || !out || !cache.pages || cache.latent ||
        page_elements != cache.elements ||
        cache.plane_bytes != row_nbytes(kv_key_dtype(cache.dtype), cache.elements) ||
        last >= INT_MAX - kKvPageTokens ||
        last / kKvPageTokens >= cache.max_pages)
        throw std::invalid_argument("Invalid online GQA prefill geometry");
    if (reinterpret_cast<uintptr_t>(out) % alignof(float2) != 0)
        throw std::invalid_argument("Online GQA prefill requires an 8-byte-aligned output");
    auto launch = [&]<int HD, int Warps, typename Cache>() {
        if constexpr (std::is_same_v<Cache, half>) {
            if (use_fp32_f16_prefill(cache.dtype, start_pos, rows, image_bounds)) {
                constexpr int staged = 4 * (HD == 512 ? 8 : 16) * HD * sizeof(half);
                const auto grouped_rows = int64_t{rows} * (q_heads / kv_heads);
                const dim3 grid(static_cast<unsigned>((grouped_rows + 7) / 8), kv_heads);
                auto precise = [&]<bool Windowed, bool ImageMask = false>() {
                    k_gqa_prefill_tiled<HD, half, false, 8, false, Windowed, true, ImageMask, true>
                        <<<grid, 256, staged, stream>>>(q, q_stride, nullptr, nullptr, out, rows, q_heads, kv_heads,
                            start_pos, scale, nullptr, 1, nullptr, cache, sliding_window, image_bounds);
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
                    q, q_stride, cache, out, rows, q_heads, kv_heads, start_pos, scale2, sliding_window);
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
                    q, q_stride, cache, out, rows, q_heads, kv_heads, start_pos, scale2, sliding_window, image_bounds);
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
        else if (cache.dtype == DType::BF16) launch.template operator()<HD, Warps, __nv_bfloat16>();
        else if (cache.dtype == DType::F8_E4M3) launch.template operator()<HD, Warps, __nv_fp8_e4m3>();
        else launch.template operator()<HD, Warps, float>();
    };
    if (head_dim == 64) dispatch.template operator()<64, 4>();
    else if (head_dim == 128) dispatch.template operator()<128, 4>();
    else if (head_dim == 256) dispatch.template operator()<256, 4>();
    else if (head_dim == 512) {
        if (cache.dtype == DType::F16) launch.template operator()<512, 2, half>();
        else if (cache.dtype == DType::Q8_0) launch.template operator()<512, 4, int8_t>();
        else if (cache.dtype == DType::K8V4) launch.template operator()<512, 4, uint8_t>();
        else if (cache.dtype == DType::K4V4) launch.template operator()<512, 4, KvQ4>();
        else if (cache.dtype == DType::BF16) launch.template operator()<512, 2, __nv_bfloat16>();
        else if (cache.dtype == DType::F8_E4M3) launch.template operator()<512, 2, __nv_fp8_e4m3>();
        else gqa_prefill_causal_f32(q, nullptr, nullptr, out, rows, q_heads, kv_heads, head_dim, start_pos, 0,
                                   scale, stream, q_stride, cache.dtype, cache, sliding_window, true, image_bounds);
    }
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

}  // namespace fusionrt::cuda_ops
