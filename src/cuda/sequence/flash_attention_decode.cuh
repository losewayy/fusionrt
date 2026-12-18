#pragma once

#include "kv_tile_loader.cuh"

namespace fusionrt::cuda_ops {
namespace {

// Preserve FP32 dequantization of block codecs (especially wide K8/V4).
// Dense scalars stay in their native exact 16-bit representation until read.
template <typename Cache>
using DecodeScalar = std::conditional_t<kv_block_packed<Cache>, float,
    std::conditional_t<std::is_same_v<Cache, __nv_bfloat16>, __nv_bfloat16, half>>;

template <typename T>
__device__ __forceinline__ float2 decode_pair(const T* x) {
    if constexpr (std::is_same_v<T, float>) return *reinterpret_cast<const float2*>(x);
    else if constexpr (std::is_same_v<T, __nv_bfloat16>)
        return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x));
    else return __half22float2(*reinterpret_cast<const half2*>(x));
}

template <int HD, typename Cache, int Warps, int Tile>
__global__ __launch_bounds__(Warps * 32)
void k_gqa_decode_tiles(const float* q, float* out, float* partial_ml,
                        int nq, int nkv, const int* kv_len_dev, int kv_len_host, float scale,
                        int splits, KvTileSource source, int sliding_window, CudaPagedDecodeBatch batch) {
    using Scalar = DecodeScalar<Cache>;
    using Loader = KvTileLoader<HD, Cache, Tile, Warps * 32>;
    constexpr bool Async = Loader::template Async<Scalar>;
    constexpr unsigned mask = 0xffffffffu;
    constexpr int KeyChunk = 16;
    // Interleave four token rows in K so each eight-lane subgroup sees its
    // own bank range. V is row-major for 32 consecutive output channel pairs.
    alignas(16) __shared__ Scalar smem[Async ? 2 : 1][2 * Tile * HD];
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const int group = nq / nkv, groups_per_head = (group + Warps - 1) / Warps;
    const bool shared_verify = !batch.rows && batch.count > 1;
    const int row_idx = shared_verify ? (blockIdx.x % batch.count) : blockIdx.z;
    const int head_block = shared_verify ? (blockIdx.x / batch.count) : blockIdx.x;
    const int head = head_block / groups_per_head, split = blockIdx.y;
    int split_count = splits;
    int kv_len;
    if (batch.rows) {
        const auto row = batch.rows[row_idx];
        if (split >= row.splits) return;
        split_count = row.splits;
        kv_len = row.length;
        source.cache.pages = row.pages;
        q += static_cast<int64_t>(row_idx) * batch.q_stride;
    } else if (shared_verify) {
        kv_len = kv_len_dev ? kv_len_dev[row_idx] : (kv_len_host - (batch.count - 1 - row_idx));
        q += static_cast<int64_t>(row_idx) * batch.q_stride;
    } else kv_len = kv_len_dev ? *kv_len_dev : kv_len_host;
    const int first = sliding_window > 0 ? max(0, kv_len - sliding_window) : 0;
    const int begin = attention_split_tile<Tile>(first, kv_len, split, split_count);
    const int end = attention_split_tile<Tile>(first, kv_len, split + 1, split_count);
    const int local_head = (head_block % groups_per_head) * Warps + warp;
    const bool active = local_head < group;
    const int qh = head * group + local_head;
    float2 query[HD / KeyChunk];
    if (active) {
        const auto* qr = q + static_cast<int64_t>(qh) * HD + 2 * (lane % 8);
        #pragma unroll
        for (int d = 0; d < HD / KeyChunk; ++d)
            query[d] = {qr[KeyChunk * d] * scale, qr[KeyChunk * d + 1] * scale};
    }
    float peak = -INFINITY, mass = 0.0f;
    float2 acc[HD / 64]{};
    auto key_swizzle = [](int col) {
        if constexpr (Loader::Quantized) return ((col / 32) & 3) * 4;
        return 0;
    };
    auto value_col = [](int col) {
        if constexpr (Loader::Quantized) return col ^ (((col / 32) & 7) * 4);
        return col;
    };
    auto load = [&](int stage, int base) {
        auto* keys = smem[stage];
        auto* values = keys + Tile * HD;
        Loader{source, base, first, kv_len, head, nkv}.template stage<Scalar>(
            [&](int r, int d) {
                return keys + r * KeyChunk + d / KeyChunk * Tile * KeyChunk + (d % KeyChunk ^ key_swizzle(d));
            },
            [&](int r, int d) { return values + r * HD + value_col(d); });
    };
    if constexpr (Async) {
        if (begin < end) {
            load(0, begin);
            attention_wait();
            __syncthreads();
        }
    }
    int stage = 0;
    for (int base = begin; base < end; base += Tile) {
        const bool more = base + Tile < end;
        if constexpr (Async) {
            if (more) load(stage ^ 1, base + Tile);
        } else {
            load(0, base);
            __syncthreads();
        }
        if (active) {
            const auto* keys = smem[stage];
            const auto* values = keys + Tile * HD;
            float score = -INFINITY;
            #pragma unroll
            for (int t = 0; t < Tile; t += 4) {
                const auto* key = keys + (t + lane / 8) * KeyChunk;
                float x = 0.0f, y = 0.0f;
                #pragma unroll
                for (int d = 0; d < HD / KeyChunk; ++d) {
                    const int col = (2 * (lane % 8)) ^ key_swizzle(d * KeyChunk);
                    const auto k = decode_pair(key + d * Tile * KeyChunk + col);
                    x = fmaf(query[d].x, k.x, x);
                    y = fmaf(query[d].y, k.y, y);
                }
                float dot = x + y;
                #pragma unroll
                for (int step = 4; step > 0; step >>= 1) dot += __shfl_xor_sync(mask, dot, step);
                if (lane % 8 == t / 4) score = dot;
            }
            const int token = base + 4 * (lane % 8) + lane / 8;
            if (token < first || token >= kv_len) score = -INFINITY;
            const float next = attention_warp_max(fmaxf(score, peak));
            const float keep = peak == next ? 1.0f : expf(peak - next);
            const float p = score != -INFINITY ? expf(score - next) : 0.0f;
            mass = fmaf(keep, mass, warp_reduce_sum(p));
            peak = next;
            #pragma unroll
            for (auto& a : acc) a = {a.x * keep, a.y * keep};
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                const float w = __shfl_sync(mask, p, 8 * (t % 4) + t / 4);
                #pragma unroll
                for (int d = 0; d < HD / 64; ++d) {
                    const auto v = decode_pair(values + t * HD + value_col(d * 64 + 2 * lane));
                    acc[d] = {fmaf(w, v.x, acc[d].x), fmaf(w, v.y, acc[d].y)};
                }
            }
        }
        if (more) {
            if constexpr (Async) {
                attention_wait();
                stage ^= 1;
            }
            __syncthreads();
        }
    }
    if (active) {
        const int64_t row = (static_cast<int64_t>(row_idx) * nq + qh) * splits + split;
        float inv = 1.f;
        if (partial_ml) {
            if (lane == 0) {
                partial_ml[2 * row] = peak;
                partial_ml[2 * row + 1] = mass;
            }
        } else {
            mass = __shfl_sync(mask, mass, 0);
            inv = mass > 0.f ? 1.f / mass : 0.f;
        }
        auto* dst = out + row * HD + 2 * lane;
        #pragma unroll
        for (int d = 0; d < HD / 64; ++d) {
            dst[64 * d] = acc[d].x * inv;
            dst[64 * d + 1] = acc[d].y * inv;
        }
    }
}

}  // namespace
}  // namespace fusionrt::cuda_ops
