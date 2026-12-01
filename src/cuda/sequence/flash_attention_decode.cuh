#pragma once

#include "attention_common.cuh"

namespace fusionrt::cuda_ops {
namespace {

template <int HD, int Tile, int Threads, bool PackedKeys>
__device__ __forceinline__ void stage_decode_f16(half2* keys, half2* values, CudaKvView cache,
                                                 int base, int first, int last, int head, int heads) {
    static_assert(kKvPageTokens % Tile == 0);
    constexpr int KeyRowStride = PackedKeys ? 8 : HD / 2 + 8;
    constexpr int VStride = HD / 2, Chunks = HD / 8;
    const auto* page = cache.pages[base / kKvPageTokens];
    const auto* k = reinterpret_cast<const half*>(page);
    const auto* v = reinterpret_cast<const half*>(page + cache.plane_bytes);
    const int col = threadIdx.x % Chunks;
    const int offset = ((base % kKvPageTokens) * heads + head) * HD + col * 8;
    // Packed K stores eight half2 channels of each token together. Four
    // successive tokens then fill the banks without the row padding.
    const int key_col = PackedKeys ? (col / 2) * Tile * 8 + (col % 2) * 4 : col * 4;
    #pragma unroll 1
    for (int row = threadIdx.x / Chunks; row < Tile; row += Threads / Chunks) {
        const int token = base + row;
        const int off = offset + row * heads * HD;
        const int bytes = token >= first && token < last ? 16 : 0;
        attention_copy_16<true>(keys + row * KeyRowStride + key_col, k + off, bytes);
        attention_copy_16<true>(values + row * VStride + col * 4, v + off, bytes);
    }
    attention_commit();
}

template <int HD, int Warps, bool Batched, int Tile = (HD == 512 ? 8 : 16)>
__global__ __launch_bounds__(Warps * 32)
void k_gqa_decode_paged_f16(const float* q, float* partial_out, float* partial_ml,
                            int nq, int nkv, const int* kv_len_dev, int kv_len_host, float scale,
                            int splits, CudaKvView cache, int sliding_window, CudaPagedDecodeBatch batch) {
    constexpr unsigned mask = 0xffffffffu;
    constexpr int VStride = HD / 2;
    constexpr bool PackedKeys = HD >= 256 || Tile == 32;
    constexpr int KeyRowStride = PackedKeys ? 8 : VStride + 8;
    constexpr int KeyChannelStride = PackedKeys ? Tile * 8 : 8;
    constexpr int KeyElements = Tile * (VStride + (PackedKeys ? 0 : 8));
    alignas(16) __shared__ half2 smem[2][KeyElements + Tile * VStride];
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const int head = blockIdx.x, split = blockIdx.y, group = nq / nkv;
    int split_count = splits;
    int kv_len;
    if constexpr (Batched) {
        const auto row = batch.rows[blockIdx.z];
        if (split >= row.splits) return;
        split_count = row.splits;
        kv_len = row.length;
        cache.pages = row.pages;
        q += static_cast<int64_t>(blockIdx.z) * batch.q_stride;
    } else kv_len = kv_len_dev ? *kv_len_dev : kv_len_host;
    const int first = sliding_window > 0 ? max(0, kv_len - sliding_window) : 0;
    const int begin = attention_split_tile<Tile>(first, kv_len, split, split_count);
    const int end = attention_split_tile<Tile>(first, kv_len, split + 1, split_count);
    const bool active = warp < group;
    const int qh = head * group + warp;
    float2 query[HD / 16];
    if (active) {
        const auto* qr = q + static_cast<int64_t>(qh) * HD + 2 * (lane % 8);
        #pragma unroll
        for (int d = 0; d < HD / 16; ++d)
            query[d] = {qr[16 * d] * scale, qr[16 * d + 1] * scale};
    }
    float peak = -INFINITY, mass = 0.0f;
    float2 out[HD / 64]{};
    auto load = [&](int stage, int base) {
        stage_decode_f16<HD, Tile, Warps * 32, PackedKeys>(
            smem[stage], smem[stage] + KeyElements, cache, base, first, kv_len, head, nkv);
    };
    if (begin < end) {
        load(0, begin);
        attention_wait();
        __syncthreads();
    }
    int stage = 0;
    for (int base = begin; base < end; base += Tile, stage ^= 1) {
        const bool more = base + Tile < end;
        if (more) load(stage ^ 1, base + Tile);
        if (active) {
            const auto* keys = smem[stage];
            const auto* values = keys + KeyElements;
            float score = -INFINITY;
            #pragma unroll
            for (int t = 0; t < Tile; t += 4) {
                const auto* key = keys + (t + lane / 8) * KeyRowStride + lane % 8;
                float x = 0.0f, y = 0.0f;
                #pragma unroll
                for (int d = 0; d < HD / 16; ++d) {
                    const auto k = __half22float2(key[d * KeyChannelStride]);
                    x = fmaf(query[d].x, k.x, x);
                    y = fmaf(query[d].y, k.y, y);
                }
                float dot = x + y;
                #pragma unroll
                for (int step = 4; step > 0; step >>= 1)
                    dot += __shfl_xor_sync(mask, dot, step);
                // The eight lanes already hold the same dot product. One
                // of them keeps this score for the softmax and PV broadcast.
                if (lane % 8 == t / 4) score = dot;
            }
            const int token = base + 4 * (lane % 8) + lane / 8;
            if (token < first || token >= kv_len) score = -INFINITY;
            float next = fmaxf(score, peak);
            if constexpr (PackedKeys) {
                #pragma unroll
                for (int step = 16; step > 0; step >>= 1)
                    next = fmaxf(next, __shfl_xor_sync(mask, next, step));
            } else {
                next = attention_warp_max(next);
            }
            const float keep = peak == next ? 1.0f : expf(peak - next);
            const float p = score != -INFINITY ? expf(score - next) : 0.0f;
            mass = fmaf(keep, mass, warp_reduce_sum(p));
            peak = next;
            #pragma unroll
            for (auto& a : out) a = {a.x * keep, a.y * keep};
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                const float w = __shfl_sync(mask, p, 8 * (t % 4) + t / 4);
                #pragma unroll
                for (int d = 0; d < HD / 64; ++d) {
                    const auto v = __half22float2(values[t * VStride + d * 32 + lane]);
                    out[d] = {fmaf(w, v.x, out[d].x), fmaf(w, v.y, out[d].y)};
                }
            }
        }
        if (more) {
            attention_wait();
            __syncthreads();
        }
    }
    if (active) {
        const int64_t row = (static_cast<int64_t>(Batched ? blockIdx.z : 0) * nq + qh) * splits + split;
        if (lane == 0) {
            partial_ml[2 * row] = peak;
            partial_ml[2 * row + 1] = mass;
        }
        auto* dst = partial_out + row * HD + 2 * lane;
        #pragma unroll
        for (int d = 0; d < HD / 64; ++d) {
            dst[64 * d] = out[d].x;
            dst[64 * d + 1] = out[d].y;
        }
    }
}

// Packed planes are head-major. Use aligned vector loads within each
// quantization block; split the vectors for small mixed tiles to keep more
// loader lanes busy.
template <int HD, int Tile, int Threads, bool OrderedKeys = false>
__device__ __forceinline__ void stage_decode_k8v4(float (*keys)[HD + (OrderedKeys ? 0 : 8)], float (*values)[HD],
                                                 CudaKvView cache, int base, int count, int head) {
    static_assert(HD % 32 == 0);
    constexpr int Vec = !OrderedKeys && Tile * HD <= Threads * 16 ? 8 : 16;
    using Load = std::conditional_t<Vec == 8, uint2, uint4>;
    for (int i = threadIdx.x; i < Tile * HD / Vec; i += Threads) {
        const int r = i / (HD / Vec), d = (i % (HD / Vec)) * Vec;
        const int pos = base + min(r, count - 1);
        const int row = kv_packed_row(pos, head);
        const auto* page = cache.pages[pos / kKvPageTokens];
        const auto* v = page + cache.plane_bytes;
        const int block = row * (HD / 32) + d / 32;
        const float dk = __half2float(reinterpret_cast<const half*>(page + cache.elements)[block]);
        const float dv = __half2float(reinterpret_cast<const half*>(v + cache.elements / 2)[block]);
        const Load kbytes = *reinterpret_cast<const Load*>(page + row * HD + d);
        const int v_offset = row * (HD / 2) + d / 32 * 16 + d % 16;
        const Load vbytes = *reinterpret_cast<const Load*>(v + v_offset);
        const int shift = (d & 16) / 4;
        const auto* k = reinterpret_cast<const int8_t*>(&kbytes);
        const auto* b = reinterpret_cast<const uint8_t*>(&vbytes);
        #pragma unroll
        for (int j = 0; j < Vec; j += 4) {
            const int col = d + j;
            // Transpose four neighboring 32-channel stripes into groups
            // of eight consecutive lanes, one bank per lane on the QK read.
            const int kc = OrderedKeys ? col / 128 * 128 + col % 32 / 8 * 32 + col % 128 / 32 * 8 + col % 8 : col;
            const auto decode_v = [&](int x) { return float(((b[x] >> shift) & 15) - 8) * dv; };
            *reinterpret_cast<float4*>(keys[r] + kc) =
                {k[j] * dk, k[j + 1] * dk, k[j + 2] * dk, k[j + 3] * dk};
            *reinterpret_cast<float4*>(values[r] + col) =
                {decode_v(j), decode_v(j + 1), decode_v(j + 2), decode_v(j + 3)};
        }
    }
}

}  // namespace
}  // namespace fusionrt::cuda_ops
