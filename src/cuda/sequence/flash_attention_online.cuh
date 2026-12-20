#pragma once

#include "flash_attention.h"
#include "fusionrt/cuda/check.h"
#include "attention_mma.cuh"
#include "flash_attention_decode.cuh"

#include "../context_id.h"

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <type_traits>

namespace fusionrt::cuda_ops::flash_detail {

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

// k_gqa_merge_wide_f16_prefill lives in flash_attention_online_fp.cu.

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


template <int HD, int Warps, typename Cache>
inline void launch_gqa_prefill_online_typed(
    const float* q, int q_stride, const KvTileSource& source, float* out,
    int rows, int q_heads, int kv_heads, int start_pos, float scale2,
    int sliding_window, const int* image_bounds, bool causal, cudaStream_t stream) {
    constexpr int Q = OnlineAttentionTile<HD, Warps, Cache>::Q;
    constexpr size_t bytes = OnlineAttentionTile<HD, Warps, Cache>::Bytes;
    const int64_t queries = int64_t{rows} * (q_heads / kv_heads);
    const int64_t tiles = (queries + Q - 1) / Q;
    if (tiles > 65535) throw std::invalid_argument("Online GQA prefill exceeds the CUDA grid Y limit");
    const dim3 grid(kv_heads, static_cast<unsigned>(tiles));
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
}

void gqa_prefill_online_quant8(
    DType dtype, int head_dim, const float* q, int q_stride,
    CudaKvView cache, const void* k_cache, const void* v_cache, int64_t plane_elements, float* out,
    int rows, int q_heads, int kv_heads, int start_pos, float scale2,
    int sliding_window, const int* image_bounds, bool causal, cudaStream_t stream);

void gqa_prefill_online_quant4(
    DType dtype, int head_dim, const float* q, int q_stride,
    CudaKvView cache, const void* k_cache, const void* v_cache, int64_t plane_elements, float* out,
    int rows, int q_heads, int kv_heads, int start_pos, float scale2,
    int sliding_window, const int* image_bounds, bool causal, cudaStream_t stream);

}  // namespace fusionrt::cuda_ops::flash_detail
