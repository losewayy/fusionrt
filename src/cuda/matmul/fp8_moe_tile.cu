#include "fp8_moe_tile.cuh"
#include "../epilogue/epilogue_common.cuh"
#include "fusionrt/cuda_context.h"
#include "fusionrt/weight_codec.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace fusionrt::cuda_ops {
namespace {

constexpr int kMaxRoutes = 64;
constexpr int kRouteTile = 8;

struct Fp8TilePlan {
    int32_t* group_slot;    // [max_groups] resident slot for group g
    int32_t* group_expert;  // [max_groups] original expert id for group g (for scales)
    uint64_t* group_mask;   // [max_groups] 64-bit route membership bitmap
    uint8_t* is_hot;        // [n_routes] 1 if route r maps to a resident slot
    int32_t* n_groups;      // [1] count of unique resident slots
};

__host__ __device__ __forceinline__ size_t channel_fp8_planar_bytes(size_t rows, size_t cols) {
    return rows * cols + ((rows * sizeof(float) + 127u) & ~size_t{127});
}

__device__ __forceinline__ size_t fp8_row_bytes(DType fmt, int cols) {
    if (fmt == DType::F8_E4M3_SCALED) {
        return static_cast<size_t>(cols / 128) * 132u;
    }
    return static_cast<size_t>(cols);
}

// 1-CTA device-side expert deduplicator for n_routes <= 64.
// Deduplicates by resident slot with no upper bound on num_experts.
__global__ void __launch_bounds__(64)
k_fp8_moe_plan(const int32_t* __restrict__ topk_idx,
               int n_routes, int num_experts,
               int first_expert, int resident,
               const int32_t* __restrict__ expert_to_slot,
               Fp8TilePlan P) {
    __shared__ int32_t s_slot[kMaxRoutes];
    __shared__ int32_t s_eid[kMaxRoutes];
    __shared__ int32_t s_w0_total;

    const int r = threadIdx.x;
    if (r < n_routes) {
        const int32_t eid = topk_idx[r];
        int32_t slot = -1;
        if (eid >= 0 && eid < num_experts) {
            const int32_t raw = expert_to_slot ? expert_to_slot[eid] : eid;
            const int32_t mapped = raw - first_expert;
            if (mapped >= 0 && mapped < resident) slot = mapped;
        }
        s_slot[r] = slot;
        s_eid[r] = (slot >= 0) ? eid : -1;
        P.is_hot[r] = (slot >= 0) ? 1u : 0u;
    } else {
        s_slot[r] = -1;
        s_eid[r] = -1;
    }
    __syncthreads();

    int is_first = 0;
    uint64_t mask = 0;
    const int32_t my_slot = s_slot[r];
    if (r < n_routes && my_slot >= 0) {
        is_first = 1;
        for (int j = 0; j < r; ++j) {
            if (s_slot[j] == my_slot) {
                is_first = 0;
                break;
            }
        }
        if (is_first) {
            for (int j = r; j < n_routes; ++j) {
                if (s_slot[j] == my_slot) {
                    mask |= (uint64_t{1} << j);
                }
            }
        }
    }

    const int lane = r & 31;
    const int wid = r >> 5;
    int inc = is_first;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) inc += v;
    }
    if (wid == 0 && lane == 31) s_w0_total = inc;
    __syncthreads();

    if (is_first) {
        const int gi = (wid == 0 ? 0 : s_w0_total) + inc - 1;
        P.group_slot[gi] = my_slot;
        P.group_expert[gi] = s_eid[r];
        P.group_mask[gi] = mask;
    }
    if (r == 63) {
        *P.n_groups = s_w0_total + inc;
    }
}

template <DType Fmt, bool Gelu, bool PlanarChannelFp8 = false>
__global__ void __launch_bounds__(256)
k_fp8_moe_gate_up(const float* __restrict__ x,
                  const uint8_t* __restrict__ gate_w,
                  const uint8_t* __restrict__ up_w,
                  const float* __restrict__ gate_scale,
                  const float* __restrict__ up_scale,
                  Fp8TilePlan P,
                  float* __restrict__ H_out,
                  int hidden, int inter, int top_k,
                  size_t gate_stride = 0, size_t up_stride = 0) {
    static_assert(!PlanarChannelFp8 || Fmt == DType::F8_E4M3_SCALED);
    const int g = blockIdx.y;
    if (g >= *P.n_groups) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * 8 + warp;
    if (c >= inter) return;

    const int32_t slot = P.group_slot[g];
    const int32_t eid = P.group_expert[g];
    const uint64_t full_mask = P.group_mask[g];
    const uint8_t* g_row = nullptr;
    const uint8_t* u_row = nullptr;
    float g_ch_scale = 1.0f;
    float u_ch_scale = 1.0f;
    if constexpr (PlanarChannelFp8) {
        const size_t g_exp_bytes = gate_stride ? gate_stride
            : channel_fp8_planar_bytes(static_cast<size_t>(up_w ? inter : 2 * inter), static_cast<size_t>(hidden));
        const uint8_t* g_expert = gate_w + static_cast<size_t>(slot) * g_exp_bytes;
        g_row = g_expert + static_cast<size_t>(c) * hidden;
        if (up_w) {
            const size_t u_exp_bytes = up_stride ? up_stride
                : channel_fp8_planar_bytes(static_cast<size_t>(inter), static_cast<size_t>(hidden));
            const uint8_t* u_expert = up_w + static_cast<size_t>(slot) * u_exp_bytes;
            u_row = u_expert + static_cast<size_t>(c) * hidden;
            g_ch_scale = __ldg(reinterpret_cast<const float*>(g_expert + static_cast<size_t>(inter) * hidden) + c);
            u_ch_scale = __ldg(reinterpret_cast<const float*>(u_expert + static_cast<size_t>(inter) * hidden) + c);
        } else {
            u_row = g_expert + static_cast<size_t>(inter + c) * hidden;
            const float* scales = reinterpret_cast<const float*>(g_expert + static_cast<size_t>(2 * inter) * hidden);
            g_ch_scale = __ldg(scales + c);
            u_ch_scale = __ldg(scales + inter + c);
        }
    } else {
        (void)gate_stride;
        (void)up_stride;
        const size_t row_bytes = fp8_row_bytes(Fmt, hidden);
        const size_t gate_row = static_cast<size_t>(up_w ? slot : 2 * slot) * inter + c;
        g_row = gate_w + gate_row * row_bytes;
        u_row = up_w
            ? (up_w + gate_row * row_bytes)
            : (gate_w + (gate_row + static_cast<size_t>(inter)) * row_bytes);
    }

    const float gs_e = gate_scale ? gate_scale[eid] : 1.0f;
    const float us_e = up_scale ? up_scale[eid] : 1.0f;

    uint64_t rem = full_mask;
    while (rem != 0) {
        int r_idx[kRouteTile];
        const float* xp[kRouteTile];
        int cnt = 0;
#pragma unroll
        for (int t = 0; t < kRouteTile; ++t) {
            if (rem == 0) break;
            const int r = __ffsll(static_cast<long long>(rem)) - 1;
            rem &= (rem - 1);
            r_idx[t] = r;
            xp[t] = x + static_cast<size_t>(r / top_k) * hidden;
            ++cnt;
        }

        float g_acc[kRouteTile] = {};
        float u_acc[kRouteTile] = {};

        if constexpr (PlanarChannelFp8) {
            int base = 0;
            if (((reinterpret_cast<uintptr_t>(g_row) | reinterpret_cast<uintptr_t>(u_row)) & 15u) == 0u) {
                for (; base + 512 <= hidden; base += 512) {
                    const uint4 gq = __ldg(reinterpret_cast<const uint4*>(g_row + base + lane * 16));
                    const uint4 uq = __ldg(reinterpret_cast<const uint4*>(u_row + base + lane * 16));
                    const uint32_t gw_u32[4]{gq.x, gq.y, gq.z, gq.w};
                    const uint32_t uw_u32[4]{uq.x, uq.y, uq.z, uq.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float4 gw = codec_detail::fp8x4_to_float4<DType::F8_E4M3>(gw_u32[j]);
                        const float4 uw = codec_detail::fp8x4_to_float4<DType::F8_E4M3>(uw_u32[j]);
                        const int col = base + lane * 16 + j * 4;
                        for (int t = 0; t < cnt; ++t) {
                            const float4 a = __ldg(reinterpret_cast<const float4*>(xp[t] + col));
                            g_acc[t] = __fadd_rn(g_acc[t], codec_detail::fp8x4_dot(a, gw));
                            u_acc[t] = __fadd_rn(u_acc[t], codec_detail::fp8x4_dot(a, uw));
                        }
                    }
                }
            }
            for (; base + 128 <= hidden; base += 128) {
                const uint32_t g_word = (reinterpret_cast<uintptr_t>(g_row + base + lane * 4) & 3u) == 0u
                    ? __ldg(reinterpret_cast<const uint32_t*>(g_row + base + lane * 4))
                    : codec_detail::le32(g_row + base + lane * 4);
                const uint32_t u_word = (reinterpret_cast<uintptr_t>(u_row + base + lane * 4) & 3u) == 0u
                    ? __ldg(reinterpret_cast<const uint32_t*>(u_row + base + lane * 4))
                    : codec_detail::le32(u_row + base + lane * 4);
                const float4 gw = codec_detail::fp8x4_to_float4<DType::F8_E4M3>(g_word);
                const float4 uw = codec_detail::fp8x4_to_float4<DType::F8_E4M3>(u_word);
                const int col = base + lane * 4;
                for (int t = 0; t < cnt; ++t) {
                    const float4 a = __ldg(reinterpret_cast<const float4*>(xp[t] + col));
                    g_acc[t] = __fadd_rn(g_acc[t], codec_detail::fp8x4_dot(a, gw));
                    u_acc[t] = __fadd_rn(u_acc[t], codec_detail::fp8x4_dot(a, uw));
                }
            }
        } else if constexpr (Fmt == DType::F8_E4M3_SCALED) {
            const int n_blocks = hidden / 128;
            for (int blk = 0; blk < n_blocks; ++blk) {
                const uint8_t* gb = g_row + static_cast<size_t>(blk) * 132u;
                const uint8_t* ub = u_row + static_cast<size_t>(blk) * 132u;
                const float gs = codec_detail::float_bits(codec_detail::le32(gb + 128));
                const float us = codec_detail::float_bits(codec_detail::le32(ub + 128));
                const float4 gw = codec_detail::fp8x4_to_float4<DType::F8_E4M3>(
                    codec_detail::le32(gb + lane * 4));
                const float4 uw = codec_detail::fp8x4_to_float4<DType::F8_E4M3>(
                    codec_detail::le32(ub + lane * 4));
                const float4 gws = make_float4(gw.x * gs, gw.y * gs, gw.z * gs, gw.w * gs);
                const float4 uws = make_float4(uw.x * us, uw.y * us, uw.z * us, uw.w * us);
                const int col = blk * 128 + lane * 4;
                for (int t = 0; t < cnt; ++t) {
                    const float4 a = __ldg(reinterpret_cast<const float4*>(xp[t] + col));
                    g_acc[t] = __fadd_rn(g_acc[t], codec_detail::fp8x4_dot(a, gws));
                    u_acc[t] = __fadd_rn(u_acc[t], codec_detail::fp8x4_dot(a, uws));
                }
            }
        } else {
            int base = 0;
            for (; base + 128 <= hidden; base += 128) {
                const float4 gw = codec_detail::fp8x4_to_float4<Fmt>(
                    codec_detail::le32(g_row + base + lane * 4));
                const float4 uw = codec_detail::fp8x4_to_float4<Fmt>(
                    codec_detail::le32(u_row + base + lane * 4));
                const int col = base + lane * 4;
                for (int t = 0; t < cnt; ++t) {
                    const float4 a = __ldg(reinterpret_cast<const float4*>(xp[t] + col));
                    g_acc[t] = __fadd_rn(g_acc[t], codec_detail::fp8x4_dot(a, gw));
                    u_acc[t] = __fadd_rn(u_acc[t], codec_detail::fp8x4_dot(a, uw));
                }
            }
            for (int col = base + lane; col < hidden; col += 32) {
                const float gw = codec_detail::fp8_value<Fmt>(g_row[col]);
                const float uw = codec_detail::fp8_value<Fmt>(u_row[col]);
                for (int t = 0; t < cnt; ++t) {
                    const float a = __ldg(xp[t] + col);
                    g_acc[t] += a * gw;
                    u_acc[t] += a * uw;
                }
            }
        }

        for (int t = 0; t < cnt; ++t) {
            float gv = warp_reduce_sum(g_acc[t]);
            float uv = warp_reduce_sum(u_acc[t]);
            if (lane == 0) {
                if constexpr (PlanarChannelFp8) {
                    gv *= g_ch_scale;
                    uv *= u_ch_scale;
                }
                if (gate_scale) gv *= gs_e;
                if (up_scale) uv *= us_e;
                H_out[static_cast<size_t>(r_idx[t]) * inter + c] = gated_activation<Gelu>(gv, uv);
            }
        }
    }
}

template <DType Fmt, bool PlanarChannelFp8 = false>
__global__ void __launch_bounds__(256)
k_fp8_moe_down(const float* __restrict__ H_in,
               const uint8_t* __restrict__ down_w,
               const float* __restrict__ topk_weight,
               Fp8TilePlan P,
               float* __restrict__ parts,
               int hidden, int inter,
               size_t down_stride = 0) {
    static_assert(!PlanarChannelFp8 || Fmt == DType::F8_E4M3_SCALED);
    const int g = blockIdx.y;
    if (g >= *P.n_groups) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * 8 + warp;
    if (col >= hidden) return;

    const int32_t slot = P.group_slot[g];
    const uint64_t full_mask = P.group_mask[g];
    const uint8_t* d_row = nullptr;
    float d_ch_scale = 1.0f;
    if constexpr (PlanarChannelFp8) {
        const size_t d_exp_bytes = down_stride ? down_stride
            : channel_fp8_planar_bytes(static_cast<size_t>(hidden), static_cast<size_t>(inter));
        const uint8_t* d_expert = down_w + static_cast<size_t>(slot) * d_exp_bytes;
        d_row = d_expert + static_cast<size_t>(col) * inter;
        d_ch_scale = __ldg(reinterpret_cast<const float*>(d_expert + static_cast<size_t>(hidden) * inter) + col);
    } else {
        (void)down_stride;
        const size_t row_bytes = fp8_row_bytes(Fmt, inter);
        d_row = down_w + (static_cast<size_t>(slot) * hidden + col) * row_bytes;
    }

    uint64_t rem = full_mask;
    while (rem != 0) {
        int r_idx[kRouteTile];
        const float* hp[kRouteTile];
        int cnt = 0;
#pragma unroll
        for (int t = 0; t < kRouteTile; ++t) {
            if (rem == 0) break;
            const int r = __ffsll(static_cast<long long>(rem)) - 1;
            rem &= (rem - 1);
            r_idx[t] = r;
            hp[t] = H_in + static_cast<size_t>(r) * inter;
            ++cnt;
        }

        float acc[kRouteTile] = {};

        if constexpr (PlanarChannelFp8) {
            int base = 0;
            if ((reinterpret_cast<uintptr_t>(d_row) & 15u) == 0u) {
                for (; base + 512 <= inter; base += 512) {
                    const uint4 dq = __ldg(reinterpret_cast<const uint4*>(d_row + base + lane * 16));
                    const uint32_t dw_u32[4]{dq.x, dq.y, dq.z, dq.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float4 dw = codec_detail::fp8x4_to_float4<DType::F8_E4M3>(dw_u32[j]);
                        const int k = base + lane * 16 + j * 4;
                        for (int t = 0; t < cnt; ++t) {
                            const float4 a = __ldg(reinterpret_cast<const float4*>(hp[t] + k));
                            acc[t] = __fadd_rn(acc[t], codec_detail::fp8x4_dot(a, dw));
                        }
                    }
                }
            }
            for (; base + 128 <= inter; base += 128) {
                const uint32_t d_word = (reinterpret_cast<uintptr_t>(d_row + base + lane * 4) & 3u) == 0u
                    ? __ldg(reinterpret_cast<const uint32_t*>(d_row + base + lane * 4))
                    : codec_detail::le32(d_row + base + lane * 4);
                const float4 dw = codec_detail::fp8x4_to_float4<DType::F8_E4M3>(d_word);
                const int k = base + lane * 4;
                for (int t = 0; t < cnt; ++t) {
                    const float4 a = __ldg(reinterpret_cast<const float4*>(hp[t] + k));
                    acc[t] = __fadd_rn(acc[t], codec_detail::fp8x4_dot(a, dw));
                }
            }
        } else if constexpr (Fmt == DType::F8_E4M3_SCALED) {
            const int n_blocks = inter / 128;
            for (int blk = 0; blk < n_blocks; ++blk) {
                const uint8_t* db = d_row + static_cast<size_t>(blk) * 132u;
                const float ds = codec_detail::float_bits(codec_detail::le32(db + 128));
                const float4 dw = codec_detail::fp8x4_to_float4<DType::F8_E4M3>(
                    codec_detail::le32(db + lane * 4));
                const float4 dws = make_float4(dw.x * ds, dw.y * ds, dw.z * ds, dw.w * ds);
                const int k = blk * 128 + lane * 4;
                for (int t = 0; t < cnt; ++t) {
                    const float4 a = __ldg(reinterpret_cast<const float4*>(hp[t] + k));
                    acc[t] = __fadd_rn(acc[t], codec_detail::fp8x4_dot(a, dws));
                }
            }
        } else {
            int base = 0;
            for (; base + 128 <= inter; base += 128) {
                const float4 dw = codec_detail::fp8x4_to_float4<Fmt>(
                    codec_detail::le32(d_row + base + lane * 4));
                const int k = base + lane * 4;
                for (int t = 0; t < cnt; ++t) {
                    const float4 a = __ldg(reinterpret_cast<const float4*>(hp[t] + k));
                    acc[t] = __fadd_rn(acc[t], codec_detail::fp8x4_dot(a, dw));
                }
            }
            for (int k = base + lane; k < inter; k += 32) {
                const float dw = codec_detail::fp8_value<Fmt>(d_row[k]);
                for (int t = 0; t < cnt; ++t) {
                    acc[t] += __ldg(hp[t] + k) * dw;
                }
            }
        }

        for (int t = 0; t < cnt; ++t) {
            const float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                const int r = r_idx[t];
                const float scaled = PlanarChannelFp8 ? (sum * d_ch_scale) : sum;
                parts[static_cast<size_t>(r) * hidden + col] = scaled * topk_weight[r];
            }
        }
    }
}

__global__ void __launch_bounds__(256)
k_fp8_moe_combine(const uint8_t* __restrict__ is_hot,
                  const float* __restrict__ parts,
                  float* __restrict__ out,
                  int hidden, int top_k, bool accumulate_out) {
    const int tok = blockIdx.y;
    const int col4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = hidden >> 2;
    if (col4 >= n4) return;

    const int route_base = tok * top_k;
    float4 acc = accumulate_out
        ? reinterpret_cast<const float4*>(out + static_cast<size_t>(tok) * hidden)[col4]
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < top_k; ++k) {
        const int r = route_base + k;
        if (!is_hot[r]) continue;
        const float4 v = reinterpret_cast<const float4*>(
            parts + static_cast<size_t>(r) * hidden)[col4];
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    reinterpret_cast<float4*>(out + static_cast<size_t>(tok) * hidden)[col4] = acc;
}

bool fp8_tile_supported(DType fmt) {
    return fmt == DType::F8_E4M3 ||
           fmt == DType::F8_E5M2 ||
           fmt == DType::F8_E4M3_SCALED;
}

bool fp8_k_aligned(DType fmt, int k) {
    if (fmt == DType::F8_E4M3_SCALED) return (k % 128) == 0;
    return (k % 4) == 0;
}

bool add_aligned_256(size_t& total, size_t bytes) {
    constexpr size_t kAlignMask = size_t{255};
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    if (bytes > kMax - kAlignMask) return false;
    const size_t aligned = (bytes + kAlignMask) & ~kAlignMask;
    if (aligned > kMax - total) return false;
    total += aligned;
    return true;
}

}  // namespace

bool try_fp8_moe_tile_decode(
    const float* x, const int32_t* topk_idx,
    const void* gate_w, DType gate_type,
    const void* up_w, DType up_type,
    const void* down_w, DType down_type,
    const float* topk_weight, float* out,
    int hidden, int inter, int top_k, int num_experts,
    int resident, int first_expert, bool geglu,
    const float* gate_scale, const float* up_scale,
    const int32_t* expert_to_slot, int rows,
    CudaArena& arena, cudaStream_t stream,
    bool accumulate_out,
    bool planar_channel_fp8,
    size_t gate_stride,
    size_t up_stride,
    size_t down_stride)
{
    if (!gate_w || !down_w || !x || !topk_idx || !topk_weight || !out) return false;
    const int min_rows = planar_channel_fp8 ? 1 : 2;
    if (rows < min_rows || rows > 8 || top_k < 1 || top_k > 8) return false;
    const int n_routes = rows * top_k;
    if (n_routes > kMaxRoutes) return false;
    if (hidden <= 0 || inter <= 0 || num_experts <= 0 || resident <= 0) return false;
    if ((hidden % 4) != 0) return false;
    if (!fp8_tile_supported(gate_type) || !fp8_tile_supported(down_type)) return false;
    if (up_w && up_type != gate_type) return false;
    if (!fp8_k_aligned(gate_type, hidden) || !fp8_k_aligned(down_type, inter)) return false;
    size_t g_stride = 0;
    size_t u_stride = 0;
    size_t d_stride = 0;
    if (planar_channel_fp8) {
        if (gate_type != DType::F8_E4M3_SCALED || down_type != DType::F8_E4M3_SCALED) return false;
        if ((hidden % 128) != 0 || (inter % 128) != 0) return false;
        const size_t min_g = channel_fp8_planar_bytes(
            static_cast<size_t>(up_w ? inter : 2 * inter), static_cast<size_t>(hidden));
        const size_t min_u = up_w
            ? channel_fp8_planar_bytes(static_cast<size_t>(inter), static_cast<size_t>(hidden)) : 0u;
        const size_t min_d = channel_fp8_planar_bytes(
            static_cast<size_t>(hidden), static_cast<size_t>(inter));
        g_stride = gate_stride ? gate_stride : min_g;
        u_stride = up_w ? (up_stride ? up_stride : min_u) : 0u;
        d_stride = down_stride ? down_stride : min_d;
        if (g_stride < min_g || (up_w && u_stride < min_u) || d_stride < min_d) return false;
        if ((g_stride & 3u) != 0 || (up_w && (u_stride & 3u) != 0) || (d_stride & 3u) != 0) return false;
    }

    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(out) & 15u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(gate_w) & 3u) != 0) return false;
    if (up_w && (reinterpret_cast<uintptr_t>(up_w) & 3u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(down_w) & 3u) != 0) return false;

    const int max_groups = std::min(n_routes, resident);
    const size_t max_dim = static_cast<size_t>(std::max(hidden, inter));
    if (static_cast<size_t>(n_routes) > std::numeric_limits<size_t>::max() / sizeof(float) / max_dim) {
        return false;
    }

    const size_t group_slot_bytes = static_cast<size_t>(max_groups) * sizeof(int32_t);
    const size_t group_expert_bytes = static_cast<size_t>(max_groups) * sizeof(int32_t);
    const size_t group_mask_bytes = static_cast<size_t>(max_groups) * sizeof(uint64_t);
    const size_t is_hot_bytes = static_cast<size_t>(n_routes) * sizeof(uint8_t);
    const size_t n_groups_bytes = sizeof(int32_t);
    const size_t h_bytes = static_cast<size_t>(n_routes) * static_cast<size_t>(inter) * sizeof(float);
    const size_t parts_bytes = static_cast<size_t>(n_routes) * static_cast<size_t>(hidden) * sizeof(float);

    size_t needed = 0;
    if (!add_aligned_256(needed, group_slot_bytes) ||
        !add_aligned_256(needed, group_expert_bytes) ||
        !add_aligned_256(needed, group_mask_bytes) ||
        !add_aligned_256(needed, is_hot_bytes) ||
        !add_aligned_256(needed, n_groups_bytes) ||
        !add_aligned_256(needed, h_bytes) ||
        !add_aligned_256(needed, parts_bytes)) {
        return false;
    }

    const size_t start = detail::checked_align_up(arena.used(), CudaArena::default_alignment);
    if (start > arena.capacity() || arena.capacity() - start < needed) return false;

    auto rewind = arena.scoped_rewind();
    Fp8TilePlan P{};
    P.group_slot = static_cast<int32_t*>(arena.alloc(group_slot_bytes, 256));
    P.group_expert = static_cast<int32_t*>(arena.alloc(group_expert_bytes, 256));
    P.group_mask = static_cast<uint64_t*>(arena.alloc(group_mask_bytes, 256));
    P.is_hot = static_cast<uint8_t*>(arena.alloc(is_hot_bytes, 256));
    P.n_groups = static_cast<int32_t*>(arena.alloc(n_groups_bytes, 256));
    auto* H_buf = static_cast<float*>(arena.alloc(h_bytes, 256));
    auto* parts = static_cast<float*>(arena.alloc(parts_bytes, 256));

    k_fp8_moe_plan<<<1, 64, 0, stream>>>(
        topk_idx, n_routes, num_experts, first_expert, resident, expert_to_slot, P);

    const auto* g_ptr = static_cast<const uint8_t*>(gate_w);
    const auto* u_ptr = static_cast<const uint8_t*>(up_w);
    const auto* d_ptr = static_cast<const uint8_t*>(down_w);

    const dim3 gu_grid(static_cast<unsigned>((inter + 7) / 8), static_cast<unsigned>(max_groups));
    if (planar_channel_fp8) {
        if (geglu) {
            k_fp8_moe_gate_up<DType::F8_E4M3_SCALED, true, true><<<gu_grid, 256, 0, stream>>>(
                x, g_ptr, u_ptr, gate_scale, up_scale, P, H_buf, hidden, inter, top_k, g_stride, u_stride);
        } else {
            k_fp8_moe_gate_up<DType::F8_E4M3_SCALED, false, true><<<gu_grid, 256, 0, stream>>>(
                x, g_ptr, u_ptr, gate_scale, up_scale, P, H_buf, hidden, inter, top_k, g_stride, u_stride);
        }
    } else {
        const auto launch_gu = [&]<DType Fmt>() {
            if (geglu) {
                k_fp8_moe_gate_up<Fmt, true><<<gu_grid, 256, 0, stream>>>(
                    x, g_ptr, u_ptr, gate_scale, up_scale, P, H_buf, hidden, inter, top_k);
            } else {
                k_fp8_moe_gate_up<Fmt, false><<<gu_grid, 256, 0, stream>>>(
                    x, g_ptr, u_ptr, gate_scale, up_scale, P, H_buf, hidden, inter, top_k);
            }
        };
        switch (gate_type) {
            case DType::F8_E4M3_SCALED: launch_gu.template operator()<DType::F8_E4M3_SCALED>(); break;
            case DType::F8_E4M3:        launch_gu.template operator()<DType::F8_E4M3>(); break;
            case DType::F8_E5M2:        launch_gu.template operator()<DType::F8_E5M2>(); break;
            default: return false;
        }
    }

    const dim3 dn_grid(static_cast<unsigned>((hidden + 7) / 8), static_cast<unsigned>(max_groups));
    if (planar_channel_fp8) {
        k_fp8_moe_down<DType::F8_E4M3_SCALED, true><<<dn_grid, 256, 0, stream>>>(
            H_buf, d_ptr, topk_weight, P, parts, hidden, inter, d_stride);
    } else {
        const auto launch_dn = [&]<DType Fmt>() {
            k_fp8_moe_down<Fmt><<<dn_grid, 256, 0, stream>>>(
                H_buf, d_ptr, topk_weight, P, parts, hidden, inter);
        };
        switch (down_type) {
            case DType::F8_E4M3_SCALED: launch_dn.template operator()<DType::F8_E4M3_SCALED>(); break;
            case DType::F8_E4M3:        launch_dn.template operator()<DType::F8_E4M3>(); break;
            case DType::F8_E5M2:        launch_dn.template operator()<DType::F8_E5M2>(); break;
            default: return false;
        }
    }

    const dim3 comb_grid(static_cast<unsigned>(((hidden / 4) + 255) / 256), static_cast<unsigned>(rows));
    k_fp8_moe_combine<<<comb_grid, 256, 0, stream>>>(
        P.is_hot, parts, out, hidden, top_k, accumulate_out);

    return true;
}

}  // namespace fusionrt::cuda_ops
