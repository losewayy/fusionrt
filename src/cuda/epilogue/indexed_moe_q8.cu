#include "indexed_moe_q8.cuh"
#include "moe_q8_workspace.h"
#include "epilogue_common.cuh"
#include "../matmul/packed_gemv_basis.cuh"

#include <algorithm>
#include <stdexcept>

namespace fusionrt::cuda_ops {

// The following Q8_1 quantization reads every route, including nonresident
// and padded ones. Each gate block owns one contiguous tile of that row.
template<int Tile>
__device__ __forceinline__ int gate_slot_or_clear(
    int eid, const int32_t* expert_to_slot, int first_expert, int resident,
    float* scratch_inter, int64_t route, int inter)
{
    const int slot = eid < 0 ? -1 : (expert_to_slot ? expert_to_slot[eid] : eid) - first_expert;
    if (slot >= 0 && slot < resident) return slot;
    const int channel = blockIdx.x * Tile + threadIdx.x;
    if (threadIdx.x < Tile && channel < inter)
        scratch_inter[route * inter + channel] = 0.f;
    return -1;
}

template<DType Type, int Warps, int ChannelsPerWarp, int Alignment = 1>
__global__ void k_moe_indexed_gate_up_swiglu_q8_1(
    const BlockQ8_1* __restrict__ x_q8,
    const int* __restrict__ topk_idx,
    const uint8_t* __restrict__ gate_w,
    const uint8_t* __restrict__ up_w,
    float* __restrict__ scratch_inter,
    int hidden, int inter, int top_k, int resident, int first_expert,
    bool geglu, const float* __restrict__ gate_scale, const float* __restrict__ up_scale,
    const int32_t* __restrict__ expert_to_slot, bool cache_x)
{
    using Basis = IntegerWeightBasis<Type>;
    constexpr int block_groups = Basis::kBlockSize / 32;
    const int token = blockIdx.z;
    const int k_slot = blockIdx.y;
    const int c_base = (blockIdx.x * Warps + (threadIdx.x >> 5)) * ChannelsPerWarp;
    const int eid = topk_idx[static_cast<int64_t>(token) * top_k + k_slot];
    const int slot = gate_slot_or_clear<Warps * ChannelsPerWarp>(eid, expert_to_slot, first_expert,
        resident, scratch_inter, static_cast<int64_t>(token) * top_k + k_slot, inter);
    if (slot < 0) return;

    const int groups = hidden / 32;
    const BlockQ8_1* x_row = x_q8 + static_cast<int64_t>(token) * groups;
    extern __shared__ __align__(16) unsigned char moe_smem_up[];
    auto* sx = reinterpret_cast<BlockQ8_1*>(moe_smem_up);
    if (cache_x) {
        const auto* src_i4 = reinterpret_cast<const int4*>(x_row);
        auto* dst_i4 = reinterpret_cast<int4*>(sx);
        const int vecs = groups * static_cast<int>(sizeof(BlockQ8_1) / sizeof(int4));
        for (int idx = threadIdx.x; idx < vecs; idx += Warps * 32) dst_i4[idx] = __ldg(src_i4 + idx);
        __syncthreads();
    }
    if (c_base >= inter) return;

    const int lane = threadIdx.x & 31;
    const int word = (lane % 4) * 2;
    const int64_t stride = static_cast<int64_t>(hidden / Basis::kBlockSize) * Basis::kBlockBytes;
    const uint8_t* g_base = gate_w + static_cast<int64_t>(up_w ? slot : 2 * slot) * inter * stride;
    const uint8_t* u_base = (up_w ? up_w : gate_w) +
        static_cast<int64_t>(up_w ? slot : (2 * slot + 1)) * inter * stride;

    float g_acc[ChannelsPerWarp]{};
    float u_acc[ChannelsPerWarp]{};
    for (int g = lane / 4; g < groups; g += 8) {
        const BlockQ8_1* a = cache_x ? (sx + g) : (x_row + g);
        const int2 aq = *reinterpret_cast<const int2*>(a->qs + word);
        const float d = a->d;
        float s = 0.f;
        if constexpr (Basis::kAffine) {
            if constexpr (Basis::kMmqScaleSize == 16) {
                if (word == 0) s = a->s_lo;
                if (word == 4) s = a->s_hi;
            } else if (word == 0) s = a->s_all;
        }
        const int sub = g % block_groups;
        const size_t blk_off = static_cast<size_t>(g / block_groups) * Basis::kBlockBytes;
        #pragma unroll
        for (int r = 0; r < ChannelsPerWarp; ++r) {
            const int c = c_base + r;
            if (c >= inter) break;
            const auto g_b = packed_gemv_basis<Type, Alignment>(g_base + c * stride + blk_off, sub, word);
            const auto u_b = packed_gemv_basis<Type, Alignment>(u_base + c * stride + blk_off, sub, word);
            const int g_dot = __dp4a(g_b.q.y, aq.y, __dp4a(g_b.q.x, aq.x, 0));
            const int u_dot = __dp4a(u_b.q.y, aq.y, __dp4a(u_b.q.x, aq.x, 0));
            g_acc[r] = fmaf(g_b.p.scale * d, g_dot, g_acc[r]);
            u_acc[r] = fmaf(u_b.p.scale * d, u_dot, u_acc[r]);
            if constexpr (Basis::kAffine) {
                if (word % (Basis::kMmqScaleSize / 4) == 0) {
                    g_acc[r] = fmaf(g_b.p.offset, s, g_acc[r]);
                    u_acc[r] = fmaf(u_b.p.offset, s, u_acc[r]);
                }
            }
        }
    }
    const float g_scale_v = gate_scale ? gate_scale[eid] : 1.0f;
    const float u_scale_v = up_scale ? up_scale[eid] : 1.0f;
    #pragma unroll
    for (int r = 0; r < ChannelsPerWarp; ++r) {
        const int c = c_base + r;
        if (c >= inter) break;
        const float g_sum = warp_reduce_sum(g_acc[r]);
        const float u_sum = warp_reduce_sum(u_acc[r]);
        if (lane == 0) {
            const float gv = g_sum * g_scale_v;
            const float uv = u_sum * u_scale_v;
            scratch_inter[(static_cast<int64_t>(token) * top_k + k_slot) * inter + c] =
                geglu ? gated_activation<true>(gv, uv) : gated_activation<false>(gv, uv);
        }
    }
}

template<DType Type, int Warps, int ColsPerWarp, int Alignment = 1>
__global__ void k_moe_indexed_down_q8_1(
    const BlockQ8_1* __restrict__ inter_q8,
    const int* __restrict__ topk_idx,
    const uint8_t* __restrict__ down_w,
    const float* __restrict__ topk_weight,
    float* __restrict__ out,
    int hidden, int inter, int top_k, int resident, int first_expert,
    const int32_t* __restrict__ expert_to_slot, bool cache_inter)
{
    using Basis = IntegerWeightBasis<Type>;
    constexpr int block_groups = Basis::kBlockSize / 32;
    constexpr int ColsPerBlock = Warps * ColsPerWarp;
    const int token = blockIdx.y;
    const int col0 = blockIdx.x * ColsPerBlock;
    if (col0 >= hidden) return;

    __shared__ int s_slots[32];
    __shared__ int s_routes[32];
    __shared__ float s_weights[32];
    __shared__ int s_hits;
    extern __shared__ __align__(16) unsigned char moe_smem_down[];
    auto* s_inter = reinterpret_cast<BlockQ8_1*>(moe_smem_down);

    const int* token_ids = topk_idx + static_cast<int64_t>(token) * top_k;
    const float* token_w = topk_weight + static_cast<int64_t>(token) * top_k;
    if (threadIdx.x == 0) {
        int hits = 0;
        for (int k = 0; k < top_k; ++k) {
            const int eid = token_ids[k];
            const int slot = (eid < 0) ? -1 : ((expert_to_slot ? expert_to_slot[eid] : eid) - first_expert);
            if (slot >= 0 && slot < resident) {
                s_slots[hits] = slot;
                s_routes[hits] = k;
                s_weights[hits] = token_w[k];
                ++hits;
            }
        }
        s_hits = hits;
    }
    __syncthreads();

    const int n_hits = s_hits;
    if (n_hits == 0) {
        for (int c = threadIdx.x; c < ColsPerBlock; c += Warps * 32) {
            if (col0 + c < hidden) out[static_cast<int64_t>(token) * hidden + col0 + c] = 0.0f;
        }
        return;
    }

    const int groups = inter / 32;
    const BlockQ8_1* token_inter = inter_q8 + static_cast<int64_t>(token) * top_k * groups;
    if (cache_inter) {
        constexpr int i4_per_blk = static_cast<int>(sizeof(BlockQ8_1) / sizeof(int4));
        const int route_i4 = groups * i4_per_blk;
        const int total_i4 = n_hits * route_i4;
        auto* dst_i4 = reinterpret_cast<int4*>(s_inter);
        for (int idx = threadIdx.x; idx < total_i4; idx += Warps * 32) {
            const int h = idx / route_i4;
            const int rem = idx - h * route_i4;
            const auto* src_i4 = reinterpret_cast<const int4*>(token_inter + s_routes[h] * groups);
            dst_i4[idx] = __ldg(src_i4 + rem);
        }
        __syncthreads();
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c_base = col0 + warp * ColsPerWarp;
    if (c_base >= hidden) return;
    const int valid_cols = min(ColsPerWarp, hidden - c_base);
    const int word = (lane % 4) * 2;
    const int64_t stride = static_cast<int64_t>(inter / Basis::kBlockSize) * Basis::kBlockBytes;
    float total[ColsPerWarp]{};

    for (int h = 0; h < n_hits; ++h) {
        const int slot = s_slots[h];
        const float rw = s_weights[h];
        const BlockQ8_1* r_inter = cache_inter ? (s_inter + h * groups) : (token_inter + s_routes[h] * groups);
        const uint8_t* w_slot = down_w + (static_cast<int64_t>(slot) * hidden + c_base) * stride;
        for (int g = lane / 4; g < groups; g += 8) {
            const BlockQ8_1* a = r_inter + g;
            const int2 aq = *reinterpret_cast<const int2*>(a->qs + word);
            const float d = a->d * rw;
            float s = 0.f;
            if constexpr (Basis::kAffine) {
                if constexpr (Basis::kMmqScaleSize == 16) {
                    if (word == 0) s = a->s_lo * rw;
                    if (word == 4) s = a->s_hi * rw;
                } else if (word == 0) s = a->s_all * rw;
            }
            const int sub = g % block_groups;
            const size_t blk_off = static_cast<size_t>(g / block_groups) * Basis::kBlockBytes;
            #pragma unroll
            for (int c = 0; c < ColsPerWarp; ++c) {
                if (c >= valid_cols) break;
                const auto b = packed_gemv_basis<Type, Alignment>(w_slot + c * stride + blk_off, sub, word);
                const int dot = __dp4a(b.q.y, aq.y, __dp4a(b.q.x, aq.x, 0));
                total[c] = fmaf(b.p.scale * d, dot, total[c]);
                if constexpr (Basis::kAffine) {
                    if (word % (Basis::kMmqScaleSize / 4) == 0) total[c] = fmaf(b.p.offset, s, total[c]);
                }
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < ColsPerWarp; ++c) {
        if (c >= valid_cols) break;
        const float sum = warp_reduce_sum(total[c]);
        if (lane == 0) out[static_cast<int64_t>(token) * hidden + c_base + c] = sum;
    }
}

bool supports_moe_q8_1(DType type) {
    switch (type) {
#define FUSIONRT_MOE_Q8_CASE(type) case DType::type: return true;
        FUSIONRT_MOE_Q8_1_FORMATS(FUSIONRT_MOE_Q8_CASE)
#undef FUSIONRT_MOE_Q8_CASE
        default: return false;
    }
}

// Multi-token hot MoE gate/up verify kernel with zero-workspace cross-token expert deduplication.
// The first (token, k_slot) hitting a given expert acts as leader and reuses each weight block
// across all tokens in the verify batch that selected the same expert; duplicate blocks exit immediately.
template<DType Type, int Warps, int Alignment = 1>
__global__ void k_moe_indexed_gate_up_swiglu_q8_1_grouped(
    const BlockQ8_1* __restrict__ x_q8,
    const int* __restrict__ topk_idx,
    const uint8_t* __restrict__ gate_w,
    const uint8_t* __restrict__ up_w,
    float* __restrict__ scratch_inter,
    int hidden, int inter, int top_k, int resident, int first_expert,
    bool geglu, const float* __restrict__ gate_scale, const float* __restrict__ up_scale,
    const int32_t* __restrict__ expert_to_slot, int rows)
{
    using Basis = IntegerWeightBasis<Type>;
    constexpr int block_groups = Basis::kBlockSize / 32;
    const int token = blockIdx.z;
    const int k_slot = blockIdx.y;
    const int c = blockIdx.x * Warps + (threadIdx.x >> 5);
    const int my_route = token * top_k + k_slot;
    const int eid = topk_idx[my_route];
    const int slot = gate_slot_or_clear<Warps>(eid, expert_to_slot, first_expert,
        resident, scratch_inter, my_route, inter);
    if (slot < 0) return;

    __shared__ int s_tok[8];
    __shared__ int s_k[8];
    __shared__ int s_cnt;
    if (threadIdx.x == 0) {
        bool is_leader = true;
        for (int r = 0; r < my_route; ++r) {
            if (topk_idx[r] == eid) { is_leader = false; break; }
        }
        int cnt = 0;
        if (is_leader) {
            const int total_routes = rows * top_k;
            for (int r = my_route; r < total_routes; ++r) {
                if (topk_idx[r] == eid) {
                    if (cnt < 8) {
                        s_tok[cnt] = r / top_k;
                        s_k[cnt] = r % top_k;
                    }
                    ++cnt;
                }
            }
        }
        s_cnt = cnt;
    }
    __syncthreads();
    const int total_matches = s_cnt;
    if (total_matches == 0 || c >= inter) return;

    const int lane = threadIdx.x & 31;
    const int word = (lane % 4) * 2;
    const int groups = hidden / 32;
    const int64_t stride = static_cast<int64_t>(hidden / Basis::kBlockSize) * Basis::kBlockBytes;
    const uint8_t* g_row = gate_w + (static_cast<int64_t>(up_w ? slot : 2 * slot) * inter + c) * stride;
    const uint8_t* u_row = (up_w ? up_w : gate_w) +
        (static_cast<int64_t>(up_w ? slot : (2 * slot + 1)) * inter + c) * stride;
    const float g_scale_v = gate_scale ? gate_scale[eid] : 1.0f;
    const float u_scale_v = up_scale ? up_scale[eid] : 1.0f;

    const int chunk = total_matches <= 8 ? total_matches : 8;
    float g_acc[8]{};
    float u_acc[8]{};
    for (int g = lane / 4; g < groups; g += 8) {
        const int sub = g % block_groups;
        const size_t blk_off = static_cast<size_t>(g / block_groups) * Basis::kBlockBytes;
        const auto g_b = packed_gemv_basis<Type, Alignment>(g_row + blk_off, sub, word);
        const auto u_b = packed_gemv_basis<Type, Alignment>(u_row + blk_off, sub, word);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= chunk) break;
            const BlockQ8_1* a = x_q8 + static_cast<int64_t>(s_tok[m]) * groups + g;
            const int2 aq = __ldg(reinterpret_cast<const int2*>(a->qs + word));
            const float d = __ldg(&a->d);
            const int g_dot = __dp4a(g_b.q.y, aq.y, __dp4a(g_b.q.x, aq.x, 0));
            const int u_dot = __dp4a(u_b.q.y, aq.y, __dp4a(u_b.q.x, aq.x, 0));
            g_acc[m] = fmaf(g_b.p.scale * d, g_dot, g_acc[m]);
            u_acc[m] = fmaf(u_b.p.scale * d, u_dot, u_acc[m]);
            if constexpr (Basis::kAffine) {
                if (word % (Basis::kMmqScaleSize / 4) == 0) {
                    float s = 0.f;
                    if constexpr (Basis::kMmqScaleSize == 16) {
                        s = (word == 0) ? __ldg(&a->s_lo) : __ldg(&a->s_hi);
                    } else {
                        s = __ldg(&a->s_all);
                    }
                    g_acc[m] = fmaf(g_b.p.offset, s, g_acc[m]);
                    u_acc[m] = fmaf(u_b.p.offset, s, u_acc[m]);
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= chunk) break;
        const float g_sum = warp_reduce_sum(g_acc[m]);
        const float u_sum = warp_reduce_sum(u_acc[m]);
        if (lane == 0) {
            const float gv = g_sum * g_scale_v;
            const float uv = u_sum * u_scale_v;
            scratch_inter[(static_cast<int64_t>(s_tok[m]) * top_k + s_k[m]) * inter + c] =
                geglu ? gated_activation<true>(gv, uv) : gated_activation<false>(gv, uv);
        }
    }
}

template<DType Type>
void launch_moe_gate_up_q8_1_typed(
    const BlockQ8_1* x_q8, const int* topk_idx, const uint8_t* gate_w, const uint8_t* up_w,
    float* scratch_inter, int hidden, int inter, int top_k, int resident, int first_expert,
    bool geglu, const float* gate_scale, const float* up_scale, const int32_t* expert_to_slot,
    int rows, cudaStream_t stream)
{
    if (rows >= 2 && rows <= 8) {
        constexpr int UpWarps = 4;
        const dim3 up_grid((inter + UpWarps - 1) / UpWarps, top_k, rows);
        if constexpr ((Type == DType::NVFP4 || Type == DType::NVFP4_SCALED) &&
                      IntegerWeightBasis<Type>::kBlockBytes % 4 == 0) {
            if (reinterpret_cast<uintptr_t>(gate_w) % 4 == 0 &&
                (!up_w || reinterpret_cast<uintptr_t>(up_w) % 4 == 0)) {
                k_moe_indexed_gate_up_swiglu_q8_1_grouped<Type, UpWarps, 4>
                    <<<up_grid, UpWarps * 32, 0, stream>>>(
                        x_q8, topk_idx, gate_w, up_w, scratch_inter, hidden, inter, top_k, resident,
                        first_expert, geglu, gate_scale, up_scale, expert_to_slot, rows);
                return;
            }
        }
        k_moe_indexed_gate_up_swiglu_q8_1_grouped<Type, UpWarps, 1>
            <<<up_grid, UpWarps * 32, 0, stream>>>(
                x_q8, topk_idx, gate_w, up_w, scratch_inter, hidden, inter, top_k, resident,
                first_expert, geglu, gate_scale, up_scale, expert_to_slot, rows);
        return;
    }
    constexpr int UpWarps = 4, ChannelsPerWarp = 2;
    const dim3 up_grid((inter + UpWarps * ChannelsPerWarp - 1) / (UpWarps * ChannelsPerWarp), top_k, rows);
    const bool cache_x = (hidden / 32) <= 256;
    const size_t smem = cache_x ? static_cast<size_t>(hidden / 32) * sizeof(BlockQ8_1) : 0;
    if constexpr ((Type == DType::NVFP4 || Type == DType::NVFP4_SCALED) &&
                  IntegerWeightBasis<Type>::kBlockBytes % 4 == 0) {
        if (reinterpret_cast<uintptr_t>(gate_w) % 4 == 0 &&
            (!up_w || reinterpret_cast<uintptr_t>(up_w) % 4 == 0)) {
            k_moe_indexed_gate_up_swiglu_q8_1<Type, UpWarps, ChannelsPerWarp, 4>
                <<<up_grid, UpWarps * 32, smem, stream>>>(
                    x_q8, topk_idx, gate_w, up_w, scratch_inter, hidden, inter, top_k, resident,
                    first_expert, geglu, gate_scale, up_scale, expert_to_slot, cache_x);
            return;
        }
    }
    k_moe_indexed_gate_up_swiglu_q8_1<Type, UpWarps, ChannelsPerWarp, 1>
        <<<up_grid, UpWarps * 32, smem, stream>>>(
            x_q8, topk_idx, gate_w, up_w, scratch_inter, hidden, inter, top_k, resident,
            first_expert, geglu, gate_scale, up_scale, expert_to_slot, cache_x);
}

template<DType Type>
void launch_moe_down_q8_1_typed(
    const BlockQ8_1* inter_q8, const int* topk_idx, const uint8_t* down_w,
    const float* topk_weight, float* out, int hidden, int inter, int top_k,
    int resident, int first_expert, const int32_t* expert_to_slot, int rows, cudaStream_t stream)
{
    constexpr int DownWarps = 4, ColsPerWarp = 2;
    constexpr int ColsPerBlock = DownWarps * ColsPerWarp;
    const dim3 down_grid((hidden + ColsPerBlock - 1) / ColsPerBlock, rows);
    const bool cache_inter = (top_k * (inter / 32)) <= 256;
    const size_t smem = cache_inter ? static_cast<size_t>(top_k) * (inter / 32) * sizeof(BlockQ8_1) : 0;
    if constexpr ((Type == DType::NVFP4 || Type == DType::NVFP4_SCALED) &&
                  IntegerWeightBasis<Type>::kBlockBytes % 4 == 0) {
        if (reinterpret_cast<uintptr_t>(down_w) % 4 == 0) {
            k_moe_indexed_down_q8_1<Type, DownWarps, ColsPerWarp, 4>
                <<<down_grid, DownWarps * 32, smem, stream>>>(
                    inter_q8, topk_idx, down_w, topk_weight, out, hidden, inter, top_k,
                    resident, first_expert, expert_to_slot, cache_inter);
            return;
        }
    }
    k_moe_indexed_down_q8_1<Type, DownWarps, ColsPerWarp, 1>
        <<<down_grid, DownWarps * 32, smem, stream>>>(
            inter_q8, topk_idx, down_w, topk_weight, out, hidden, inter, top_k,
            resident, first_expert, expert_to_slot, cache_inter);
}

void dispatch_moe_gate_up_q8_1(
    DType type, const BlockQ8_1* x_q8, const int* topk_idx, const uint8_t* gate_w, const uint8_t* up_w,
    float* scratch_inter, int hidden, int inter, int top_k, int resident, int first_expert,
    bool geglu, const float* gate_scale, const float* up_scale, const int32_t* expert_to_slot,
    int rows, cudaStream_t stream)
{
    switch (type) {
#define FUSIONRT_MOE_Q8_UP_CASE(t) case DType::t: \
    return launch_moe_gate_up_q8_1_typed<DType::t>(x_q8, topk_idx, gate_w, up_w, scratch_inter, \
        hidden, inter, top_k, resident, first_expert, geglu, gate_scale, up_scale, expert_to_slot, rows, stream);
        FUSIONRT_MOE_Q8_1_FORMATS(FUSIONRT_MOE_Q8_UP_CASE)
#undef FUSIONRT_MOE_Q8_UP_CASE
        default: throw std::invalid_argument("Unsupported MoE Q8_1 gate/up dtype");
    }
}

void dispatch_moe_down_q8_1(
    DType type, const BlockQ8_1* inter_q8, const int* topk_idx, const uint8_t* down_w,
    const float* topk_weight, float* out, int hidden, int inter, int top_k,
    int resident, int first_expert, const int32_t* expert_to_slot, int rows, cudaStream_t stream)
{
    switch (type) {
#define FUSIONRT_MOE_Q8_DOWN_CASE(t) case DType::t: \
    return launch_moe_down_q8_1_typed<DType::t>(inter_q8, topk_idx, down_w, topk_weight, out, \
        hidden, inter, top_k, resident, first_expert, expert_to_slot, rows, stream);
        FUSIONRT_MOE_Q8_1_FORMATS(FUSIONRT_MOE_Q8_DOWN_CASE)
#undef FUSIONRT_MOE_Q8_DOWN_CASE
        default: throw std::invalid_argument("Unsupported MoE Q8_1 down dtype");
    }
}

size_t indexed_moe_q8_row_bytes(DType gate, DType up, DType down, int hidden, int inter, int top_k) {
    if (top_k <= 0 || top_k > 32 || gate != up || !supports_moe_q8_1(gate) || !supports_moe_q8_1(down) ||
        hidden <= 0 || hidden % dtype_block_size(gate) || hidden % 32 ||
        inter <= 0 || inter % dtype_block_size(down) || inter % 32) return 0;
    return std::max<size_t>(hidden / 32, static_cast<size_t>(top_k) * (inter / 32)) * sizeof(BlockQ8_1);
}

}  // namespace fusionrt::cuda_ops
