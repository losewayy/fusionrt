#include "moe_grouped_mmq.cuh"
#include "fusionrt/cost_model.h"
#include "moe_window_mmq.h"
#include "fusionrt/weight_codec.h"
#include "nvfp4_sm120.cuh"
#include "../epilogue/epilogue_common.cuh"
#include "../epilogue/q8_1_store.cuh"
#include "../sequence/attention_mma.cuh"
#include "fusionrt/cuda/matmul_kernels.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <optional>

namespace fusionrt::cuda_ops {
namespace {

__device__ int resident_slot(int id, const int32_t* map, int experts, int first, int slots) {
    if (id < 0 || id >= experts) return -1;
    const int slot = (map ? map[id] : id) - first;
    return slot >= 0 && slot < slots ? slot : -1;
}

template<bool Scatter>
__global__ void k_bin_moe_routes(const int32_t* ids, const int32_t* map, int* counts,
                                 const int* offsets, int32_t* order, int routes,
                                 int experts, int first, int slots) {
    const int route = blockIdx.x * blockDim.x + threadIdx.x;
    if (route >= routes) return;
    const int slot = resident_slot(ids[route], map, experts, first, slots);
    if (slot < 0) return;
    const int row = atomicAdd(counts + slot, 1);
    if constexpr (Scatter) order[offsets[slot] + row] = route;
}

constexpr int plan_warps = 4;

template<int TileRows = kMoeTileRows>
__global__ void k_plan_moe_tiles(int* counts, int* offsets, MoeExpertTile* tiles, int* total_tiles, int slots) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ int warp_rows[plan_warps], warp_tiles[plan_warps];
    int rows_before = 0, tiles_before = 0;
    for (int base = 0; base < slots; base += blockDim.x) {
        const int slot = base + threadIdx.x;
        const int count = slot < slots ? counts[slot] : 0;
        const int blocks = count ? (count - 1) / TileRows + 1 : 0;
        int rows = count, tasks = blocks;
        #pragma unroll
        for (int step = 1; step < 32; step *= 2) {
            const int r = __shfl_up_sync(0xffffffffu, rows, step);
            const int t = __shfl_up_sync(0xffffffffu, tasks, step);
            if (lane >= step) { rows += r; tasks += t; }
        }
        if (lane == 31) { warp_rows[warp] = rows; warp_tiles[warp] = tasks; }
        __syncthreads();
        int first = rows_before + rows - count, first_tile = tiles_before + tasks - blocks;
        #pragma unroll
        for (int i = 0; i < plan_warps; ++i) {
            const int r = warp_rows[i], t = warp_tiles[i];
            if (i < warp) { first += r; first_tile += t; }
            rows_before += r;
            tiles_before += t;
        }
        if (slot < slots) {
            offsets[slot] = first;
            counts[slot] = 0; // Reuse as the scatter cursor.
            for (int i = 0; i < blocks; ++i)
                tiles[first_tile + i] = {slot, first + i * TileRows,
                    min(TileRows, count - i * TileRows)};
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *total_tiles = tiles_before;
}

template<bool Preweighted = false>
__global__ void k_sum_moe_routes(const float* projected, const float* weights, const int32_t* ids,
                                 const int32_t* map, float* out, int rows, int hidden, int top_k,
                                 int experts, int first, int slots, int first_column, int width, bool add_output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    const int token = i / width, column = i % width;
    const int64_t start = static_cast<int64_t>(token) * top_k;
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const auto route = start + k;
        if (resident_slot(ids[route], map, experts, first, slots) >= 0) {
            const float value = projected[route * width + column];
            if constexpr (Preweighted) sum += value;
            else sum = fmaf(weights[route], value, sum);
        }
    }
    auto& value = out[static_cast<int64_t>(token) * hidden + first_column + column];
    value = add_output ? sum + value : sum;
}

#ifdef FUSIONRT_NVFP4_SM120
// Consume a preweighted stripe while it is still hot. Load independent
// routes in parallel, then add them in the same order as k_sum_moe_routes.
__global__ void k_sum_eight_routes(const float4* __restrict__ projected,
                                   const int32_t* __restrict__ ids, float4* __restrict__ out,
                                   int columns, int hidden, int first, int experts) {
    const int token = blockIdx.y, offset = blockIdx.x * blockDim.x + threadIdx.x;
    if (offset >= columns) return;
    float4 values[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rank = token * 8 + i;
        values[i] = static_cast<unsigned>(ids[rank]) < static_cast<unsigned>(experts)
                  ? projected[rank * columns + offset] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float4 sum{};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        sum.x += values[i].x;
        sum.y += values[i].y;
        sum.z += values[i].z;
        sum.w += values[i].w;
    }
    out[token * hidden + first + offset] = sum;
}
#endif

__device__ int task_route(int row, int first_task, const MoeExpertTile* tiles, const int* total,
                           const int32_t* order) {
    const int task = first_task + row / kMoeChunkTileRows;
    if (task >= *total) return -1;
    const auto tile = tiles[task];
    const int local = row % kMoeChunkTileRows;
    return local < tile.count ? order[tile.first + local] : -1;
}

__global__ void k_pack_moe_wave(const float* x, BlockQ8_1* packed, int hidden, int top_k,
                                int first_task, const MoeExpertTile* tiles, const int* total,
                                const int32_t* order) {
    const int row = blockIdx.x;
    const int route = task_route(row, first_task, tiles, total, order);
    if (route < 0) return;
    const auto* source = reinterpret_cast<const float4*>(x + static_cast<int64_t>(route / top_k) * hidden);
    auto* output = packed + static_cast<int64_t>(row) * (hidden / 32);
    for (int column = threadIdx.x; column < hidden / 4; column += blockDim.x)
        store_q8_1x4(source[column], output + column / 8);
}

template<bool Gelu>
__global__ void k_quantize_gate_panel(const float* gate_up, BlockQ8_1* activated,
                                      const int32_t* ids, int experts, int rows, int inter, int first_column,
                                      int width, int first_task, const MoeExpertTile* tiles, const int* total,
                                      const int32_t* order) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int vectors = width / 4;
    const int row = i / vectors, column = (i % vectors) * 4;
    if (row >= rows) return;
    const int route = first_task >= 0 ? task_route(row, first_task, tiles, total, order)
        : (ids[row] >= 0 && ids[row] < experts ? row : -1);
    if (route < 0) return;
    const auto* panel = gate_up + static_cast<int64_t>(row) * 2 * width + column;
    const auto g = *reinterpret_cast<const float4*>(panel);
    const auto u = *reinterpret_cast<const float4*>(panel + width);
    store_q8_1x4(make_float4(gated_activation<Gelu>(g.x, u.x), gated_activation<Gelu>(g.y, u.y),
                             gated_activation<Gelu>(g.z, u.z), gated_activation<Gelu>(g.w, u.w)),
               activated + static_cast<int64_t>(route) * (inter / 32) + (first_column + column) / 32);
}

// One warp projects one output column for a tile of routes to the same expert.
// Decode each coefficient once per tile, retaining codec_warp_dot's per-block
// rounding, lane assignment and warp reduction. No activation quantization.
template<class Codec, bool PlanarChannelFp8 = false>
__global__ void k_float_expert_tiles(const float* x, const uint8_t* bank, float* output,
                                      const MoeExpertTile* tasks, const int* total, const int32_t* order,
                                      int n, int k, int divisor, int input_stride, int output_stride,
                                      const int32_t* locations, const uint8_t* window,
                                      size_t expert_stride = 0, int n_offset = 0, int panel_n = 0) {
    if (blockIdx.y >= *total) return;
    const auto tile = tasks[blockIdx.y];
    const int out_n = panel_n ? panel_n : n;
    const int local_col = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (local_col >= out_n) return;
    const int col = n_offset + local_col;
    if (col >= n) return;
    const int lane = threadIdx.x % 32;
    int slot = locations ? locations[tile.slot] : tile.slot;
    if (slot < 0) { bank = window; slot = ~slot; }
    constexpr int block = Codec::kBlockSize;
    static_assert(Codec::kFloatOnly && (block == 1 || block % 32 == 0));
    static_assert(!PlanarChannelFp8 || Codec::kFormat == DType::F8_E4M3_SCALED);
    const int blocks = k / block;
    const uint8_t* w = nullptr;
    float planar_scale = 1.0f;
    if constexpr (PlanarChannelFp8) {
        const size_t stride_bytes = expert_stride ? expert_stride
            : channel_fp8_planar_bytes(static_cast<size_t>(n), static_cast<size_t>(k));
        const uint8_t* w_expert = bank + static_cast<size_t>(slot) * stride_bytes;
        w = w_expert + int64_t{col} * k;
        planar_scale = __ldg(reinterpret_cast<const float*>(w_expert + int64_t{n} * k) + col);
    } else {
        (void)expert_stride;
        w = bank + (int64_t{slot} * n + col) * blocks * Codec::kBlockBytes;
    }
    int rows[kMoeTileRows];
    float sums[kMoeTileRows]{};
    #pragma unroll
    for (int r = 0; r < kMoeTileRows; ++r)
        rows[r] = r < tile.count ? order[tile.first + r] / divisor : -1;
    if constexpr (PlanarChannelFp8) {
        int base = 0;
        if ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) {
            for (; base + 512 <= k; base += 512) {
                const uint4 q = __ldg(reinterpret_cast<const uint4*>(w + base + lane * 16));
                const uint32_t words[4]{q.x, q.y, q.z, q.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 raw = codec_detail::fp8x4_to_float4<DType::F8_E4M3>(words[j]);
                    const int offset = base + lane * 16 + j * 4;
                    #pragma unroll
                    for (int r = 0; r < kMoeTileRows; ++r) {
                        if (rows[r] < 0) continue;
                        const float* xp = x + int64_t{rows[r]} * input_stride + offset;
                        const float4 a = (reinterpret_cast<uintptr_t>(xp) & 15u) == 0u
                            ? __ldg(reinterpret_cast<const float4*>(xp))
                            : make_float4(__ldg(xp), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
                        sums[r] = __fadd_rn(sums[r], codec_detail::fp8x4_dot(a, raw));
                    }
                }
            }
        }
        for (; base + 128 <= k; base += 128) {
            const uint32_t word = (reinterpret_cast<uintptr_t>(w + base + lane * 4) & 3u) == 0u
                ? __ldg(reinterpret_cast<const uint32_t*>(w + base + lane * 4))
                : codec_detail::le32(w + base + lane * 4);
            const float4 raw = codec_detail::fp8x4_to_float4<DType::F8_E4M3>(word);
            #pragma unroll
            for (int r = 0; r < kMoeTileRows; ++r) {
                if (rows[r] < 0) continue;
                const float* xp = x + int64_t{rows[r]} * input_stride + base + lane * 4;
                const float4 a = (reinterpret_cast<uintptr_t>(xp) & 15u) == 0u
                    ? __ldg(reinterpret_cast<const float4*>(xp))
                    : make_float4(__ldg(xp), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
                sums[r] = __fadd_rn(sums[r], codec_detail::fp8x4_dot(a, raw));
            }
        }
    } else if constexpr (Codec::kFormat == DType::F8_E4M3_SCALED) {
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* blk = w + int64_t{b} * Codec::kBlockBytes;
            const float4 raw = codec_detail::fp8x4_to_float4<DType::F8_E4M3>(
                codec_detail::le32(blk + lane * 4));
            const float scale = codec_detail::float_bits(codec_detail::le32(blk + block));
            const float4 ws = make_float4(raw.x * scale, raw.y * scale, raw.z * scale, raw.w * scale);
            #pragma unroll
            for (int r = 0; r < kMoeTileRows; ++r) {
                if (rows[r] < 0) continue;
                const float* xp = x + int64_t{rows[r]} * input_stride + b * block + lane * 4;
                const float4 a = (reinterpret_cast<uintptr_t>(xp) & 15u) == 0u
                    ? __ldg(reinterpret_cast<const float4*>(xp))
                    : make_float4(__ldg(xp), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
                sums[r] = __fadd_rn(sums[r], codec_detail::fp8x4_dot(a, ws));
            }
        }
    } else if constexpr (Codec::kBlockSize == 1) {
        int base = 0;
        for (; base + 128 <= k; base += 128) {
            const float4 fw = codec_detail::fp8x4_to_float4<Codec::kFormat>(
                codec_detail::le32(w + base + lane * 4));
            #pragma unroll
            for (int r = 0; r < kMoeTileRows; ++r) {
                if (rows[r] < 0) continue;
                const float* xp = x + int64_t{rows[r]} * input_stride + base + lane * 4;
                const float4 a = (reinterpret_cast<uintptr_t>(xp) & 15u) == 0u
                    ? __ldg(reinterpret_cast<const float4*>(xp))
                    : make_float4(__ldg(xp), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
                sums[r] = __fadd_rn(sums[r], codec_detail::fp8x4_dot(a, fw));
            }
        }
        for (int c = base + lane; c < k; c += 32) {
            const float fw = codec_detail::fp8_value<Codec::kFormat>(w[c]);
            #pragma unroll
            for (int r = 0; r < kMoeTileRows; ++r) {
                if (rows[r] < 0) continue;
                sums[r] += __ldg(x + int64_t{rows[r]} * input_stride + c) * fw;
            }
        }
    } else {
        constexpr int step = 32 / Codec::kWarpBlockLanes;
        constexpr int values = block / Codec::kWarpBlockLanes;
        for (int b = lane / Codec::kWarpBlockLanes; b < blocks; b += step) {
            const int offset = lane % Codec::kWarpBlockLanes;
            float coeff[values];
            #pragma unroll
            for (int i = 0; i < values; ++i)
                coeff[i] = Codec::value(w + int64_t{b} * Codec::kBlockBytes, offset + 32 * i);
            #pragma unroll
            for (int r = 0; r < kMoeTileRows; ++r) {
                if (rows[r] < 0) continue;
                const auto* row = x + int64_t{rows[r]} * input_stride + b * block + offset;
                float partial = 0.0f;
                #pragma unroll
                for (int i = 0; i < values; ++i) partial += row[32 * i] * coeff[i];
                sums[r] += partial;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < kMoeTileRows; ++r) {
        if (rows[r] < 0) continue;
        const float sum = warp_reduce_sum(sums[r]);
        if (lane == 0) output[int64_t{order[tile.first + r]} * output_stride + local_col] =
            PlanarChannelFp8 ? (sum * planar_scale) : sum;
    }
}

template<DType Format>
__device__ __forceinline__ __nv_bfloat162 fp8x2_to_bf162(uint16_t packed) {
    static_assert(Format == DType::F8_E4M3 || Format == DType::F8_E5M2);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr __nv_fp8_interpretation_t interp =
        Format == DType::F8_E4M3 ? __NV_E4M3 : __NV_E5M2;
    const float2 f = __half22float2(half2(__nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(packed), interp)));
    return __float22bfloat162_rn(f);
#else
    return __float22bfloat162_rn(make_float2(
        codec_detail::fp8_value<Format>(static_cast<uint8_t>(packed)),
        codec_detail::fp8_value<Format>(static_cast<uint8_t>(packed >> 8))));
#endif
}

template<int kBn, int kBk, int kStride>
__device__ __forceinline__ void load_planar_fp8_tile_bf16(
        __nv_bfloat16 (&sB)[kBn][kStride], const uint8_t* w_expert, bool w_aligned16,
        int n_base, int n_end, int k, int k_pos, int tid, int block_threads,
        __nv_bfloat162 zero_bf162) {
    if (w_aligned16) {
        for (int i = tid; i < kBn * (kBk / 16); i += block_threads) {
            const int r = i / (kBk / 16);
            const int c = (i % (kBk / 16)) * 16;
            const int col = n_base + r;
            auto* dst = reinterpret_cast<__nv_bfloat162*>(&sB[r][c]);
            if (col < n_end) {
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                    w_expert + int64_t{col} * k + k_pos + c));
                dst[0] = fp8x2_to_bf162<DType::F8_E4M3>(static_cast<uint16_t>(v.x));
                dst[1] = fp8x2_to_bf162<DType::F8_E4M3>(static_cast<uint16_t>(v.x >> 16));
                dst[2] = fp8x2_to_bf162<DType::F8_E4M3>(static_cast<uint16_t>(v.y));
                dst[3] = fp8x2_to_bf162<DType::F8_E4M3>(static_cast<uint16_t>(v.y >> 16));
                dst[4] = fp8x2_to_bf162<DType::F8_E4M3>(static_cast<uint16_t>(v.z));
                dst[5] = fp8x2_to_bf162<DType::F8_E4M3>(static_cast<uint16_t>(v.z >> 16));
                dst[6] = fp8x2_to_bf162<DType::F8_E4M3>(static_cast<uint16_t>(v.w));
                dst[7] = fp8x2_to_bf162<DType::F8_E4M3>(static_cast<uint16_t>(v.w >> 16));
            } else {
                #pragma unroll
                for (int t = 0; t < 8; ++t) dst[t] = zero_bf162;
            }
        }
    } else {
        for (int i = tid; i < kBn * (kBk / 4); i += block_threads) {
            const int r = i / (kBk / 4);
            const int c = (i % (kBk / 4)) * 4;
            const int col = n_base + r;
            auto* dst = reinterpret_cast<__nv_bfloat162*>(&sB[r][c]);
            if (col < n_end) {
                const uint32_t packed = codec_detail::le32(
                    w_expert + int64_t{col} * k + k_pos + c);
                dst[0] = fp8x2_to_bf162<DType::F8_E4M3>(static_cast<uint16_t>(packed));
                dst[1] = fp8x2_to_bf162<DType::F8_E4M3>(static_cast<uint16_t>(packed >> 16));
            } else {
                dst[0] = zero_bf162;
                dst[1] = zero_bf162;
            }
        }
    }
}

// BF16 Tensor Core (m16n8k16) grouped FP8 projection.
// Each finite FP8 value (E4M3/E5M2) converts losslessly to BF16. For
// block-scaled F8_E4M3_SCALED the per-128 block scale is NEVER pre-multiplied
// into BF16: each K=128 block accumulates into acc_blk and folds into acc_outer
// in FP32 via fmaf(acc_blk, scale, acc_outer). For PlanarChannelFp8 each row
// has one FP32 scale loaded once in the prologue and applied once in the epilogue.
template<class Codec, int BM, bool PlanarChannelFp8 = false>
__global__ void k_fp8_expert_tiles_bf16_tc(const float* x, const uint8_t* bank, float* output,
                                           const MoeExpertTile* tasks, const int* total,
                                           const int32_t* order, int n, int k, int divisor,
                                           int input_stride, int output_stride,
                                           const int32_t* locations, const uint8_t* window,
                                           size_t expert_stride = 0, int n_offset = 0, int panel_n = 0) {
    static_assert(BM == 32 || BM == 64);
    static_assert(Codec::kFloatOnly);
    static_assert(Codec::kFormat == DType::F8_E4M3_SCALED ? Codec::kBlockSize == 128 : Codec::kBlockSize == 1);
    static_assert(!PlanarChannelFp8 || Codec::kFormat == DType::F8_E4M3_SCALED);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (blockIdx.y >= *total) return;
    constexpr int kBn = 64;
    constexpr int kBk = 32;
    constexpr int kStride = 40;
    constexpr int kWarpsN = 2;
    constexpr bool kScaled = (Codec::kFormat == DType::F8_E4M3_SCALED);
    constexpr bool kBlockScaled = kScaled && !PlanarChannelFp8;
    constexpr DType kFp8Fmt = kScaled ? DType::F8_E4M3 : Codec::kFormat;

    __shared__ alignas(16) __nv_bfloat16 sA[BM][kStride];
    __shared__ alignas(16) __nv_bfloat16 sB[kBn][kStride];
    __shared__ float sm_b_scale[kScaled ? kBn : 1];
    __shared__ int in_rows[BM];
    __shared__ int out_rows[BM];

    const int tid = threadIdx.x;
    const MoeExpertTile tile = tasks[blockIdx.y];
    const int out_n = panel_n ? panel_n : n;
    const int n_end = min(n, n_offset + out_n);
    const int n_base = n_offset + static_cast<int>(blockIdx.x) * kBn;
    if (tid < BM) {
        if (tid < tile.count) {
            const int route = order[tile.first + tid];
            in_rows[tid] = route / divisor;
            out_rows[tid] = route;
        } else {
            in_rows[tid] = -1;
            out_rows[tid] = -1;
        }
    }
    __syncthreads();

    int slot = locations ? locations[tile.slot] : tile.slot;
    if (slot < 0) { bank = window; slot = ~slot; }

    const uint8_t* w_expert = nullptr;
    bool w_aligned16 = false;
    if constexpr (PlanarChannelFp8) {
        const size_t stride_bytes = expert_stride ? expert_stride
            : channel_fp8_planar_bytes(static_cast<size_t>(n), static_cast<size_t>(k));
        w_expert = bank + static_cast<size_t>(slot) * stride_bytes;
        w_aligned16 = (reinterpret_cast<uintptr_t>(w_expert) & 15u) == 0u;
        if (tid < kBn) {
            const int col = n_base + tid;
            const float* w_scales = reinterpret_cast<const float*>(w_expert + int64_t{n} * k);
            sm_b_scale[tid] = (col < n_end) ? __ldg(w_scales + col) : 0.0f;
        }
    } else {
        (void)expert_stride;
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warp_m = warp / kWarpsN;
    const int warp_n = warp % kWarpsN;
    const int wm = warp_m * 16;
    const int wn = warp_n * 32;
    const int arow = lane & 15;
    const int acol = (lane >> 4) << 3;
    const int brow = (lane & 7) + ((lane & 16) >> 1);
    const int bcol = lane & 8;
    const bool warp_active = wm < tile.count;
    const __nv_bfloat162 zero_bf162 = __float22bfloat162_rn(make_float2(0.0f, 0.0f));

    auto load_a = [&](int k_pos) {
        for (int i = tid; i < BM * (kBk / 4); i += blockDim.x) {
            const int r = i / (kBk / 4);
            const int c = (i % (kBk / 4)) * 4;
            const int src_row = in_rows[r];
            auto* dst = reinterpret_cast<__nv_bfloat162*>(&sA[r][c]);
            if (src_row >= 0) {
                const float* xp = x + int64_t{src_row} * input_stride + k_pos + c;
                const float4 v = (reinterpret_cast<uintptr_t>(xp) & 15u) == 0u
                    ? __ldg(reinterpret_cast<const float4*>(xp))
                    : make_float4(__ldg(xp), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
                dst[0] = __float22bfloat162_rn(make_float2(v.x, v.y));
                dst[1] = __float22bfloat162_rn(make_float2(v.z, v.w));
            } else {
                dst[0] = zero_bf162;
                dst[1] = zero_bf162;
            }
        }
    };

    float4 acc_outer[4]{};
    if constexpr (kBlockScaled) {
        const int64_t num_blocks = k / 128;
        for (int k_outer = 0; k_outer < k; k_outer += 128) {
            const int blk_idx = k_outer / 128;
            if (tid < kBn) {
                const int col = n_base + tid;
                if (col < n_end) {
                    const uint8_t* blk = bank + ((int64_t{slot} * n + col) * num_blocks + blk_idx)
                                              * Codec::kBlockBytes;
                    sm_b_scale[tid] = codec_detail::float_bits(codec_detail::le32(blk + 128));
                } else {
                    sm_b_scale[tid] = 0.0f;
                }
            }
            float4 acc_blk[4]{};
            for (int k_step = 0; k_step < 128; k_step += kBk) {
                load_a(k_outer + k_step);
                for (int i = tid; i < kBn * (kBk / 4); i += blockDim.x) {
                    const int r = i / (kBk / 4);
                    const int c = (i % (kBk / 4)) * 4;
                    const int col = n_base + r;
                    auto* dst = reinterpret_cast<__nv_bfloat162*>(&sB[r][c]);
                    if (col < n_end) {
                        const uint8_t* bp = bank + ((int64_t{slot} * n + col) * num_blocks + blk_idx)
                                                 * Codec::kBlockBytes + k_step + c;
                        const uint32_t packed = codec_detail::le32(bp);
                        dst[0] = fp8x2_to_bf162<kFp8Fmt>(static_cast<uint16_t>(packed));
                        dst[1] = fp8x2_to_bf162<kFp8Fmt>(static_cast<uint16_t>(packed >> 16));
                    } else {
                        dst[0] = zero_bf162;
                        dst[1] = zero_bf162;
                    }
                }
                __syncthreads();
                if (warp_active) {
                    #pragma unroll
                    for (int kk = 0; kk < kBk; kk += 16) {
                        const uint4 a = attention_load_x4<false>(&sA[wm + arow][kk + acol]);
                        const uint4 b0 = attention_load_x4<false>(&sB[wn + brow][kk + bcol]);
                        const uint4 b1 = attention_load_x4<false>(&sB[wn + 16 + brow][kk + bcol]);
                        attention_mma<true>(acc_blk[0], a, make_uint2(b0.x, b0.y));
                        attention_mma<true>(acc_blk[1], a, make_uint2(b0.z, b0.w));
                        attention_mma<true>(acc_blk[2], a, make_uint2(b1.x, b1.y));
                        attention_mma<true>(acc_blk[3], a, make_uint2(b1.z, b1.w));
                    }
                }
                __syncthreads();
            }
            if (warp_active) {
                const int c0 = (lane & 3) * 2;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float s0 = sm_b_scale[wn + j * 8 + c0];
                    const float s1 = sm_b_scale[wn + j * 8 + c0 + 1];
                    acc_outer[j].x = fmaf(acc_blk[j].x, s0, acc_outer[j].x);
                    acc_outer[j].y = fmaf(acc_blk[j].y, s1, acc_outer[j].y);
                    acc_outer[j].z = fmaf(acc_blk[j].z, s0, acc_outer[j].z);
                    acc_outer[j].w = fmaf(acc_blk[j].w, s1, acc_outer[j].w);
                }
            }
            if (k_outer + 128 < k) __syncthreads();
        }
    } else {
        for (int k_pos = 0; k_pos < k; k_pos += kBk) {
            load_a(k_pos);
            if constexpr (PlanarChannelFp8) {
                load_planar_fp8_tile_bf16<kBn, kBk, kStride>(
                    sB, w_expert, w_aligned16, n_base, n_end, k, k_pos, tid, blockDim.x, zero_bf162);
            } else {
                for (int i = tid; i < kBn * (kBk / 4); i += blockDim.x) {
                    const int r = i / (kBk / 4);
                    const int c = (i % (kBk / 4)) * 4;
                    const int col = n_base + r;
                    auto* dst = reinterpret_cast<__nv_bfloat162*>(&sB[r][c]);
                    if (col < n_end) {
                        const uint8_t* bp = bank + (int64_t{slot} * n + col) * k + k_pos + c;
                        const uint32_t packed = codec_detail::le32(bp);
                        dst[0] = fp8x2_to_bf162<kFp8Fmt>(static_cast<uint16_t>(packed));
                        dst[1] = fp8x2_to_bf162<kFp8Fmt>(static_cast<uint16_t>(packed >> 16));
                    } else {
                        dst[0] = zero_bf162;
                        dst[1] = zero_bf162;
                    }
                }
            }
            __syncthreads();
            if (warp_active) {
                #pragma unroll
                for (int kk = 0; kk < kBk; kk += 16) {
                    const uint4 a = attention_load_x4<false>(&sA[wm + arow][kk + acol]);
                    const uint4 b0 = attention_load_x4<false>(&sB[wn + brow][kk + bcol]);
                    const uint4 b1 = attention_load_x4<false>(&sB[wn + 16 + brow][kk + bcol]);
                    attention_mma<true>(acc_outer[0], a, make_uint2(b0.x, b0.y));
                    attention_mma<true>(acc_outer[1], a, make_uint2(b0.z, b0.w));
                    attention_mma<true>(acc_outer[2], a, make_uint2(b1.x, b1.y));
                    attention_mma<true>(acc_outer[3], a, make_uint2(b1.z, b1.w));
                }
            }
            if (k_pos + kBk < k) __syncthreads();
        }
    }

    if (warp_active) {
        const int r0 = lane >> 2;
        const int r1 = r0 + 8;
        const int c0 = (lane & 3) * 2;
        const int m0 = wm + r0;
        const int m1 = wm + r1;
        const int out_r0 = m0 < tile.count ? out_rows[m0] : -1;
        const int out_r1 = m1 < tile.count ? out_rows[m1] : -1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col0 = n_base + wn + j * 8 + c0;
            const int col1 = col0 + 1;
            const float s0 = PlanarChannelFp8 ? sm_b_scale[wn + j * 8 + c0] : 1.0f;
            const float s1 = PlanarChannelFp8 ? sm_b_scale[wn + j * 8 + c0 + 1] : 1.0f;
            if (out_r0 >= 0) {
                float* op0 = output + int64_t{out_r0} * output_stride;
                if (col0 < n_end) op0[col0 - n_offset] = PlanarChannelFp8 ? (acc_outer[j].x * s0) : acc_outer[j].x;
                if (col1 < n_end) op0[col1 - n_offset] = PlanarChannelFp8 ? (acc_outer[j].y * s1) : acc_outer[j].y;
            }
            if (out_r1 >= 0) {
                float* op1 = output + int64_t{out_r1} * output_stride;
                if (col0 < n_end) op1[col0 - n_offset] = PlanarChannelFp8 ? (acc_outer[j].z * s0) : acc_outer[j].z;
                if (col1 < n_end) op1[col1 - n_offset] = PlanarChannelFp8 ? (acc_outer[j].w * s1) : acc_outer[j].w;
            }
        }
    }
#else
    (void)x; (void)bank; (void)output; (void)tasks; (void)total; (void)order;
    (void)n; (void)k; (void)divisor; (void)input_stride; (void)output_stride;
    (void)locations; (void)window; (void)expert_stride; (void)n_offset; (void)panel_n;
#endif
}

// Fused planar ChannelFp8 Gate + Up + SwiGLU/GeGLU BF16 Tensor Core kernel.
// Uses full-width BK=64 (100% thread utilization on 256-thread uint4 weight
// loads), shares sA and ldmatrix A fragments across gate and up, and writes
// BF16 activations directly to act_out with zero intermediate FP32 gate_up
// buffer, zero memset, and zero separate activation launch.
template<int BM, bool Gelu>
__global__ void k_fp8_planar_gate_up_act_bf16_tc(const float* x, const uint8_t* gate_bank,
                                                 const uint8_t* up_bank, __nv_bfloat16* act_out,
                                                 const MoeExpertTile* tasks, const int* total,
                                                 const int32_t* order, int inter, int hidden,
                                                 int divisor, const int32_t* locations,
                                                 const uint8_t* gate_window,
                                                 const uint8_t* up_window,
                                                 size_t gate_stride, size_t up_stride) {
    static_assert(BM == 32 || BM == 64);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (blockIdx.y >= *total) return;
    constexpr int kBn = 64;
    constexpr int kBk = 64;
    constexpr int kStride = 72;
    constexpr int kWarpsN = 2;

    __shared__ alignas(16) __nv_bfloat16 sA[BM][kStride];
    __shared__ alignas(16) __nv_bfloat16 sBg[kBn][kStride];
    __shared__ alignas(16) __nv_bfloat16 sBu[kBn][kStride];
    __shared__ float sm_sg[kBn];
    __shared__ float sm_su[kBn];
    __shared__ int in_rows[BM];
    __shared__ int out_rows[BM];

    const int tid = threadIdx.x;
    const MoeExpertTile tile = tasks[blockIdx.y];
    const int n_base = static_cast<int>(blockIdx.x) * kBn;

    if (tid < BM) {
        if (tid < tile.count) {
            const int route = order[tile.first + tid];
            in_rows[tid] = route / divisor;
            out_rows[tid] = route;
        } else {
            in_rows[tid] = -1;
            out_rows[tid] = -1;
        }
    }

    int slot = locations ? locations[tile.slot] : tile.slot;
    const uint8_t* g_bank = gate_bank;
    const uint8_t* u_bank = up_bank;
    if (slot < 0) {
        g_bank = gate_window;
        u_bank = up_window;
        slot = ~slot;
    }

    const size_t g_stride = gate_stride ? gate_stride
        : channel_fp8_planar_bytes(static_cast<size_t>(inter), static_cast<size_t>(hidden));
    const size_t u_stride = up_stride ? up_stride
        : channel_fp8_planar_bytes(static_cast<size_t>(inter), static_cast<size_t>(hidden));
    const uint8_t* wg_expert = g_bank + static_cast<size_t>(slot) * g_stride;
    const uint8_t* wu_expert = u_bank + static_cast<size_t>(slot) * u_stride;
    const bool wg_aligned16 = (reinterpret_cast<uintptr_t>(wg_expert) & 15u) == 0u;
    const bool wu_aligned16 = (reinterpret_cast<uintptr_t>(wu_expert) & 15u) == 0u;

    if (tid < kBn) {
        const int col = n_base + tid;
        const float* wg_scales = reinterpret_cast<const float*>(wg_expert + int64_t{inter} * hidden);
        const float* wu_scales = reinterpret_cast<const float*>(wu_expert + int64_t{inter} * hidden);
        sm_sg[tid] = (col < inter) ? __ldg(wg_scales + col) : 0.0f;
        sm_su[tid] = (col < inter) ? __ldg(wu_scales + col) : 0.0f;
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warp_m = warp / kWarpsN;
    const int warp_n = warp % kWarpsN;
    const int wm = warp_m * 16;
    const int wn = warp_n * 32;
    const int arow = lane & 15;
    const int acol = (lane >> 4) << 3;
    const int brow = (lane & 7) + ((lane & 16) >> 1);
    const int bcol = lane & 8;
    const bool warp_active = wm < tile.count;
    const __nv_bfloat162 zero_bf162 = __float22bfloat162_rn(make_float2(0.0f, 0.0f));

    float4 acc_g[4]{};
    float4 acc_u[4]{};
    for (int k_pos = 0; k_pos < hidden; k_pos += kBk) {
        for (int i = tid; i < BM * (kBk / 4); i += blockDim.x) {
            const int r = i / (kBk / 4);
            const int c = (i % (kBk / 4)) * 4;
            const int src_row = in_rows[r];
            auto* dst = reinterpret_cast<__nv_bfloat162*>(&sA[r][c]);
            if (src_row >= 0) {
                const float* xp = x + int64_t{src_row} * hidden + k_pos + c;
                const float4 v = (reinterpret_cast<uintptr_t>(xp) & 15u) == 0u
                    ? __ldg(reinterpret_cast<const float4*>(xp))
                    : make_float4(__ldg(xp), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
                dst[0] = __float22bfloat162_rn(make_float2(v.x, v.y));
                dst[1] = __float22bfloat162_rn(make_float2(v.z, v.w));
            } else {
                dst[0] = zero_bf162;
                dst[1] = zero_bf162;
            }
        }
        load_planar_fp8_tile_bf16<kBn, kBk, kStride>(
            sBg, wg_expert, wg_aligned16, n_base, inter, hidden, k_pos, tid, blockDim.x, zero_bf162);
        load_planar_fp8_tile_bf16<kBn, kBk, kStride>(
            sBu, wu_expert, wu_aligned16, n_base, inter, hidden, k_pos, tid, blockDim.x, zero_bf162);
        __syncthreads();
        if (warp_active) {
            #pragma unroll
            for (int kk = 0; kk < kBk; kk += 16) {
                const uint4 a = attention_load_x4<false>(&sA[wm + arow][kk + acol]);
                const uint4 bg0 = attention_load_x4<false>(&sBg[wn + brow][kk + bcol]);
                const uint4 bg1 = attention_load_x4<false>(&sBg[wn + 16 + brow][kk + bcol]);
                attention_mma<true>(acc_g[0], a, make_uint2(bg0.x, bg0.y));
                attention_mma<true>(acc_g[1], a, make_uint2(bg0.z, bg0.w));
                attention_mma<true>(acc_g[2], a, make_uint2(bg1.x, bg1.y));
                attention_mma<true>(acc_g[3], a, make_uint2(bg1.z, bg1.w));
                const uint4 bu0 = attention_load_x4<false>(&sBu[wn + brow][kk + bcol]);
                const uint4 bu1 = attention_load_x4<false>(&sBu[wn + 16 + brow][kk + bcol]);
                attention_mma<true>(acc_u[0], a, make_uint2(bu0.x, bu0.y));
                attention_mma<true>(acc_u[1], a, make_uint2(bu0.z, bu0.w));
                attention_mma<true>(acc_u[2], a, make_uint2(bu1.x, bu1.y));
                attention_mma<true>(acc_u[3], a, make_uint2(bu1.z, bu1.w));
            }
        }
        if (k_pos + kBk < hidden) __syncthreads();
    }

    if (warp_active) {
        const int r0 = lane >> 2;
        const int r1 = r0 + 8;
        const int c0 = (lane & 3) * 2;
        const int m0 = wm + r0;
        const int m1 = wm + r1;
        const int out_r0 = m0 < tile.count ? out_rows[m0] : -1;
        const int out_r1 = m1 < tile.count ? out_rows[m1] : -1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int lc0 = wn + j * 8 + c0;
            const int col0 = n_base + lc0;
            const int col1 = col0 + 1;
            const float sg0 = sm_sg[lc0];
            const float sg1 = sm_sg[lc0 + 1];
            const float su0 = sm_su[lc0];
            const float su1 = sm_su[lc0 + 1];
            if (out_r0 >= 0) {
                __nv_bfloat16* op0 = act_out + int64_t{out_r0} * inter;
                if (col1 < inter) {
                    const float v0 = gated_activation<Gelu>(acc_g[j].x * sg0, acc_u[j].x * su0);
                    const float v1 = gated_activation<Gelu>(acc_g[j].y * sg1, acc_u[j].y * su1);
                    *reinterpret_cast<__nv_bfloat162*>(op0 + col0) =
                        __float22bfloat162_rn(make_float2(v0, v1));
                } else if (col0 < inter) {
                    op0[col0] = __float2bfloat16_rn(
                        gated_activation<Gelu>(acc_g[j].x * sg0, acc_u[j].x * su0));
                }
            }
            if (out_r1 >= 0) {
                __nv_bfloat16* op1 = act_out + int64_t{out_r1} * inter;
                if (col1 < inter) {
                    const float v0 = gated_activation<Gelu>(acc_g[j].z * sg0, acc_u[j].z * su0);
                    const float v1 = gated_activation<Gelu>(acc_g[j].w * sg1, acc_u[j].w * su1);
                    *reinterpret_cast<__nv_bfloat162*>(op1 + col0) =
                        __float22bfloat162_rn(make_float2(v0, v1));
                } else if (col0 < inter) {
                    op1[col0] = __float2bfloat16_rn(
                        gated_activation<Gelu>(acc_g[j].z * sg0, acc_u[j].z * su0));
                }
            }
        }
    }
#else
    (void)x; (void)gate_bank; (void)up_bank; (void)act_out; (void)tasks; (void)total;
    (void)order; (void)inter; (void)hidden; (void)divisor; (void)locations;
    (void)gate_window; (void)up_window; (void)gate_stride; (void)up_stride;
#endif
}

// Striped planar ChannelFp8 down projection reading BF16 activations directly
// with uint4 loads and full-width BK=64 weight tiles (100% thread utilization).
template<int BM>
__global__ void k_fp8_planar_down_bf16_tc(const __nv_bfloat16* x_bf16, const uint8_t* bank,
                                          float* output, const MoeExpertTile* tasks,
                                          const int* total, const int32_t* order,
                                          int hidden, int inter, int n_offset, int panel_n,
                                          const int32_t* locations, const uint8_t* window,
                                          size_t expert_stride) {
    static_assert(BM == 32 || BM == 64);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (blockIdx.y >= *total) return;
    constexpr int kBn = 64;
    constexpr int kBk = 64;
    constexpr int kStride = 72;
    constexpr int kWarpsN = 2;

    __shared__ alignas(16) __nv_bfloat16 sA[BM][kStride];
    __shared__ alignas(16) __nv_bfloat16 sB[kBn][kStride];
    __shared__ float sm_b_scale[kBn];
    __shared__ int rows[BM];

    const int tid = threadIdx.x;
    const MoeExpertTile tile = tasks[blockIdx.y];
    const int n_base = n_offset + static_cast<int>(blockIdx.x) * kBn;
    const int n_end = min(hidden, n_offset + panel_n);

    if (tid < BM) {
        rows[tid] = tid < tile.count ? order[tile.first + tid] : -1;
    }

    int slot = locations ? locations[tile.slot] : tile.slot;
    if (slot < 0) { bank = window; slot = ~slot; }

    const size_t stride_bytes = expert_stride ? expert_stride
        : channel_fp8_planar_bytes(static_cast<size_t>(hidden), static_cast<size_t>(inter));
    const uint8_t* w_expert = bank + static_cast<size_t>(slot) * stride_bytes;
    const bool w_aligned16 = (reinterpret_cast<uintptr_t>(w_expert) & 15u) == 0u;
    if (tid < kBn) {
        const int col = n_base + tid;
        const float* w_scales = reinterpret_cast<const float*>(w_expert + int64_t{hidden} * inter);
        sm_b_scale[tid] = (col < n_end) ? __ldg(w_scales + col) : 0.0f;
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warp_m = warp / kWarpsN;
    const int warp_n = warp % kWarpsN;
    const int wm = warp_m * 16;
    const int wn = warp_n * 32;
    const int arow = lane & 15;
    const int acol = (lane >> 4) << 3;
    const int brow = (lane & 7) + ((lane & 16) >> 1);
    const int bcol = lane & 8;
    const bool warp_active = wm < tile.count;
    const __nv_bfloat162 zero_bf162 = __float22bfloat162_rn(make_float2(0.0f, 0.0f));
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);

    float4 acc_outer[4]{};
    for (int k_pos = 0; k_pos < inter; k_pos += kBk) {
        for (int i = tid; i < BM * (kBk / 8); i += blockDim.x) {
            const int r = i / (kBk / 8);
            const int c = (i % (kBk / 8)) * 8;
            const int src_row = rows[r];
            auto* dst = reinterpret_cast<uint4*>(&sA[r][c]);
            if (src_row >= 0) {
                *dst = __ldg(reinterpret_cast<const uint4*>(
                    x_bf16 + int64_t{src_row} * inter + k_pos + c));
            } else {
                *dst = zero_u4;
            }
        }
        load_planar_fp8_tile_bf16<kBn, kBk, kStride>(
            sB, w_expert, w_aligned16, n_base, n_end, inter, k_pos, tid, blockDim.x, zero_bf162);
        __syncthreads();
        if (warp_active) {
            #pragma unroll
            for (int kk = 0; kk < kBk; kk += 16) {
                const uint4 a = attention_load_x4<false>(&sA[wm + arow][kk + acol]);
                const uint4 b0 = attention_load_x4<false>(&sB[wn + brow][kk + bcol]);
                const uint4 b1 = attention_load_x4<false>(&sB[wn + 16 + brow][kk + bcol]);
                attention_mma<true>(acc_outer[0], a, make_uint2(b0.x, b0.y));
                attention_mma<true>(acc_outer[1], a, make_uint2(b0.z, b0.w));
                attention_mma<true>(acc_outer[2], a, make_uint2(b1.x, b1.y));
                attention_mma<true>(acc_outer[3], a, make_uint2(b1.z, b1.w));
            }
        }
        if (k_pos + kBk < inter) __syncthreads();
    }

    if (warp_active) {
        const int r0 = lane >> 2;
        const int r1 = r0 + 8;
        const int c0 = (lane & 3) * 2;
        const int m0 = wm + r0;
        const int m1 = wm + r1;
        const int out_r0 = m0 < tile.count ? rows[m0] : -1;
        const int out_r1 = m1 < tile.count ? rows[m1] : -1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int lc0 = wn + j * 8 + c0;
            const int col0 = n_base + lc0;
            const int col1 = col0 + 1;
            const float s0 = sm_b_scale[lc0];
            const float s1 = sm_b_scale[lc0 + 1];
            if (out_r0 >= 0) {
                float* op0 = output + int64_t{out_r0} * panel_n;
                if (col1 < n_end && ((panel_n & 1) == 0)) {
                    *reinterpret_cast<float2*>(op0 + (col0 - n_offset)) =
                        make_float2(acc_outer[j].x * s0, acc_outer[j].y * s1);
                } else {
                    if (col0 < n_end) op0[col0 - n_offset] = acc_outer[j].x * s0;
                    if (col1 < n_end) op0[col1 - n_offset] = acc_outer[j].y * s1;
                }
            }
            if (out_r1 >= 0) {
                float* op1 = output + int64_t{out_r1} * panel_n;
                if (col1 < n_end && ((panel_n & 1) == 0)) {
                    *reinterpret_cast<float2*>(op1 + (col0 - n_offset)) =
                        make_float2(acc_outer[j].z * s0, acc_outer[j].w * s1);
                } else {
                    if (col0 < n_end) op1[col0 - n_offset] = acc_outer[j].z * s0;
                    if (col1 < n_end) op1[col1 - n_offset] = acc_outer[j].w * s1;
                }
            }
        }
    }
#else
    (void)x_bf16; (void)bank; (void)output; (void)tasks; (void)total; (void)order;
    (void)hidden; (void)inter; (void)n_offset; (void)panel_n;
    (void)locations; (void)window; (void)expert_stride;
#endif
}

bool fp8_tc_supported() {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void)cudaGetLastError();
        return false;
    }
    static std::array<std::atomic<int8_t>, 64> cache{};
    if (dev < static_cast<int>(cache.size())) {
        const int8_t cached = cache[dev].load(std::memory_order_relaxed);
        if (cached != 0) return cached > 0;
    }
    int major = 0;
    const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                    major >= 8;
    (void)cudaGetLastError();
    if (dev < static_cast<int>(cache.size()))
        cache[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
    return ok;
}

// Reuse the gate half in place. Down reads the same 2*inter row stride.
__global__ void k_float_gate(float* gu, int inter, bool geglu) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= inter) return;
    auto* g = gu + static_cast<int64_t>(blockIdx.y) * 2 * inter + col;
    *g = geglu ? gated_activation<true>(*g, g[inter]) : gated_activation<false>(*g, g[inter]);
}

auto grouped_workspace(int rows, int hidden, int inter, int routes, int slots, int capacity) {
    return std::array<Tensor, 9>{
        Tensor::make_contiguous({slots}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({slots}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({routes}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({capacity, static_cast<int64_t>(sizeof(MoeExpertTile) / sizeof(int))}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({1}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({rows, hidden}, DType::Q8_1, Backend::CUDA),
        Tensor::make_contiguous({routes, 2LL * inter}, DType::F32, Backend::CUDA),
        Tensor::make_contiguous({routes, inter}, DType::Q8_1, Backend::CUDA),
        Tensor::make_contiguous({routes, hidden}, DType::F32, Backend::CUDA),
    };
}

constexpr int kFloatDownPanel = 256;

auto grouped_float_workspace(int hidden, int inter, int routes, int slots, int capacity) {
    return std::array<Tensor, 7>{
        Tensor::make_contiguous({slots}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({slots}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({routes}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({capacity, static_cast<int64_t>(sizeof(MoeExpertTile) / sizeof(int))}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({1}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({routes, 2LL * inter}, DType::F32, Backend::CUDA),
        Tensor::make_contiguous({routes, std::min(hidden, kFloatDownPanel)}, DType::F32, Backend::CUDA),
    };
}

auto grouped_planar_fp8_workspace(int hidden, int inter, int routes, int slots, int capacity) {
    return std::array<Tensor, 7>{
        Tensor::make_contiguous({slots}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({slots}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({routes}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({capacity, static_cast<int64_t>(sizeof(MoeExpertTile) / sizeof(int))}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({1}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({routes, inter}, DType::BF16, Backend::CUDA),
        Tensor::make_contiguous({routes, std::min(hidden, kFloatDownPanel)}, DType::F32, Backend::CUDA),
    };
}

bool supports_fused_planar_fp8(const Tensor& gate, const Tensor& up, const Tensor& down,
                               int hidden, int inter, bool planar_fp8, int tile_rows) {
    return planar_fp8 && up.data &&
        gate.dtype == DType::F8_E4M3_SCALED &&
        up.dtype == DType::F8_E4M3_SCALED &&
        down.dtype == DType::F8_E4M3_SCALED &&
        fp8_tc_supported() &&
        (tile_rows == 64 || tile_rows == 32) &&
        (hidden % 128) == 0 && (inter % 128) == 0;
}

int tile_capacity(int routes, int slots, int tile_rows = kMoeTileRows) {
    return static_cast<int>(std::min<int64_t>(routes, int64_t{routes / tile_rows} + slots));
}

std::optional<size_t> workspace_end(size_t offset, size_t capacity, std::span<const size_t> sizes) {
    for (const size_t bytes : sizes) {
        offset = fusionrt::detail::checked_align_up(offset, size_t{256});
        if (offset > capacity || bytes > capacity - offset) return std::nullopt;
        offset += bytes;
    }
    return offset;
}

template<size_t Size>
std::optional<size_t> workspace_end(size_t offset, size_t capacity, const std::array<Tensor, Size>& work) {
    std::array<size_t, Size> sizes{};
    std::ranges::transform(work, sizes.begin(), [](const Tensor& t) { return t.nbytes(); });
    return workspace_end(offset, capacity, sizes);
}

bool grouped_dimensions(int rows, int hidden, int inter, int top_k) {
    // The activation and float tile kernels index routes via grid.y. The
    // output reduction uses signed 32-bit indices including launch padding.
    return rows > 0 && top_k > 0 && rows <= 65535 / top_k &&
        hidden > 0 && hidden % 32 == 0 && int64_t{rows} * hidden <= INT_MAX - 255 &&
        inter > 0 && inter % 32 == 0 && inter <= INT_MAX / 2;
}

bool grouped_mmq_fits(size_t offset, size_t bytes, int rows, int hidden, int inter, int top_k, int slots,
                      bool fp = false, int tile_rows = kMoeTileRows, bool fused_planar_fp8 = false) {
    if (!grouped_dimensions(rows, hidden, inter, top_k) || slots <= 0) return false;
    const int routes = rows * top_k;
    const int capacity = tile_capacity(routes, slots, tile_rows);
    if (int64_t{capacity} * ((std::max<int64_t>(hidden, 2LL * inter) - 1) / 64 + 1) > INT_MAX) return false;
    if (fused_planar_fp8)
        return workspace_end(offset, bytes, grouped_planar_fp8_workspace(hidden, inter, routes, slots, capacity)).has_value();
    if (fp) return workspace_end(offset, bytes, grouped_float_workspace(hidden, inter, routes, slots, capacity)).has_value();
    return workspace_end(offset, bytes, grouped_workspace(rows, hidden, inter, routes, slots, capacity)).has_value();
}

#ifdef FUSIONRT_NVFP4_SM120
bool supports_native_grouped(const Tensor& gate, const Tensor& up, const Tensor& down,
                             int hidden, int inter, MoeProjectionScales scales) {
    return native_fp4_moe(gate.dtype) && (!up.data || up.dtype == gate.dtype) && down.dtype == gate.dtype &&
        ((!scales.gate && !scales.up) || (up.data && gate.dtype == DType::NVFP4)) &&
        hidden > 0 && hidden % 64 == 0 && inter > 0 && inter % 64 == 0 &&
        reinterpret_cast<uintptr_t>(gate.ptr()) % 4 == 0 &&
        (!up.data || reinterpret_cast<uintptr_t>(up.ptr()) % 4 == 0) &&
        reinterpret_cast<uintptr_t>(down.ptr()) % 4 == 0;
}

auto native_grouped_workspace(int rows, int hidden, int inter, int routes, int slots, int capacity) {
    return std::array{
        static_cast<size_t>(slots) * sizeof(int),
        static_cast<size_t>(slots) * sizeof(int),
        static_cast<size_t>(routes) * sizeof(int32_t),
        static_cast<size_t>(capacity) * sizeof(MoeExpertTile),
        sizeof(int),
        std::max(nvfp4_sm120::act_bytes(rows, hidden), nvfp4_sm120::act_bytes(routes, inter)),
        static_cast<size_t>(routes) * 2 * inter * sizeof(float),
    };
}
#endif

bool grouped_integer_weight(DType type) {
    return cost_detail::mmq_weight_alignment(type) != 0 || type == DType::Q2_K ||
        (is_weight_codec_dtype(type) && !dtype_is_fp8(type));
}

bool valid_grouped_projections(const Tensor& gate, const Tensor& up, const Tensor& down,
                               int rows, int hidden, int inter, int top_k, int experts) {
    if (!grouped_dimensions(rows, hidden, inter, top_k) || experts < top_k ||
        gate.ndim != 3 || gate.shape[0] <= 0 || gate.shape[0] > INT_MAX) return false;
    const auto packed = [&](const Tensor& t, int64_t out, int in) {
        return t.data && t.ndim == 3 && t.shape[0] == gate.shape[0] &&
            t.shape[1] == out && t.shape[2] == in && in % dtype_block_size(t.dtype) == 0 &&
            !t.hadamard_block && !t.hadamard_signs && t.is_contiguous();
    };
    if (!packed(gate, up.data ? inter : 2LL * inter, hidden) ||
        (up.data && !packed(up, inter, hidden)) || !packed(down, hidden, inter)) return false;
    return float_moe_projections(gate.dtype, up.data ? up.dtype : gate.dtype, down.dtype) ||
        (grouped_integer_weight(gate.dtype) && (!up.data || grouped_integer_weight(up.dtype)) &&
         grouped_integer_weight(down.dtype));
}

}  // namespace

void accumulate_moe_route_counts(const int32_t* ids, int routes, int32_t* counts, int experts, cudaStream_t stream) {
    constexpr int threads = 256;
    k_bin_moe_routes<false><<<1 + (routes - 1) / threads, threads, 0, stream>>>(
        ids, nullptr, counts, nullptr, nullptr, routes, experts, 0, experts);
    FUSIONRT_CUDA_CHECK(cudaGetLastError());
}

bool moe_grouped_mmq_fits(const CudaArena& arena, int rows, int hidden, int inter, int top_k, int slots) {
    return grouped_mmq_fits(arena.used(), arena.capacity(), rows, hidden, inter, top_k, slots);
}

bool moe_grouped_window_fits(const Tensor& gate, const Tensor& up, const Tensor& down,
                             int rows, int hidden, int inter, int top_k, int experts,
                             MoeProjectionScales scales, size_t workspace_bytes) {
    if (!valid_grouped_projections(gate, up, down, rows, hidden, inter, top_k, experts)) return false;
#ifdef FUSIONRT_NVFP4_SM120
    if (supports_native_grouped(gate, up, down, hidden, inter, scales)) {
        const int routes = rows * top_k;
        const int capacity = tile_capacity(routes, experts,
            nvfp4_sm120::grouped_tile_rows(rows, routes, experts, hidden, inter, gate.dtype));
        if (capacity <= 65535 && workspace_end(0, workspace_bytes,
            native_grouped_workspace(rows, hidden, inter, routes, experts, capacity))) return true;
    }
#endif
    const bool fp = float_moe_projections(gate.dtype, up.data ? up.dtype : gate.dtype, down.dtype);
    const int routes = (rows > 0 && top_k > 0 && rows <= 65535 / top_k) ? rows * top_k : 0;
    const int tile_rows = (fp && fp8_tc_supported())
        ? fp8_grouped_tile_rows(rows, routes, experts)
        : kMoeTileRows;
    return !scales.gate && !scales.up &&
        grouped_mmq_fits(0, workspace_bytes, rows, hidden, inter, top_k, experts, fp, tile_rows);
}

static bool moe_grouped_mmq(const float* x, const int32_t* ids, const float* route_weights,
                            const int32_t* expert_to_slot, const Tensor& gate, const Tensor& up,
                            const Tensor& down, float* output, int rows, int hidden, int inter,
                            int top_k, int experts, bool geglu, CudaArena& arena, cudaStream_t stream,
                            int first_slot, const MoeWindowBank* window, MoeProjectionScales scales,
                            MappedWeightLayout explicit_layout = MappedWeightLayout::Other,
                            MoeExpertStrides explicit_strides = {}) {
    if (!valid_grouped_projections(gate, up, down, rows, hidden, inter, top_k, experts) ||
        !x || !ids || !route_weights || !output || first_slot < 0 ||
        (window && (!window->locations || !window->gate || (up.data && !window->up) || !window->down)))
        return false;
    const int slots = window ? experts : static_cast<int>(gate.shape[0]);
#ifdef FUSIONRT_NVFP4_SM120
    if (supports_native_grouped(gate, up, down, hidden, inter, scales) &&
        reinterpret_cast<uintptr_t>(x) % 16 == 0) {
        const int routes = rows * top_k;
        const int tile_rows = nvfp4_sm120::grouped_tile_rows(rows, routes, slots, hidden, inter, gate.dtype);
        const int capacity = tile_capacity(routes, slots, tile_rows);
        if (capacity <= 65535) {
            const auto workspace = native_grouped_workspace(rows, hidden, inter, routes, slots, capacity);
            if (workspace_end(arena.used(), arena.capacity(), workspace)) {
                static const bool pprof = []() {
                    const char* e = std::getenv("FUSIONRT_PREFILL_PROFILE");
                    return e && e[0] == '1';
                }();
                static int logged_mask = 0;
                const int bit = (rows == 2048) ? 1 : (rows == 1024 ? 2 : (rows == 512 ? 4 : 0));
                const bool log_sub = pprof && bit != 0 && ((logged_mask & bit) == 0);
                if (log_sub) logged_mask |= bit;
                cudaEvent_t ev[7]{};
                if (log_sub) {
                    for (auto& e : ev) FUSIONRT_CUDA_CHECK(cudaEventCreate(&e));
                    FUSIONRT_CUDA_CHECK(cudaEventRecord(ev[0], stream));
                }
                auto rewind = arena.scoped_rewind();
                const auto [counts_bytes, offsets_bytes, order_bytes, tiles_bytes, total_bytes,
                            act_bytes, work_bytes] = workspace;
                void* p_counts = arena.alloc(counts_bytes);
                void* p_offsets = arena.alloc(offsets_bytes);
                void* p_order = arena.alloc(order_bytes);
                void* p_tiles = arena.alloc(tiles_bytes);
                void* p_total = arena.alloc(total_bytes);
                void* p_act = arena.alloc(act_bytes);
                float* p_work = static_cast<float*>(arena.alloc(work_bytes));

                const int blocks = (routes + 255) / 256;
                auto* tasks = static_cast<MoeExpertTile*>(p_tiles);
                FUSIONRT_CUDA_CHECK(cudaMemsetAsync(p_counts, 0, counts_bytes, stream));
                k_bin_moe_routes<false><<<blocks, 256, 0, stream>>>(
                    ids, expert_to_slot, static_cast<int*>(p_counts), nullptr, nullptr, routes, experts, first_slot, slots);
                auto plan = [&]<int TileRows>() {
                    k_plan_moe_tiles<TileRows><<<1, plan_warps * 32, 0, stream>>>(
                        static_cast<int*>(p_counts), static_cast<int*>(p_offsets), tasks, static_cast<int*>(p_total), slots);
                };
                if (tile_rows == 64) plan.template operator()<64>();
                else if (tile_rows == 32) plan.template operator()<32>();
                else plan.template operator()<16>();
                k_bin_moe_routes<true><<<blocks, 256, 0, stream>>>(
                    ids, expert_to_slot, static_cast<int*>(p_counts), static_cast<int*>(p_offsets),
                    static_cast<int32_t*>(p_order), routes, experts, first_slot, slots);
                if (log_sub) FUSIONRT_CUDA_CHECK(cudaEventRecord(ev[1], stream));
                // Lifetime 1: quantize x -> p_act, gate/up -> p_work
                const bool single_term = rows >= nvfp4_sm120::kSingleTermRows;
                nvfp4_sm120::quantize_f32(x, nullptr, 0.0f, p_act, rows, hidden, stream, single_term);
                if (log_sub) FUSIONRT_CUDA_CHECK(cudaEventRecord(ev[2], stream));
                const auto* indices = static_cast<const int32_t*>(p_order);
                const auto* sizes = static_cast<const int*>(p_total);
                const auto* locations = window ? window->locations : nullptr;
                nvfp4_sm120::GroupedProjection gate_source{ids, scales.gate, locations, window ? window->gate : nullptr};
                nvfp4_sm120::GroupedProjection up_source{ids, scales.up, locations, window ? window->up : nullptr};
                if (window) gate_source.streamed_layout = up_source.streamed_layout = window->streamed_layout;
                const bool paired_gate_up = !geglu && tile_rows == 64 && single_term &&
                    hidden == 2048 && inter == 512 && top_k == 8 && up.data && gate.dtype == DType::NVFP4;
                if (paired_gate_up) {
                    nvfp4_sm120::gemm_grouped_swiglu(p_act, rows, gate, up, p_work, tasks, sizes, indices,
                                                  capacity, gate_source, up_source, stream);
                } else if (!up.data) {
                    nvfp4_sm120::gemm_grouped_moe(p_act, rows, gate, p_work, tasks, sizes, indices,
                                                  tile_rows, capacity, 2 * inter, hidden, top_k, 2 * inter, stream,
                                                  gate_source, single_term);
                } else {
                    nvfp4_sm120::gemm_grouped_moe(p_act, rows, gate, p_work, tasks, sizes, indices,
                                                  tile_rows, capacity, inter, hidden, top_k, 2 * inter, stream,
                                                  gate_source, single_term);
                    nvfp4_sm120::gemm_grouped_moe(p_act, rows, up, p_work + inter, tasks, sizes, indices,
                                                  tile_rows, capacity, inter, hidden, top_k, 2 * inter, stream,
                                                  up_source, single_term);
                }
                if (log_sub) FUSIONRT_CUDA_CHECK(cudaEventRecord(ev[3], stream));
                // SwiGLU/GeGLU consumes gate/up before the same workspace is
                // reused for preweighted down panels. Sum in route order.
                if (paired_gate_up)
                    nvfp4_sm120::quantize_swiglu(p_work, p_act, routes, stream);
                else
                    nvfp4_sm120::swiglu_quantize_f32(p_work, p_act, routes, inter, geglu, stream, single_term);
                if (log_sub) FUSIONRT_CUDA_CHECK(cudaEventRecord(ev[4], stream));
                nvfp4_sm120::GroupedProjection down_source{ids, nullptr, locations, window ? window->down : nullptr, route_weights};
                if (window) down_source.streamed_layout = window->streamed_layout;
                // Keep each 2048 x 8 x 256 stripe at 16 MiB rather than writing
                // and rereading a 64 MiB intermediate between projection and reduction.
                const bool striped = paired_gate_up && window && rows == 2048 &&
                    !expert_to_slot && first_slot == 0 && slots == experts &&
                    ((reinterpret_cast<uintptr_t>(output) | reinterpret_cast<uintptr_t>(p_work)) & 15u) == 0;
                const int panel = striped ? 256 : std::min(hidden, 2 * inter);
                for (int column = 0; column < hidden; column += panel) {
                    const int width = std::min(panel, hidden - column);
                    down_source.first_column = column;
                    nvfp4_sm120::gemm_grouped_moe(p_act, routes, down, p_work, tasks, sizes, indices,
                                                  tile_rows, capacity, width, inter, 1, width, stream, down_source,
                                                  single_term);
                    if (striped) {
                        k_sum_eight_routes<<<dim3((width + 511) / 512, rows), 128, 0, stream>>>(
                            reinterpret_cast<const float4*>(p_work), ids, reinterpret_cast<float4*>(output),
                            width / 4, hidden / 4, column / 4, experts);
                        continue;
                    }
                    k_sum_moe_routes<true><<<(rows * width + 255) / 256, 256, 0, stream>>>(
                        p_work, nullptr, ids, expert_to_slot, output, rows, hidden, top_k, experts,
                        first_slot, slots, column, width, false);
                }
                if (log_sub) FUSIONRT_CUDA_CHECK(cudaEventRecord(ev[5], stream));
                if (log_sub) {
                    FUSIONRT_CUDA_CHECK(cudaEventRecord(ev[6], stream));
                    FUSIONRT_CUDA_CHECK(cudaEventSynchronize(ev[6]));
                    float ms[6]{};
                    for (int i = 0; i < 6; ++i) FUSIONRT_CUDA_CHECK(cudaEventElapsedTime(&ms[i], ev[i], ev[i + 1]));
                    for (auto& e : ev) FUSIONRT_CUDA_CHECK(cudaEventDestroy(e));
                    std::fprintf(stderr,
                                 "[MOE_MMQ rows=%d cap=%d slots=%d] plan=%.3f quant=%.3f gu=%.3f swiglu=%.3f down=%.3f sum=%.3fms\n",
                                 rows, capacity, slots, ms[0], ms[1], ms[2], ms[3], ms[4], ms[5]);
                }
                return true;
            }
        }
    }
#endif
    const MappedWeightLayout layout = window ? window->streamed_layout : explicit_layout;
    if (layout != MappedWeightLayout::Other && layout != MappedWeightLayout::ChannelFp8) return false;
    if (scales.gate || scales.up) return false;
    const bool fp = float_moe_projections(gate.dtype, up.data ? up.dtype : gate.dtype, down.dtype);
    const bool planar_fp8 = layout == MappedWeightLayout::ChannelFp8;
    const size_t gate_stride = window ? window->gate_stride : explicit_strides.gate;
    const size_t up_stride = window ? window->up_stride : explicit_strides.up;
    const size_t down_stride = window ? window->down_stride : explicit_strides.down;
    if (planar_fp8) {
        if (!fp || gate.dtype != DType::F8_E4M3_SCALED ||
            (up.data && up.dtype != DType::F8_E4M3_SCALED) ||
            down.dtype != DType::F8_E4M3_SCALED ||
            (hidden % 128) != 0 || (inter % 128) != 0 ||
            (reinterpret_cast<uintptr_t>(gate.ptr()) & 3u) != 0 ||
            (up.data && (reinterpret_cast<uintptr_t>(up.ptr()) & 3u) != 0) ||
            (reinterpret_cast<uintptr_t>(down.ptr()) & 3u) != 0 ||
            (window && ((reinterpret_cast<uintptr_t>(window->gate) & 3u) != 0 ||
                        (up.data && (reinterpret_cast<uintptr_t>(window->up) & 3u) != 0) ||
                        (reinterpret_cast<uintptr_t>(window->down) & 3u) != 0)))
            return false;
        const size_t min_g = channel_fp8_planar_bytes(static_cast<size_t>(gate.shape[1]), static_cast<size_t>(gate.shape[2]));
        const size_t min_u = up.data ? channel_fp8_planar_bytes(static_cast<size_t>(up.shape[1]), static_cast<size_t>(up.shape[2])) : 0u;
        const size_t min_d = channel_fp8_planar_bytes(static_cast<size_t>(down.shape[1]), static_cast<size_t>(down.shape[2]));
        if ((gate_stride && (gate_stride < min_g || (gate_stride & 3u) != 0)) ||
            (up.data && up_stride && (up_stride < min_u || (up_stride & 3u) != 0)) ||
            (down_stride && (down_stride < min_d || (down_stride & 3u) != 0)))
            return false;
    }
    const int routes = rows * top_k;
    const int tile_rows = (fp && fp8_tc_supported())
        ? fp8_grouped_tile_rows(rows, routes, slots)
        : kMoeTileRows;
    const bool fused_planar_fp8 = supports_fused_planar_fp8(
        gate, up, down, hidden, inter, planar_fp8, tile_rows);
    if (!grouped_mmq_fits(arena.used(), arena.capacity(), rows, hidden, inter, top_k, slots, fp,
                          tile_rows, fused_planar_fp8))
        return false;
    // Number of nonempty tiles is at most one tail per slot plus full tiles.
    const int capacity = tile_capacity(routes, slots, tile_rows);
    auto rewind = arena.scoped_rewind();
    const int blocks = (routes + 255) / 256;
    const auto* locations = window ? window->locations : nullptr;
    if (fp) {
        if (fused_planar_fp8) {
            auto work = grouped_planar_fp8_workspace(hidden, inter, routes, slots, capacity);
            for (auto& t : work) t.data = arena.alloc(t.nbytes());
            auto& [counts, offsets, order, tiles, total, activated, projected] = work;
            auto* tasks = tiles.ptr<MoeExpertTile>();
            FUSIONRT_CUDA_CHECK(cudaMemsetAsync(counts.ptr(), 0, counts.nbytes(), stream));
            k_bin_moe_routes<false><<<blocks, 256, 0, stream>>>(
                ids, expert_to_slot, counts.ptr<int>(), nullptr, nullptr, routes, experts, first_slot, slots);
            if (tile_rows == 64)
                k_plan_moe_tiles<64><<<1, plan_warps * 32, 0, stream>>>(
                    counts.ptr<int>(), offsets.ptr<int>(), tasks, total.ptr<int>(), slots);
            else
                k_plan_moe_tiles<32><<<1, plan_warps * 32, 0, stream>>>(
                    counts.ptr<int>(), offsets.ptr<int>(), tasks, total.ptr<int>(), slots);
            k_bin_moe_routes<true><<<blocks, 256, 0, stream>>>(
                ids, expert_to_slot, counts.ptr<int>(), offsets.ptr<int>(), order.ptr<int32_t>(),
                routes, experts, first_slot, slots);
            const auto* indices = order.ptr<int32_t>();
            const auto* sizes = total.ptr<int>();
            auto* act = static_cast<__nv_bfloat16*>(activated.ptr());
            const dim3 gu_grid((inter + 63) / 64, capacity);
            const auto launch_gu = [&]<int BM, bool Gelu>() {
                k_fp8_planar_gate_up_act_bf16_tc<BM, Gelu><<<gu_grid, (BM / 16) * 64, 0, stream>>>(
                    x, gate.ptr<uint8_t>(), up.ptr<uint8_t>(), act, tasks, sizes, indices,
                    inter, hidden, top_k, locations,
                    window ? static_cast<const uint8_t*>(window->gate) : nullptr,
                    window ? static_cast<const uint8_t*>(window->up) : nullptr,
                    gate_stride, up_stride);
            };
            if (tile_rows == 64) {
                if (geglu) launch_gu.template operator()<64, true>();
                else launch_gu.template operator()<64, false>();
            } else {
                if (geglu) launch_gu.template operator()<32, true>();
                else launch_gu.template operator()<32, false>();
            }
            const int panel = std::min(hidden, kFloatDownPanel);
            for (int n_off = 0; n_off < hidden; n_off += panel) {
                const int width = std::min(panel, hidden - n_off);
                const dim3 down_grid((width + 63) / 64, capacity);
                if (tile_rows == 64)
                    k_fp8_planar_down_bf16_tc<64><<<down_grid, 256, 0, stream>>>(
                        act, down.ptr<uint8_t>(), projected.ptr<float>(), tasks, sizes, indices,
                        hidden, inter, n_off, width, locations,
                        window ? static_cast<const uint8_t*>(window->down) : nullptr,
                        down_stride);
                else
                    k_fp8_planar_down_bf16_tc<32><<<down_grid, 128, 0, stream>>>(
                        act, down.ptr<uint8_t>(), projected.ptr<float>(), tasks, sizes, indices,
                        hidden, inter, n_off, width, locations,
                        window ? static_cast<const uint8_t*>(window->down) : nullptr,
                        down_stride);
                k_sum_moe_routes<<<(rows * width + 255) / 256, 256, 0, stream>>>(
                    projected.ptr<float>(), route_weights, ids, expert_to_slot, output,
                    rows, hidden, top_k, experts, first_slot, slots, n_off, width, false);
            }
            FUSIONRT_CUDA_CHECK(cudaGetLastError());
            return true;
        }
        auto work = grouped_float_workspace(hidden, inter, routes, slots, capacity);
        for (auto& t : work) t.data = arena.alloc(t.nbytes());
        auto& [counts, offsets, order, tiles, total, gate_up, projected] = work;
        auto* tasks = tiles.ptr<MoeExpertTile>();
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(counts.ptr(), 0, counts.nbytes(), stream));
        k_bin_moe_routes<false><<<blocks, 256, 0, stream>>>(
            ids, expert_to_slot, counts.ptr<int>(), nullptr, nullptr, routes, experts, first_slot, slots);
        if (tile_rows == 64)
            k_plan_moe_tiles<64><<<1, plan_warps * 32, 0, stream>>>(
                counts.ptr<int>(), offsets.ptr<int>(), tasks, total.ptr<int>(), slots);
        else if (tile_rows == 32)
            k_plan_moe_tiles<32><<<1, plan_warps * 32, 0, stream>>>(
                counts.ptr<int>(), offsets.ptr<int>(), tasks, total.ptr<int>(), slots);
        else
            k_plan_moe_tiles<16><<<1, plan_warps * 32, 0, stream>>>(
                counts.ptr<int>(), offsets.ptr<int>(), tasks, total.ptr<int>(), slots);
        k_bin_moe_routes<true><<<blocks, 256, 0, stream>>>(
            ids, expert_to_slot, counts.ptr<int>(), offsets.ptr<int>(), order.ptr<int32_t>(), routes, experts, first_slot, slots);
        const auto* indices = order.ptr<int32_t>();
        const auto* sizes = total.ptr<int>();
        auto* gu = gate_up.ptr<float>();
        // Inactive routes must not read stale gate/up data in the activation kernel.
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(gu, 0, gate_up.nbytes(), stream));
        const auto project = [&](const Tensor& w, const void* bank, size_t expert_stride, const float* input, int divisor,
                                 int input_stride, float* out, int stride, int n_offset = 0, int panel_n = 0) {
            visit_weight_codec(w.dtype, [&]<class Codec>() {
                if constexpr (Codec::kFloatOnly) {
                    const int n = static_cast<int>(w.shape[1]);
                    const int k = static_cast<int>(w.shape[2]);
                    const int out_n = panel_n ? panel_n : n;
                    if (planar_fp8) {
                        if constexpr (Codec::kFormat == DType::F8_E4M3_SCALED) {
                            if (tile_rows == 64) {
                                const dim3 grid((out_n + 63) / 64, capacity);
                                k_fp8_expert_tiles_bf16_tc<Codec, 64, true><<<grid, 256, 0, stream>>>(
                                    input, w.ptr<uint8_t>(), out, tasks, sizes, indices, n, k,
                                    divisor, input_stride, stride, locations, static_cast<const uint8_t*>(bank),
                                    expert_stride, n_offset, panel_n);
                            } else if (tile_rows == 32) {
                                const dim3 grid((out_n + 63) / 64, capacity);
                                k_fp8_expert_tiles_bf16_tc<Codec, 32, true><<<grid, 128, 0, stream>>>(
                                    input, w.ptr<uint8_t>(), out, tasks, sizes, indices, n, k,
                                    divisor, input_stride, stride, locations, static_cast<const uint8_t*>(bank),
                                    expert_stride, n_offset, panel_n);
                            } else {
                                constexpr int warps = 4;
                                const dim3 grid(1 + (out_n - 1) / warps, capacity);
                                k_float_expert_tiles<Codec, true><<<grid, warps * 32, 0, stream>>>(
                                    input, w.ptr<uint8_t>(), out, tasks, sizes, indices, n, k,
                                    divisor, input_stride, stride, locations, static_cast<const uint8_t*>(bank),
                                    expert_stride, n_offset, panel_n);
                            }
                        }
                    } else if (tile_rows == 64) {
                        const dim3 grid((out_n + 63) / 64, capacity);
                        k_fp8_expert_tiles_bf16_tc<Codec, 64><<<grid, 256, 0, stream>>>(
                            input, w.ptr<uint8_t>(), out, tasks, sizes, indices, n, k,
                            divisor, input_stride, stride, locations, static_cast<const uint8_t*>(bank),
                            0, n_offset, panel_n);
                    } else if (tile_rows == 32) {
                        const dim3 grid((out_n + 63) / 64, capacity);
                        k_fp8_expert_tiles_bf16_tc<Codec, 32><<<grid, 128, 0, stream>>>(
                            input, w.ptr<uint8_t>(), out, tasks, sizes, indices, n, k,
                            divisor, input_stride, stride, locations, static_cast<const uint8_t*>(bank),
                            0, n_offset, panel_n);
                    } else {
                        constexpr int warps = 4;
                        const dim3 grid(1 + (out_n - 1) / warps, capacity);
                        k_float_expert_tiles<Codec><<<grid, warps * 32, 0, stream>>>(
                            input, w.ptr<uint8_t>(), out, tasks, sizes, indices, n, k,
                            divisor, input_stride, stride, locations, static_cast<const uint8_t*>(bank),
                            0, n_offset, panel_n);
                    }
                }
            });
        };
        project(gate, window ? window->gate : nullptr, gate_stride, x, top_k, hidden, gu, 2 * inter);
        if (up.data) project(up, window ? window->up : nullptr, up_stride, x, top_k, hidden, gu + inter, 2 * inter);
        k_float_gate<<<dim3(1 + (inter - 1) / 256, routes), 256, 0, stream>>>(gu, inter, geglu);
        const int panel = std::min(hidden, kFloatDownPanel);
        for (int n_off = 0; n_off < hidden; n_off += panel) {
            const int width = std::min(panel, hidden - n_off);
            project(down, window ? window->down : nullptr, down_stride, gu, 1, 2 * inter,
                    projected.ptr<float>(), width, n_off, width);
            k_sum_moe_routes<<<(rows * width + 255) / 256, 256, 0, stream>>>(
                projected.ptr<float>(), route_weights, ids, expert_to_slot, output,
                rows, hidden, top_k, experts, first_slot, slots, n_off, width, false);
        }
        FUSIONRT_CUDA_CHECK(cudaGetLastError());
        return true;
    }
    auto work = grouped_workspace(rows, hidden, inter, routes, slots, capacity);
    for (auto& t : work) t.data = arena.alloc(t.nbytes());
    auto& [counts, offsets, order, tiles, total, qx, gate_up, activated, projected] = work;
    auto* tasks = tiles.ptr<MoeExpertTile>();
    FUSIONRT_CUDA_CHECK(cudaMemsetAsync(counts.ptr(), 0, counts.nbytes(), stream));
    k_bin_moe_routes<false><<<blocks, 256, 0, stream>>>(
        ids, expert_to_slot, counts.ptr<int>(), nullptr, nullptr, routes, experts, first_slot, slots);
    k_plan_moe_tiles<<<1, plan_warps * 32, 0, stream>>>(counts.ptr<int>(), offsets.ptr<int>(), tasks, total.ptr<int>(), slots);
    k_bin_moe_routes<true><<<blocks, 256, 0, stream>>>(
        ids, expert_to_slot, counts.ptr<int>(), offsets.ptr<int>(), order.ptr<int32_t>(), routes, experts, first_slot, slots);
    quantize_x_q8_1(x, nullptr, nullptr, nullptr, qx.ptr(), rows, hidden, 0.f, stream);
    const auto* indices = order.ptr<int32_t>();
    const auto* sizes = total.ptr<int>();
    auto* gu = gate_up.ptr<float>();
    // Inactive routes must not read stale gate/up data in the activation kernel.
    FUSIONRT_CUDA_CHECK(cudaMemsetAsync(gu, 0, gate_up.nbytes(), stream));
    launch_mmq_expert_tiles(qx.ptr<BlockQ8_1>(), gate, gu, tasks, sizes, capacity, indices, top_k,
                            2 * inter, stream, locations, window ? window->gate : nullptr);
    if (up.data)
        launch_mmq_expert_tiles(qx.ptr<BlockQ8_1>(), up, gu + inter, tasks, sizes, capacity, indices, top_k,
                                2 * inter, stream, locations, window ? window->up : nullptr);
    (geglu ? geglu_interleaved_q8_1 : swiglu_interleaved_q8_1)(gu, activated.ptr(), routes, inter, stream);
    launch_mmq_expert_tiles(activated.ptr<BlockQ8_1>(), down, projected.ptr<float>(), tasks, sizes,
                            capacity, indices, 1, hidden, stream, locations, window ? window->down : nullptr);
    k_sum_moe_routes<<<(rows * hidden + 255) / 256, 256, 0, stream>>>(projected.ptr<float>(), route_weights,
        ids, expert_to_slot, output, rows, hidden, top_k, experts, first_slot, slots, 0, hidden, false);
    return true;
}

MoeWindowChunk reserve_moe_window_chunk(CudaArena& arena, const Tensor& staging, int rows, int hidden, int inter,
                                        int top_k, int experts, int row_tile) {
    if (rows <= 0 || rows > 65535 || row_tile < kMoeChunkTileRows ||
        hidden <= 0 || hidden % 32 || inter <= 0 || inter % 32 || top_k <= 0 ||
        experts < top_k || rows > (INT_MAX - 255) / std::max<int64_t>(hidden, top_k * 32LL))
        return {};

    const int routes = rows * top_k;
    const int capacity = tile_capacity(routes, experts, kMoeChunkTileRows);
    std::array live{
        Tensor::make_contiguous({routes}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({capacity, static_cast<int64_t>(sizeof(MoeExpertTile) / sizeof(int))}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({1}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({routes, inter}, DType::Q8_1, Backend::CUDA),
    };
    const auto end = workspace_end(arena.used(), arena.capacity(), live);
    if (!end) return {};
    const auto start = fusionrt::detail::checked_align_up(*end, size_t{256});
    // Leave room for two ordinary activation row tiles. This also keeps the
    // long-chunk path from consuming the last free bytes of the shared arena.
    const size_t reserve = static_cast<size_t>(row_tile) * hidden * 2 * sizeof(float) + 512;
    const size_t free_bytes = start <= arena.capacity() ? arena.capacity() - start : 0;
    const size_t workspace = free_bytes > reserve ? free_bytes - reserve : 0;
    const size_t reusable = staging.data ? staging.nbytes() : 0;
    const size_t fp32_column = static_cast<size_t>(routes) * sizeof(float);
    int down_columns = 2 * kMoeMmqColumns;
    while (down_columns > 0 && fp32_column * down_columns > std::max(workspace, reusable)) down_columns /= 2;
    down_columns = std::min(hidden, down_columns);

    const size_t qx_stride = row_nbytes(DType::Q8_1, hidden);
    const size_t qx_bytes = qx_stride * static_cast<size_t>(rows);
    int gate_columns = std::min(inter, kMoeMmqColumns);
    int wave_tiles = 0;
    if (qx_bytes + 2 * fp32_column * gate_columns > workspace) {
        // Process consecutive tiles from the chunk-wide expert plan instead of
        // narrowing to 32-column full-chunk passes (which multiply HBM reads of qx).
        const size_t wave_tile_bytes = static_cast<size_t>(kMoeChunkTileRows) *
            (qx_stride + 64 * sizeof(float));
        wave_tiles = static_cast<int>(std::min<size_t>(row_tile / kMoeChunkTileRows, workspace / wave_tile_bytes));
        gate_columns = 0;
        if (wave_tiles != 0) {
            const size_t wave_rows = static_cast<size_t>(wave_tiles) * kMoeChunkTileRows;
            const auto product_row_bytes = std::max(workspace - wave_rows * qx_stride, reusable) / wave_rows;
            const auto columns = std::min<size_t>(inter, product_row_bytes / (2 * sizeof(float)));
            gate_columns = static_cast<int>(columns / 32 * 32);
        }
    }
    // The plan's counters and offsets are transient and obey the same budget.
    if (down_columns < 8 || gate_columns == 0 ||
        static_cast<size_t>(experts) * 2 * sizeof(int) + 256 > workspace) return {};
    for (auto& t : live) t.data = arena.alloc(t.nbytes());
    auto& [order, tiles, total, activated] = live;
    return {order, tiles, total, activated, staging, capacity, gate_columns, down_columns, wave_tiles};
}

void moe_window_chunk_gate(const MoeWindowChunk& chunk, const float* x, const int32_t* ids,
                            const Tensor& gate, const Tensor& up, const MoeWindowBank& window,
                            int rows, int hidden, int inter, int top_k, int experts, bool geglu,
                            CudaArena& arena, cudaStream_t stream) {
    const int routes = rows * top_k;
    const auto* tasks = chunk.tiles.ptr<MoeExpertTile>();
    const auto* order = chunk.order.ptr<int32_t>();
    const auto* total = chunk.tile_count.ptr<int>();
    constexpr int threads = 256;
    {
        auto rewind = arena.scoped_rewind();
        const size_t bytes = static_cast<size_t>(experts) * sizeof(int);
        auto* counts = static_cast<int*>(arena.alloc(bytes));
        auto* offsets = static_cast<int*>(arena.alloc(bytes));
        const int blocks = (routes + threads - 1) / threads;
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(counts, 0, bytes, stream));
        k_bin_moe_routes<false><<<blocks, threads, 0, stream>>>(
            ids, nullptr, counts, nullptr, nullptr, routes, experts, 0, experts);
        k_plan_moe_tiles<kMoeChunkTileRows><<<1, plan_warps * 32, 0, stream>>>(
            counts, offsets, chunk.tiles.ptr<MoeExpertTile>(), chunk.tile_count.ptr<int>(), experts);
        k_bin_moe_routes<true><<<blocks, threads, 0, stream>>>(
            ids, nullptr, counts, offsets, chunk.order.ptr<int32_t>(), routes, experts, 0, experts);
    }
    auto rewind = arena.scoped_rewind();
    const bool compact = chunk.wave_tiles != 0;
    const int tile_step = compact ? chunk.wave_tiles : chunk.capacity;
    const int packed_rows = compact ? tile_step * kMoeChunkTileRows : rows;
    const int panel_rows = compact ? packed_rows : routes;
    auto* packed = static_cast<BlockQ8_1*>(arena.alloc(static_cast<size_t>(packed_rows) * row_nbytes(DType::Q8_1, hidden)));
    const size_t product_bytes = static_cast<size_t>(panel_rows) * 2 * chunk.gate_columns * sizeof(float);
    auto* product = product_bytes <= chunk.staging.nbytes() && chunk.staging.data
        ? chunk.staging.ptr<float>() : static_cast<float*>(arena.alloc(product_bytes));
    if (!compact) quantize_x_q8_1(x, nullptr, nullptr, nullptr, packed, rows, hidden, 0.0f, stream);
    for (int tile = 0; tile < chunk.capacity; tile += tile_step) {
        const int task_count = std::min(tile_step, chunk.capacity - tile);
        const int first_task = compact ? tile : -1;
        const int active_rows = compact ? task_count * kMoeChunkTileRows : routes;
        if (compact)
            k_pack_moe_wave<<<active_rows, 128, 0, stream>>>(x, packed, hidden, top_k, tile, tasks, total, order);

        for (int column = 0; column < inter; column += chunk.gate_columns) {
            const int width = std::min(chunk.gate_columns, inter - column);
            launch_mmq_expert_panel(packed, gate, product, tasks, total, task_count, order, top_k,
                                    2 * width, column, width, stream, window.locations, window.gate, first_task);
            launch_mmq_expert_panel(packed, up.data ? up : gate, product + width, tasks, total, task_count, order, top_k,
                                    2 * width, up.data ? column : inter + column, width, stream, window.locations,
                                    up.data ? window.up : window.gate, first_task);
            const int blocks = (active_rows * (width / 4) + threads - 1) / threads;
            if (geglu)
                k_quantize_gate_panel<true><<<blocks, threads, 0, stream>>>(product, chunk.activated.ptr<BlockQ8_1>(),
                    ids, experts, active_rows, inter, column, width, first_task, tasks, total, order);
            else
                k_quantize_gate_panel<false><<<blocks, threads, 0, stream>>>(product, chunk.activated.ptr<BlockQ8_1>(),
                    ids, experts, active_rows, inter, column, width, first_task, tasks, total, order);
        }
    }
    FUSIONRT_CUDA_CHECK(cudaGetLastError());
}

void moe_window_chunk_down(const MoeWindowChunk& chunk, const int32_t* ids, const float* route_weights,
                            const Tensor& down, const MoeWindowBank& window, float* output,
                            int rows, int hidden, int top_k, int experts, bool add_output,
                            CudaArena& arena, cudaStream_t stream) {
    auto rewind = arena.scoped_rewind();
    const size_t product_bytes = static_cast<size_t>(rows) * top_k * chunk.down_columns * sizeof(float);
    auto* product = product_bytes <= chunk.staging.nbytes() && chunk.staging.data
        ? chunk.staging.ptr<float>() : static_cast<float*>(arena.alloc(product_bytes));
    constexpr int threads = 256;
    // Each stripe consumes distinct weight rows. Sum in routing-rank order,
    // not expert order, to keep the original FP32 accumulation.
    for (int column = 0; column < hidden; column += chunk.down_columns) {
        const int width = std::min(chunk.down_columns, hidden - column);
        launch_mmq_expert_panel(chunk.activated.ptr<BlockQ8_1>(), down, product, chunk.tiles.ptr<MoeExpertTile>(),
            chunk.tile_count.ptr<int>(), chunk.capacity, chunk.order.ptr<int32_t>(), 1, width, column, width,
            stream, window.locations, window.down);
        k_sum_moe_routes<<<(rows * width + threads - 1) / threads, threads, 0, stream>>>(
            product, route_weights, ids, nullptr, output, rows, hidden, top_k, experts, 0, experts, column, width, add_output);
    }
    FUSIONRT_CUDA_CHECK(cudaGetLastError());
}

bool moe_grouped_mmq_f32(const float* x, const int32_t* ids, const float* route_weights,
                          const int32_t* expert_to_slot, const Tensor& gate, const Tensor& up,
                          const Tensor& down, float* output, int rows, int hidden, int inter,
                          int top_k, int experts, bool geglu, CudaArena& arena, cudaStream_t stream,
                          int first_slot) {
    return moe_grouped_mmq_f32(x, ids, route_weights, expert_to_slot, gate, up, down, output, rows,
                               hidden, inter, top_k, experts, geglu, arena, stream, first_slot, {});
}

bool moe_grouped_mmq_f32(const float* x, const int32_t* ids, const float* route_weights,
                          const int32_t* expert_to_slot, const Tensor& gate, const Tensor& up,
                          const Tensor& down, float* output, int rows, int hidden, int inter,
                          int top_k, int experts, bool geglu, CudaArena& arena, cudaStream_t stream,
                          int first_slot, MoeProjectionScales scales,
                          MappedWeightLayout layout, MoeExpertStrides strides) {
    return moe_grouped_mmq(x, ids, route_weights, expert_to_slot, gate, up, down, output, rows, hidden,
                           inter, top_k, experts, geglu, arena, stream, first_slot, nullptr, scales,
                           layout, strides);
}

bool moe_grouped_window_mmq_f32(const float* x, const int32_t* ids, const float* route_weights,
                                const Tensor& gate, const Tensor& up, const Tensor& down,
                                const MoeWindowBank& window, float* output, int rows, int hidden, int inter,
                                int top_k, int experts, bool geglu, CudaArena& arena, cudaStream_t stream,
                                MoeProjectionScales scales) {
    return moe_grouped_mmq(x, ids, route_weights, nullptr, gate, up, down, output, rows, hidden,
                           inter, top_k, experts, geglu, arena, stream, 0, &window, scales);
}

}  // namespace fusionrt::cuda_ops
