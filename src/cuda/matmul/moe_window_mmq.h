#pragma once

#include "fusionrt/cuda_kernels.h"
#include "fusionrt/packed_weight_source.h"

namespace fusionrt::cuda_ops {

// Keep mixed integer/float projections on the existing indexed path.
inline bool float_moe_projections(DType gate, DType up, DType down) {
    return dtype_is_fp8(gate) && dtype_is_fp8(up) && dtype_is_fp8(down);
}

inline constexpr int fp8_grouped_tile_rows(int rows, int routes, int slots) {
    if (rows >= 1024 && slots > 0 && routes / slots >= 32) return 64;
    if (rows >= 16 && slots > 0 && routes / slots >= 8) return 32;
    return 16;
}

inline bool native_fp4_moe(DType type) {
    return (type == DType::NVFP4 || type == DType::NVFP4_SCALED) && nvfp4_native_supported();
}

namespace nvfp4_sm120 {
inline constexpr int kSingleTermRows = 1024;
inline constexpr int kWideK = 4 * 64;

// A paired tile reuses each weight fragment across two groups of 32 rows.
// Estimate occupancy from logical routes; sparse tails can skip inactive warps.
constexpr int grouped_tile_rows(int rows, int routes, int slots, int hidden, int inter, DType type) {
    if (rows >= kSingleTermRows && slots > 0 && routes / slots >= 32 && type == DType::NVFP4 &&
        hidden % kWideK == 0 && inter % kWideK == 0) return 64;
    return rows >= 512 ? 32 : 16;
}
}  // namespace nvfp4_sm120

#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr size_t channel_fp8_planar_bytes(size_t rows, size_t cols) noexcept {
    return rows * cols + ((rows * sizeof(float) + 127u) & ~size_t{127});
}

struct MoeExpertStrides {
    size_t gate = 0;  // Optional explicit per-expert bytes (0 = derive from shape/layout)
    size_t up = 0;
    size_t down = 0;
};

// Per-logical-expert location: a nonnegative resident slot, or the bitwise
// complement of a slot in the streamed bank. Both banks use the same codec;
// only the temporary bank can retain the original mapped byte layout.
struct MoeWindowBank {
    const int32_t* locations;
    const void* gate;
    const void* up;
    const void* down;
    MappedWeightLayout streamed_layout = MappedWeightLayout::Other;
    size_t gate_stride = 0;
    size_t up_stride = 0;
    size_t down_stride = 0;
};

struct MoeProjectionScales {
    const float* gate = nullptr;  // Indexed by logical expert ID, not its cache slot.
    const float* up = nullptr;
};

// Preflight the two-bank consumer before the cache lends resident slots.
bool moe_grouped_window_fits(const Tensor& gate, const Tensor& up, const Tensor& down,
                             int rows, int hidden, int inter, int top_k, int experts,
                             MoeProjectionScales scales, size_t workspace_bytes);

bool moe_grouped_mmq_f32(const float* x, const int32_t* ids, const float* route_weights,
                         const int32_t* expert_to_slot, const Tensor& gate, const Tensor& up,
                         const Tensor& down, float* output, int rows, int hidden, int inter,
                         int top_k, int experts, bool geglu, CudaArena& arena, cudaStream_t stream,
                         int first_slot, MoeProjectionScales scales,
                         MappedWeightLayout layout = MappedWeightLayout::Other,
                         MoeExpertStrides strides = {});

bool moe_grouped_window_mmq_f32(const float* x, const int32_t* ids, const float* route_weights,
                                const Tensor& gate, const Tensor& up, const Tensor& down,
                                const MoeWindowBank& window, float* output, int rows, int hidden, int inter,
                                int top_k, int experts, bool geglu, CudaArena& arena, cudaStream_t stream,
                                MoeProjectionScales scales = {});

// One route plan per logical chunk. Gate and down reuse the same scratch tail.
struct MoeWindowChunk {
    Tensor order, tiles, tile_count, activated;
    Tensor staging;  // Caller-owned scratch that is dead until the next layer.
    int capacity = 0;
    int gate_columns = 0, down_columns = 0;
    int wave_tiles = 0;  // Zero means the full packed input fits.
};

MoeWindowChunk reserve_moe_window_chunk(CudaArena& arena, const Tensor& staging, int rows, int hidden, int inter,
                                        int top_k, int experts, int row_tile);
void moe_window_chunk_gate(const MoeWindowChunk& chunk, const float* x, const int32_t* ids,
                            const Tensor& gate, const Tensor& up, const MoeWindowBank& window,
                            int rows, int hidden, int inter, int top_k, int experts, bool geglu,
                            CudaArena& arena, cudaStream_t stream);
void moe_window_chunk_down(const MoeWindowChunk& chunk, const int32_t* ids, const float* route_weights,
                            const Tensor& down, const MoeWindowBank& window, float* output,
                            int rows, int hidden, int top_k, int experts, bool add_output,
                            CudaArena& arena, cudaStream_t stream);

}  // namespace fusionrt::cuda_ops
