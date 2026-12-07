#pragma once

#include "fusionrt/cuda_kernels.h"

namespace fusionrt::cuda_ops {

inline bool native_fp4_moe(DType type) {
    return (type == DType::NVFP4 || type == DType::NVFP4_SCALED) && nvfp4_native_supported();
}

// Per-logical-expert location: a nonnegative resident slot, or the bitwise
// complement of a slot in the streamed bank. Both banks use the same codecs.
struct MoeWindowBank {
    const int32_t* locations;
    const void* gate;
    const void* up;
    const void* down;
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
                         int first_slot, MoeProjectionScales scales);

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
