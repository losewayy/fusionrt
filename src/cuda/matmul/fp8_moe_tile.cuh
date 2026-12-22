#pragma once

#include "fusionrt/types.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace fusionrt {
class CudaArena;
}

namespace fusionrt::cuda_ops {

// CUDA Graph-safe FP8 cross-token expert-deduplicated verify kernels (M = 2..8,
// and M = 1..8 for planar ChannelFp8).
// Supports F8_E4M3_SCALED (128-element blocks with FP32 scale, 132 B/block, 4 B aligned;
// or planar ChannelFp8 with [rows, cols] uint8 values + 128B-aligned float[rows] scales),
// F8_E4M3, and F8_E5M2 in both packed [slot, 2*inter, hidden] (up_w == nullptr) and
// split [slot, inter, hidden] layouts. Zero host sync, zero cudaMemsetAsync, fixed grids.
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
    bool accumulate_out = false,
    bool planar_channel_fp8 = false,
    size_t gate_stride = 0,
    size_t up_stride = 0,
    size_t down_stride = 0);

}  // namespace fusionrt::cuda_ops
#endif
