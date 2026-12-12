#pragma once

#include "fusionrt/types.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <cuda_runtime.h>
#include <cstdint>

namespace fusionrt {
class CudaArena;
}

namespace fusionrt::cuda_ops {

struct MoeZcPlan;

// SM120 Blackwell Tensor-Core NVFP4 grouped MoE decode/verify kernels (M = 1..8).
// Adapted from Basalt (MIT License, Copyright (c) 2026 Jesús Gulfo).
bool nvfp4_moe_tile_supported();

// Attempts to run hot-expert NVFP4 MoE for M in [1, 8] using SM120 Tensor Core
// tiles (GateUpSmall + Down + PDL chaining + device-side expert grouping).
// Returns false if geometry, alignment, or device capability is not supported.
bool try_nvfp4_moe_tile_decode(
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
    bool accumulate_out = false);

// In-graph zero-copy PCIe NVFP4 MoE for pinned-L2 cold experts (M = 1..8).
// Reads BlockNvfp4 rows directly from cudaHostAllocMapped device pointers on
// the compute stream so it runs inside the single 40-layer CUDA Graph with
// zero second stream, zero WDDM flushes, and zero extra VRAM staging.
bool launch_nvfp4_moe_zerocopy(
    const float* x, const float* topk_weight,
    const uint8_t* const* d_pin_gate_ptrs,
    const uint8_t* const* d_pin_up_ptrs,
    const uint8_t* const* d_pin_down_ptrs,
    size_t up_off_bytes,
    float* out,
    int hidden, int inter, int top_k, int rows, bool geglu,
    const float* gate_scale, const float* up_scale,
    const MoeZcPlan* d_plan,
    CudaArena& arena, cudaStream_t stream,
    bool accumulate_out = true);

}  // namespace fusionrt::cuda_ops
#endif
