#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace fusionrt {
class CudaArena;

namespace cuda_ops {

// For short mixed CPU/GPU calls, preserve each router rank until reduction.
// Weight planes use the ordinary slot layout, with scales indexed by expert.
struct RankedMoe {
    int hidden;
    int intermediate;
    int experts;
    int top_k;
    int rows;
    const int32_t* slots;
    const int32_t* ids;
    const float* weights;
    const uint8_t* gate;
    const uint8_t* up;
    const uint8_t* down;
    const float* gate_scale;
    const float* up_scale;
    // Planar channel-scaled E4M3 uses FP32 inputs and per-row scales
    // inside each slot, in addition to any per-expert projection scales.
    bool channel_fp8 = false;

    bool supported(size_t gate_bytes, size_t up_bytes, size_t down_bytes) const;
    float* project(CudaArena& scratch, const float* input, cudaStream_t stream) const;
    // Use the first eight-row plan and contiguous inputs/IDs for the entire
    // group. The returned buffer keeps rank order for each tile's merge.
    // On nullptr, no work was submitted; fall back to project per tile.
    float* project_group(CudaArena& scratch, const float* input, int count, cudaStream_t stream) const;
    void merge(const float* resident, const float* host, const float* shared, bool residual,
               float* output, cudaStream_t stream) const;
};

}  // namespace cuda_ops
}  // namespace fusionrt
