#pragma once

#include "../cuda_common.cuh"
#include "fusionrt/cuda/matmul_kernels.h"

namespace fusionrt::cuda_ops {

inline constexpr int kMoeTileRows = 16;
inline constexpr int kMoeChunkTileRows = 64;
inline constexpr int kMoeMmqColumns = 64;
struct MoeExpertTile { int slot, first, count; };

void launch_mmq_expert_tiles(const BlockQ8_1* x, const Tensor& w, float* y, const MoeExpertTile* tiles,
                            const int* tile_count, int capacity, const int32_t* order,
                            int divisor, int stride, cudaStream_t stream,
                            const int32_t* locations = nullptr, const void* window = nullptr);

// The column range is local to each expert's projection. Output uses panel-local columns.
void launch_mmq_expert_panel(const BlockQ8_1* x, const Tensor& w, float* y, const MoeExpertTile* tiles,
                             const int* tile_count, int capacity, const int32_t* order,
                             int divisor, int stride, int first_column, int width, cudaStream_t stream,
                             const int32_t* locations, const void* window, int first_task = -1);

}  // namespace fusionrt::cuda_ops
