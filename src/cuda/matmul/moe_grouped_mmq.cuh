#pragma once

#include "../cuda_common.cuh"

namespace fusionrt::cuda_ops {

inline constexpr int kMoeTileRows = 16;
struct MoeExpertTile { int slot, first, count; };

void launch_mmq_expert_tiles(const BlockQ8_1* x, const Tensor& w, float* y, const MoeExpertTile* tiles,
                            const int* tile_count, int capacity, const int32_t* order,
                            int divisor, int stride, cudaStream_t stream,
                            const int32_t* locations = nullptr, const void* window = nullptr);

}  // namespace fusionrt::cuda_ops
