#pragma once

#include "../cuda_common.cuh"
#include "moe_grouped_mmq.cuh"

namespace fusionrt::cuda_ops::nvfp4_sm120 {

size_t act_bytes(int rows, int K);

void quantize_f32(const float* x, const float* norm_w, float eps, void* act_buf,
                  int rows, int K, cudaStream_t stream);

void swiglu_quantize_f32(const float* gate_up, void* act_buf, int rows, int inter,
                         bool geglu, cudaStream_t stream);

void gemm_dense(const void* act_buf, const void* w, DType w_dtype, float* y,
                int M, int N, int K, cudaStream_t stream);

struct GroupedProjection {
    const int32_t* expert_ids = nullptr;
    const float* scales = nullptr;
    const int32_t* locations = nullptr;
    const void* streamed = nullptr;
};

void gemm_grouped_moe(const void* act_buf, int act_rows, const Tensor& w, float* y,
                      const MoeExpertTile* tiles, const int* tile_count, const int32_t* order,
                      int tile_rows, int tile_capacity, int N, int K,
                      int input_divisor, int output_stride, cudaStream_t stream,
                      const float* scatter_weights = nullptr, int scatter_divisor = 1,
                      GroupedProjection projection = {});

}  // namespace fusionrt::cuda_ops::nvfp4_sm120
