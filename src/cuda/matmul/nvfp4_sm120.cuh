#pragma once

#include "../cuda_common.cuh"
#include "fusionrt/cuda/matmul_kernels.h"
#include "moe_grouped_mmq.cuh"
#include "fusionrt/packed_weight_source.h"

namespace fusionrt::cuda_ops::nvfp4_sm120 {

size_t act_bytes(int rows, int K);

void quantize_f32(const float* x, const float* norm_w, float eps, void* act_buf,
                  int rows, int K, cudaStream_t stream, bool single_term = false);

void swiglu_quantize_f32(const float* gate_up, void* act_buf, int rows, int inter,
                         bool geglu, cudaStream_t stream, bool single_term = false);

void gemm_dense(const void* act_buf, const void* w, DType w_dtype, float* y,
                int M, int N, int K, cudaStream_t stream);

struct GroupedProjection {
    const int32_t* expert_ids = nullptr;
    const float* scales = nullptr;
    const int32_t* locations = nullptr;
    const void* streamed = nullptr;
    const float* route_weights = nullptr;
    int first_column = 0;
    MappedWeightLayout streamed_layout = MappedWeightLayout::Other;
};

void quantize_swiglu(const float* x, void* dst, int rows, cudaStream_t stream);
void gemm_grouped_swiglu(const void* act_buf, int rows, const Tensor& gate, const Tensor& up, float* y,
                       const MoeExpertTile* tiles, const int* tile_count, const int32_t* order,
                       int capacity, GroupedProjection g, GroupedProjection u, cudaStream_t stream);

void gemm_grouped_moe(const void* act_buf, int act_rows, const Tensor& w, float* y,
                      const MoeExpertTile* tiles, const int* tile_count, const int32_t* order,
                      int tile_rows, int tile_capacity, int N, int K,
                      int input_divisor, int output_stride, cudaStream_t stream,
                      GroupedProjection projection = {}, bool single_term = false);

}  // namespace fusionrt::cuda_ops::nvfp4_sm120
