#pragma once

#include "fusionrt/cuda_kernels.h"

namespace fusionrt::cuda_ops {

// Choose one sink. The packed sink replaces only the existing FP32-to-Q8_1
// staging step; it does not change either state or the projection's precision.
struct GdnOutput {
    float* f32 = nullptr;
    BlockQ8_1* q8_1 = nullptr;
};

constexpr bool gdn_can_pack_output(int rows, int dk, int dv, bool bf16_state) {
    return (dk == 64 || dk == 128) && dv > 0 && dv <= 256 && dv % 32 == 0 &&
           ((rows == 1 && dv >= 64) || (rows >= 4 && !bf16_state));
}

void fused_gated_deltanet_step(
    const float* qkv_proj, const float* z, const float* a, const float* b,
    const float* conv_w, const float* conv_bias, const float* A_log, const float* dt_bias,
    const float* norm_w, float* conv_state, float* ssm_state, GdnOutput out,
    int num_k_heads, int num_v_heads, int dk, int dv,
    float eps, float q_scale, cudaStream_t stream, float* scratch, bool tiled_value_heads,
    int conv_kernel, bool bf16_state, bool sigmoid_output_gate);

// A grouped prompt keeps the same recurrence boundary as a series of
// short calls. Zero workspace indicates that the caller must stay tiled.
size_t gdn_grouped_scratch_floats(int rows, int step, int nk, int nv, int dk, int dv);

int fused_gated_deltanet_prefill(
    const float* qkv_proj, int qkv_stride, const float* z, int z_stride,
    const float* a, int a_stride, const float* b, int b_stride,
    const float* conv_w, const float* conv_bias, const float* A_log, const float* dt_bias,
    const float* norm_w, float* conv_state, float* ssm_state, GdnOutput out,
    int M, int num_k_heads, int num_v_heads, int dk, int dv,
    float eps, float q_scale, cudaStream_t stream, float* scratch, size_t scratch_floats,
    bool tiled_value_heads, int conv_kernel, int sm_count, bool bf16_state, bool sigmoid_output_gate,
    int recurrence_rows = 0);

}  // namespace fusionrt::cuda_ops
