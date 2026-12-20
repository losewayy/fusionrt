#pragma once

#include "fusionrt/types.h"
#include <cuda_runtime_api.h>

namespace fusionrt::cuda_ops {

void dispatch_moe_gate_up_q8_1(
    DType type, const BlockQ8_1* x_q8, const int* topk_idx, const uint8_t* gate_w, const uint8_t* up_w,
    float* scratch_inter, int hidden, int inter, int top_k, int resident, int first_expert,
    bool geglu, const float* gate_scale, const float* up_scale, const int32_t* expert_to_slot,
    int rows, cudaStream_t stream);

void dispatch_moe_down_q8_1(
    DType type, const BlockQ8_1* inter_q8, const int* topk_idx, const uint8_t* down_w,
    const float* topk_weight, float* out, int hidden, int inter, int top_k,
    int resident, int first_expert, const int32_t* expert_to_slot, int rows, cudaStream_t stream);

}  // namespace fusionrt::cuda_ops
