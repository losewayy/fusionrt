#pragma once

#include "fusionrt/cuda_kernels.h"
#include <cstdint>

namespace fusionrt::cuda_ops {

// Extended GPU candidate path selector for DFlash 2:
// - exports pre-softmax bigram-adjusted scores (`out_scores`) for counterfactual draft temperature tuning
// - computes unscaled (T=1) top-1 confidence for AdaptiveDraft calibration
// - applies optional repeat_penalty over recent_ids + intra-block picked tokens
void dflash2_candidate_path_scores_f32(
    const int32_t* top_ids, const float* top_vals, const float* projected,
    const uint16_t* pred_bf16, const uint16_t* succ_bf16,
    const int32_t* meta_dev, int limit, int top_k, int rank,
    DFlash2Pick* picks, float* out_probs, float* out_scores,
    cudaStream_t stream, DFlash2ShortlistCache cache = {},
    const uint8_t* presence_mask = nullptr,
    const int32_t* repeat_ids = nullptr, int repeat_hist_len = 0,
    float repeat_penalty = 1.0f);

}  // namespace fusionrt::cuda_ops
