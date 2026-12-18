#pragma once

#ifdef FUSIONRT_ENABLE_CUDA
#include "cuda_session.h"
#include "cuda_weights.h"
#include <span>

namespace fusionrt {

void execute_deepseek_v4_trunk_cuda(
    CudaContext& ctx, const CudaModelWeights& weights, CudaDeepseekV4State& state,
    const Tensor& embeddings, std::span<const int32_t> host_tokens, Tensor& logits,
    int rows, int start_pos, bool fused, bool compute_logits, bool all_logits);

}  // namespace fusionrt
#endif
