#pragma once

#include "fusionrt/cuda_kernels.h"

namespace fusionrt::cuda_ops {

// Per-logical-expert location: a nonnegative resident slot, or the bitwise
// complement of a slot in the streamed bank. Both banks use the same codecs.
struct MoeWindowBank {
    const int32_t* locations;
    const void* gate;
    const void* up;
    const void* down;
};

bool moe_grouped_window_mmq_f32(const float* x, const int32_t* ids, const float* route_weights,
                                const Tensor& gate, const Tensor& up, const Tensor& down,
                                const MoeWindowBank& window, float* output, int rows, int hidden, int inter,
                                int top_k, int experts, bool geglu, CudaArena& arena, cudaStream_t stream);

}  // namespace fusionrt::cuda_ops
