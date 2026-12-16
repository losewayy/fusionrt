#pragma once

#include "fusionrt/types.h"
#include <cuda_runtime_api.h>

namespace fusionrt::cuda_ops {

// One 256-value BF16 superblock per CTA. Encode the same block layout as
// quantize_row_* followed by the CPU repacker, including first-peak ties.
void quantize_bf16_upload(const uint16_t* src, void* dst, DType type, int blocks, cudaStream_t stream);

}  // namespace fusionrt::cuda_ops
