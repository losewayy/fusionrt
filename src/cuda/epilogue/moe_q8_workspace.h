#pragma once

#include "fusionrt/types.h"

namespace fusionrt::cuda_ops {

// Combined input and intermediate Q8_1 storage per token, or zero when
// indexed MoE cannot use the integer projection for these weights.
size_t indexed_moe_q8_row_bytes(DType gate, DType up, DType down, int hidden, int inter, int top_k);

}  // namespace fusionrt::cuda_ops
