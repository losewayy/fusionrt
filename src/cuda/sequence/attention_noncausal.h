#pragma once

#include "fusionrt/ops.h"

namespace fusionrt::cuda_ops {

// INT8 workspace stores all packed Q rows, then all K rows, followed by
// their FP32 scales in the same order. Rows are dense in logical BHLD order.
struct AttentionWorkspace {
    uint64_t q_rows, total_rows;
    size_t scale_offset;
    size_t value_offset = 0;
    size_t value_scale_offset = 0;
    uint64_t value_stride = 0;
};

int noncausal_attention_capabilities(int device, uint32_t* capabilities);
int noncausal_attention_fp8_pv_capabilities(int device, uint32_t* capabilities);
int noncausal_attention(const fusionrt_ops_attention_desc_v1& desc, const void* q,
                        const void* k, const void* v, void* out, void* workspace,
                        AttentionWorkspace layout, void* stream);

}  // namespace fusionrt::cuda_ops
