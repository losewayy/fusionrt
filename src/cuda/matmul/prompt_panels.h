#pragma once
#include "fusionrt/types.h"
#include <cuda_runtime_api.h>

namespace fusionrt::cuda_ops {

// A 128-row x 128-column code panel plus 4 FP32 scales per row.
constexpr size_t q4_panel_bytes(int rows) {
    return (static_cast<size_t>(rows) + 127) / 128 * 16 * 128 * 144;
}

cudaError_t prepare_q4_panel(const BlockQ4_A* weight, void* panel, int n, cudaStream_t stream);
cudaError_t project_q4_panel(const BlockQ8_1* q8, void* activation, const void* panel,
                             float* out, int n, cudaStream_t stream);

// 1024-row combined HC down/inject, four 2048-element streams and 256 low-rank channels.
// workspace aliases the full Q8_1 activation allocation; all launches share one stream.
void hc_prompt_bulk(float* residual, const float* norm, const float* previous,
                    const void* down, const void* up, float* mixed, float* inject, float eps,
                    float* inverse, float* raw, void* low, void* workspace, cudaStream_t stream);
}  // namespace fusionrt::cuda_ops
