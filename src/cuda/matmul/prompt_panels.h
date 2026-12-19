#pragma once
#include "fusionrt/types.h"
#include <cuda_runtime_api.h>

namespace fusionrt::cuda_ops {

// Round output rows to 128. Each row stores 2048 signed codes and 64 FP32 scales.
constexpr size_t q4_panel_bytes(int rows) {
    return (static_cast<size_t>(rows) + 127) / 128 * 128 * (2048 + 64 * sizeof(float));
}

cudaError_t prepare_q4_panel(const BlockQ4_A* weight, void* panel, int n, cudaStream_t stream);
cudaError_t project_q4_panel(const float* raw, void* activation, const void* panel,
                             float* out, int n, cudaStream_t stream);

// Pre-packed HC down/inject weight panel (260 outputs rounded to 320, K=8192 = 64 panels).
constexpr size_t hc_down_panel_bytes() noexcept {
    return 5u * 64u * 9216u;
}
void prepare_hc_down_panel(const void* down, void* panel, cudaStream_t stream);

// 1024-row combined HC down/inject, four 2048-element streams and 256 low-rank channels.
// workspace aliases the full Q8_1 activation allocation; all launches share one stream.
// Optional packed_down skips repacking `down` across consecutive 1024-row tiles.
void hc_prompt_bulk(float* residual, const float* norm, const float* previous,
                    const void* down, const void* up, float* mixed, float* inject, float eps,
                    float* inverse, float* raw, void* low, void* workspace, cudaStream_t stream,
                    const void* packed_down = nullptr);
void hc_prompt_bulk_bf16(uint16_t* residual, const float* norm, const float* previous,
                         const void* down, const void* up, float* mixed, float* inject, float eps,
                         float* inverse, float* raw, void* low, void* workspace, cudaStream_t stream,
                         const void* packed_down = nullptr);
}  // namespace fusionrt::cuda_ops
