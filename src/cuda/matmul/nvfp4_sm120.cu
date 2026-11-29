#include "nvfp4_quantize.cuh"

namespace fusionrt::cuda_ops {

void launch_sm120_nvfp4_quantize(const void* x, DType dtype, float global, const float* dynamic_scale,
                               uint8_t* qdata, uint8_t* scales, int rows, int cols, int packed_stride,
                               cudaStream_t stream) {
    launch_quantize_kernel(x, dtype, global, dynamic_scale, qdata, scales, rows, cols, packed_stride,
                           scale_layout(rows, cols), stream);
}

}  // namespace fusionrt::cuda_ops
