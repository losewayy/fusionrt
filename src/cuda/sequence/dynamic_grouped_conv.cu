#include "dynamic_grouped_conv.h"
#include "fusionrt/cuda_backend.h"

namespace fusionrt::cuda_ops {
namespace {

__global__ void convolve(const float* x, const float* delta, const float* base,
                         const float* residual, float* y, int channels, int group,
                         int taps, int delta_stride) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    const int row = blockIdx.y;
    const int groups = channels / group;
    const auto* d = delta + static_cast<size_t>(row) * delta_stride + channel / group;
    float value = 0.0f;
    for (int tap = 0; tap < taps && tap <= row; ++tap) {
        const auto index = static_cast<size_t>(row - tap) * channels + channel;
        value = fmaf(base[static_cast<size_t>(tap) * channels + channel] + d[tap * groups], x[index], value);
    }
    const auto index = static_cast<size_t>(row) * channels + channel;
    y[index] = residual ? value + residual[index] : value;
}

}  // namespace

void dynamic_grouped_conv_f32(const float* x, const float* delta, const float* base,
                              const float* residual, float* y, int rows, int channels,
                              int group, int taps, int delta_stride, cudaStream_t stream) {
    constexpr int threads = 256;
    convolve<<<dim3(1 + (channels - 1) / threads, rows), threads, 0, stream>>>(
        x, delta, base, residual, y, channels, group, taps, delta_stride);
    FUSIONRT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace fusionrt::cuda_ops
