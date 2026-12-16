#include "dense_attention.h"
#include "attention_common.cuh"

#include <algorithm>
#include <climits>
#include <stdexcept>

namespace fusionrt::cuda_ops {
namespace {

constexpr int threads = 256;
constexpr int max_keys = 4096;

// One exact softmax per query and head. Each score is read and written once.
__global__ void normalize_rows(float* scores, int keys) {
    constexpr int per_thread = max_keys / threads;
    constexpr int warps = threads / 32;
    __shared__ float partial[warps];
    float x[per_thread];
    float* row = scores + size_t(blockIdx.x) * keys;
    const int tid = threadIdx.x, lane = tid & 31;
    float peak = -INFINITY;
#pragma unroll
    for (int i = 0; i < per_thread; ++i) {
        const int t = tid + i * threads;
        x[i] = t < keys ? row[t] : -INFINITY;
        peak = fmaxf(peak, x[i]);
    }
    peak = attention_warp_max(peak);
    if (lane == 0) partial[tid / 32] = peak;
    __syncthreads();
    peak = attention_warp_max(lane < warps ? partial[lane] : -INFINITY);
    __syncthreads();
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < per_thread; ++i) {
        x[i] = expf(x[i] - peak);
        sum += x[i];
    }
    const float inv = 1.f / block_reduce_sum(sum, partial);
#pragma unroll
    for (int i = 0; i < per_thread; ++i) {
        const int t = tid + i * threads;
        if (t < keys) row[t] = x[i] * inv;
    }
}

bool supported(cublasStatus_t status) {
    if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH) return false;
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("FP32 attention GEMM failed: " + std::to_string(static_cast<int>(status)));
    return true;
}

}  // namespace

bool try_dense_attention_f32(CudaContext& ctx, const float* q, const float* k, const float* v,
                             float* out, int rows, int heads, int dim, float scale) {
    if (rows < threads || rows > max_keys || heads <= 0 || dim <= 0 || !ctx.cublas()) return false;
    if (heads > INT_MAX / std::max(rows, dim)) return false;
    // Only the queries are tiled. Every tile sees the entire image; neither
    // K/V nor a full quadratic matrix needs to be copied or allocated.
    auto& arena = ctx.scratch_arena();
    const size_t start = detail::checked_align_up(arena.used(), size_t{256});
    const size_t available = arena.capacity() - std::min(start, arena.capacity());
    const size_t per_query = size_t(rows) * heads * sizeof(float);
    const int fit = static_cast<int>(std::min(size_t(rows), available / per_query));
    const int tile = fit == rows ? rows : fit / 32 * 32;
    if (!tile) return false;

    auto rewind = arena.scoped_rewind();
    auto* scores = static_cast<float*>(arena.alloc(tile * per_query));
    const float zero = 0.f, one = 1.f;
    const int width = heads * dim;
    for (int first = 0; first < rows; first += tile) {
        const int count = std::min(tile, rows - first);
        const auto offset = size_t(first) * width;
        const auto stride = static_cast<long long>(count) * rows;
        // The column-major view of each interleaved head is [dim, rows].
        // Keep the original FP32 inputs, including the probabilities for PV.
        if (!supported(cublasGemmStridedBatchedEx(ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                rows, count, dim, &scale, k, CUDA_R_32F, width, dim, q + offset, CUDA_R_32F, width, dim,
                &zero, scores, CUDA_R_32F, rows, stride, heads, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT)))
            return false;
        normalize_rows<<<count * heads, threads, 0, ctx.stream()>>>(scores, rows);
        FUSIONRT_CUDA_CHECK(cudaGetLastError());
        if (!supported(cublasGemmStridedBatchedEx(ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                dim, count, rows, &one, v, CUDA_R_32F, width, dim, scores, CUDA_R_32F, rows, stride,
                &zero, out + offset, CUDA_R_32F, width, dim, heads, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT)))
            return false;
    }
    return true;
}

}  // namespace fusionrt::cuda_ops
