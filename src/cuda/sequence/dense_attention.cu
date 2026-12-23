#include "dense_attention.h"
#include "attention_common.cuh"

#include <algorithm>
#include <climits>
#include <stdexcept>

namespace fusionrt::cuda_ops {
namespace {

constexpr int threads = 256;
constexpr int register_keys = 16;  // Per-thread score cache of the existing short-row kernel.

// One exact softmax per query and head. When the row no longer fits in
// registers, reuse the query tile's score storage for the exponentials.
// All keys still contribute to one maximum and one normalization factor.
template<bool cached>
__global__ void normalize_rows(float* scores, int keys) {
    constexpr int warps = threads / 32;
    __shared__ float partial[warps];
    float x[register_keys];
    float* row = scores + size_t(blockIdx.x) * keys;
    const int tid = threadIdx.x, lane = tid & 31;
    float peak = -INFINITY;
    if constexpr (cached) {
#pragma unroll
        for (int i = 0; i < register_keys; ++i) {
            const int t = tid + i * threads;
            x[i] = t < keys ? row[t] : -INFINITY;
            peak = fmaxf(peak, x[i]);
        }
    } else {
        for (size_t t = tid; t < size_t(keys); t += threads) peak = fmaxf(peak, row[t]);
    }
    peak = attention_warp_max(peak);
    if (lane == 0) partial[tid / 32] = peak;
    __syncthreads();
    peak = attention_warp_max(lane < warps ? partial[lane] : -INFINITY);
    __syncthreads();
    float sum = 0.f;
    if constexpr (cached) {
#pragma unroll
        for (int i = 0; i < register_keys; ++i) {
            x[i] = expf(x[i] - peak);
            sum += x[i];
        }
    } else {
        for (size_t t = tid; t < size_t(keys); t += threads) {
            row[t] = expf(row[t] - peak);
            sum += row[t];
        }
    }
    const float inv = 1.f / block_reduce_sum(sum, partial);
    if constexpr (cached) {
#pragma unroll
        for (int i = 0; i < register_keys; ++i) {
            const int t = tid + i * threads;
            if (t < keys) row[t] = x[i] * inv;
        }
    } else {
        for (size_t t = tid; t < size_t(keys); t += threads) row[t] *= inv;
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
    if (rows < threads || heads <= 0 || dim <= 0 || !ctx.cublas()) return false;
    if (heads > INT_MAX / std::max(rows, dim)) return false;
    // Only the queries are tiled. Every tile sees the entire image; neither
    // K/V nor a full quadratic matrix needs to be copied or allocated.
    auto& arena = ctx.scratch_arena();
    const size_t start = detail::checked_align_up(arena.used(), size_t{256});
    const size_t available = arena.capacity() - std::min(start, arena.capacity());
    const size_t per_query = size_t(rows) * heads * sizeof(float);
    const int fit = static_cast<int>(std::min(size_t(rows), available / per_query));
    const int tile = fit == rows || fit < 32 ? fit : fit / 32 * 32;
    if (!tile) return false;

    auto rewind = arena.scoped_rewind();
    auto* scores = static_cast<float*>(arena.alloc(tile * per_query));
    const float zero = 0.f, one = 1.f;
    const int width = heads * dim;
    for (int first = 0; first < rows; ) {
        const int count = std::min(tile, rows - first);
        const auto offset = size_t(first) * width;
        const auto stride = static_cast<long long>(count) * rows;
        // The column-major view of each interleaved head is [dim, rows].
        // Keep the original FP32 inputs, including the probabilities for PV.
        if (!supported(cublasGemmStridedBatchedEx(ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                rows, count, dim, &scale, k, CUDA_R_32F, width, dim, q + offset, CUDA_R_32F, width, dim,
                &zero, scores, CUDA_R_32F, rows, stride, heads, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT)))
            return false;
        if (rows <= threads * register_keys)
            normalize_rows<true><<<count * heads, threads, 0, ctx.stream()>>>(scores, rows);
        else
            normalize_rows<false><<<count * heads, threads, 0, ctx.stream()>>>(scores, rows);
        FUSIONRT_CUDA_CHECK(cudaGetLastError());
        if (!supported(cublasGemmStridedBatchedEx(ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                dim, count, rows, &one, v, CUDA_R_32F, width, dim, scores, CUDA_R_32F, rows, stride,
                &zero, out + offset, CUDA_R_32F, width, dim, heads, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT)))
            return false;
        first += count;
    }
    return true;
}

}  // namespace fusionrt::cuda_ops
