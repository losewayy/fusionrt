#include "block_diffusion.h"
#include "../cuda_common.cuh"
#include "fusionrt/cuda/sequence_kernels.h"
#include "fusionrt/model_types.h"
#include <algorithm>
#include <stdexcept>

namespace fusionrt::cuda_ops {
namespace {

constexpr int max_block = BlockDiffusionConfig::max_block_size;

__global__ void k_preview_conv(const float* qkv, int stride, const float* left, const float* bias,
                               const float* right, const float* tail, float* out, int width, int rows) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (col >= width) return;

    float value = bias ? bias[col] : 0.0f;
    for (int tap = 0; tap < 4; ++tap) {
        const int source = row + tap - 3;
        const float x = source < 0 ? tail[col * 3 + source + 3] : qkv[int64_t{source} * stride + col];
        value += x * left[col * 4 + tap];
    }
    for (int tap = 0; tap < 3 && row + 1 + tap < rows; ++tap)
        value += qkv[int64_t{row + 1 + tap} * stride + col] * right[col * 3 + tap];
    out[int64_t{row} * width + col] = silu_f(value);
}

__global__ void k_preview_l2(float* convolved, int width, int dim) {
    __shared__ float reduction[32];
    auto* head = convolved + int64_t{blockIdx.y} * width + int64_t{blockIdx.x} * dim;
    float squares = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) squares += head[i] * head[i];
    const float inv = rsqrtf(block_reduce_sum(squares, reduction) + 1e-6f);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) head[i] *= inv;
}

__global__ void k_preview_gdn(const float* convolved, const float* z, int z_stride, const float* norm,
                               const float* state, const float* logit_scale, const float* history_bias,
                               const float* history_length, float* out, int rows, int prefix,
                               int nk, int nv, int dk, int dv, float eps, bool tiled) {
    __shared__ float weights[max_block + 1];
    __shared__ float reduction[32];
    constexpr unsigned full_warp = 0xffffffffu;
    const int h = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    const int kh = tiled ? h % nk : h / (nv / nk);
    const int q_dim = nk * dk, width = 2 * q_dim + nv * dv;
    const int v_offset = 2 * q_dim + h * dv;
    const float* q = convolved + int64_t{row} * width + kh * dk;
    const int lane = tid % 32;
    for (int j = tid / 32; j < rows; j += blockDim.x / 32) {
        const float* k = convolved + int64_t{j} * width + q_dim + kh * dk;
        float dot = 0.0f;
        for (int i = lane; i < dk; i += 32) dot += q[i] * k[i];
        dot = warp_reduce_sum(dot);
        if (lane == 0) weights[j] = logit_scale[h] * dot;
    }
    if (tid == 0) weights[rows] = history_bias[h] + history_length[h] * logf(rows / 32.0f);
    __syncthreads();

    if (tid < 32) {
        float peak = -INFINITY;
        for (int i = lane; i <= rows; i += 32) peak = fmaxf(peak, weights[i]);
        for (int offset = 16; offset > 0; offset /= 2)
            peak = fmaxf(peak, __shfl_down_sync(full_warp, peak, offset));
        peak = __shfl_sync(full_warp, peak, 0);
        float sum = 0.0f;
        for (int i = lane; i <= rows; i += 32) {
            weights[i] = expf(weights[i] - peak);
            sum += weights[i];
        }
        sum = __shfl_sync(full_warp, warp_reduce_sum(sum), 0);
        for (int i = lane; i <= rows; i += 32) weights[i] /= sum;
    }
    __syncthreads();

    const float* s = state + int64_t{h} * dk * dv;
    float result = 0.0f;
    if (tid < dv) {
        float history = 0.0f;
        // The recurrence is stored as [value head, key channel, value channel].
        if (prefix > 0)
            for (int i = 0; i < dk; ++i) history += q[i] * s[int64_t{i} * dv + tid];
        result = history * rsqrtf(static_cast<float>(dk)) * weights[rows];
        for (int j = 0; j < rows; ++j)
            result += weights[j] * convolved[int64_t{j} * width + v_offset + tid];
    }
    const float inv = rsqrtf(block_reduce_sum(result * result, reduction) / dv + eps);
    if (tid < dv) {
        const float gate = z[int64_t{row} * z_stride + h * dv + tid];
        out[(int64_t{row} * nv + h) * dv + tid] = (result * inv * norm[tid]) * silu_f(gate);
    }
}

__global__ void k_coreset_mask(float* logits, const int32_t* top_ids, const float* top_probs,
                                int rows, int experts, int top_k, float top_p) {
    extern __shared__ float mass[];
    const int expert = threadIdx.x;
    float weight = 0.0f;
    for (int r = 0; r < rows * top_k; ++r)
        if (top_ids[r] == expert) weight += top_probs[r];
    mass[expert] = weight;
    __syncthreads();

    // Include the expert that crosses the nucleus threshold; equal masses sort by ID.
    float total = 0.0f, before = 0.0f;
    for (int e = 0; e < experts; ++e) {
        const float m = mass[e];
        total += m;
        if (m > weight || (m == weight && e < expert)) before += m;
    }
    if (weight <= 0.0f || (top_p < 1.0f && before >= top_p * total))
        for (int r = 0; r < rows; ++r) logits[r * experts + expert] = -INFINITY;
}

__global__ void k_skip_zero_routes(int32_t* ids, const float* weights, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && weights[i] == 0.0f) ids[i] = -1;
}

}  // namespace

void gdn_preview_f32(const float* qkv, int qkv_stride, const float* z, int z_stride,
                     const float* left, const float* bias, const float* right, const float* norm,
                     const float* tail, const float* state, const float* logit_scale,
                     const float* history_bias, const float* history_length, float* conv, float* out,
                     int rows, int prefix, int nk, int nv, int dk, int dv, float eps, bool tiled,
                     cudaStream_t stream) {
    if (rows < 1 || rows > max_block || prefix < 0 || nk < 1 || nv < 1 || nv > 65535 ||
        nv % nk || dk < 1 || dv < 1 || dv > 1024)
        throw std::invalid_argument("Invalid CUDA GDN preview geometry");
    const int width = 2 * nk * dk + nv * dv;
    const int threads = std::max(128, (dv + 31) / 32 * 32);
    k_preview_conv<<<dim3((width + 127) / 128, rows), 128, 0, stream>>>(
        qkv, qkv_stride, left, bias, right, tail, conv, width, rows);
    k_preview_l2<<<dim3(2 * nk, rows), 128, 0, stream>>>(conv, width, dk);
    k_preview_gdn<<<dim3(nv, rows), threads, 0, stream>>>(
        conv, z, z_stride, norm, state, logit_scale, history_bias, history_length, out,
        rows, prefix, nk, nv, dk, dv, eps, tiled);
    FUSIONRT_CUDA_CHECK(cudaGetLastError());
}

void moe_coreset_mask_f32(float* logits, const int32_t* ids, const float* probabilities,
                         int rows, int experts, int top_k, float top_p, cudaStream_t stream) {
    if (rows < 1 || rows > max_block || experts < 1 || experts > 1024 || top_k < 1 || top_k > experts ||
        !(top_p > 0 && top_p <= 1))
        throw std::invalid_argument("Invalid CUDA MoE coreset geometry");
    k_coreset_mask<<<1, experts, experts * sizeof(float), stream>>>(
        logits, ids, probabilities, rows, experts, top_k, top_p);
    FUSIONRT_CUDA_CHECK(cudaGetLastError());
}

void moe_skip_zero_routes(int32_t* ids, const float* weights, int count, cudaStream_t stream) {
    k_skip_zero_routes<<<(count + 127) / 128, 128, 0, stream>>>(ids, weights, count);
    FUSIONRT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace fusionrt::cuda_ops
