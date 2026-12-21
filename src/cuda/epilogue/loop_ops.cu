#include "loop_ops.h"
#include "../cuda_common.cuh"

#include <cmath>
#include <stdexcept>

namespace fusionrt::cuda_ops {
namespace {

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

// Intentionally omit __restrict__ so in-place (h_out == h_cur or h_out == h_ref) is valid.
__global__ void k_affine_blend_rmsmatch_f32(const float* h_ref, const float* h_cur, float* h_out,
                                            int cols, float lambda, float eps) {
    __shared__ float smem_cur[32];
    __shared__ float smem_y[32];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;

    const int64_t base = static_cast<int64_t>(blockIdx.x) * cols;
    const float* ref_row = h_ref + base;
    const float* cur_row = h_cur + base;
    float* out_row = h_out + base;

    float cur_sq = 0.0f;
    float y_sq = 0.0f;
    for (int j = tid; j < cols; j += blockDim.x) {
        const float r = ref_row[j];
        const float c = cur_row[j];
        const float y = r + lambda * (c - r);
        out_row[j] = y;
        cur_sq = fmaf(c, c, cur_sq);
        y_sq = fmaf(y, y, y_sq);
    }

    cur_sq = warp_reduce_sum(cur_sq);
    y_sq = warp_reduce_sum(y_sq);
    if (lane == 0) {
        smem_cur[wid] = cur_sq;
        smem_y[wid] = y_sq;
    }
    __syncthreads();

    if (wid == 0) {
        float total_cur = (tid < num_warps) ? smem_cur[tid] : 0.0f;
        float total_y = (tid < num_warps) ? smem_y[tid] : 0.0f;
        total_cur = warp_reduce_sum(total_cur);
        total_y = warp_reduce_sum(total_y);
        if (tid == 0) {
            const float fcols = static_cast<float>(cols);
            const float rms_cur = sqrtf(total_cur / fcols + eps);
            const float rms_y = sqrtf(total_y / fcols + eps);
            smem_cur[0] = rms_cur / fmaxf(rms_y, eps);
        }
    }
    __syncthreads();

    const float scale = smem_cur[0];
    for (int j = tid; j < cols; j += blockDim.x) {
        out_row[j] *= scale;
    }
}

__global__ void k_moe_pinned_route_weights_f32(
    const float* __restrict__ logits,
    const int32_t* __restrict__ pinned_ids,
    float* __restrict__ out_weights,
    int rows, int num_experts, int top_k,
    bool norm_topk_prob, bool sigmoid_router,
    const float* __restrict__ router_logit_bias,
    float expert_weights_scale,
    const float* __restrict__ down_scale) {
    constexpr int kWarpsPerBlock = 4;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * kWarpsPerBlock + warp;
    if (row >= rows) return;

    const float* row_logits = logits + static_cast<int64_t>(row) * num_experts;
    const int32_t* row_ids = pinned_ids + static_cast<int64_t>(row) * top_k;
    float* row_out = out_weights + static_cast<int64_t>(row) * top_k;

    float max_l = 0.0f;
    float sum_exp = 1.0f;
    if (!sigmoid_router) {
        float local_max = -INFINITY;
        for (int e = lane; e < num_experts; e += 32) {
            float l = row_logits[e];
            if (router_logit_bias) l += router_logit_bias[e];
            local_max = fmaxf(local_max, l);
        }
        max_l = warp_reduce_max(local_max);

        float local_sum = 0.0f;
        for (int e = lane; e < num_experts; e += 32) {
            float l = row_logits[e];
            if (router_logit_bias) l += router_logit_bias[e];
            local_sum += expf(l - max_l);
        }
        sum_exp = warp_allreduce_sum(local_sum);
    }

    float local_wsum = 0.0f;
    for (int k = lane; k < top_k; k += 32) {
        const int eid = row_ids[k];
        float w = 0.0f;
        if (eid >= 0 && eid < num_experts) {
            float l = row_logits[eid];
            if (router_logit_bias) l += router_logit_bias[eid];
            w = sigmoid_router ? (1.0f / (1.0f + expf(-l))) : (expf(l - max_l) / sum_exp);
        }
        row_out[k] = w;
        local_wsum += w;
    }

    if (norm_topk_prob || expert_weights_scale != 1.0f || down_scale != nullptr) {
        const float denom = norm_topk_prob ? fmaxf(warp_allreduce_sum(local_wsum), 0x1p-14f) : 1.0f;
        for (int k = lane; k < top_k; k += 32) {
            float w = row_out[k];
            if (norm_topk_prob) w /= denom;
            if (expert_weights_scale != 1.0f) w *= expert_weights_scale;
            if (down_scale != nullptr) {
                const int eid = row_ids[k];
                if (eid >= 0 && eid < num_experts) w *= down_scale[eid];
            }
            row_out[k] = w;
        }
    }
}

}  // namespace

void affine_blend_rmsmatch_f32(const float* h_ref, const float* h_cur, float* h_out,
                               int rows, int cols, float lambda, float eps,
                               cudaStream_t stream) {
    if (!h_ref || !h_cur || !h_out) {
        throw std::invalid_argument("affine_blend_rmsmatch_f32: null tensor pointer");
    }
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument("affine_blend_rmsmatch_f32: rows and cols must be > 0");
    }
    if (!std::isfinite(lambda) || !std::isfinite(eps) || eps < 0.0f) {
        throw std::invalid_argument("affine_blend_rmsmatch_f32: invalid lambda or eps");
    }
    constexpr int kThreads = 256;
    k_affine_blend_rmsmatch_f32<<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
        h_ref, h_cur, h_out, cols, lambda, eps);
}

void moe_pinned_route_weights_f32(const float* logits, const int32_t* pinned_ids,
                                  float* out_weights, int rows, int num_experts, int top_k,
                                  bool norm_topk_prob, bool sigmoid_router,
                                  const float* router_logit_bias,
                                  float expert_weights_scale,
                                  const float* down_scale,
                                  cudaStream_t stream) {
    if (!logits || !pinned_ids || !out_weights) {
        throw std::invalid_argument("moe_pinned_route_weights_f32: null tensor pointer");
    }
    if (rows <= 0 || num_experts <= 0 || top_k <= 0) {
        throw std::invalid_argument("moe_pinned_route_weights_f32: rows, num_experts, top_k must be > 0");
    }
    constexpr int kWarpsPerBlock = 4;
    const unsigned grid = static_cast<unsigned>((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
    k_moe_pinned_route_weights_f32<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
        logits, pinned_ids, out_weights, rows, num_experts, top_k,
        norm_topk_prob, sigmoid_router, router_logit_bias,
        expert_weights_scale, down_scale);
}

}  // namespace fusionrt::cuda_ops
