#include "gated_residual.h"
#include "../cuda_common.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace fusionrt::cuda_ops {

namespace {

constexpr int kGRMaxStreams = 8;
constexpr int kGRThreads = 256;

int gr_grid_blocks(int64_t count) {
    const int64_t blocks = (count + kGRThreads - 1) / kGRThreads;
    return static_cast<int>(std::min<int64_t>(blocks, 65535));
}

// One thread per (m, h): writes all S streams for that element.
__global__ void k_gr_expand_elem(const float* __restrict__ x_in, float* __restrict__ x_streams,
                                 const float* __restrict__ init_scale, int M, int S, int H) {
    const int64_t total = static_cast<int64_t>(M) * H;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int64_t m = idx / H;
        const int64_t h = idx - m * H;
        const float v = x_in[idx];
        float* dst = x_streams + (m * S) * H + h;
        for (int s = 0; s < S; ++s) {
            const float scale = init_scale ? init_scale[s] : 1.0f;
            dst[static_cast<int64_t>(s) * H] = v * scale;
        }
    }
}

template <bool HasNorm>
__global__ void k_gr_pre_mix(const float* __restrict__ x_streams, const float* __restrict__ norm_w,
                             const float* __restrict__ alpha_pre, float* __restrict__ sublayer_in,
                             int S, int H, float eps, bool offset_norm) {
    __shared__ float red[32];
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const float* base = x_streams + static_cast<int64_t>(m) * S * H;

    float inv[kGRMaxStreams];
    for (int s = 0; s < kGRMaxStreams; ++s) inv[s] = 1.0f;

    if constexpr (HasNorm) {
        for (int s = 0; s < S; ++s) {
            float sq = 0.0f;
            const float* sp = base + static_cast<int64_t>(s) * H;
            for (int h = tid; h < H; h += blockDim.x) {
                const float v = sp[h];
                sq += v * v;
            }
            inv[s] = rsqrtf(block_reduce_sum(sq, red) / static_cast<float>(H) + eps);
        }
    }

    float* dst = sublayer_in + static_cast<int64_t>(m) * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float acc = 0.0f;
        if constexpr (HasNorm) {
            const float w = offset_norm ? 1.0f + norm_w[h] : norm_w[h];
            for (int s = 0; s < S; ++s) {
                const float xv = base[static_cast<int64_t>(s) * H + h];
                acc += alpha_pre[static_cast<int64_t>(m) * S + s] * (xv * inv[s] * w);
            }
        } else {
            for (int s = 0; s < S; ++s) {
                const float xv = base[static_cast<int64_t>(s) * H + h];
                acc += alpha_pre[static_cast<int64_t>(m) * S + s] * xv;
            }
        }
        dst[h] = acc;
    }
}

// One thread per (m, h): loads all S streams into registers before writing, so x_out == x_in is race-free.
__global__ void k_gr_combine(const float* __restrict__ x_in, const float* __restrict__ sublayer_out,
                             const float* __restrict__ H_res, const float* __restrict__ beta_post,
                             float* __restrict__ x_out, int M, int S, int H) {
    const int64_t total = static_cast<int64_t>(M) * H;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int64_t m = idx / H;
        const int64_t h = idx - m * H;
        const float* xin = x_in + (m * S) * H + h;

        float vals[kGRMaxStreams];
        for (int s = 0; s < S; ++s) vals[s] = xin[static_cast<int64_t>(s) * H];

        const float so = sublayer_out[m * H + h];
        for (int s = 0; s < S; ++s) {
            const float* hrow = H_res + (m * S + s) * S;
            float acc = 0.0f;
            for (int j = 0; j < S; ++j) acc += hrow[j] * vals[j];
            acc += beta_post[m * S + s] * so;
            x_out[(m * S + s) * H + h] = acc;
        }
    }
}

// One thread per (m, h): reads only; never writes x_streams.
__global__ void k_gr_final_mix(const float* __restrict__ x_streams, const float* __restrict__ final_w,
                               float* __restrict__ sample_hidden, int M, int S, int H) {
    const int64_t total = static_cast<int64_t>(M) * H;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float uniform = 1.0f / static_cast<float>(S);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int64_t m = idx / H;
        const int64_t h = idx - m * H;
        const float* base = x_streams + (m * S) * H + h;
        float acc = 0.0f;
        for (int s = 0; s < S; ++s) {
            const float w = final_w ? final_w[s] : uniform;
            acc += w * base[static_cast<int64_t>(s) * H];
        }
        sample_hidden[idx] = acc;
    }
}

void check_streams_geometry(int M, int S, int H) {
    if (M < 0) throw std::invalid_argument("gated residual requires M >= 0");
    if (S < 1 || S > kGRMaxStreams) throw std::invalid_argument("gated residual requires 1 <= S <= 8");
    if (H <= 0) throw std::invalid_argument("gated residual requires H > 0");
}

}  // namespace

void gated_residual_expand_f32(const float* x_in, float* x_streams,
                               const float* init_scale,
                               int M, int S, int H, cudaStream_t stream) {
    if (M == 0) return;
    check_streams_geometry(M, S, H);
    if (!x_in || !x_streams) throw std::invalid_argument("gated residual expand requires input and output");
    const int64_t count = static_cast<int64_t>(M) * H;
    const int blocks = gr_grid_blocks(count);
    k_gr_expand_elem<<<blocks, kGRThreads, 0, stream>>>(x_in, x_streams, init_scale, M, S, H);
}

void gated_residual_pre_mix_f32(const float* x_streams, const float* norm_w,
                                const float* alpha_pre, float* sublayer_in,
                                int M, int S, int H, float eps, bool offset_norm,
                                cudaStream_t stream) {
    if (M == 0) return;
    check_streams_geometry(M, S, H);
    if (!x_streams || !alpha_pre || !sublayer_in)
        throw std::invalid_argument("gated residual pre-mix requires streams, alpha and output");
    if (norm_w) k_gr_pre_mix<true><<<M, kGRThreads, 0, stream>>>(x_streams, norm_w, alpha_pre, sublayer_in, S, H, eps, offset_norm);
    else k_gr_pre_mix<false><<<M, kGRThreads, 0, stream>>>(x_streams, norm_w, alpha_pre, sublayer_in, S, H, eps, offset_norm);
}

void gated_residual_combine_f32(const float* x_in, const float* sublayer_out,
                                const float* H_res, const float* beta_post,
                                float* x_out, int M, int S, int H, cudaStream_t stream) {
    if (M == 0) return;
    check_streams_geometry(M, S, H);
    if (!x_in || !sublayer_out || !H_res || !beta_post || !x_out)
        throw std::invalid_argument("gated residual combine requires all buffers");
    const int64_t count = static_cast<int64_t>(M) * H;
    const int blocks = gr_grid_blocks(count);
    k_gr_combine<<<blocks, kGRThreads, 0, stream>>>(x_in, sublayer_out, H_res, beta_post, x_out, M, S, H);
}

void gated_residual_final_mix_f32(const float* x_streams, const float* final_w,
                                  float* sample_hidden, int M, int S, int H, cudaStream_t stream) {
    if (M == 0) return;
    check_streams_geometry(M, S, H);
    if (!x_streams || !sample_hidden) throw std::invalid_argument("gated residual final mix requires input and output");
    const int64_t count = static_cast<int64_t>(M) * H;
    const int blocks = gr_grid_blocks(count);
    k_gr_final_mix<<<blocks, kGRThreads, 0, stream>>>(x_streams, final_w, sample_hidden, M, S, H);
}

}  // namespace fusionrt::cuda_ops
