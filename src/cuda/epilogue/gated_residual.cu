#include "gated_residual.h"
#include "q8_1_store.cuh"
#include "../cuda_common.cuh"
#include "fusionrt/cuda/epilogue_kernels.h"

#include <algorithm>
#include <cmath>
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

// One thread per (m, h): loads all S streams before writing, matching k_gr_combine
// except that H_res is int8 with one fp16 scale per row.
__global__ void k_gr_combine_hc8_elems(const float* __restrict__ x_in, const float* __restrict__ sublayer_out,
                                       const int8_t* __restrict__ H_res_q, const uint16_t* __restrict__ H_res_scale,
                                       const float* __restrict__ beta_post, float* __restrict__ x_out,
                                       int M, int S, int H) {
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
            const int64_t row = m * S + s;
            const float scale = half_bits_to_f32(H_res_scale[row]);
            const int8_t* qrow = H_res_q + row * S;
            float acc = 0.0f;
            for (int j = 0; j < S; ++j) acc += (static_cast<float>(qrow[j]) * scale) * vals[j];
            acc += beta_post[row] * so;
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

Hc8Rows hc8_quantize_rows(const float* values, int rows, int cols) {
    if (rows < 0 || cols < 0) throw std::invalid_argument("hc8 quantization requires non-negative geometry");
    if (rows > 0 && cols > 0 && !values) throw std::invalid_argument("hc8 quantization requires input");
    Hc8Rows out;
    out.rows = rows;
    out.cols = cols;
    out.q.assign(static_cast<size_t>(rows) * cols, 0);
    out.scale.assign(static_cast<size_t>(rows), 0);
    for (int r = 0; r < rows; ++r) {
        const float* row = values + static_cast<size_t>(r) * cols;
        float max_abs = 0.0f;
        for (int c = 0; c < cols; ++c) max_abs = std::max(max_abs, std::fabs(row[c]));
        const uint16_t scale_bits = fp32_to_fp16(max_abs / 127.0f);
        out.scale[r] = scale_bits;
        const float scale = fp16_to_fp32(scale_bits);
        if (scale <= 0.0f) continue;
        int8_t* qrow = out.q.data() + static_cast<size_t>(r) * cols;
        for (int c = 0; c < cols; ++c) {
            const float scaled = row[c] / scale;
            const int quant = std::clamp(static_cast<int>(std::lround(scaled)), -127, 127);
            qrow[c] = static_cast<int8_t>(quant);
        }
    }
    return out;
}

void hc8_dequantize_row(const Hc8Rows& weights, int row, float* out) {
    if (row < 0 || row >= weights.rows || !out)
        throw std::invalid_argument("hc8 read requires a valid row and output");
    const float scale = fp16_to_fp32(weights.scale[row]);
    const int8_t* qrow = weights.q.data() + static_cast<size_t>(row) * weights.cols;
    for (int c = 0; c < weights.cols; ++c) out[c] = static_cast<float>(qrow[c]) * scale;
}

void gated_residual_combine_hc8_f32(const float* x_in, const float* sublayer_out,
                                    const int8_t* H_res_q, const uint16_t* H_res_scale,
                                    const float* beta_post, float* x_out,
                                    int M, int S, int H, cudaStream_t stream) {
    if (M == 0) return;
    check_streams_geometry(M, S, H);
    if (!x_in || !sublayer_out || !H_res_q || !H_res_scale || !beta_post || !x_out)
        throw std::invalid_argument("hc8 gated residual combine requires all buffers");
    const int64_t count = static_cast<int64_t>(M) * H;
    const int blocks = gr_grid_blocks(count);
    k_gr_combine_hc8_elems<<<blocks, kGRThreads, 0, stream>>>(x_in, sublayer_out, H_res_q, H_res_scale,
                                                              beta_post, x_out, M, S, H);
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

namespace {

__global__ void k_hc_grouped_rmsnorm(const float* __restrict__ x, const float* __restrict__ w,
                                     float* __restrict__ out, int hc, int H, float eps) {
    __shared__ float red[32];
    const int row = blockIdx.x;  // m * hc + c
    const int c = row % hc;
    const int tid = threadIdx.x;
    const float* src = x + static_cast<int64_t>(row) * H;
    const float* wc = w + static_cast<int64_t>(c) * H;
    float* dst = out + static_cast<int64_t>(row) * H;
    float sq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        const float v = src[h];
        sq += v * v;
    }
    const float inv = rsqrtf(block_reduce_sum(sq, red) / static_cast<float>(H) + eps);
    for (int h = tid; h < H; h += blockDim.x) dst[h] = src[h] * inv * wc[h];
}

template <bool Write, bool SinglePass = false>
__global__ void k_hc_norm_pack(float* __restrict__ residual, const float* __restrict__ norm,
                               const float* __restrict__ previous_out,
                               const float* __restrict__ previous_inject, float* __restrict__ inverse_rms,
                               BlockQ8_1* __restrict__ packed, int streams, int width, float eps) {
    __shared__ float red[32];
    const int64_t group = blockIdx.x;
    const int stream = group % streams;
    const int tid = threadIdx.x;
    float* row = residual + group * width;
    const float* weight = norm + static_cast<int64_t>(stream) * width;
    float coefficient = 0.f;
    if constexpr (Write) coefficient = 2.f / (1.f + expf(-previous_inject[group]));
    const int64_t previous_row = (group / streams) * width;

    auto* out = packed + group * (width / 32);
    auto* rows4 = reinterpret_cast<float4*>(row);
    const auto* weights4 = reinterpret_cast<const float4*>(weight);

    if constexpr (SinglePass) {
        float4 reg_v[4];
        float square = 0.f;
        int k = 0;
        for (int col = tid; col < width / 4; col += blockDim.x, ++k) {
            float4 v = rows4[col];
            if constexpr (Write) {
                const float4 po = reinterpret_cast<const float4*>(previous_out + previous_row)[col];
                v.x = fmaf(po.x, coefficient, v.x);
                v.y = fmaf(po.y, coefficient, v.y);
                v.z = fmaf(po.z, coefficient, v.z);
                v.w = fmaf(po.w, coefficient, v.w);
                rows4[col] = v;
            }
            reg_v[k] = v;
            square += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float inverse = rsqrtf(block_reduce_sum(square, red) / static_cast<float>(width) + eps);
        if (tid == 0) inverse_rms[group] = inverse;
        k = 0;
        for (int col = tid; col < width / 4; col += blockDim.x, ++k) {
            const float4 v = reg_v[k], w = weights4[col];
            store_q8_1x4(make_float4(v.x * inverse * w.x, v.y * inverse * w.y,
                                    v.z * inverse * w.z, v.w * inverse * w.w), out + col / 8);
        }
        return;
    }

    // Fallback for widths > 4096 or unaligned previous_out.
    float square = 0.f;
    for (int h = tid; h < width; h += blockDim.x) {
        float value = row[h];
        if constexpr (Write) {
            value = fmaf(previous_out[previous_row + h], coefficient, value);
            row[h] = value;
        }
        square += value * value;
    }
    const float inverse = rsqrtf(block_reduce_sum(square, red) / static_cast<float>(width) + eps);
    if (tid == 0) inverse_rms[group] = inverse;

    for (int col = tid; col < width / 4; col += blockDim.x) {
        const float4 v = rows4[col], w = weights4[col];
        store_q8_1x4(make_float4(v.x * inverse * w.x, v.y * inverse * w.y,
                                v.z * inverse * w.z, v.w * inverse * w.w), out + col / 8);
    }
}

template <bool Decode>
__global__ void k_hc_scale_silu_pack(const float* __restrict__ down, BlockQ8_1* __restrict__ packed,
                                     float* __restrict__ inject, int streams, int rank, float scale) {
    const int64_t row = blockIdx.y;
    const float* src = down + row * (rank + (inject ? streams : 0));
    if (inject && blockIdx.x == 0) {
        for (int c = threadIdx.x; c < streams; c += blockDim.x)
            inject[row * streams + c] = src[rank + c] * scale;
    }
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= rank / 4) return;
    src += 4 * col;
    store_q8_1x4<false, Decode>(make_float4(silu_f(src[0] * scale), silu_f(src[1] * scale),
                                          silu_f(src[2] * scale), silu_f(src[3] * scale)),
                               packed + row * (rank / 32) + col / 8);
}

__global__ void k_hc_scale_silu_split(const float* __restrict__ src, float* __restrict__ lo_silu,
                                      float* __restrict__ inject_out, int M, int n_lo, int hc, float scale) {
    const int stride_in = inject_out ? (n_lo + hc) : n_lo;
    const int64_t total = static_cast<int64_t>(M) * stride_in;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += step) {
        const int64_t m = idx / stride_in;
        const int col = static_cast<int>(idx - m * stride_in);
        const float v = src[idx] * scale;
        if (col < n_lo) {
            lo_silu[m * n_lo + col] = silu_f(v);
        } else if (inject_out) {
            inject_out[m * hc + (col - n_lo)] = v;
        }
    }
}

__global__ void k_hc_pre_gated_mean(const float* __restrict__ xn, const float* __restrict__ gate,
                                    float* __restrict__ out, int M, int hc, int H) {
    const int64_t total = static_cast<int64_t>(M) * H;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += step) {
        const int64_t m = idx / H;
        const int64_t h = idx - m * H;
        const int64_t base = m * hc * H + h;
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const int64_t off = base + static_cast<int64_t>(c) * H;
            const float g = 1.0f / (1.0f + expf(-gate[off]));
            acc += xn[off] * g;
        }
        out[idx] = acc * inv_hc;
    }
}

__global__ void k_hc_post_inject(float* __restrict__ res_hc, const float* __restrict__ block_out,
                                 const float* __restrict__ inject, int M, int hc, int H) {
    const int64_t total = static_cast<int64_t>(M) * hc * H;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += step) {
        const int64_t row = idx / H;
        const int64_t h = idx - row * H;
        const int64_t m = row / hc;
        const float w = 2.0f / (1.0f + expf(-inject[row]));
        res_hc[idx] += block_out[m * H + h] * w;
    }
}

__global__ void k_hc_post_inject_f4(float4* __restrict__ res_hc, const float4* __restrict__ block_out,
                                    const float* __restrict__ inject, int hc, int H4) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= H4) return;
    const int row = blockIdx.y;
    const int m = row / hc;
    const float w = 2.0f / (1.0f + expf(-__ldg(&inject[row])));
    float4* dst = res_hc + static_cast<int64_t>(row) * H4 + col;
    float4 r = *dst;
    const float4 b = __ldg(&block_out[static_cast<int64_t>(m) * H4 + col]);
    r.x += b.x * w;
    r.y += b.y * w;
    r.z += b.z * w;
    r.w += b.w * w;
    *dst = r;
}

__global__ void k_ple_gate_value(const float* __restrict__ key, const float* __restrict__ query,
                                 const float* __restrict__ value, float* __restrict__ gated,
                                 int hc, int H) {
    __shared__ float red[32];
    const int row = blockIdx.x;  // m * hc + c
    const int m = row / hc;
    const int tid = threadIdx.x;
    const float* kp = key + static_cast<int64_t>(row) * H;
    const float* qp = query + static_cast<int64_t>(row) * H;
    const float* vp = value + static_cast<int64_t>(m) * H;
    float* gp = gated + static_cast<int64_t>(row) * H;
    float dot = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) dot += kp[h] * qp[h];
    const float s = block_reduce_sum(dot, red) * rsqrtf(static_cast<float>(H));
    const float sgn = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float g = 1.0f / (1.0f + expf(-(sgn * mag)));
    for (int h = tid; h < H; h += blockDim.x) gp[h] = vp[h] * g;
}

__global__ void k_ple_dilated_conv1d_silu_add(const float* __restrict__ x_norm, const float* __restrict__ conv_w,
                                              float* __restrict__ conv_state, const float* __restrict__ gated,
                                              float* __restrict__ res_hc, int M, int C, int K, int dil,
                                              bool update_state) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int hist = (K - 1) * dil;
    const float* wc = conv_w + static_cast<int64_t>(c) * K;
    auto read_ext = [&](int pos) -> float {
        if (pos < hist) return conv_state[static_cast<int64_t>(pos) * C + c];
        return x_norm[static_cast<int64_t>(pos - hist) * C + c];
    };
    for (int t = 0; t < M; ++t) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            const int ext_pos = t + hist - (K - 1 - k) * dil;
            acc += wc[k] * read_ext(ext_pos);
        }
        const int64_t off = static_cast<int64_t>(t) * C + c;
        res_hc[off] += gated[off] + silu_f(acc);
    }
    if (update_state) {
        // Save trailing `hist` rows of [conv_state(hist), x_norm(M)] into conv_state.
        if (M >= hist) {
            for (int r = 0; r < hist; ++r) {
                conv_state[static_cast<int64_t>(r) * C + c] =
                    x_norm[static_cast<int64_t>(M - hist + r) * C + c];
            }
        } else {
            const int keep = hist - M;
            for (int r = 0; r < keep; ++r) {
                conv_state[static_cast<int64_t>(r) * C + c] =
                    conv_state[static_cast<int64_t>(r + M) * C + c];
            }
            for (int r = 0; r < M; ++r) {
                conv_state[static_cast<int64_t>(keep + r) * C + c] =
                    x_norm[static_cast<int64_t>(r) * C + c];
            }
        }
    }
}

__global__ void k_mtp_hc_concat(const float* __restrict__ e_norm, const float* __restrict__ h_norm,
                                float* __restrict__ out, int M, int hc, int H) {
    const int64_t total = static_cast<int64_t>(M) * hc * H;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += step) {
        const int64_t row = idx / H;
        const int64_t h = idx - row * H;
        const int64_t m = row / hc;
        float* dst = out + row * (2 * H);
        dst[h] = e_norm[m * H + h];
        dst[H + h] = h_norm[idx];
    }
}

}  // namespace

void hc_grouped_rmsnorm_f32(const float* x, const float* w, float* out,
                            int M, int hc, int H, float eps, cudaStream_t stream) {
    if (M <= 0) return;
    k_hc_grouped_rmsnorm<<<M * hc, kGRThreads, 0, stream>>>(x, w, out, hc, H, eps);
}

void hc_scale_silu_split_f32(const float* lo_inject, float* lo_silu, float* inject_out,
                             int M, int n_lo, int hc, float scale, cudaStream_t stream) {
    if (M <= 0) return;
    const int64_t total = static_cast<int64_t>(M) * (inject_out ? (n_lo + hc) : n_lo);
    k_hc_scale_silu_split<<<gr_grid_blocks(total), kGRThreads, 0, stream>>>(
        lo_inject, lo_silu, inject_out, M, n_lo, hc, scale);
}

void hc_pre_gated_mean_f32(const float* xn, const float* gate, float* out,
                           int M, int hc, int H, cudaStream_t stream) {
    if (M <= 0) return;
    const int64_t total = static_cast<int64_t>(M) * H;
    k_hc_pre_gated_mean<<<gr_grid_blocks(total), kGRThreads, 0, stream>>>(xn, gate, out, M, hc, H);
}

void hc_post_inject_f32(float* res_hc, const float* block_out, const float* inject,
                        int M, int hc, int H, cudaStream_t stream) {
    if (M <= 0) return;
    if (hc > 0 && H > 0 && H % 4 == 0 && static_cast<int64_t>(M) * hc <= 65535 &&
        ((reinterpret_cast<uintptr_t>(res_hc) | reinterpret_cast<uintptr_t>(block_out)) & 15u) == 0) {
        const int H4 = H / 4;
        const int threads = H4 <= 64 ? 64 : (H4 <= 128 ? 128 : kGRThreads);
        const dim3 grid(static_cast<unsigned>((H4 + threads - 1) / threads), static_cast<unsigned>(M * hc));
        k_hc_post_inject_f4<<<grid, threads, 0, stream>>>(
            reinterpret_cast<float4*>(res_hc), reinterpret_cast<const float4*>(block_out), inject, hc, H4);
        return;
    }
    const int64_t total = static_cast<int64_t>(M) * hc * H;
    k_hc_post_inject<<<gr_grid_blocks(total), kGRThreads, 0, stream>>>(res_hc, block_out, inject, M, hc, H);
}

void hc_norm_pack_q8_1(float* residual, const float* norm, const float* previous_out,
                       const float* previous_inject, float* inverse_rms, void* packed,
                       int rows, int streams, int width, float eps, cudaStream_t stream) {
    if (rows == 0) return;
    const int64_t groups = static_cast<int64_t>(rows) * streams;
    if (rows < 0 || streams <= 0 || groups > INT32_MAX || width <= 0 || width % 32 != 0 ||
        !residual || !norm || !inverse_rms || !packed || bool(previous_out) != bool(previous_inject) ||
        (reinterpret_cast<uintptr_t>(residual) | reinterpret_cast<uintptr_t>(norm)) % alignof(float4) != 0)
        throw std::invalid_argument("Invalid HC grouped norm inputs");
    const unsigned grid = static_cast<unsigned>(groups);
    auto* out = static_cast<BlockQ8_1*>(packed);
    const bool single_pass = width <= 4 * 4 * kGRThreads &&
                             (!previous_out || reinterpret_cast<uintptr_t>(previous_out) % alignof(float4) == 0);
    if (previous_out) {
        if (single_pass) {
            k_hc_norm_pack<true, true><<<grid, kGRThreads, 0, stream>>>(
                residual, norm, previous_out, previous_inject, inverse_rms, out, streams, width, eps);
        } else {
            k_hc_norm_pack<true, false><<<grid, kGRThreads, 0, stream>>>(
                residual, norm, previous_out, previous_inject, inverse_rms, out, streams, width, eps);
        }
    } else if (single_pass) {
        k_hc_norm_pack<false, true><<<grid, kGRThreads, 0, stream>>>(
            residual, norm, nullptr, nullptr, inverse_rms, out, streams, width, eps);
    } else {
        k_hc_norm_pack<false, false><<<grid, kGRThreads, 0, stream>>>(
            residual, norm, nullptr, nullptr, inverse_rms, out, streams, width, eps);
    }
}

void hc_scale_silu_pack_q8_1(const float* down, void* packed, float* inject,
                             int rows, int streams, int rank, bool decode, cudaStream_t stream) {
    if (rows == 0) return;
    if (rows < 0 || rows > 65535 || streams <= 0 || rank <= 0 || rank % 32 != 0 || !down || !packed)
        throw std::invalid_argument("Invalid HC SiLU pack inputs");
    const int threads = rank == 256 ? 64 : 128;
    const dim3 grid((rank - 1) / (4 * threads) + 1, rows);
    auto* out = static_cast<BlockQ8_1*>(packed);
    const float scale = 1.f / static_cast<float>(streams);
    if (decode)
        k_hc_scale_silu_pack<true><<<grid, threads, 0, stream>>>(down, out, inject, streams, rank, scale);
    else
        k_hc_scale_silu_pack<false><<<grid, threads, 0, stream>>>(down, out, inject, streams, rank, scale);
}

void ple_gate_value_f32(const float* key, const float* query, const float* value, float* gated,
                        int M, int hc, int H, cudaStream_t stream) {
    if (M <= 0) return;
    k_ple_gate_value<<<M * hc, kGRThreads, 0, stream>>>(key, query, value, gated, hc, H);
}

void ple_dilated_conv1d_silu_add_f32(const float* x_norm, const float* conv_w, float* conv_state,
                                     const float* gated, float* res_hc,
                                     int M, int C, int K, int dil, bool update_state,
                                     cudaStream_t stream) {
    if (M <= 0) return;
    const int blocks = (C + kGRThreads - 1) / kGRThreads;
    k_ple_dilated_conv1d_silu_add<<<blocks, kGRThreads, 0, stream>>>(
        x_norm, conv_w, conv_state, gated, res_hc, M, C, K, dil, update_state);
}

void mtp_hc_concat_f32(const float* e_norm, const float* h_norm, float* out,
                       int M, int hc, int H, cudaStream_t stream) {
    if (M <= 0) return;
    const int64_t total = static_cast<int64_t>(M) * hc * H;
    k_mtp_hc_concat<<<gr_grid_blocks(total), kGRThreads, 0, stream>>>(e_norm, h_norm, out, M, hc, H);
}

namespace {
template <bool HasNorm>
__global__ void k_qsa_pool_verify_dev(const float* __restrict__ raw_k, float* __restrict__ pooled_k,
                                      const float* __restrict__ raw_tail_k, const float* __restrict__ norm_w,
                                      const int* __restrict__ pos_dev, int M, int block_tokens,
                                      int index_dim, int rope_dim, float eps, bool offset_norm,
                                      float rope_theta) {
    extern __shared__ float smem[];
    float* vec = smem;               // [index_dim]
    float* red = smem + index_dim;   // [32]

    const int pos_cur = *pos_dev;
    const int tail_len = pos_cur % block_tokens;
    const int block_offset = pos_cur / block_tokens;
    const int new_blocks = (tail_len + M) / block_tokens;
    const int b = static_cast<int>(blockIdx.x);
    if (b >= new_blocks) return;

    const int tid = static_cast<int>(threadIdx.x);
    const float inv_bt = 1.0f / static_cast<float>(block_tokens);
    for (int i = tid; i < index_dim; i += static_cast<int>(blockDim.x)) {
        float s = 0.0f;
        for (int t = 0; t < block_tokens; ++t) {
            const int row = b * block_tokens + t;
            const float v = (row < tail_len)
                ? raw_tail_k[static_cast<int64_t>(row) * index_dim + i]
                : raw_k[static_cast<int64_t>(row - tail_len) * index_dim + i];
            s += v;
        }
        vec[i] = s * inv_bt;
    }
    __syncthreads();

    if constexpr (HasNorm) {
        float sq = 0.0f;
        for (int i = tid; i < index_dim; i += static_cast<int>(blockDim.x)) {
            const float v = vec[i];
            sq += v * v;
        }
        const float inv = rsqrtf(block_reduce_sum(sq, red) / static_cast<float>(index_dim) + eps);
        for (int i = tid; i < index_dim; i += static_cast<int>(blockDim.x)) {
            const float w = offset_norm ? 1.0f + norm_w[i] : norm_w[i];
            vec[i] = vec[i] * inv * w;
        }
        __syncthreads();
    }

    const int half = rope_dim >> 1;
    if (half > 0) {
        const int pos = block_offset + b;
        for (int p = tid; p < half; p += static_cast<int>(blockDim.x)) {
            const float freq = powf(rope_theta, -static_cast<float>(2 * p) / static_cast<float>(rope_dim));
            const float angle = static_cast<float>(pos) * freq;
            float sn = 0.0f, cs = 0.0f;
            sincosf(angle, &sn, &cs);
            const float x0 = vec[p];
            const float x1 = vec[p + half];
            vec[p] = x0 * cs - x1 * sn;
            vec[p + half] = x0 * sn + x1 * cs;
        }
        __syncthreads();
    }

    float* dst = pooled_k + static_cast<int64_t>(block_offset + b) * index_dim;
    for (int i = tid; i < index_dim; i += static_cast<int>(blockDim.x)) dst[i] = vec[i];
}
}  // namespace

void qsa_pool_verify_dev_f32(const float* raw_k, float* pooled_k, const float* raw_tail_k,
                             const float* norm_w, const int* pos_dev, int M, int block_tokens,
                             int index_dim, int rope_dim, float eps, bool offset_norm,
                             float rope_theta, cudaStream_t stream) {
    if (M <= 0 || block_tokens <= 0 || !pos_dev || !raw_k || !pooled_k || !raw_tail_k) return;
    const int max_new_blocks = (block_tokens - 1 + M) / block_tokens;
    if (max_new_blocks <= 0) return;
    const int threads = std::min(256, std::max(32, ((index_dim + 31) / 32) * 32));
    const size_t smem = static_cast<size_t>(index_dim + 32) * sizeof(float);
    if (norm_w) {
        k_qsa_pool_verify_dev<true><<<max_new_blocks, threads, smem, stream>>>(
            raw_k, pooled_k, raw_tail_k, norm_w, pos_dev, M, block_tokens, index_dim, rope_dim, eps, offset_norm, rope_theta);
    } else {
        k_qsa_pool_verify_dev<false><<<max_new_blocks, threads, smem, stream>>>(
            raw_k, pooled_k, raw_tail_k, nullptr, pos_dev, M, block_tokens, index_dim, rope_dim, eps, offset_norm, rope_theta);
    }
}

namespace {

__device__ __forceinline__ float gr_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t gr_f32_to_bf16_rn(float f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint16_t r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
    return r;
#else
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t bias = 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
#endif
}

__device__ __forceinline__ uint32_t gr_f32x2_to_bf16x2_rn(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
#else
    return static_cast<uint32_t>(gr_f32_to_bf16_rn(lo)) |
           (static_cast<uint32_t>(gr_f32_to_bf16_rn(hi)) << 16);
#endif
}

__global__ void k_gr_expand_elem_bf16(const float* __restrict__ x_in, uint16_t* __restrict__ x_streams,
                                      const float* __restrict__ init_scale, int M, int S, int H) {
    const int64_t total = static_cast<int64_t>(M) * H;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int64_t m = idx / H;
        const int64_t h = idx - m * H;
        const float v = x_in[idx];
        uint16_t* dst = x_streams + (m * S) * H + h;
        for (int s = 0; s < S; ++s) {
            const float scale = init_scale ? init_scale[s] : 1.0f;
            dst[static_cast<int64_t>(s) * H] = gr_f32_to_bf16_rn(v * scale);
        }
    }
}

__global__ void k_hc_grouped_rmsnorm_bf16(const uint16_t* __restrict__ x, const float* __restrict__ w,
                                          float* __restrict__ out, int hc, int H, float eps) {
    __shared__ float red[32];
    const int row = blockIdx.x;
    const int c = row % hc;
    const int tid = threadIdx.x;
    const uint16_t* src = x + static_cast<int64_t>(row) * H;
    const float* wc = w + static_cast<int64_t>(c) * H;
    float* dst = out + static_cast<int64_t>(row) * H;
    float sq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        const float v = gr_bf16_to_f32(src[h]);
        sq += v * v;
    }
    const float inv = rsqrtf(block_reduce_sum(sq, red) / static_cast<float>(H) + eps);
    for (int h = tid; h < H; h += blockDim.x) dst[h] = gr_bf16_to_f32(src[h]) * inv * wc[h];
}

__global__ void k_hc_post_inject_bf16(uint16_t* __restrict__ res_hc, const float* __restrict__ block_out,
                                      const float* __restrict__ inject, int M, int hc, int H) {
    const int64_t total = static_cast<int64_t>(M) * hc * H;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += step) {
        const int64_t row = idx / H;
        const int64_t h = idx - row * H;
        const int64_t m = row / hc;
        const float w = 2.0f / (1.0f + expf(-inject[row]));
        const float cur = gr_bf16_to_f32(res_hc[idx]);
        res_hc[idx] = gr_f32_to_bf16_rn(fmaf(block_out[m * H + h], w, cur));
    }
}

template <bool Write, bool SinglePass = false>
__global__ void k_hc_norm_pack_bf16(uint16_t* __restrict__ residual, const float* __restrict__ norm,
                                    const float* __restrict__ previous_out,
                                    const float* __restrict__ previous_inject, float* __restrict__ inverse_rms,
                                    BlockQ8_1* __restrict__ packed, int streams, int width, float eps) {
    __shared__ float red[32];
    const int64_t group = blockIdx.x;
    const int stream = group % streams;
    const int tid = threadIdx.x;
    uint16_t* row = residual + group * width;
    const float* weight = norm + static_cast<int64_t>(stream) * width;
    float coefficient = 0.f;
    if constexpr (Write) coefficient = 2.f / (1.f + expf(-previous_inject[group]));
    const int64_t previous_row = (group / streams) * width;

    auto* out = packed + group * (width / 32);
    auto* rows4 = reinterpret_cast<uint2*>(row);
    const auto* weights4 = reinterpret_cast<const float4*>(weight);

    if constexpr (SinglePass) {
        float4 reg_v[4];
        float square = 0.f;
        int k = 0;
        for (int col = tid; col < width / 4; col += blockDim.x, ++k) {
            const uint2 u = rows4[col];
            float4 v = make_float4(
                __uint_as_float((u.x & 0xffffu) << 16),
                __uint_as_float(u.x & 0xffff0000u),
                __uint_as_float((u.y & 0xffffu) << 16),
                __uint_as_float(u.y & 0xffff0000u));
            if constexpr (Write) {
                const float4 po = reinterpret_cast<const float4*>(previous_out + previous_row)[col];
                v.x = fmaf(po.x, coefficient, v.x);
                v.y = fmaf(po.y, coefficient, v.y);
                v.z = fmaf(po.z, coefficient, v.z);
                v.w = fmaf(po.w, coefficient, v.w);
                const uint2 nu = make_uint2(gr_f32x2_to_bf16x2_rn(v.x, v.y), gr_f32x2_to_bf16x2_rn(v.z, v.w));
                rows4[col] = nu;
                v = make_float4(
                    __uint_as_float((nu.x & 0xffffu) << 16),
                    __uint_as_float(nu.x & 0xffff0000u),
                    __uint_as_float((nu.y & 0xffffu) << 16),
                    __uint_as_float(nu.y & 0xffff0000u));
            }
            reg_v[k] = v;
            square += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float inverse = rsqrtf(block_reduce_sum(square, red) / static_cast<float>(width) + eps);
        if (tid == 0) inverse_rms[group] = inverse;
        k = 0;
        for (int col = tid; col < width / 4; col += blockDim.x, ++k) {
            const float4 v = reg_v[k], w = weights4[col];
            store_q8_1x4(make_float4(v.x * inverse * w.x, v.y * inverse * w.y,
                                     v.z * inverse * w.z, v.w * inverse * w.w), out + col / 8);
        }
        return;
    }

    float square = 0.f;
    for (int h = tid; h < width; h += blockDim.x) {
        float value = gr_bf16_to_f32(row[h]);
        if constexpr (Write) {
            value = fmaf(previous_out[previous_row + h], coefficient, value);
            const uint16_t b = gr_f32_to_bf16_rn(value);
            row[h] = b;
            value = gr_bf16_to_f32(b);
        }
        square += value * value;
    }
    const float inverse = rsqrtf(block_reduce_sum(square, red) / static_cast<float>(width) + eps);
    if (tid == 0) inverse_rms[group] = inverse;
    for (int col = tid; col < width / 4; col += blockDim.x) {
        const uint2 u = rows4[col];
        const float4 v = make_float4(
            __uint_as_float((u.x & 0xffffu) << 16),
            __uint_as_float(u.x & 0xffff0000u),
            __uint_as_float((u.y & 0xffffu) << 16),
            __uint_as_float(u.y & 0xffff0000u));
        const float4 w = weights4[col];
        store_q8_1x4(make_float4(v.x * inverse * w.x, v.y * inverse * w.y,
                                 v.z * inverse * w.z, v.w * inverse * w.w), out + col / 8);
    }
}

__global__ void k_ple_dilated_conv1d_silu_add_bf16(const float* __restrict__ x_norm, const float* __restrict__ conv_w,
                                                   float* __restrict__ conv_state, const float* __restrict__ gated,
                                                   uint16_t* __restrict__ res_hc, int M, int C, int K, int dil,
                                                   bool update_state) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int hist = (K - 1) * dil;
    const float* wc = conv_w + static_cast<int64_t>(c) * K;
    auto read_ext = [&](int pos) -> float {
        if (pos < hist) return conv_state[static_cast<int64_t>(pos) * C + c];
        return x_norm[static_cast<int64_t>(pos - hist) * C + c];
    };
    for (int t = 0; t < M; ++t) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            const int ext_pos = t + hist - (K - 1 - k) * dil;
            acc += wc[k] * read_ext(ext_pos);
        }
        const int64_t off = static_cast<int64_t>(t) * C + c;
        const float cur = gr_bf16_to_f32(res_hc[off]);
        res_hc[off] = gr_f32_to_bf16_rn(cur + gated[off] + silu_f(acc));
    }
    if (update_state) {
        if (M >= hist) {
            for (int r = 0; r < hist; ++r) {
                conv_state[static_cast<int64_t>(r) * C + c] =
                    x_norm[static_cast<int64_t>(M - hist + r) * C + c];
            }
        } else {
            const int keep = hist - M;
            for (int r = 0; r < keep; ++r) {
                conv_state[static_cast<int64_t>(r) * C + c] =
                    conv_state[static_cast<int64_t>(r + M) * C + c];
            }
            for (int r = 0; r < M; ++r) {
                conv_state[static_cast<int64_t>(keep + r) * C + c] =
                    x_norm[static_cast<int64_t>(r) * C + c];
            }
        }
    }
}

__global__ void k_bf16_to_f32_rows(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t count) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < count; idx += step) {
        dst[idx] = gr_bf16_to_f32(src[idx]);
    }
}

}  // namespace

void gated_residual_expand_bf16(const float* x_in, uint16_t* x_streams,
                                const float* init_scale,
                                int M, int S, int H, cudaStream_t stream) {
    if (M <= 0) return;
    const int64_t count = static_cast<int64_t>(M) * H;
    k_gr_expand_elem_bf16<<<gr_grid_blocks(count), kGRThreads, 0, stream>>>(x_in, x_streams, init_scale, M, S, H);
}

void hc_grouped_rmsnorm_bf16_to_f32(const uint16_t* x, const float* w, float* out,
                                    int M, int hc, int H, float eps, cudaStream_t stream) {
    if (M <= 0) return;
    k_hc_grouped_rmsnorm_bf16<<<M * hc, kGRThreads, 0, stream>>>(x, w, out, hc, H, eps);
}

void hc_post_inject_bf16(uint16_t* res_hc, const float* block_out, const float* inject,
                         int M, int hc, int H, cudaStream_t stream) {
    if (M <= 0) return;
    const int64_t total = static_cast<int64_t>(M) * hc * H;
    k_hc_post_inject_bf16<<<gr_grid_blocks(total), kGRThreads, 0, stream>>>(res_hc, block_out, inject, M, hc, H);
}

void hc_norm_pack_q8_1_bf16(uint16_t* residual, const float* norm, const float* previous_out,
                            const float* previous_inject, float* inverse_rms, void* packed,
                            int rows, int streams, int width, float eps, cudaStream_t stream) {
    if (rows == 0) return;
    const int64_t groups = static_cast<int64_t>(rows) * streams;
    if (rows < 0 || streams <= 0 || groups > INT32_MAX || width <= 0 || width % 32 != 0 ||
        !residual || !norm || !inverse_rms || !packed || bool(previous_out) != bool(previous_inject) ||
        (reinterpret_cast<uintptr_t>(residual) % alignof(uint2) != 0) ||
        (reinterpret_cast<uintptr_t>(norm) % alignof(float4) != 0))
        throw std::invalid_argument("Invalid BF16 HC grouped norm inputs");
    const unsigned grid = static_cast<unsigned>(groups);
    auto* out = static_cast<BlockQ8_1*>(packed);
    const bool single_pass = width <= 4 * 4 * kGRThreads &&
                             (!previous_out || reinterpret_cast<uintptr_t>(previous_out) % alignof(float4) == 0);
    if (previous_out) {
        if (single_pass) {
            k_hc_norm_pack_bf16<true, true><<<grid, kGRThreads, 0, stream>>>(
                residual, norm, previous_out, previous_inject, inverse_rms, out, streams, width, eps);
        } else {
            k_hc_norm_pack_bf16<true, false><<<grid, kGRThreads, 0, stream>>>(
                residual, norm, previous_out, previous_inject, inverse_rms, out, streams, width, eps);
        }
    } else if (single_pass) {
        k_hc_norm_pack_bf16<false, true><<<grid, kGRThreads, 0, stream>>>(
            residual, norm, nullptr, nullptr, inverse_rms, out, streams, width, eps);
    } else {
        k_hc_norm_pack_bf16<false, false><<<grid, kGRThreads, 0, stream>>>(
            residual, norm, nullptr, nullptr, inverse_rms, out, streams, width, eps);
    }
}

void ple_dilated_conv1d_silu_add_bf16(const float* x_norm, const float* conv_w, float* conv_state,
                                      const float* gated, uint16_t* res_hc,
                                      int M, int C, int K, int dil, bool update_state,
                                      cudaStream_t stream) {
    if (M <= 0) return;
    const int blocks = (C + kGRThreads - 1) / kGRThreads;
    k_ple_dilated_conv1d_silu_add_bf16<<<blocks, kGRThreads, 0, stream>>>(
        x_norm, conv_w, conv_state, gated, res_hc, M, C, K, dil, update_state);
}

void bf16_to_f32_rows(const uint16_t* src, float* dst, int64_t count, cudaStream_t stream) {
    if (count <= 0) return;
    k_bf16_to_f32_rows<<<gr_grid_blocks(count), kGRThreads, 0, stream>>>(src, dst, count);
}

}  // namespace fusionrt::cuda_ops

#if defined(FUSIONRT_NVFP4_SM120) && CUDART_VERSION >= 12080
#include "../matmul/prompt_panels.cuh"
#endif
