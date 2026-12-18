#include "epilogue_common.cuh"
#include "elementwise_ops.h"
#include "fusionrt/cuda/epilogue_kernels.h"
#include "fusionrt/cuda/sequence_kernels.h"

#include <algorithm>
#include <stdexcept>

namespace fusionrt::cuda_ops {

namespace {

// Publishes a monotonically increasing sequence value to host-mapped memory.
// The system-scope fence makes the store visible to the spinning host thread.
__global__ void k_moe_doorbell(unsigned int* word, unsigned int seq) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        __threadfence_system();
        *reinterpret_cast<volatile unsigned int*>(word) = seq;
        __threadfence_system();
    }
}

__global__ void k_layernorm(const float* x, const float* weight, const float* bias, float* out,
                            int cols, float eps) {
    __shared__ float reduce[32];
    const auto* src = x + blockIdx.x * cols;
    auto* dst = out + blockIdx.x * cols;
    float sum = 0;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) sum += src[i];
    const float mean = block_reduce_sum(sum, reduce) / cols;
    __syncthreads();
    float sq = 0;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float d = src[i] - mean;
        sq = fmaf(d, d, sq);
    }
    const float inv = rsqrtf(block_reduce_sum(sq, reduce) / cols + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x)
        dst[i] = (src[i] - mean) * inv * weight[i] + (bias ? bias[i] : 0.0f);
}

__global__ void k_vision_merge(const float* x, float* out, int count, int width, int cols, int merge, bool average) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int stride = cols * (average ? 1 : merge * merge);
    const int group = i / stride, lane = i % stride;
    const int base = (group / (width / merge) * width + group % (width / merge)) * merge;
    if (average) {
        float sum = 0;
        for (int y = 0; y < merge; ++y)
            for (int xx = 0; xx < merge; ++xx) sum += x[(base + y * width + xx) * cols + lane];
        out[i] = sum / (merge * merge);
    } else {
        const int patch = lane / cols;
        out[i] = x[(base + patch / merge * width + patch % merge) * cols + lane % cols];
    }
}

__global__ void k_rope_2d(float* x, int width, int heads, int half_dim, float theta, bool vision_layout) {
    const int patch = blockIdx.x / heads, pair = threadIdx.x;
    const int quarter = half_dim / 2;
    const bool row_axis = pair >= quarter;
    const int pos = row_axis != vision_layout ? patch / width : patch % width;
    const float angle = pos * powf(theta, -static_cast<float>(pair % quarter) / quarter);
    float s, c;
    sincosf(angle, &s, &c);
    const int lo = vision_layout ? pair : pair + (row_axis ? quarter : 0);
    const int hi = lo + (vision_layout ? half_dim : quarter);
    auto* v = x + blockIdx.x * (2 * half_dim);
    const float a = v[lo], b = v[hi];
    v[lo] = a * c - b * s;
    v[hi] = a * s + b * c;
}

__global__ void k_clamp(const float* x, float* out, int count, float lo, float hi) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = fminf(hi, fmaxf(lo, x[i]));
}

__global__ void k_vision_standardize(float* x, const float* bias, const float* scale, int count, int cols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] = (x[i] - bias[i % cols]) * scale[i % cols];
}

template <bool Mix = false, bool AddResidual = false>
__global__ void k_rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ w,
                              const float* __restrict__ residual, float* __restrict__ y, int cols, float eps,
                              float input_scale, float output_scale) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    const float* xr = x + row * cols;
    float* yr = y + row * cols;

    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = xr[c];
        sum_sq += v * v;
    }
    float total_sq = block_reduce_sum(sum_sq, smem);
    float inv_rms = rsqrtf(total_sq / static_cast<float>(cols) + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float norm = xr[c] * inv_rms * w[c];
        if constexpr (AddResidual) {
            // Retain the separate FP32 rounding boundaries of norm, residual, and scale.
            yr[c] = __fadd_rn(residual[row * cols + c], norm) * output_scale;
        } else if constexpr (Mix) {
            // Match separate scale, add, and scale kernels at their FP32 rounding boundaries.
            yr[c] = __fadd_rn(yr[c] * input_scale, norm) * output_scale;
        } else {
            yr[c] = norm;
        }
    }
}

__global__ void k_rope_f32(float* __restrict__ x, int num_heads, int head_dim, int rot_dim,
                           int pos, float theta, bool neox) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    int half_rot = rot_dim >> 1;
    if (h >= num_heads || i >= half_rot) return;

    float* xh = x + h * head_dim;
    float freq = powf(theta, -static_cast<float>(2 * i) / static_cast<float>(rot_dim));
    float angle = static_cast<float>(pos) * freq;
    float cs = cosf(angle);
    float sn = sinf(angle);
    if (neox) {
        float x0 = xh[i];
        float x1 = xh[i + half_rot];
        xh[i] = x0 * cs - x1 * sn;
        xh[i + half_rot] = x0 * sn + x1 * cs;
    } else {
        float x0 = xh[2 * i];
        float x1 = xh[2 * i + 1];
        xh[2 * i] = x0 * cs - x1 * sn;
        xh[2 * i + 1] = x0 * sn + x1 * cs;
    }
}

__global__ void k_kv_append_f32(const float* __restrict__ k_in, const float* __restrict__ v_in,
                                float* __restrict__ k_cache, float* __restrict__ v_cache,
                                int num_kv_heads, int head_dim, int pos) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_kv_heads * head_dim;
    if (idx >= total) return;
    int64_t dst_off = static_cast<int64_t>(pos) * total + idx;
    k_cache[dst_off] = k_in[idx];
    v_cache[dst_off] = v_in[idx];
}

__global__ void k_vision_activation(float* x, int count, bool gelu, bool quick) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float t = x[i];
        x[i] = quick ? t / (1.0f + expf(-1.702f * t)) :
               gelu ? gated_activation<true>(t, 1.f) : silu_f(t);
    }
}

constexpr int kElementwiseThreads = 256;

int elementwise_blocks(int64_t count) {
    return static_cast<int>(std::min<int64_t>(1 + (count - 1) / kElementwiseThreads, 65535));
}

template <bool Gelu>
__global__ void k_gated_f32(const float* gate, const float* up, float* out, int64_t n) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
        out[i] = gated_activation<Gelu>(gate[i], up[i]);
}


template <bool Gelu>
__global__ void k_gated_interleaved_f32(const float* __restrict__ gate_up, float* __restrict__ out,
                                         int64_t total, int inter_dim) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t row_stride = 2LL * inter_dim;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
        const auto input = i / inter_dim * row_stride + i % inter_dim;
        out[i] = gated_activation<Gelu>(gate_up[input], gate_up[input + inter_dim]);
    }
}

template <bool Softcap>
__global__ void k_scale_f32(float* x, int n, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if constexpr (Softcap) x[i] = scale * tanhf(x[i] / scale);
        else x[i] *= scale;
    }
}

__global__ void k_add_residual_f32(const float* a, const float* b,
                                   float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = a[idx] + b[idx];
}

__global__ void k_split_q_gate_f32(const float* __restrict__ q_full,
                                   float* __restrict__ q_out,
                                   float* __restrict__ gate_out,
                                   int M, int num_q_heads, int head_dim, int src_row_stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int q_dim = num_q_heads * head_dim;
    int total = M * q_dim;
    if (idx >= total) return;
    int m = idx / q_dim;
    int rem = idx % q_dim;
    int h = rem / head_dim;
    int d = rem % head_dim;
    int src_off = m * src_row_stride + h * (2 * head_dim) + d;
    q_out[idx] = q_full[src_off];
    gate_out[idx] = q_full[src_off + head_dim];
}

__global__ void k_apply_sigmoid_gate_f32(float* __restrict__ attn_out,
                                         const float* __restrict__ gate,
                                         int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float s = 1.0f / (1.0f + expf(-gate[idx]));
    attn_out[idx] *= s;
}

__global__ void k_argmax_f32(const float* __restrict__ x, int n, int32_t* __restrict__ out_idx,
                             float* partial_values, const int32_t* indices, int* pos, int* kv_len, int history_size) {
    __shared__ float sv[32];
    __shared__ int32_t si[32];

    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    float best_v = -INFINITY;
    int32_t best_i = -1;

    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        float v = __ldg(x + i);
        if (v > best_v) {
            best_v = v;
            best_i = indices ? indices[i] : i;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        sv[wid] = best_v;
        si[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        best_v = (lane < nwarps) ? sv[lane] : -INFINITY;
        best_i = (lane < nwarps) ? si[lane] : -1;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            out_idx[blockIdx.x] = best_i;
            if (partial_values) partial_values[blockIdx.x] = best_v;
            if (pos) {
                int i = *pos;
                if (static_cast<unsigned>(i) < static_cast<unsigned>(history_size)) out_idx[1 + i] = best_i;
                *pos = i + 1;
            }
            if (kv_len) ++*kv_len;
        }
    }
}

__device__ __forceinline__ void kv_quantize_q4(float value, uint8_t* bytes, half* scales, int i) {
    constexpr unsigned mask = 0xffffffffu;
    const int magnitude = __float_as_int(fabsf(value));
    const int amax = __reduce_max_sync(mask, magnitude);
    const int peak_lane = __ffs(__ballot_sync(mask, magnitude == amax)) - 1;
    const float d = __shfl_sync(mask, value, peak_lane) * (-1.0f / 8.0f);
    const float scaled = d != 0.0f ? __fdividef(value, d) : 0.0f;
    const int q = min(15, max(0, __float2int_rz(scaled + 8.5f)));
    const int hi = __shfl_xor_sync(mask, q, 16);
    const int lane = i % 32;
    if (lane < 16) bytes[i / 32 * 16 + lane] = static_cast<uint8_t>(q | (hi << 4));
    if (lane == 0) scales[i / 32] = __float2half_rn(d);
}

template <typename Cache, bool ValueNorm, bool Bias, bool Batched>
__global__ void k_qk_norm_rope_kv_append(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ rotary_factors,
    const float* __restrict__ q_bias, const float* __restrict__ k_bias, const float* __restrict__ v_bias,
    bool write_k,
    Cache* __restrict__ k_cache,
    Cache* __restrict__ v_cache,
    int num_q_heads, int num_kv_heads, int head_dim, int rot_dim,
    const int* __restrict__ pos_dev, int pos_host,
    float theta, float eps, bool neox, int q_stride, int k_stride, int v_stride, CudaKvView cache,
    CudaMultimodalRope mrope, const CudaPagedDecodeRow* decode_rows)
{
    extern __shared__ float smem[];
    float* red_buf = smem;      // [32]
    float* h_buf = smem + 32;   // [head_dim]

    int h = blockIdx.x;
    int tid = threadIdx.x;
    const int m = blockIdx.y;
    const int pos = Batched ? decode_rows[m].position : (pos_dev ? *pos_dev : pos_host) + m;
    if constexpr (Batched) cache.pages = decode_rows[m].pages;
    bool is_q = (h < num_q_heads);
    int kh = is_q ? h : (h - num_q_heads);
    if (!is_q && kh >= num_kv_heads) return;

    const int col = (is_q ? h : kh) * head_dim;
    float* vec = is_q ? q + static_cast<int64_t>(m) * q_stride + col :
                       k + static_cast<int64_t>(m) * k_stride + col;
    const float* nw = is_q ? q_norm_w : k_norm_w;
    const float* bias = is_q ? q_bias : k_bias;
    if (bias) bias += col;

    float sq = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        const float val = load_with_bias<Bias>(vec, bias, i);
        h_buf[i] = val;
        sq += val * val;
    }
    __syncthreads();

    if (nw != nullptr) {
        float inv = rsqrtf(block_reduce_sum(sq, red_buf) / static_cast<float>(head_dim) + eps);
        for (int i = tid; i < head_dim; i += blockDim.x) {
            h_buf[i] = h_buf[i] * inv * nw[i];
        }
        __syncthreads();
    }

    int half_rot = rot_dim >> 1;
    for (int i = tid; i < half_rot; i += blockDim.x) {
        float freq = powf(theta, -static_cast<float>(2 * i) / static_cast<float>(rot_dim));
        int rope_pos = pos + mrope.offset;
        if (mrope.positions) {
            const int axis = i % 3;
            const int limit = axis == 0 ? mrope.temporal_pairs : axis == 1 ? mrope.height_pairs : mrope.width_pairs;
            rope_pos = mrope.positions[4 * m + (i / 3 < limit ? axis : 3)];
        }
        float angle = static_cast<float>(rope_pos) * freq;
        if (rotary_factors) angle /= rotary_factors[i];
        float cs = cosf(angle);
        float sn = sinf(angle);
        if (neox) {
            float x0 = h_buf[i];
            float x1 = h_buf[i + half_rot];
            h_buf[i] = x0 * cs - x1 * sn;
            h_buf[i + half_rot] = x0 * sn + x1 * cs;
        } else {
            float x0 = h_buf[2 * i];
            float x1 = h_buf[2 * i + 1];
            h_buf[2 * i] = x0 * cs - x1 * sn;
            h_buf[2 * i + 1] = x0 * sn + x1 * cs;
        }
    }
    __syncthreads();

    if (is_q) {
        for (int i = tid; i < head_dim; i += blockDim.x) vec[i] = h_buf[i];
        return;
    }
    auto rows = [&]<bool Value>(Cache* contiguous) {
        return kv_row<Value>(contiguous, cache, pos, kh, num_kv_heads, head_dim);
    };
    auto* keys = rows.template operator()<false>(k_cache);
    auto* values = rows.template operator()<true>(v_cache);
    const auto* src_v = ValueNorm && !v ? vec : v + static_cast<int64_t>(m) * v_stride + col;
    const auto* value_bias = ValueNorm && !v ? bias : v_bias;
    if (value_bias && v) value_bias += col;
    float v_inv = 1.0f;
    if constexpr (ValueNorm) {
        float v_sq = 0.0f;
        for (int i = tid; i < head_dim; i += blockDim.x) {
            const float value = load_with_bias<Bias>(src_v, value_bias, i);
            v_sq += value * value;
        }
        v_inv = rsqrtf(block_reduce_sum(v_sq, red_buf) / static_cast<float>(head_dim) + eps);
    }
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float value = load_with_bias<Bias>(src_v, value_bias, i);
        if constexpr (ValueNorm) value *= v_inv;
        if (!Bias || write_k) vec[i] = h_buf[i];
        if constexpr (std::is_same_v<Cache, int8_t>) {
            kv_quantize(h_buf[i], keys, kv_scales<false>(cache, pos, kh, head_dim), i);
            kv_quantize(value, values, kv_scales<true>(cache, pos, kh, head_dim), i);
        } else if constexpr (std::is_same_v<Cache, uint8_t>) {
            kv_quantize(h_buf[i], reinterpret_cast<int8_t*>(keys), kv_scales<false>(cache, pos, kh, head_dim), i);
            kv_quantize_q4(value, values, kv_scales<true, true>(cache, pos, kh, head_dim), i);
        } else if constexpr (std::is_same_v<Cache, KvQ4>) {
            kv_quantize_q4(h_buf[i], reinterpret_cast<uint8_t*>(keys), kv_scales<false, true>(cache, pos, kh, head_dim), i);
            kv_quantize_q4(value, reinterpret_cast<uint8_t*>(values), kv_scales<true, true>(cache, pos, kh, head_dim), i);
        } else if constexpr (std::is_same_v<Cache, KvNvfp4>) {
            kv_quantize_nvfp4(h_buf[i], reinterpret_cast<uint8_t*>(keys), kv_scales<false, true>(cache, pos, kh, head_dim), i);
            kv_quantize_nvfp4(value, reinterpret_cast<uint8_t*>(values), kv_scales<true, true>(cache, pos, kh, head_dim), i);
        } else if constexpr (std::is_same_v<Cache, KvTq3>) {
            kv_quantize_tq3(h_buf[i], reinterpret_cast<uint8_t*>(keys), kv_scales<false, false, true>(cache, pos, kh, head_dim), i);
            kv_quantize_tq3(value, reinterpret_cast<uint8_t*>(values), kv_scales<true, false, true>(cache, pos, kh, head_dim), i);
        } else {
            keys[i] = static_cast<Cache>(h_buf[i]);
            values[i] = static_cast<Cache>(value);
        }
    }
}

__global__ void k_add_rmsnorm_f32(const float* __restrict__ a,
                                  const float* __restrict__ b,
                                  const float* __restrict__ norm_w,
                                  float* __restrict__ res_out,
                                  float* __restrict__ norm_out,
                                  int cols, float eps) {
    __shared__ float smem[32];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* ar = a + static_cast<int64_t>(row) * cols;
    const float* br = b + static_cast<int64_t>(row) * cols;
    float* rr = res_out ? (res_out + static_cast<int64_t>(row) * cols) : nullptr;
    float* yr = norm_out + static_cast<int64_t>(row) * cols;

    float sum_sq = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        float v = __ldg(&ar[c]) + __ldg(&br[c]);
        if (rr) rr[c] = v;
        sum_sq += v * v;
    }
    float total_sq = block_reduce_sum(sum_sq, smem);
    float inv = rsqrtf(total_sq / static_cast<float>(cols) + eps);
    for (int c = tid; c < cols; c += blockDim.x) {
        float v = rr ? rr[c] : (__ldg(&ar[c]) + __ldg(&br[c]));
        yr[c] = v * inv * __ldg(&norm_w[c]);
    }
}

}  // namespace

void layernorm_f32(const float* x, const float* weight, const float* bias, float* out,
                   int rows, int cols, float eps, cudaStream_t stream) {
    const int threads = std::min(256, ((cols + 31) / 32) * 32);
    k_layernorm<<<rows, threads, 0, stream>>>(x, weight, bias, out, cols, eps);
}

void vision_merge_f32(const float* x, float* out, int height, int width, int cols, int merge,
                      bool average, cudaStream_t stream) {
    const int count = height / merge * (width / merge) * cols * (average ? 1 : merge * merge);
    k_vision_merge<<<(count + 255) / 256, 256, 0, stream>>>(x, out, count, width, cols, merge, average);
}

void rope_2d_f32(float* x, int height, int width, int heads, int dim, float theta,
                 cudaStream_t stream, bool vision_layout) {
    k_rope_2d<<<height * width * heads, dim / 2, 0, stream>>>(x, width, heads, dim / 2, theta, vision_layout);
}

void vision_activation_f32(float* x, int count, bool gelu, bool quick_gelu, cudaStream_t stream) {
    k_vision_activation<<<(count + 255) / 256, 256, 0, stream>>>(x, count, gelu, quick_gelu);
}

void clamp_f32(const float* x, float* out, int count, float lo, float hi, cudaStream_t stream) {
    k_clamp<<<(count + 255) / 256, 256, 0, stream>>>(x, out, count, lo, hi);
}

void vision_standardize_f32(float* x, const float* bias, const float* scale, int rows, int cols, cudaStream_t stream) {
    const int count = rows * cols;
    k_vision_standardize<<<(count + 255) / 256, 256, 0, stream>>>(x, bias, scale, count, cols);
}

void rmsnorm_f32(const float* x, const float* weight, float* y,
                 int rows, int cols, float eps, cudaStream_t stream) {
    int threads = std::min(1024, std::max(32, ((cols + 31) / 32) * 32));
    k_rmsnorm_f32<><<<rows, threads, 0, stream>>>(x, weight, nullptr, y, cols, eps, 0.f, 0.f);
}

void rmsnorm_residual_f32(const float* x, const float* weight, const float* residual, float* out,
                          int rows, int cols, float eps, float output_scale, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    const int threads = std::min(1024, std::max(32, ((cols - 1) / 32 + 1) * 32));
    k_rmsnorm_f32<false, true><<<rows, threads, 0, stream>>>(
        x, weight, residual, out, cols, eps, 0.f, output_scale);
}

void rmsnorm_add_residual_f32(const float* x, const float* weight, const float* residual, float* out,
                              int rows, int cols, float eps, float scale, cudaStream_t stream) {
    rmsnorm_residual_f32(x, weight, residual, out, rows, cols, eps, scale, stream);
}

void rmsnorm_mix_f32(const float* x, const float* weight, float* inout, int rows, int cols,
                     float eps, float input_scale, float output_scale, cudaStream_t stream) {
    if (rows == 0) return;
    if (rows < 0 || cols <= 0 || int64_t{rows} * cols > INT_MAX)
        throw std::invalid_argument("Invalid RMSNorm mix geometry");
    const int threads = std::min(1024, std::max(32, ((cols - 1) / 32 + 1) * 32));
    k_rmsnorm_f32<true><<<rows, threads, 0, stream>>>(x, weight, nullptr, inout, cols, eps, input_scale, output_scale);
}

void rope_f32(float* x, int num_heads, int head_dim, int rot_dim, int pos,
              float theta, bool neox, cudaStream_t stream) {
    int half_rot = rot_dim >> 1;
    if (half_rot <= 0) return;
    k_rope_f32<<<num_heads, half_rot, 0, stream>>>(x, num_heads, head_dim, rot_dim, pos, theta, neox);
}

void kv_append_f32(const float* k_in, const float* v_in,
                   float* k_cache, float* v_cache,
                   int num_kv_heads, int head_dim, int pos, int /*max_seq*/,
                   cudaStream_t stream) {
    int total = num_kv_heads * head_dim;
    int blocks = (total + 255) / 256;
    k_kv_append_f32<<<blocks, 256, 0, stream>>>(k_in, v_in, k_cache, v_cache, num_kv_heads, head_dim, pos);
}

void scale_f32(float* x, int n, float scale, cudaStream_t stream) {
    k_scale_f32<false><<<(n + 255) / 256, 256, 0, stream>>>(x, n, scale);
}

void softcap_f32(float* x, int n, float cap, cudaStream_t stream) {
    k_scale_f32<true><<<(n + 255) / 256, 256, 0, stream>>>(x, n, cap);
}

void geglu_f32(const float* gate, const float* up, float* out, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    k_gated_f32<true><<<elementwise_blocks(n), kElementwiseThreads, 0, stream>>>(gate, up, out, n);
}

__global__ void k_gemma_ple_gate(const float* gate, const float* inputs, float* out,
                                 int64_t count, int width, int stride, int offset) {
    const int64_t step = int64_t{gridDim.x} * blockDim.x;
    for (int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x; i < count; i += step) {
        out[i] = gated_activation<true>(gate[i], inputs[(i / width) * int64_t{stride} + offset + i % width]);
    }
}

void gemma_ple_gate_f32(const float* gate, const float* inputs, float* out,
                       int rows, int width, int input_stride, int input_offset, cudaStream_t stream) {
    if (rows == 0) return;
    if (rows < 0 || width <= 0 || input_offset < 0 || int64_t{input_offset} + width > input_stride)
        throw std::invalid_argument("Invalid Gemma PLE gate geometry");
    const int64_t count = int64_t{rows} * width;
    k_gemma_ple_gate<<<elementwise_blocks(count), kElementwiseThreads, 0, stream>>>(
        gate, inputs, out, count, width, input_stride, input_offset);
}

void geglu_interleaved_f32(const float* gate_up, float* out, int rows, int inter_dim, cudaStream_t stream) {
    if (rows <= 0 || inter_dim <= 0) return;
    const int64_t total = static_cast<int64_t>(rows) * inter_dim;
    k_gated_interleaved_f32<true><<<elementwise_blocks(total), kElementwiseThreads, 0, stream>>>(
        gate_up, out, total, inter_dim);
}

void swiglu_f32(const float* gate, const float* up, float* out, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    k_gated_f32<false><<<elementwise_blocks(n), kElementwiseThreads, 0, stream>>>(gate, up, out, n);
}

void swiglu_interleaved_f32(const float* gate_up, float* out, int rows, int inter_dim, cudaStream_t stream) {
    if (rows <= 0 || inter_dim <= 0) return;
    const int64_t total = static_cast<int64_t>(rows) * inter_dim;
    k_gated_interleaved_f32<false><<<elementwise_blocks(total), kElementwiseThreads, 0, stream>>>(
        gate_up, out, total, inter_dim);
}

__global__ void k_add_bias_f32(float* out, const float* bias, int64_t total, int cols, int stride) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += step) {
        out[i / cols * stride + i % cols] += bias[i % cols];
    }
}

void add_bias_f32(float* out, const float* bias, int rows, int cols, int stride, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    const int64_t total = static_cast<int64_t>(rows) * cols;
    k_add_bias_f32<<<elementwise_blocks(total), kElementwiseThreads, 0, stream>>>(out, bias, total, cols, stride);
}

void add_residual_f32(const float* a, const float* b, float* out, int n, cudaStream_t stream) {
    k_add_residual_f32<<<(n + 255) / 256, 256, 0, stream>>>(a, b, out, n);
}

void moe_doorbell_signal(unsigned int* device_word, unsigned int seq, cudaStream_t stream) {
    k_moe_doorbell<<<1, 1, 0, stream>>>(device_word, seq);
}

void argmax_f32(const float* x, int n, int32_t* out_idx, cudaStream_t stream,
                 void* scratch, int* pos, int* kv_len, int history_size) {
    if (scratch) {
        auto* values = static_cast<float*>(scratch);
        auto* indices = reinterpret_cast<int32_t*>(values + kArgmaxParts);
        k_argmax_f32<<<kArgmaxParts, 128, 0, stream>>>(x, n, indices, values, nullptr, nullptr, nullptr, 0);
        k_argmax_f32<<<1, kArgmaxParts, 0, stream>>>(values, kArgmaxParts, out_idx, nullptr, indices, pos, kv_len, history_size);
    } else {
        k_argmax_f32<<<1, 256, 0, stream>>>(x, n, out_idx, nullptr, nullptr, pos, kv_len, history_size);
    }
}

__global__ void k_argmax_mass(const float* x, int n, const int32_t* idx, float* parts) {
    __shared__ float reduce[32];
    const int best = *idx;
    const float mx = best >= 0 ? x[best] : -INFINITY;
    float mass = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float v = x[i];
        if (best >= 0 && !isnan(v)) mass += isinf(mx) ? float(v == mx) : expf(v - mx);
    }
    const float sum = block_reduce_sum(mass, reduce);
    if (threadIdx.x == 0) parts[blockIdx.x] = sum;
}

__global__ void k_argmax_probability(const float* parts, float* probability) {
    __shared__ float reduce[32];
    const float total = block_reduce_sum(parts[threadIdx.x], reduce);
    if (threadIdx.x == 0) *probability = total > 0.f ? 1.f / total : 0.f;
}

void argmax_probability_f32(const float* x, int n, const int32_t* idx, float* probability,
                            float* scratch, cudaStream_t stream) {
    k_argmax_mass<<<kArgmaxParts, 128, 0, stream>>>(x, n, idx, scratch);
    k_argmax_probability<<<1, kArgmaxParts, 0, stream>>>(scratch, probability);
}

__device__ __forceinline__ bool topk_better(float av, int32_t ai, float bv, int32_t bi) {
    if (ai < 0) return false;
    if (bi < 0) return true;
    return av != bv ? (av > bv) : (ai < bi);
}

__device__ void sort_top512(float* sv, int32_t* si, int tid) {
    for (int size = 2; size <= 512; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int a = 2 * tid - (tid & (stride - 1));
            const int b = a + stride;
            const bool ascending = (a & size) != 0;
            const float av = sv[a], bv = sv[b];
            const int32_t ai = si[a], bi = si[b];
            const bool swap = ascending ? topk_better(av, ai, bv, bi) : topk_better(bv, bi, av, ai);
            if (swap) {
                sv[a] = bv;
                si[a] = bi;
                sv[b] = av;
                si[b] = ai;
            }
            __syncthreads();
        }
    }
}

template <bool FromPairs, bool HasPenalty>
__global__ void k_topk_f32(const float* __restrict__ in_v, const int32_t* __restrict__ in_i,
                           int n, int k, float* __restrict__ out_v, int32_t* __restrict__ out_i,
                           const uint8_t* __restrict__ presence_mask, float presence_penalty,
                           const int32_t* __restrict__ extra_seen_ids, int extra_seen_override = -1,
                           bool shared_row_map = false,
                           const int32_t* __restrict__ repeat_ids = nullptr, int repeat_hist_len = 0,
                           int repeat_window_size = 0, float repeat_penalty = 1.0f) {
    __shared__ float sv[512];
    __shared__ int32_t si[512];
    __shared__ int warp_cnt[8];
    __shared__ int warp_off[8];
    __shared__ int batch_total;
    __shared__ int fill_count;
    __shared__ int32_t s_extra[8];
    __shared__ int32_t s_repeat[kTopKMaxRepeatWindow];
    __shared__ uint32_t s_rbloom[16];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int row = blockIdx.y;
    const int raw_extra = extra_seen_override >= 0 ? extra_seen_override : row;
    const int extra_count = (HasPenalty && extra_seen_ids && raw_extra > 0) ? (raw_extra < 8 ? raw_extra : 8) : 0;
    const bool apply_presence = HasPenalty && presence_penalty != 0.0f && (presence_mask != nullptr || extra_count > 0);
    int repeat_count = 0;

    sv[tid] = -INFINITY;
    si[tid] = -1;
    sv[256 + tid] = -INFINITY;
    si[256 + tid] = -1;
    if (tid == 0) fill_count = 0;
    if constexpr (HasPenalty) {
        if (tid < extra_count) s_extra[tid] = extra_seen_ids[tid];
        if (repeat_penalty > 1.0f && repeat_window_size > 0) {
            if (tid < 16) s_rbloom[tid] = 0u;
            const int eff_win = repeat_window_size < kTopKMaxRepeatWindow ? repeat_window_size : kTopKMaxRepeatWindow;
            const int total_hist = repeat_hist_len + extra_count;
            const int drop = total_hist > eff_win ? (total_hist - eff_win) : 0;
            repeat_count = total_hist - drop;
            __syncthreads();
            if (tid < repeat_count) {
                const int src_idx = drop + tid;
                const int32_t tok = src_idx < repeat_hist_len
                    ? (repeat_ids ? repeat_ids[src_idx] : -1)
                    : s_extra[src_idx - repeat_hist_len];
                s_repeat[tid] = tok;
                if (tok >= 0) atomicOr(&s_rbloom[(tok & 511) >> 5], 1u << (tok & 31));
            }
        }
    }
    __syncthreads();

    const float* row_v = in_v + static_cast<int64_t>(row) * n;
    const int32_t* row_i = FromPairs ? (shared_row_map ? in_i : (in_i + static_cast<int64_t>(row) * n)) : nullptr;
    const int step = gridDim.x * 256;
    const int base_start = blockIdx.x * 256;
    for (int base = base_start; base < n; base += step) {
        const int idx = base + tid;
        float v = -INFINITY;
        int32_t id = -1;
        bool pass = false;
        if (idx < n) {
            v = __ldg(row_v + idx);
            id = FromPairs ? __ldg(row_i + idx) : idx;
            if (id >= 0 && !isnan(v) && v != -INFINITY) {
                if constexpr (HasPenalty) {
                    if (apply_presence) {
                        bool seen = presence_mask && (__ldg(presence_mask + id) != 0);
                        if (!seen && extra_count > 0) {
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                if (r < extra_count && s_extra[r] == id) {
                                    seen = true;
                                    break;
                                }
                            }
                        }
                        if (seen) v -= presence_penalty;
                    }
                    if (repeat_count > 0 && (s_rbloom[(id & 511) >> 5] & (1u << (id & 31)))) {
                        for (int r = 0; r < repeat_count; ++r) {
                            if (s_repeat[r] == id) {
                                v = v < 0.0f ? v * repeat_penalty : v / repeat_penalty;
                                break;
                            }
                        }
                    }
                }
                pass = topk_better(v, id, sv[k - 1], si[k - 1]);
            }
        }

        const unsigned mask = __ballot_sync(0xFFFFFFFFu, pass);
        const int lane_off = __popc(mask & ((1u << lane) - 1u));
        if (lane == 0) warp_cnt[wid] = __popc(mask);
        __syncthreads();

        if (tid == 0) {
            int total = 0;
            for (int w = 0; w < 8; ++w) {
                warp_off[w] = total;
                total += warp_cnt[w];
            }
            batch_total = total;
        }
        __syncthreads();

        if (batch_total > 0) {
            if (fill_count + batch_total > 256) {
                sort_top512(sv, si, tid);
                sv[256 + tid] = -INFINITY;
                si[256 + tid] = -1;
                if (tid == 0) fill_count = 0;
                __syncthreads();
            }
            if (pass) {
                const int dst = 256 + fill_count + warp_off[wid] + lane_off;
                sv[dst] = v;
                si[dst] = id;
            }
            __syncthreads();
            if (tid == 0) fill_count += batch_total;
            __syncthreads();
        }
    }

    if (fill_count > 0) {
        sort_top512(sv, si, tid);
    }
    if (tid < k) {
        const int64_t row_out = static_cast<int64_t>(row) * gridDim.x * k;
        out_v[row_out + static_cast<int64_t>(blockIdx.x) * k + tid] = sv[tid];
        out_i[row_out + static_cast<int64_t>(blockIdx.x) * k + tid] = si[tid];
    }
}

void topk_batch_f32(const float* x, int rows, int n, int k, float* out_values, int32_t* out_indices,
                    cudaStream_t stream, void* scratch,
                    const uint8_t* presence_mask, float presence_penalty,
                    const int32_t* extra_seen_ids, int extra_seen_count,
                    const int32_t* row_map,
                    const int32_t* repeat_ids, int repeat_hist_len,
                    int repeat_window_size, float repeat_penalty) {
    if (rows <= 0 || n <= 0 || k <= 0 || k > kTopKMax) {
        throw std::invalid_argument("Invalid topk_batch_f32 dimensions");
    }
    if (extra_seen_ids != nullptr &&
        ((extra_seen_count > 8) || (extra_seen_count < 0 && rows - 1 > 8))) {
        throw std::invalid_argument("topk_batch_f32 extra_seen_count exceeds 8");
    }
    if (repeat_penalty != 1.0f && repeat_window_size > kTopKMaxRepeatWindow) {
        throw std::invalid_argument("topk_batch_f32 repeat_window_size exceeds kTopKMaxRepeatWindow");
    }
    const bool has_extra = extra_seen_ids != nullptr && (extra_seen_count > 0 || (extra_seen_count < 0 && rows > 1));
    const bool has_presence = presence_penalty != 0.0f && (presence_mask != nullptr || has_extra);
    const bool has_repeat = repeat_penalty > 1.0f && repeat_window_size > 0 && (repeat_hist_len > 0 || has_extra);
    const bool has_penalty = has_presence || has_repeat;
    auto launch_stage1 = [&](const dim3& g, float* dst_v, int32_t* dst_i) {
        if (row_map) {
            if (has_penalty)
                k_topk_f32<true, true><<<g, 256, 0, stream>>>(
                    x, row_map, n, k, dst_v, dst_i, presence_mask, presence_penalty,
                    extra_seen_ids, extra_seen_count, true,
                    repeat_ids, repeat_hist_len, repeat_window_size, repeat_penalty);
            else
                k_topk_f32<true, false><<<g, 256, 0, stream>>>(
                    x, row_map, n, k, dst_v, dst_i, nullptr, 0.0f, nullptr, -1, true);
        } else {
            if (has_penalty)
                k_topk_f32<false, true><<<g, 256, 0, stream>>>(
                    x, nullptr, n, k, dst_v, dst_i, presence_mask, presence_penalty,
                    extra_seen_ids, extra_seen_count, false,
                    repeat_ids, repeat_hist_len, repeat_window_size, repeat_penalty);
            else
                k_topk_f32<false, false><<<g, 256, 0, stream>>>(
                    x, nullptr, n, k, dst_v, dst_i, nullptr, 0.0f, nullptr, -1, false);
        }
    };
    if (scratch && n > 4096) {
        auto* part_v = static_cast<float*>(scratch);
        auto* part_i = reinterpret_cast<int32_t*>(part_v + static_cast<size_t>(rows) * kTopKParts * k);
        const dim3 g1(static_cast<unsigned>(kTopKParts), static_cast<unsigned>(rows));
        const dim3 g2(1u, static_cast<unsigned>(rows));
        launch_stage1(g1, part_v, part_i);
        k_topk_f32<true, false><<<g2, 256, 0, stream>>>(
            part_v, part_i, kTopKParts * k, k, out_values, out_indices, nullptr, 0.0f, nullptr);
    } else {
        const dim3 g(1u, static_cast<unsigned>(rows));
        launch_stage1(g, out_values, out_indices);
    }
}

void topk_f32(const float* x, int n, int k, float* out_values, int32_t* out_indices,
              cudaStream_t stream, void* scratch) {
    topk_batch_f32(x, 1, n, k, out_values, out_indices, stream, scratch);
}

__global__ void k_map_token_id_i32(int32_t* dev_token, const int32_t* __restrict__ row_map,
                                   int map_len, int32_t* out_slot) {
    int32_t tok = *dev_token;
    if (row_map) {
        tok = (tok >= 0 && tok < map_len) ? row_map[tok] : -1;
        *dev_token = tok;
    }
    if (out_slot) *out_slot = tok;
}

void map_token_id_i32(int32_t* dev_token, const int32_t* row_map, int map_len,
                      int32_t* out_slot, cudaStream_t stream) {
    if (!dev_token) throw std::invalid_argument("map_token_id_i32 requires dev_token");
    k_map_token_id_i32<<<1, 1, 0, stream>>>(dev_token, row_map, map_len, out_slot);
}

__device__ __forceinline__ double splitmix64_unit(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= (x >> 31);
    return static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ void sample_from_topk_device_impl(
    const float* __restrict__ in_vals, const int32_t* __restrict__ in_ids,
    int k, float temperature, float top_p, float min_p, uint64_t seed,
    float* __restrict__ out_probs, int32_t* __restrict__ out_token,
    int32_t* __restrict__ out_next_arg, float* __restrict__ out_conf) {
    // k <= kTopKMax (256), typically 20..64. Match Sampler::distribution_topk
    // exact FP64 softmax, nucleus top_p, and min_p truncation on device.
    double w[kTopKMax];
    int32_t ids[kTopKMax];
    int valid = 0;
    for (int i = 0; i < k; ++i) {
        if (out_probs) out_probs[i] = 0.0f;
        const int32_t id = in_ids[i];
        const float sc = in_vals[i];
        if (id >= 0 && !isnan(sc) && sc != -INFINITY) {
            w[valid] = static_cast<double>(sc);
            ids[valid] = id;
            ++valid;
        }
    }
    if (valid == 0) {
        if (out_token) *out_token = -1;
        if (out_next_arg) *out_next_arg = -1;
        if (out_conf) *out_conf = 0.0f;
        return;
    }
    if (valid == 1 || temperature <= 0.0f) {
        if (out_probs) out_probs[0] = 1.0f;
        if (out_token) *out_token = ids[0];
        if (out_next_arg) *out_next_arg = ids[0];
        if (out_conf) *out_conf = 1.0f;
        return;
    }
    const double best = w[0];
    const double inv_t = 1.0 / static_cast<double>(temperature);
    double mass = 0.0;
    for (int i = 0; i < valid; ++i) {
        w[i] = (w[i] == best) ? 1.0 : exp((w[i] - best) * inv_t);
        mass += w[i];
    }
    const double cutoff = mass * static_cast<double>(top_p);
    int kept = 0;
    double retained = 0.0;
    do {
        retained += w[kept++];
    } while (kept < valid && retained < cutoff && w[kept] >= static_cast<double>(min_p));

    const double inv_retained = retained > 0.0 ? (1.0 / retained) : 0.0;
    if (out_probs) {
        int vi = 0;
        for (int i = 0; i < k && vi < kept; ++i) {
            const int32_t id = in_ids[i];
            const float sc = in_vals[i];
            if (id >= 0 && !isnan(sc) && sc != -INFINITY) {
                out_probs[i] = static_cast<float>(w[vi] * inv_retained);
                ++vi;
            }
        }
    }
    double u = splitmix64_unit(seed) * retained;
    int chosen = kept - 1;
    for (int i = 0; i < kept; ++i) {
        u -= w[i];
        if (u < 0.0) {
            chosen = i;
            break;
        }
    }
    const int32_t picked = ids[chosen];
    if (out_token) *out_token = picked;
    if (out_next_arg) *out_next_arg = picked;
    if (out_conf) *out_conf = static_cast<float>(w[0] * inv_retained);
}

__global__ void k_sample_from_topk_f32(const float* __restrict__ in_vals,
                                       const int32_t* __restrict__ in_ids,
                                       int k, float temperature, float top_p, float min_p,
                                       uint64_t seed, float* __restrict__ out_probs,
                                       int32_t* __restrict__ out_token,
                                       int32_t* __restrict__ out_next_arg,
                                       float* __restrict__ out_conf) {
    sample_from_topk_device_impl(in_vals, in_ids, k, temperature, top_p, min_p, seed,
                                 out_probs, out_token, out_next_arg, out_conf);
}

void sample_from_topk_f32(const float* in_vals, const int32_t* in_ids, int k,
                          float temperature, float top_p, float min_p, uint64_t seed,
                          float* out_probs, int32_t* out_token, int32_t* out_next_arg,
                          float* out_conf, cudaStream_t stream) {
    if (!in_vals || !in_ids || k <= 0 || k > kTopKMax)
        throw std::invalid_argument("Invalid sample_from_topk_f32 arguments");
    k_sample_from_topk_f32<<<1, 1, 0, stream>>>(
        in_vals, in_ids, k, temperature, top_p, min_p, seed, out_probs, out_token, out_next_arg, out_conf);
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
__global__ void k_mtp_chain_while_init(cudaGraphConditionalHandle handle, MtpChainControl* ctrl,
                                       int32_t* dev_args, const float* __restrict__ mtp_seed_src,
                                       float* __restrict__ draft_seed_dst, int seed_cols) {
    if (mtp_seed_src && draft_seed_dst) {
        for (int i = threadIdx.x; i < seed_cols; i += blockDim.x) {
            draft_seed_dst[i] = mtp_seed_src[i];
        }
    }
    if (threadIdx.x == 0) {
        dev_args[0] = ctrl->anchor;
        dev_args[1] = ctrl->start_pos;
        dev_args[2] = ctrl->start_pos + 1;
        ctrl->step = 0;
        ctrl->executed = 0;
        cudaGraphSetConditional(handle, ctrl->limit > 0 ? 1u : 0u);
    }
}

__global__ void k_mtp_chain_while_advance_greedy(
    cudaGraphConditionalHandle handle, MtpChainControl* ctrl, int32_t* dev_args,
    const float* __restrict__ draft_prob, const float* __restrict__ draft_hidden,
    float* __restrict__ draft_seed, int seed_cols,
    int32_t* __restrict__ chain_tokens, float* __restrict__ chain_confs) {
    __shared__ int s_keep;
    if (threadIdx.x == 0) {
        const int i = ctrl->step;
        const int32_t tok = dev_args[0];
        const float conf = draft_prob ? draft_prob[0] : 1.0f;
        chain_tokens[i] = tok;
        if (chain_confs) chain_confs[i] = conf;
        const int next_step = i + 1;
        ctrl->step = next_step;
        ctrl->executed = next_step;
        dev_args[1] = ctrl->start_pos + next_step;
        dev_args[2] = ctrl->start_pos + next_step + 1;
        const bool keep = (next_step < ctrl->limit) &&
                          (tok >= 0) &&
                          !(ctrl->spec_p_min > 0.0f && conf < ctrl->spec_p_min);
        s_keep = keep ? 1 : 0;
        cudaGraphSetConditional(handle, keep ? 1u : 0u);
    }
    __syncthreads();
    if (s_keep && draft_hidden && draft_seed) {
        for (int idx = threadIdx.x; idx < seed_cols; idx += blockDim.x) {
            draft_seed[idx] = draft_hidden[idx];
        }
    }
}

__global__ void k_mtp_chain_while_sample_and_advance_stoch(
    cudaGraphConditionalHandle handle, MtpChainControl* ctrl, int32_t* dev_args,
    const float* __restrict__ step_vals, const int32_t* __restrict__ step_ids, int k,
    const float* __restrict__ draft_hidden, float* __restrict__ draft_seed, int seed_cols,
    float* __restrict__ chain_probs, float* __restrict__ chain_vals, int32_t* __restrict__ chain_ids,
    int32_t* __restrict__ chain_tokens, float* __restrict__ chain_confs) {
    __shared__ int s_keep;
    __shared__ int s_step;
    if (threadIdx.x == 0) {
        const int i = ctrl->step;
        s_step = i;
        const size_t off = static_cast<size_t>(i) * static_cast<size_t>(k);
        float conf = 0.0f;
        int32_t picked = -1;
        sample_from_topk_device_impl(step_vals, step_ids, k,
                                     ctrl->eff_temp, ctrl->top_p, ctrl->min_p,
                                     ctrl->seeds[i],
                                     chain_probs + off, &picked, dev_args, &conf);
        chain_tokens[i] = picked;
        if (chain_confs) chain_confs[i] = conf;
        const int next_step = i + 1;
        ctrl->step = next_step;
        ctrl->executed = next_step;
        dev_args[1] = ctrl->start_pos + next_step;
        dev_args[2] = ctrl->start_pos + next_step + 1;
        const bool keep = (next_step < ctrl->limit) &&
                          (picked >= 0) &&
                          !(ctrl->spec_p_min > 0.0f && conf < ctrl->spec_p_min);
        s_keep = keep ? 1 : 0;
        cudaGraphSetConditional(handle, keep ? 1u : 0u);
    }
    __syncthreads();
    const size_t off = static_cast<size_t>(s_step) * static_cast<size_t>(k);
    for (int j = threadIdx.x; j < k; j += blockDim.x) {
        chain_vals[off + static_cast<size_t>(j)] = step_vals[j];
        chain_ids[off + static_cast<size_t>(j)] = step_ids[j];
    }
    if (s_keep && draft_hidden && draft_seed) {
        for (int idx = threadIdx.x; idx < seed_cols; idx += blockDim.x) {
            draft_seed[idx] = draft_hidden[idx];
        }
    }
}

void mtp_chain_while_init(cudaGraphConditionalHandle handle, MtpChainControl* ctrl,
                          int32_t* dev_args, const float* mtp_seed_src, float* draft_seed_dst,
                          int seed_cols, cudaStream_t stream) {
    k_mtp_chain_while_init<<<1, 256, 0, stream>>>(handle, ctrl, dev_args, mtp_seed_src, draft_seed_dst, seed_cols);
}

void mtp_chain_while_advance_greedy(cudaGraphConditionalHandle handle, MtpChainControl* ctrl,
                                    int32_t* dev_args, const float* draft_prob,
                                    const float* draft_hidden, float* draft_seed, int seed_cols,
                                    int32_t* chain_tokens, float* chain_confs, cudaStream_t stream) {
    k_mtp_chain_while_advance_greedy<<<1, 256, 0, stream>>>(
        handle, ctrl, dev_args, draft_prob, draft_hidden, draft_seed, seed_cols, chain_tokens, chain_confs);
}

void mtp_chain_while_sample_and_advance_stoch(
    cudaGraphConditionalHandle handle, MtpChainControl* ctrl, int32_t* dev_args,
    const float* step_vals, const int32_t* step_ids, int k,
    const float* draft_hidden, float* draft_seed, int seed_cols,
    float* chain_probs, float* chain_vals, int32_t* chain_ids,
    int32_t* chain_tokens, float* chain_confs, cudaStream_t stream) {
    if (!step_vals || !step_ids || k <= 0 || k > kTopKMax)
        throw std::invalid_argument("Invalid mtp_chain_while_sample_and_advance_stoch arguments");
    k_mtp_chain_while_sample_and_advance_stoch<<<1, 256, 0, stream>>>(
        handle, ctrl, dev_args, step_vals, step_ids, k,
        draft_hidden, draft_seed, seed_cols,
        chain_probs, chain_vals, chain_ids, chain_tokens, chain_confs);
}
#endif

void add_rmsnorm_f32(const float* a, const float* b, const float* norm_w,
                     float* res_out, float* norm_out, int rows, int cols, float eps, cudaStream_t stream) {
    int threads = std::min(1024, std::max(32, ((cols + 31) / 32) * 32));
    k_add_rmsnorm_f32<<<rows, threads, 0, stream>>>(a, b, norm_w, res_out, norm_out, cols, eps);
}

namespace {

template<bool Bias>
void launch_qk_norm_rope_kv_append(
    float* q, float* k, const float* v, const float* q_norm_w, const float* k_norm_w,
    const float* q_bias, const float* k_bias, const float* v_bias, bool write_k,
    void* k_cache, void* v_cache, int M, int num_q_heads, int num_kv_heads, int head_dim, int rot_dim,
    int start_pos, const int* start_dev, float theta, float eps, bool neox, cudaStream_t stream,
    int q_row_stride, int k_row_stride, int v_row_stride, const float* rotary_factors, DType kv_dtype,
    CudaKvView cache, bool v_norm, CudaMultimodalRope mrope = {}, const CudaPagedDecodeRow* decode_rows = nullptr) {
    const int threads = std::min(256, std::max(32, ((head_dim + 31) / 32) * 32));
    const size_t smem = (32 + static_cast<size_t>(head_dim)) * sizeof(float);
    const dim3 grid(num_q_heads + num_kv_heads, M);
    const int qs = q_row_stride > 0 ? q_row_stride : num_q_heads * head_dim;
    const int ks = k_row_stride > 0 ? k_row_stride : num_kv_heads * head_dim;
    const int vs = v_row_stride > 0 ? v_row_stride : ks;
    auto launch = [&]<typename Cache>() {
        auto run = [&]<bool ValueNorm, bool Batched>() {
            k_qk_norm_rope_kv_append<Cache, ValueNorm, Bias, Batched><<<grid, threads, smem, stream>>>(
                q, k, v, q_norm_w, k_norm_w, rotary_factors, q_bias, k_bias, v_bias, write_k,
                static_cast<Cache*>(k_cache), static_cast<Cache*>(v_cache), num_q_heads, num_kv_heads, head_dim,
                rot_dim, start_dev, start_pos, theta, eps, neox, qs, ks, vs, cache, mrope, decode_rows);
        };
        if (decode_rows) {
            if (v_norm) run.template operator()<true, true>();
            else run.template operator()<false, true>();
        } else {
            if (v_norm) run.template operator()<true, false>();
            else run.template operator()<false, false>();
        }
    };
    if (kv_dtype == DType::K8V4) launch.template operator()<uint8_t>();
    else if (kv_dtype == DType::Q8_0) launch.template operator()<int8_t>();
    else if (kv_dtype == DType::F16) launch.template operator()<half>();
    else if (kv_dtype == DType::K4V4) launch.template operator()<KvQ4>();
    else if (kv_dtype == DType::NVFP4) launch.template operator()<KvNvfp4>();
    else if (kv_dtype == DType::TQ3) launch.template operator()<KvTq3>();
    else if (kv_dtype == DType::BF16) launch.template operator()<__nv_bfloat16>();
    else if (kv_dtype == DType::F8_E4M3) launch.template operator()<__nv_fp8_e4m3>();
    else launch.template operator()<float>();
}

}  // namespace

void fused_qk_norm_rope_kv_append_f32(
    float* q, float* k, const float* v,
    const float* q_norm_w, const float* k_norm_w,
    void* k_cache, void* v_cache,
    int num_q_heads, int num_kv_heads, int head_dim, int rot_dim,
    const int* pos_dev, int pos_host, int /*max_seq*/,
    float theta, float eps, bool neox, cudaStream_t stream, const float* rotary_factors, DType kv_dtype, CudaKvView cache, bool v_norm)
{
    launch_qk_norm_rope_kv_append<false>(q, k, v, q_norm_w, k_norm_w, nullptr, nullptr, nullptr, true,
        k_cache, v_cache, 1, num_q_heads, num_kv_heads, head_dim, rot_dim, pos_host, pos_dev, theta, eps, neox,
        stream, 0, 0, 0, rotary_factors, kv_dtype, cache, v_norm);
}

void batched_qk_norm_rope_kv_append_f32(
    float* q, float* k, const float* v,
    const float* q_norm_w, const float* k_norm_w,
    void* k_cache, void* v_cache,
    int M, int num_q_heads, int num_kv_heads, int head_dim, int rot_dim,
    int start_pos, int /*max_seq*/, float theta, float eps, bool neox, cudaStream_t stream,
    int q_row_stride, int k_row_stride, int v_row_stride, const float* rotary_factors, DType kv_dtype,
    CudaKvView cache, bool v_norm, const int* start_dev, CudaMultimodalRope mrope, const CudaPagedDecodeRow* decode_rows)
{
    launch_qk_norm_rope_kv_append<false>(q, k, v, q_norm_w, k_norm_w, nullptr, nullptr, nullptr, true,
        k_cache, v_cache, M, num_q_heads, num_kv_heads, head_dim, rot_dim, start_pos, start_dev, theta, eps, neox,
        stream, q_row_stride, k_row_stride, v_row_stride, rotary_factors, kv_dtype, cache, v_norm, mrope, decode_rows);
}

void fused_bias_qk_norm_rope_kv_append_f32(
    float* q, float* k, const float* v, const float* q_norm_w, const float* k_norm_w,
    const float* q_bias, const float* k_bias, const float* v_bias, bool write_k,
    void* k_cache, void* v_cache, int M, int num_q_heads, int num_kv_heads, int head_dim, int rot_dim,
    int start_pos, const int* start_dev, float theta, float eps, bool neox, cudaStream_t stream,
    int q_row_stride, int k_row_stride, int v_row_stride, const float* rotary_factors, DType kv_dtype,
    CudaKvView cache, bool v_norm, CudaMultimodalRope mrope, const CudaPagedDecodeRow* decode_rows) {
    launch_qk_norm_rope_kv_append<true>(q, k, v, q_norm_w, k_norm_w, q_bias, k_bias, v_bias, write_k,
        k_cache, v_cache, M, num_q_heads, num_kv_heads, head_dim, rot_dim, start_pos, start_dev, theta, eps, neox,
        stream, q_row_stride, k_row_stride, v_row_stride, rotary_factors, kv_dtype, cache, v_norm, mrope, decode_rows);
}

void split_q_gate_f32(const float* q_full, float* q_out, float* gate_out,
                      int M, int num_q_heads, int head_dim, cudaStream_t stream, int src_row_stride) {
    int total = M * num_q_heads * head_dim;
    int srs = (src_row_stride > 0) ? src_row_stride : (2 * num_q_heads * head_dim);
    k_split_q_gate_f32<<<(total + 255) / 256, 256, 0, stream>>>(q_full, q_out, gate_out, M, num_q_heads, head_dim, srs);
}

__global__ void k_apply_row_sigmoid_gate(float* values, const float* gate, int n, int cols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) values[i] /= 1.f + expf(-gate[i / cols]);
}

void apply_row_sigmoid_gate_f32(float* values, const float* gate, int rows, int cols, cudaStream_t stream) {
    const int n = rows * cols;
    k_apply_row_sigmoid_gate<<<(n + 255) / 256, 256, 0, stream>>>(values, gate, n, cols);
}

void apply_sigmoid_gate_f32(float* attn_out, const float* gate, int n, cudaStream_t stream) {
    k_apply_sigmoid_gate_f32<<<(n + 255) / 256, 256, 0, stream>>>(attn_out, gate, n);
}

__global__ void k_scale_query_irope_f32(float* q, int rows, int q_dim, int q_stride,
                                        int start_pos, const int* pos_dev, float attn_scale, float floor_scale) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (col >= q_dim || row >= rows) return;
    const int pos = pos_dev ? pos_dev[row] : (start_pos + row);
    const float s = log1pf(floorf((static_cast<float>(pos) + 1.0f) / floor_scale)) * attn_scale + 1.0f;
    q[static_cast<int64_t>(row) * q_stride + col] *= s;
}

void scale_query_irope_f32(float* q, int rows, int q_dim, int q_stride, int start_pos, const int* pos_dev,
                           float attn_scale, float floor_scale, cudaStream_t stream) {
    if (rows <= 0 || q_dim <= 0 || attn_scale == 0.0f || floor_scale <= 0.0f) return;
    const int stride = q_stride > 0 ? q_stride : q_dim;
    const dim3 grid((q_dim + 255) / 256, rows);
    k_scale_query_irope_f32<<<grid, 256, 0, stream>>>(q, rows, q_dim, stride, start_pos, pos_dev, attn_scale, floor_scale);
}

}  // namespace fusionrt::cuda_ops
