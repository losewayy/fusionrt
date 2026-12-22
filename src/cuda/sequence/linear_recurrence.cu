#include "../cuda_common.cuh"
#include "fusionrt/cuda/sequence_kernels.h"
#include "fusionrt/cuda_ext_kernels.h"
#include "../../core/gdn_shape.h"
#include "../epilogue/q8_1_store.cuh"
#include "gdn_output.h"

#include <algorithm>
#include <cuda_bf16.h>

namespace fusionrt::cuda_ops {

namespace {

__device__ __forceinline__ float softplus_f(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// BF16 state storage: the recurrence keeps FP32 accumulators; only the stored
// element is rounded once (RNE) on writeback. Compile-time constant so the
// FP32 fast path keeps its exact instruction sequence.
__device__ __forceinline__ float gdn_state_load(const float* state, int64_t idx, bool bf16) {
    if (bf16) return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(state)[idx]);
    return state[idx];
}

__device__ __forceinline__ void gdn_state_store(float* state, int64_t idx, float value, bool bf16) {
    if (bf16) reinterpret_cast<__nv_bfloat16*>(state)[idx] = __float2bfloat16_rn(value);
    else state[idx] = value;
}

__device__ __forceinline__ float gdn_out_gate_f(float z, bool sigmoid_gate) {
    return sigmoid_gate ? (1.0f / (1.0f + expf(-z))) : silu_f(z);
}

// 1 CTA per k-head group (so conv_state for shared q/k channels is updated ONCE).
// blockDim.x = dv (must be <= 256, multiple of 32 or >= dv).
template <int MAX_DK, bool BF16 = false>
__global__ void k_fused_gated_deltanet_step(
    const float* __restrict__ qkv_proj,
    const float* __restrict__ z,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_bias,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ norm_w,
    float* __restrict__ conv_state,
    float* __restrict__ ssm_state,
    float* __restrict__ out,
    int num_k_heads, int num_v_heads, int dk, int dv,
    float eps, float q_scale, bool tiled_value_heads, bool sigmoid_gate)
{
    extern __shared__ float smem[];
    float* red_buf = smem;               // [32]
    float* q_sh = red_buf + 32;          // [dk]
    float* k_sh = q_sh + dk;             // [dk]
    float* v_sh = k_sh + dk;             // [dv]

    int kh = blockIdx.x;
    if (kh >= num_k_heads) return;
    int tid = threadIdx.x;
    int ratio = num_v_heads / num_k_heads;
    int q_dim = num_k_heads * dk;

    auto apply_conv_silu = [&](int ch) -> float {
        float* cs = conv_state + ch * 3;
        const float* cw = conv_w + ch * 4;
        float c0 = cs[0], c1 = cs[1], c2 = cs[2];
        float cur = qkv_proj[ch];
        float acc = c0 * cw[0] + c1 * cw[1] + c2 * cw[2] + cur * cw[3];
        if (conv_bias) acc += conv_bias[ch];
        cs[0] = c1;
        cs[1] = c2;
        cs[2] = cur;
        return silu_f(acc);
    };

    // 1. Causal Conv1d + SiLU on q[kh] and k[kh]
    float q_sq = 0.0f;
    float k_sq = 0.0f;
    for (int i = tid; i < dk; i += blockDim.x) {
        float qv = apply_conv_silu(kh * dk + i);
        float kv = apply_conv_silu(q_dim + kh * dk + i);
        q_sh[i] = qv;
        k_sh[i] = kv;
        q_sq += qv * qv;
        k_sq += kv * kv;
    }

    // 2. L2 normalize q and k per head
    float q_inv = rsqrtf(block_reduce_sum(q_sq, red_buf) + 1e-6f);
    __syncthreads(); // All warps must read the Q sum before K reuses red_buf.
    float k_inv = rsqrtf(block_reduce_sum(k_sq, red_buf) + 1e-6f);
    for (int i = tid; i < dk; i += blockDim.x) {
        q_sh[i] = q_sh[i] * q_inv * q_scale;
        k_sh[i] = k_sh[i] * k_inv;
    }
    __syncthreads();

    // 3. Process each associated v-head in registers
    int v_offset = 2 * q_dim;
    for (int r = 0; r < ratio; ++r) {
        int vh = tiled_value_heads ? r * num_k_heads + kh : kh * ratio + r;
        if (tid < dv) {
            v_sh[tid] = apply_conv_silu(v_offset + vh * dv + tid);
        }
        __syncthreads();

        float g = expf(-expf(A_log[vh]) * softplus_f(a[vh] + dt_bias[vh]));
        float beta = 1.0f / (1.0f + expf(-b[vh]));

        float y_j = 0.0f;
        if (tid < dv) {
            const int64_t s_base = static_cast<int64_t>(vh) * dk * dv;
            float s_reg[MAX_DK];
            float kv_mem = 0.0f;
            for (int i = 0; i < dk; ++i) {
                float s_val = gdn_state_load(ssm_state, s_base + i * dv + tid, BF16) * g;
                s_reg[i] = s_val;
                kv_mem += s_val * k_sh[i];
            }
            float delta = (v_sh[tid] - kv_mem) * beta;
            for (int i = 0; i < dk; ++i) {
                float s_new = s_reg[i] + k_sh[i] * delta;
                gdn_state_store(ssm_state, s_base + i * dv + tid, s_new, BF16);
                y_j += s_new * q_sh[i];
            }
        }

        // 4. Output Gated RMSNorm: rmsnorm(y) * silu(z)
        float y_sq = (tid < dv) ? (y_j * y_j) : 0.0f;
        float y_inv = rsqrtf(block_reduce_sum(y_sq, red_buf) / static_cast<float>(dv) + eps);
        if (tid < dv) {
            float z_val = z[vh * dv + tid];
            out[vh * dv + tid] = (y_j * y_inv * norm_w[tid]) * gdn_out_gate_f(z_val, sigmoid_gate);
        }
        __syncthreads();
    }
}

// Unfused GatedDeltaNet kernels (for ablation & differential test)
__device__ __forceinline__ float gdn_conv_silu(const float* qkv_proj, const float* conv_w,
                                                  const float* conv_bias, float* conv_state, int ch) {
    float* cs = conv_state + ch * 3;
    const float* cw = conv_w + ch * 4;
    float c0 = cs[0], c1 = cs[1], c2 = cs[2];
    float cur = qkv_proj[ch];
    float acc = c0 * cw[0] + c1 * cw[1] + c2 * cw[2] + cur * cw[3];
    if (conv_bias) acc += conv_bias[ch];
    cs[0] = c1;
    cs[1] = c2;
    cs[2] = cur;
    return silu_f(acc);
}

__global__ void k_unfused_gdn_conv_silu(const float* __restrict__ qkv_proj,
                                        const float* __restrict__ conv_w,
                                        const float* __restrict__ conv_bias,
                                        float* __restrict__ conv_state,
                                        float* __restrict__ qkv_out,
                                        int conv_dim) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch < conv_dim) qkv_out[ch] = gdn_conv_silu(qkv_proj, conv_w, conv_bias, conv_state, ch);
}

constexpr int kGdnDvSplits = 4;
constexpr int kGdnDkWarps = 4;

__global__ void k_gdn_decode_conv_qk(const float* qkv_proj, const float* a, const float* b,
                                    const float* conv_w, const float* conv_bias, const float* A_log,
                                    const float* dt_bias, float* conv_state, float* qkv,
                                    float* alpha, float* beta, int nk, int dk, int dv, float q_scale) {
    __shared__ float reduce[32];
    int head = blockIdx.x;
    bool is_qk = head < 2 * nk;
    int width = is_qk ? dk : dv;
    int offset = is_qk ? head * dk : 2 * nk * dk + (head - 2 * nk) * dv;
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < width; i += blockDim.x) {
        float v = gdn_conv_silu(qkv_proj, conv_w, conv_bias, conv_state, offset + i);
        qkv[offset + i] = v;
        sum += v * v;
    }
    if (is_qk) {
        float inv = rsqrtf(block_reduce_sum(sum, reduce) + 1e-6f);
        float scale = head < nk ? q_scale : 1.0f;
        for (int i = tid; i < width; i += blockDim.x) qkv[offset + i] *= inv * scale;
    } else if (tid == 0) {
        int vh = head - 2 * nk;
        alpha[vh] = expf(-expf(A_log[vh]) * softplus_f(a[vh] + dt_bias[vh]));
        beta[vh] = 1.0f / (1.0f + expf(-b[vh]));
    }
}

template <int DK, bool BF16 = false>
__global__ void k_gdn_decode_ssm(const float* __restrict__ qkv, const float* __restrict__ alpha,
                                 const float* __restrict__ beta, float* __restrict__ state,
                                 float* __restrict__ y, int nk, int nv, int dv, bool tiled_value_heads) {
    __shared__ float partial[kGdnDkWarps][32];
    int vh = blockIdx.x / kGdnDvSplits;
    int kh = tiled_value_heads ? vh % nk : vh / (nv / nk);
    int slice = blockIdx.x % kGdnDvSplits;
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    constexpr int chunk = DK / kGdnDkWarps;
    const float* q = qkv + kh * DK + warp * chunk;
    const float* k = q + nk * DK;
    const float* v = qkv + 2 * nk * DK + vh * dv;
    const int64_t s_base = (static_cast<int64_t>(vh) * DK + warp * chunk) * dv;
    float decay = alpha[vh];
    float rate = beta[vh];
    int columns = (dv + kGdnDvSplits - 1) / kGdnDvSplits;

    for (int col = lane; col - lane < columns; col += 32) {
        int j = slice * columns + col;
        bool active = col < columns && j < dv;
        float saved[chunk];
        float kv = 0.0f;
        if (active) {
            #pragma unroll
            for (int i = 0; i < chunk; ++i) {
                float sd = gdn_state_load(state, s_base + i * dv + j, BF16) * decay;
                saved[i] = sd;
                kv += sd * k[i];
            }
        }
        partial[warp][lane] = kv;
        __syncthreads();
        float kv_total = partial[0][lane] + partial[1][lane] + partial[2][lane] + partial[3][lane];
        __syncthreads();

        float out = 0.0f;
        if (active) {
            float delta = (v[j] - kv_total) * rate;
            #pragma unroll
            for (int i = 0; i < chunk; ++i) {
                float next = saved[i] + k[i] * delta;
                gdn_state_store(state, s_base + i * dv + j, next, BF16);
                out += next * q[i];
            }
        }
        partial[warp][lane] = out;
        __syncthreads();
        if (warp == 0 && active) {
            y[vh * dv + j] = partial[0][lane] + partial[1][lane] + partial[2][lane] + partial[3][lane];
        }
        __syncthreads();
    }
}

__global__ void k_unfused_gdn_l2norm(float* __restrict__ x, int num_heads, int dk, float scale) {
    __shared__ float smem[32];
    int h = blockIdx.x;
    if (h >= num_heads) return;
    float* xh = x + h * dk;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dk; i += blockDim.x) ss += xh[i] * xh[i];
    float inv = rsqrtf(block_reduce_sum(ss, smem) + 1e-6f) * scale;
    for (int i = threadIdx.x; i < dk; i += blockDim.x) xh[i] *= inv;
}

template <bool BF16 = false>
__global__ void k_unfused_gdn_state_step(const float* __restrict__ qkv,
                                         const float* __restrict__ a,
                                         const float* __restrict__ b,
                                         const float* __restrict__ A_log,
                                         const float* __restrict__ dt_bias,
                                         float* __restrict__ ssm_state,
                                         float* __restrict__ y_out,
                                         int num_k_heads, int num_v_heads, int dk, int dv, bool tiled_value_heads) {
    int vh = blockIdx.x;
    int j = threadIdx.x;
    if (vh >= num_v_heads || j >= dv) return;
    int kh = tiled_value_heads ? vh % num_k_heads : vh / (num_v_heads / num_k_heads);
    const float* qh = qkv + kh * dk;
    const float* kh_p = qkv + num_k_heads * dk + kh * dk;
    const float* vh_p = qkv + 2 * num_k_heads * dk + vh * dv;

    float g = expf(-expf(A_log[vh]) * softplus_f(a[vh] + dt_bias[vh]));
    float beta = 1.0f / (1.0f + expf(-b[vh]));
    const int64_t s_base = static_cast<int64_t>(vh) * dk * dv;

    float kv_mem = 0.0f;
    for (int i = 0; i < dk; ++i) {
        float sv = gdn_state_load(ssm_state, s_base + i * dv + j, BF16) * g;
        // BF16 keeps the decayed state in registers (recomputed below) so the
        // stored element is rounded exactly once, after the delta update.
        if constexpr (!BF16) ssm_state[s_base + i * dv + j] = sv;
        kv_mem += sv * kh_p[i];
    }
    float delta = (vh_p[j] - kv_mem) * beta;
    float y_j = 0.0f;
    for (int i = 0; i < dk; ++i) {
        float decayed = BF16 ? gdn_state_load(ssm_state, s_base + i * dv + j, BF16) * g
                             : ssm_state[s_base + i * dv + j];
        float s_new = decayed + kh_p[i] * delta;
        gdn_state_store(ssm_state, s_base + i * dv + j, s_new, BF16);
        y_j += s_new * qh[i];
    }
    y_out[vh * dv + j] = y_j;
}

template <typename Out>
__global__ void k_gdn_decode_gated_norm(const float* __restrict__ y, const float* __restrict__ z,
                                       const float* __restrict__ norm_w, Out* __restrict__ out,
                                       int num_v_heads, int dv, float eps, bool sigmoid_gate) {
    __shared__ float smem[32];
    int vh = blockIdx.x;
    if (vh >= num_v_heads) return;
    const auto offset = static_cast<int64_t>(vh) * dv;
    const float* yh = y + offset;
    const float* zh = z + offset;
    float ss = 0.0f;
    for (int j = threadIdx.x; j < dv; j += blockDim.x) ss += yh[j] * yh[j];
    float inv = rsqrtf(block_reduce_sum(ss, smem) / static_cast<float>(dv) + eps);
    for (int j = threadIdx.x; j < dv; j += blockDim.x) {
        const float v = (yh[j] * inv * norm_w[j]) * gdn_out_gate_f(zh[j], sigmoid_gate);
        if constexpr (std::is_same_v<Out, BlockQ8_1>) {
            // One warp owns a whole block; packed head widths are multiples of 32.
            store_q8_1(v, out + (offset + j) / 32);
        } else {
            out[offset + j] = v;
        }
    }
}

template <int MAX_DK>
__global__ void k_fused_gated_deltanet_prefill_r1(
    const float* __restrict__ qkv_proj, int qkv_stride,
    const float* __restrict__ z, int z_stride,
    const float* __restrict__ a, int a_stride,
    const float* __restrict__ b, int b_stride,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_bias,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ norm_w,
    float* __restrict__ conv_state,
    float* __restrict__ ssm_state,
    float* __restrict__ out,
    int M, int num_k_heads, int dk, float eps, float q_scale, bool sigmoid_gate)
{
    extern __shared__ float smem[];
    float* red_buf = smem;       // [32]
    float* q_sh = red_buf + 32;  // [dk]
    float* k_sh = q_sh + dk;     // [dk]

    int kh = blockIdx.x;
    if (kh >= num_k_heads) return;
    int tid = threadIdx.x;
    int q_dim = num_k_heads * dk;
    int dv = dk;
    int q_ch = kh * dk + tid;
    int k_ch = q_dim + q_ch;
    int v_ch = 2 * q_dim + q_ch;

    float qc0 = 0.0f, qc1 = 0.0f, qc2 = 0.0f;
    float kc0 = 0.0f, kc1 = 0.0f, kc2 = 0.0f;
    float vc0 = 0.0f, vc1 = 0.0f, vc2 = 0.0f;
    float qcw0 = 0.0f, qcw1 = 0.0f, qcw2 = 0.0f, qcw3 = 0.0f, qcb = 0.0f;
    float kcw0 = 0.0f, kcw1 = 0.0f, kcw2 = 0.0f, kcw3 = 0.0f, kcb = 0.0f;
    float vcw0 = 0.0f, vcw1 = 0.0f, vcw2 = 0.0f, vcw3 = 0.0f, vcb = 0.0f;
    float s_reg[MAX_DK];
    float* S_vh = ssm_state + static_cast<int64_t>(kh) * dk * dv;
    float a_exp = expf(A_log[kh]);
    float dt_b = dt_bias[kh];
    float nw = 1.0f;

    if (tid < dk) {
        qc0 = conv_state[q_ch * 3 + 0]; qc1 = conv_state[q_ch * 3 + 1]; qc2 = conv_state[q_ch * 3 + 2];
        kc0 = conv_state[k_ch * 3 + 0]; kc1 = conv_state[k_ch * 3 + 1]; kc2 = conv_state[k_ch * 3 + 2];
        vc0 = conv_state[v_ch * 3 + 0]; vc1 = conv_state[v_ch * 3 + 1]; vc2 = conv_state[v_ch * 3 + 2];
        qcw0 = conv_w[q_ch * 4 + 0]; qcw1 = conv_w[q_ch * 4 + 1]; qcw2 = conv_w[q_ch * 4 + 2]; qcw3 = conv_w[q_ch * 4 + 3];
        kcw0 = conv_w[k_ch * 4 + 0]; kcw1 = conv_w[k_ch * 4 + 1]; kcw2 = conv_w[k_ch * 4 + 2]; kcw3 = conv_w[k_ch * 4 + 3];
        vcw0 = conv_w[v_ch * 4 + 0]; vcw1 = conv_w[v_ch * 4 + 1]; vcw2 = conv_w[v_ch * 4 + 2]; vcw3 = conv_w[v_ch * 4 + 3];
        if (conv_bias) {
            qcb = conv_bias[q_ch]; kcb = conv_bias[k_ch]; vcb = conv_bias[v_ch];
        }
        nw = norm_w[tid];
        for (int i = 0; i < dk; ++i) {
            s_reg[i] = S_vh[i * dv + tid];
        }
    }

    for (int m = 0; m < M; ++m) {
        const float* qp_m = qkv_proj + static_cast<int64_t>(m) * qkv_stride;
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        float v_cur_act = 0.0f;
        if (tid < dk) {
            float q_cur = qp_m[q_ch];
            float k_cur = qp_m[k_ch];
            float v_cur = qp_m[v_ch];
            float qv = silu_f(qc0 * qcw0 + qc1 * qcw1 + qc2 * qcw2 + q_cur * qcw3 + qcb);
            float kv = silu_f(kc0 * kcw0 + kc1 * kcw1 + kc2 * kcw2 + k_cur * kcw3 + kcb);
            v_cur_act = silu_f(vc0 * vcw0 + vc1 * vcw1 + vc2 * vcw2 + v_cur * vcw3 + vcb);
            qc0 = qc1; qc1 = qc2; qc2 = q_cur;
            kc0 = kc1; kc1 = kc2; kc2 = k_cur;
            vc0 = vc1; vc1 = vc2; vc2 = v_cur;
            q_sh[tid] = qv;
            k_sh[tid] = kv;
            q_sq = qv * qv;
            k_sq = kv * kv;
        }
        float q_inv = rsqrtf(block_reduce_sum(q_sq, red_buf) + 1e-6f);
        float k_inv = rsqrtf(block_reduce_sum(k_sq, red_buf) + 1e-6f);
        if (tid < dk) {
            q_sh[tid] *= q_inv * q_scale;
            k_sh[tid] *= k_inv;
        }
        __syncthreads();

        float y_j = 0.0f;
        if (tid < dk) {
            float g = expf(-a_exp * softplus_f(a[static_cast<int64_t>(m) * a_stride + kh] + dt_b));
            float beta = 1.0f / (1.0f + expf(-b[static_cast<int64_t>(m) * b_stride + kh]));
            float kv_mem = 0.0f;
            for (int i = 0; i < dk; ++i) {
                s_reg[i] *= g;
                kv_mem += s_reg[i] * k_sh[i];
            }
            float delta = (v_cur_act - kv_mem) * beta;
            for (int i = 0; i < dk; ++i) {
                s_reg[i] += k_sh[i] * delta;
                y_j += s_reg[i] * q_sh[i];
            }
        }
        float y_sq = (tid < dk) ? (y_j * y_j) : 0.0f;
        float y_inv = rsqrtf(block_reduce_sum(y_sq, red_buf) / static_cast<float>(dv) + eps);
        if (tid < dk) {
            float z_val = z[static_cast<int64_t>(m) * z_stride + q_ch];
            out[static_cast<int64_t>(m) * q_dim + q_ch] = (y_j * y_inv * nw) * gdn_out_gate_f(z_val, sigmoid_gate);
        }
        __syncthreads();
    }

    if (tid < dk) {
        conv_state[q_ch * 3 + 0] = qc0; conv_state[q_ch * 3 + 1] = qc1; conv_state[q_ch * 3 + 2] = qc2;
        conv_state[k_ch * 3 + 0] = kc0; conv_state[k_ch * 3 + 1] = kc1; conv_state[k_ch * 3 + 2] = kc2;
        conv_state[v_ch * 3 + 0] = vc0; conv_state[v_ch * 3 + 1] = vc1; conv_state[v_ch * 3 + 2] = vc2;
        for (int i = 0; i < dk; ++i) {
            S_vh[i * dv + tid] = s_reg[i];
        }
    }
}

template <int MAX_DK, bool BF16 = false>
__global__ void k_fused_gated_deltanet_prefill_generic(
    const float* __restrict__ qkv_proj, int qkv_stride,
    const float* __restrict__ z, int z_stride,
    const float* __restrict__ a, int a_stride,
    const float* __restrict__ b, int b_stride,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_bias,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ norm_w,
    float* __restrict__ conv_state,
    float* __restrict__ ssm_state,
    float* __restrict__ out,
    int M, int num_k_heads, int num_v_heads, int dk, int dv,
    float eps, float q_scale, bool tiled_value_heads, bool sigmoid_gate)
{
    extern __shared__ float smem[];
    float* red_buf = smem;
    float* q_sh = red_buf + 32;
    float* k_sh = q_sh + dk;
    float* v_sh = k_sh + dk;

    int kh = blockIdx.x;
    if (kh >= num_k_heads) return;
    int tid = threadIdx.x;
    int ratio = num_v_heads / num_k_heads;
    int q_dim = num_k_heads * dk;
    int v_dim = num_v_heads * dv;

    for (int m = 0; m < M; ++m) {
        const float* qp_m = qkv_proj + static_cast<int64_t>(m) * qkv_stride;
        const float* zp_m = z + static_cast<int64_t>(m) * z_stride;
        const float* ap_m = a + static_cast<int64_t>(m) * a_stride;
        const float* bp_m = b + static_cast<int64_t>(m) * b_stride;
        float* out_m = out + static_cast<int64_t>(m) * v_dim;

        auto apply_conv_silu = [&](int ch) -> float {
            float* cs = conv_state + ch * 3;
            const float* cw = conv_w + ch * 4;
            float c0 = cs[0], c1 = cs[1], c2 = cs[2];
            float cur = qp_m[ch];
            float acc = c0 * cw[0] + c1 * cw[1] + c2 * cw[2] + cur * cw[3];
            if (conv_bias) acc += conv_bias[ch];
            cs[0] = c1; cs[1] = c2; cs[2] = cur;
            return silu_f(acc);
        };

        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (int i = tid; i < dk; i += blockDim.x) {
            float qv = apply_conv_silu(kh * dk + i);
            float kv = apply_conv_silu(q_dim + kh * dk + i);
            q_sh[i] = qv;
            k_sh[i] = kv;
            q_sq += qv * qv;
            k_sq += kv * kv;
        }
        float q_inv = rsqrtf(block_reduce_sum(q_sq, red_buf) + 1e-6f);
        float k_inv = rsqrtf(block_reduce_sum(k_sq, red_buf) + 1e-6f);
        for (int i = tid; i < dk; i += blockDim.x) {
            q_sh[i] *= q_inv * q_scale;
            k_sh[i] *= k_inv;
        }
        __syncthreads();

        int v_offset = 2 * q_dim;
        for (int r = 0; r < ratio; ++r) {
            int vh = tiled_value_heads ? r * num_k_heads + kh : kh * ratio + r;
            if (tid < dv) {
                v_sh[tid] = apply_conv_silu(v_offset + vh * dv + tid);
            }
            __syncthreads();

            float g = expf(-expf(A_log[vh]) * softplus_f(ap_m[vh] + dt_bias[vh]));
            float beta = 1.0f / (1.0f + expf(-bp_m[vh]));
            float y_j = 0.0f;
            if (tid < dv) {
                const int64_t s_base = static_cast<int64_t>(vh) * dk * dv;
                float s_reg[MAX_DK];
                float kv_mem = 0.0f;
                for (int i = 0; i < dk; ++i) {
                    float s_val = gdn_state_load(ssm_state, s_base + i * dv + tid, BF16) * g;
                    s_reg[i] = s_val;
                    kv_mem += s_val * k_sh[i];
                }
                float delta = (v_sh[tid] - kv_mem) * beta;
                for (int i = 0; i < dk; ++i) {
                    float s_new = s_reg[i] + k_sh[i] * delta;
                    gdn_state_store(ssm_state, s_base + i * dv + tid, s_new, BF16);
                    y_j += s_new * q_sh[i];
                }
            }
            float y_sq = (tid < dv) ? (y_j * y_j) : 0.0f;
            float y_inv = rsqrtf(block_reduce_sum(y_sq, red_buf) / static_cast<float>(dv) + eps);
            if (tid < dv) {
                out_m[vh * dv + tid] = (y_j * y_inv * norm_w[tid]) * gdn_out_gate_f(zp_m[vh * dv + tid], sigmoid_gate);
            }
            __syncthreads();
        }
    }
}

template <int DK, bool BF16 = false>
__global__ void k_fused_gated_deltanet_step_tile(
    const float* __restrict__ qkv_proj,
    const float* __restrict__ z,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_bias,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ norm_w,
    float* __restrict__ conv_state,
    float* __restrict__ ssm_state,
    float* __restrict__ out,
    int num_k_heads, int num_v_heads, int dv,
    float eps, float q_scale, bool tiled_value_heads, bool sigmoid_gate)
{
    extern __shared__ float smem[];
    float* red_buf = smem;               // [32]
    float* red_sh = red_buf + 32;        // [4 * 32]
    float* q_sh = red_sh + 128;          // [DK]
    float* k_sh = q_sh + DK;             // [DK]
    float* v_sh = k_sh + DK;             // [dv]
    float* y_sh = v_sh + dv;             // [dv]

    int kh = blockIdx.x;
    if (kh >= num_k_heads) return;
    int tid = threadIdx.x;  // 128 threads = 4 warps
    int wid = tid >> 5;
    int lane = tid & 31;
    int ratio = num_v_heads / num_k_heads;
    int q_dim = num_k_heads * DK;

    auto apply_conv_silu = [&](int ch) -> float {
        float* cs = conv_state + ch * 3;
        const float* cw = conv_w + ch * 4;
        float c0 = cs[0], c1 = cs[1], c2 = cs[2];
        float cur = qkv_proj[ch];
        float acc = c0 * cw[0] + c1 * cw[1] + c2 * cw[2] + cur * cw[3];
        if (conv_bias) acc += conv_bias[ch];
        cs[0] = c1; cs[1] = c2; cs[2] = cur;
        return silu_f(acc);
    };

    float q_sq = 0.0f, k_sq = 0.0f;
    for (int i = tid; i < DK; i += 128) {
        float qv = apply_conv_silu(kh * DK + i);
        float kv = apply_conv_silu(q_dim + kh * DK + i);
        q_sh[i] = qv;
        k_sh[i] = kv;
        q_sq += qv * qv;
        k_sq += kv * kv;
    }
    float q_inv = rsqrtf(block_reduce_sum(q_sq, red_buf) + 1e-6f);
    __syncthreads();
    float k_inv = rsqrtf(block_reduce_sum(k_sq, red_buf) + 1e-6f);
    for (int i = tid; i < DK; i += 128) {
        q_sh[i] *= q_inv * q_scale;
        k_sh[i] *= k_inv;
    }
    __syncthreads();

    int v_offset = 2 * q_dim;
    for (int r = 0; r < ratio; ++r) {
        int vh = tiled_value_heads ? r * num_k_heads + kh : kh * ratio + r;
        for (int i = tid; i < dv; i += 128) {
            v_sh[i] = apply_conv_silu(v_offset + vh * dv + i);
        }
        __syncthreads();

        float g = expf(-expf(A_log[vh]) * softplus_f(a[vh] + dt_bias[vh]));
        float beta = 1.0f / (1.0f + expf(-b[vh]));
        const int64_t s_base = static_cast<int64_t>(vh) * DK * dv;

        for (int jc = 0; jc < dv; jc += 32) {
            int j = jc + lane;
            constexpr int DK_CHUNK = DK / 4;
            float s_reg[DK_CHUNK];
            int i_base = wid * DK_CHUNK;
            float kv_part = 0.0f;
            #pragma unroll 8
            for (int ii = 0; ii < DK_CHUNK; ++ii) {
                int i = i_base + ii;
                float sv = gdn_state_load(ssm_state, s_base + i * dv + j, BF16) * g;
                s_reg[ii] = sv;
                kv_part += sv * k_sh[i];
            }
            red_sh[wid * 32 + lane] = kv_part;
            __syncthreads();
            float kv_mem = red_sh[lane] + red_sh[32 + lane] + red_sh[64 + lane] + red_sh[96 + lane];
            __syncthreads();
            float delta = (v_sh[j] - kv_mem) * beta;
            float y_part = 0.0f;
            #pragma unroll 8
            for (int ii = 0; ii < DK_CHUNK; ++ii) {
                int i = i_base + ii;
                float s_new = s_reg[ii] + k_sh[i] * delta;
                gdn_state_store(ssm_state, s_base + i * dv + j, s_new, BF16);
                y_part += s_new * q_sh[i];
            }
            red_sh[wid * 32 + lane] = y_part;
            __syncthreads();
            if (wid == 0) {
                y_sh[j] = red_sh[lane] + red_sh[32 + lane] + red_sh[64 + lane] + red_sh[96 + lane];
            }
            __syncthreads();
        }

        float y_sq = 0.0f;
        for (int j = tid; j < dv; j += 128) y_sq += y_sh[j] * y_sh[j];
        float y_inv = rsqrtf(block_reduce_sum(y_sq, red_buf) / static_cast<float>(dv) + eps);
        for (int j = tid; j < dv; j += 128) {
            out[vh * dv + j] = (y_sh[j] * y_inv * norm_w[j]) * gdn_out_gate_f(z[vh * dv + j], sigmoid_gate);
        }
        __syncthreads();
    }
}

// ReplaySSM verify forward: one CTA per k-head group, read-only S0. Phase A stages the
// W normalized q/k, convolved v and per-head decay/rate; phase B keeps each value column
// in registers across the W columns and emits the gated readout plus compact records.
// A known key width lets the compiler keep a full tile's state in registers.
template <int MAX_DK, int K_TILES, bool BF16 = false, bool Fixed128 = false>
__global__ void k_gdn_verify_record(
    const float* __restrict__ qkv_proj, int qkv_stride,
    const float* __restrict__ z, int z_stride,
    const float* __restrict__ a, int a_stride,
    const float* __restrict__ b, int b_stride,
    const float* __restrict__ conv_w, const float* __restrict__ conv_bias,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    const float* __restrict__ norm_w,
    const float* __restrict__ conv_state, const float* __restrict__ ssm_state,
    float* __restrict__ out, GdnReplayLayerView rec,
    int W, int nk, int nv, int dk_arg, int dv_arg, float eps, float q_scale, bool tiled_value_heads, bool sigmoid_gate)
{
    const int dk = Fixed128 ? 128 : dk_arg;
    const int dv = Fixed128 ? 128 : dv_arg;
    extern __shared__ float smem[];
    float* red = smem;
    float* q_sh = red + 32;                 // [W * dk]
    float* k_sh = q_sh + W * dk;            // [W * dk]
    float* v_sh = k_sh + W * dk;            // [W * dv]
    float* g_sh = v_sh + W * dv;            // [W]
    float* beta_sh = g_sh + W;              // [W]
    float* part_sh = beta_sh + W;           // [K_TILES > 1 ? K_TILES * dv : 0]

    const int vh = blockIdx.x;
    if (vh >= nv) return;
    const int ratio = nv / nk;
    const int kh = tiled_value_heads ? (vh % nk) : (vh / ratio);
    const bool write_qk = tiled_value_heads ? (vh < nk) : (vh % ratio == 0);
    const int tid = threadIdx.x;
    const int q_dim = nk * dk;
    const int conv_dim = 2 * q_dim + nv * dv;
    const int v_dim = nv * dv;

    auto raw = [&](int ch, int t) -> float {
        return t < 0 ? conv_state[ch * 3 + t + 3]
                     : qkv_proj[static_cast<int64_t>(t) * qkv_stride + ch];
    };
    auto conv_silu = [&](int ch, int t) -> float {
        const float* cw = conv_w + ch * 4;
        float acc = raw(ch, t - 3) * cw[0] + raw(ch, t - 2) * cw[1] +
                    raw(ch, t - 1) * cw[2] + raw(ch, t) * cw[3];
        if (conv_bias) acc += conv_bias[ch];
        return silu_f(acc);
    };

    for (int t = 0; t < W; ++t) {
        float q_sq = 0.0f, k_sq = 0.0f;
        for (int i = tid; i < dk; i += blockDim.x) {
            const int q_ch = kh * dk + i, k_ch = q_dim + kh * dk + i;
            const float qv = conv_silu(q_ch, t), kv = conv_silu(k_ch, t);
            q_sh[t * dk + i] = qv;
            k_sh[t * dk + i] = kv;
            if (write_qk) {
                rec.conv_record[t * conv_dim + q_ch] = raw(q_ch, t);
                rec.conv_record[t * conv_dim + k_ch] = raw(k_ch, t);
            }
            q_sq += qv * qv;
            k_sq += kv * kv;
        }
        const float q_inv = rsqrtf(block_reduce_sum(q_sq, red) + 1e-6f);
        __syncthreads();
        const float k_inv = rsqrtf(block_reduce_sum(k_sq, red) + 1e-6f);
        for (int i = tid; i < dk; i += blockDim.x) {
            q_sh[t * dk + i] *= q_inv * q_scale;
            k_sh[t * dk + i] *= k_inv;
            if (write_qk) rec.khat[t * nk * dk + kh * dk + i] = k_sh[t * dk + i];
        }
        for (int j = tid; j < dv; j += blockDim.x) {
            const int ch = 2 * q_dim + vh * dv + j;
            v_sh[t * dv + j] = conv_silu(ch, t);
            rec.conv_record[t * conv_dim + ch] = raw(ch, t);
        }
        if (tid == 0) {
            const float g = expf(-expf(A_log[vh]) * softplus_f(a[static_cast<int64_t>(t) * a_stride + vh] + dt_bias[vh]));
            g_sh[t] = g;
            beta_sh[t] = 1.0f / (1.0f + expf(-b[static_cast<int64_t>(t) * b_stride + vh]));
            rec.alpha[t * nv + vh] = g;
        }
        __syncthreads();
    }

    constexpr int REG_CAP = (MAX_DK + K_TILES - 1) / K_TILES;
    const int kt = (K_TILES == 1) ? 0 : (tid / dv);
    const int d = (K_TILES == 1) ? tid : (tid - kt * dv);
    const int k_stride_t = (dk + K_TILES - 1) / K_TILES;
    const int k0 = kt * k_stride_t;
    const int k1 = min(dk, k0 + k_stride_t);
    const int k_len = Fixed128 ? REG_CAP : max(0, k1 - k0);
    const bool active = (kt < K_TILES) && (d < dv);

    float s_reg[REG_CAP];
    if (active) {
        const int64_t s_base = static_cast<int64_t>(vh) * dk * dv;
        for (int i = 0; i < k_len; ++i) s_reg[i] = gdn_state_load(ssm_state, s_base + (k0 + i) * dv + d, BF16);
    }
    for (int t = 0; t < W; ++t) {
        const float g = g_sh[t], beta = beta_sh[t];
        const float* kk = k_sh + t * dk + k0;
        const float* qq = q_sh + t * dk + k0;
        float kv_mem = 0.0f;
        if (active) {
            for (int i = 0; i < k_len; ++i) {
                s_reg[i] *= g;
                kv_mem += s_reg[i] * kk[i];
            }
        }
        if constexpr (K_TILES > 1) {
            if (active) part_sh[kt * dv + d] = kv_mem;
            __syncthreads();
            if (active) {
                float s = 0.0f;
#pragma unroll
                for (int p = 0; p < K_TILES; ++p) s += part_sh[p * dv + d];
                kv_mem = s;
            }
        }
        float delta = 0.0f;
        if (active) {
            delta = (v_sh[t * dv + d] - kv_mem) * beta;
            if (kt == 0) rec.delta[t * v_dim + vh * dv + d] = delta;
        }
        float y = 0.0f;
        if (active) {
            for (int i = 0; i < k_len; ++i) {
                const float updated = s_reg[i] + kk[i] * delta;
                // The current readout uses FP32, but the next token loads BF16.
                y += updated * qq[i];
                if constexpr (BF16)
                    s_reg[i] = __bfloat162float(__float2bfloat16(updated));
                else
                    s_reg[i] = updated;
            }
        }
        if constexpr (K_TILES > 1) {
            __syncthreads();
            if (active) part_sh[kt * dv + d] = y;
            __syncthreads();
            if (kt == 0 && d < dv) {
                float s = 0.0f;
#pragma unroll
                for (int p = 0; p < K_TILES; ++p) s += part_sh[p * dv + d];
                y = s;
            }
        }
        const float y_sq = (kt == 0 && d < dv) ? y * y : 0.0f;
        const float y_inv = rsqrtf(block_reduce_sum(y_sq, red) / static_cast<float>(dv) + eps);
        if (kt == 0 && d < dv) {
            const float zv = z[static_cast<int64_t>(t) * z_stride + vh * dv + d];
            out[t * v_dim + vh * dv + d] = (y * y_inv * norm_w[d]) * gdn_out_gate_f(zv, sigmoid_gate);
        }
        __syncthreads();
    }
}

constexpr int kVerifyDvSplits = 4;
constexpr int kVerifyKTiles = 4;

// Split-dv ReplaySSM verify fast path for dk == dv == 128, W in [1, 8].
// Grid (nv, 4), block 128 (4 warps: wid = kt, lane = d_local in 32-col dv tile).
// Preloads ssm_state before Phase A so DRAM latency overlaps warp-specialized
// conv/L2norm (1 CTA barrier). Phase B double-buffers part_kv/part_y (2*W barriers)
// and emits raw unnormalized y_raw for Stage 2 (k_gdn_prefill_gated_rmsnorm).
template <bool BF16 = false>
__global__ void k_gdn_verify_record_split_dv(
    const float* __restrict__ qkv_proj, int qkv_stride,
    const float* __restrict__ a, int a_stride,
    const float* __restrict__ b, int b_stride,
    const float* __restrict__ conv_w, const float* __restrict__ conv_bias,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    const float* __restrict__ conv_state, const float* __restrict__ ssm_state,
    float* __restrict__ y_raw, GdnReplayLayerView rec,
    int W, int nk, int nv, float q_scale, bool tiled_value_heads)
{
    constexpr int kDvTile = 128 / kVerifyDvSplits;  // 32
    constexpr int kLen = 128 / kVerifyKTiles;       // 32

    const int vh = blockIdx.x;
    if (vh >= nv) return;
    const int ratio = nv / nk;
    const int kh = tiled_value_heads ? (vh % nk) : (vh / ratio);
    const bool write_qk = tiled_value_heads ? (vh < nk) : (vh % ratio == 0);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kt = wid;
    const int d_local = lane;
    const int d = static_cast<int>(blockIdx.y) * kDvTile + d_local;
    const int k0 = kt * kLen;
    const int q_dim = nk * 128;
    const int v_dim = nv * 128;
    const int conv_dim = 2 * q_dim + v_dim;

    // Issue coalesced ssm_state loads before Phase A so DRAM latency overlaps conv/L2norm.
    const int64_t s_base = static_cast<int64_t>(vh) * 128 * 128;
    float s_reg[kLen];
#pragma unroll
    for (int i = 0; i < kLen; ++i) {
        s_reg[i] = gdn_state_load(ssm_state, s_base + (k0 + i) * 128 + d, BF16);
    }

    extern __shared__ float smem[];
    float* q_sh = smem;                                       // [W * 128]
    float* k_sh = q_sh + W * 128;                             // [W * 128]
    float* v_sh = k_sh + W * 128;                             // [W * 32]
    float* g_sh = v_sh + W * kDvTile;                         // [W]
    float* beta_sh = g_sh + W;                                // [W]
    float* part_kv = beta_sh + W;                             // [2][4][32]
    float* part_y = part_kv + 2 * kVerifyKTiles * kDvTile;    // [2][4][32]

    // Phase A: warp-specialized conv/L2norm/g/beta with a single CTA barrier.
    if (wid == 0 || wid == 1) {
        const bool is_q = (wid == 0);
        const int base_ch = (is_q ? 0 : q_dim) + kh * 128;
        float* dst_sh = is_q ? q_sh : k_sh;
        const float scale_out = is_q ? q_scale : 1.0f;
        const bool rec_qk = (blockIdx.y == 0) && write_qk;
        float c0[4], c1[4], c2[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int ch = base_ch + lane + e * 32;
            const float* cs = conv_state + ch * 3;
            c0[e] = cs[0];
            c1[e] = cs[1];
            c2[e] = cs[2];
        }
        for (int t = 0; t < W; ++t) {
            float val[4];
            float sq = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int ch = base_ch + lane + e * 32;
                const float cur = qkv_proj[static_cast<int64_t>(t) * qkv_stride + ch];
                if (rec_qk) rec.conv_record[t * conv_dim + ch] = cur;
                const float* cw = conv_w + ch * 4;
                float acc = c0[e] * cw[0] + c1[e] * cw[1] + c2[e] * cw[2] + cur * cw[3];
                if (conv_bias) acc += conv_bias[ch];
                const float v = silu_f(acc);
                val[e] = v;
                sq += v * v;
                c0[e] = c1[e];
                c1[e] = c2[e];
                c2[e] = cur;
            }
            const float sum = __shfl_sync(0xffffffffu, warp_reduce_sum(sq), 0);
            const float inv = rsqrtf(sum + 1e-6f) * scale_out;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = lane + e * 32;
                const float norm_v = val[e] * inv;
                dst_sh[t * 128 + i] = norm_v;
                if (!is_q && rec_qk) rec.khat[t * q_dim + kh * 128 + i] = norm_v;
            }
        }
    } else if (wid == 2) {
        const int ch = 2 * q_dim + vh * 128 + d;
        const float* cs = conv_state + ch * 3;
        float c0 = cs[0], c1 = cs[1], c2 = cs[2];
        const float* cw = conv_w + ch * 4;
        const float cw0 = cw[0], cw1 = cw[1], cw2 = cw[2], cw3 = cw[3];
        const float cb = conv_bias ? conv_bias[ch] : 0.0f;
        for (int t = 0; t < W; ++t) {
            const float cur = qkv_proj[static_cast<int64_t>(t) * qkv_stride + ch];
            rec.conv_record[t * conv_dim + ch] = cur;
            float acc = c0 * cw0 + c1 * cw1 + c2 * cw2 + cur * cw3;
            if (conv_bias) acc += cb;
            v_sh[t * kDvTile + lane] = silu_f(acc);
            c0 = c1;
            c1 = c2;
            c2 = cur;
        }
    } else if (lane < W) {
        const float g = expf(-expf(A_log[vh]) * softplus_f(a[static_cast<int64_t>(lane) * a_stride + vh] + dt_bias[vh]));
        g_sh[lane] = g;
        beta_sh[lane] = 1.0f / (1.0f + expf(-b[static_cast<int64_t>(lane) * b_stride + vh]));
        if (blockIdx.y == 0) rec.alpha[lane * nv + vh] = g;
    }
    __syncthreads();

    // Phase B: double-buffered K-tile reductions preserving exact p=0..3 summation order.
    for (int t = 0; t < W; ++t) {
        const int buf = t & 1;
        const float g = g_sh[t];
        const float beta = beta_sh[t];
        const float* kk = k_sh + t * 128 + k0;
        const float* qq = q_sh + t * 128 + k0;

        float kv_mem = 0.0f;
#pragma unroll
        for (int i = 0; i < kLen; ++i) {
            s_reg[i] *= g;
            kv_mem += s_reg[i] * kk[i];
        }
        part_kv[(buf * kVerifyKTiles + kt) * kDvTile + d_local] = kv_mem;
        __syncthreads();

        float kv_total = 0.0f;
#pragma unroll
        for (int p = 0; p < kVerifyKTiles; ++p) {
            kv_total += part_kv[(buf * kVerifyKTiles + p) * kDvTile + d_local];
        }
        const float delta = (v_sh[t * kDvTile + d_local] - kv_total) * beta;
        if (kt == 0) rec.delta[t * v_dim + vh * 128 + d] = delta;

        float y = 0.0f;
#pragma unroll
        for (int i = 0; i < kLen; ++i) {
            const float updated = s_reg[i] + kk[i] * delta;
            // The current readout uses FP32, but the next token loads BF16.
            y += updated * qq[i];
            if constexpr (BF16)
                s_reg[i] = __bfloat162float(__float2bfloat16(updated));
            else
                s_reg[i] = updated;
        }
        part_y[(buf * kVerifyKTiles + kt) * kDvTile + d_local] = y;
        __syncthreads();

        if (kt == 0) {
            float y_total = 0.0f;
#pragma unroll
            for (int p = 0; p < kVerifyKTiles; ++p) {
                y_total += part_y[(buf * kVerifyKTiles + p) * kDvTile + d_local];
            }
            y_raw[t * v_dim + vh * 128 + d] = y_total;
        }
    }
}

constexpr int kReplayRows = 4;
constexpr int kReplayVec4RowsPerWarp = 4;
constexpr int kReplayVec4Warps = 4;
constexpr int kReplayVec4Rows = kReplayVec4RowsPerWarp * kReplayVec4Warps;

// Vectorized float4 replay fold for FP32 ssm_state when dk % 16 == 0 and dv == 128.
// Each warp owns 4 key rows and all 32 float4s along dv=128, reading delta once per warp.
__global__ void k_gdn_replay_fold_vec4(float* __restrict__ ssm_state,
                                       const float* __restrict__ khat, const float* __restrict__ delta,
                                       const float* __restrict__ alpha, const int* __restrict__ commit,
                                       int nk, int nv, int dk, bool tiled_value_heads)
{
    const int m = *commit;
    if (m <= 0) return;
    const int vh = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kh = tiled_value_heads ? (vh % nk) : (vh / (nv / nk));
    const int first = static_cast<int>(blockIdx.y) * kReplayVec4Rows + warp * kReplayVec4RowsPerWarp;
    float* S = ssm_state + static_cast<int64_t>(vh) * dk * 128;

    float4 state[kReplayVec4RowsPerWarp];
#pragma unroll
    for (int r = 0; r < kReplayVec4RowsPerWarp; ++r) {
        state[r] = *reinterpret_cast<const float4*>(S + (first + r) * 128 + lane * 4);
    }
    for (int t = 0; t < m; ++t) {
        const float decay = alpha[t * nv + vh];
        const float4 d = *reinterpret_cast<const float4*>(delta + (static_cast<int64_t>(t) * nv + vh) * 128 + lane * 4);
        const float* keys = khat + (static_cast<int64_t>(t) * nk + kh) * dk + first;
#pragma unroll
        for (int r = 0; r < kReplayVec4RowsPerWarp; ++r) {
            const float k = keys[r];
            state[r].x = fmaf(k, d.x, __fmul_rn(state[r].x, decay));
            state[r].y = fmaf(k, d.y, __fmul_rn(state[r].y, decay));
            state[r].z = fmaf(k, d.z, __fmul_rn(state[r].z, decay));
            state[r].w = fmaf(k, d.w, __fmul_rn(state[r].w, decay));
        }
    }
#pragma unroll
    for (int r = 0; r < kReplayVec4RowsPerWarp; ++r) {
        *reinterpret_cast<float4*>(S + (first + r) * 128 + lane * 4) = state[r];
    }
}

// Apply the recorded columns in decode order. StateT controls the write-back precision.
template <class StateT>
__global__ void k_gdn_replay_fold(StateT* __restrict__ ssm_state,
                                  const float* __restrict__ khat, const float* __restrict__ delta,
                                  const float* __restrict__ alpha, const int* __restrict__ commit,
                                  int nk, int nv, int dk, int dv, bool tiled_value_heads)
{
    const int vh = blockIdx.x, j = threadIdx.x;
    if (j >= dv) return;
    const int m = *commit;
    if (m <= 0) return;
    const int kh = tiled_value_heads ? vh % nk : vh / (nv / nk);
    // Each state matrix entry depends only on itself and the recorded columns.
    // Spread independent key rows over CTAs; keep each entry's time order intact.
    constexpr int Rows = kReplayRows;
    const int first = static_cast<int>(blockIdx.y) * Rows;
    StateT* S = ssm_state + static_cast<int64_t>(vh) * dk * dv;
    float state[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r)
        state[r] = first + r < dk ? static_cast<float>(S[(first + r) * dv + j]) : 0.0f;
    for (int t = 0; t < m; ++t) {
        const float decay = alpha[t * nv + vh];
        const float d = delta[(t * nv + vh) * dv + j];
        const float* keys = khat + (static_cast<int64_t>(t) * nk + kh) * dk + first;
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (first + r >= dk) continue;
            const float decayed = __fmul_rn(state[r], decay);
            state[r] = fmaf(keys[r], d, decayed);
            if constexpr (std::is_same_v<StateT, __nv_bfloat16>)
                state[r] = __bfloat162float(__float2bfloat16(state[r]));
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r)
        if (first + r < dk) S[(first + r) * dv + j] = static_cast<StateT>(state[r]);
}

__global__ void k_gdn_replay_conv_tail(float* __restrict__ conv_state, const float* __restrict__ rec,
                                       const int* __restrict__ commit, int conv_dim)
{
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_dim) return;
    const int m = *commit;
    if (m <= 0) return;
    const float c1 = conv_state[ch * 3 + 1], c2 = conv_state[ch * 3 + 2];
    float h0, h1, h2;
    if (m >= 3) {
        h0 = rec[(m - 3) * conv_dim + ch];
        h1 = rec[(m - 2) * conv_dim + ch];
        h2 = rec[(m - 1) * conv_dim + ch];
    } else if (m == 2) {
        h0 = c2; h1 = rec[ch]; h2 = rec[conv_dim + ch];
    } else {
        h0 = c1; h1 = c2; h2 = rec[ch];
    }
    conv_state[ch * 3] = h0;
    conv_state[ch * 3 + 1] = h1;
    conv_state[ch * 3 + 2] = h2;
}

#include "linear_recurrence_chunked.cuh"
#include "linear_recurrence_resident.cuh"

}  // namespace

void fused_gated_deltanet_step(
    const float* qkv_proj, const float* z, const float* a, const float* b,
    const float* conv_w, const float* conv_bias, const float* A_log, const float* dt_bias,
    const float* norm_w, float* conv_state, float* ssm_state, GdnOutput out,
    int num_k_heads, int num_v_heads, int dk, int dv,
    float eps, float q_scale, cudaStream_t stream, float* scratch, bool tiled_value_heads, int conv_kernel,
    bool bf16_state, bool sigmoid_output_gate)
{
    validate_gdn_shape(conv_kernel, dk, dv, num_k_heads, num_v_heads);
    if (out.q8_1 && (!scratch || out.f32 || !gdn_can_pack_output(1, dk, dv, bf16_state) ||
                     reinterpret_cast<uintptr_t>(out.q8_1) % alignof(BlockQ8_1) != 0)) {
        throw std::invalid_argument("GDN decode Q8_1 output requires aligned blocks and split-decode scratch");
    }
    auto launch = [&]<bool BF16>() {
    if (scratch && dv >= 64 && (dk == 64 || dk == 128)) {
        float* alpha = scratch + 2 * num_k_heads * dk + num_v_heads * dv;
        float* beta = alpha + num_v_heads;
        float* y = beta + num_v_heads;
        k_gdn_decode_conv_qk<<<2 * num_k_heads + num_v_heads, 128, 0, stream>>>(
            qkv_proj, a, b, conv_w, conv_bias, A_log, dt_bias, conv_state, scratch, alpha, beta,
            num_k_heads, dk, dv, q_scale);
        if (dk == 128) {
            k_gdn_decode_ssm<128, BF16><<<num_v_heads * kGdnDvSplits, 32 * kGdnDkWarps, 0, stream>>>(
                scratch, alpha, beta, ssm_state, y, num_k_heads, num_v_heads, dv, tiled_value_heads);
        } else {
            k_gdn_decode_ssm<64, BF16><<<num_v_heads * kGdnDvSplits, 32 * kGdnDkWarps, 0, stream>>>(
                scratch, alpha, beta, ssm_state, y, num_k_heads, num_v_heads, dv, tiled_value_heads);
        }
        if (out.q8_1)
            k_gdn_decode_gated_norm<<<num_v_heads, 128, 0, stream>>>(
                y, z, norm_w, out.q8_1, num_v_heads, dv, eps, sigmoid_output_gate);
        else
            k_gdn_decode_gated_norm<<<num_v_heads, 128, 0, stream>>>(
                y, z, norm_w, out.f32, num_v_heads, dv, eps, sigmoid_output_gate);
        return;
    }
    if ((dk == 64 || dk == 128) && (dv % 32 == 0)) {
        size_t smem_bytes = (160 + 2 * static_cast<size_t>(dk) + 2 * static_cast<size_t>(dv)) * sizeof(float);
        if (dk == 64) {
            k_fused_gated_deltanet_step_tile<64, BF16><<<num_k_heads, 128, smem_bytes, stream>>>(
                qkv_proj, z, a, b, conv_w, conv_bias, A_log, dt_bias, norm_w,
                conv_state, ssm_state, out.f32, num_k_heads, num_v_heads, dv, eps, q_scale, tiled_value_heads, sigmoid_output_gate);
        } else {
            k_fused_gated_deltanet_step_tile<128, BF16><<<num_k_heads, 128, smem_bytes, stream>>>(
                qkv_proj, z, a, b, conv_w, conv_bias, A_log, dt_bias, norm_w,
                conv_state, ssm_state, out.f32, num_k_heads, num_v_heads, dv, eps, q_scale, tiled_value_heads, sigmoid_output_gate);
        }
        return;
    }
    int threads = std::min(256, std::max(32, ((std::max(dk, dv) + 31) / 32) * 32));
    size_t smem_bytes = (32 + 2 * static_cast<size_t>(dk) + static_cast<size_t>(dv)) * sizeof(float);
    if (dk <= 64) {
        k_fused_gated_deltanet_step<64, BF16><<<num_k_heads, threads, smem_bytes, stream>>>(
            qkv_proj, z, a, b, conv_w, conv_bias, A_log, dt_bias, norm_w,
            conv_state, ssm_state, out.f32, num_k_heads, num_v_heads, dk, dv, eps, q_scale, tiled_value_heads, sigmoid_output_gate);
    } else {
        k_fused_gated_deltanet_step<128, BF16><<<num_k_heads, threads, smem_bytes, stream>>>(
            qkv_proj, z, a, b, conv_w, conv_bias, A_log, dt_bias, norm_w,
            conv_state, ssm_state, out.f32, num_k_heads, num_v_heads, dk, dv, eps, q_scale, tiled_value_heads, sigmoid_output_gate);
    }
    };
    if (bf16_state) launch.template operator()<true>();
    else launch.template operator()<false>();
}

void fused_gated_deltanet_step_f32(
    const float* qkv_proj, const float* z, const float* a, const float* b,
    const float* conv_w, const float* conv_bias, const float* A_log, const float* dt_bias,
    const float* norm_w, float* conv_state, float* ssm_state, float* out,
    int num_k_heads, int num_v_heads, int dk, int dv,
    float eps, float q_scale, cudaStream_t stream, float* scratch, bool tiled_value_heads, int conv_kernel,
    bool bf16_state, bool sigmoid_output_gate)
{
    fused_gated_deltanet_step(qkv_proj, z, a, b, conv_w, conv_bias, A_log, dt_bias, norm_w,
        conv_state, ssm_state, {out}, num_k_heads, num_v_heads, dk, dv, eps, q_scale, stream,
        scratch, tiled_value_heads, conv_kernel, bf16_state, sigmoid_output_gate);
}

void unfused_gated_deltanet_step_f32(
    const float* qkv_proj, const float* z, const float* a, const float* b,
    const float* conv_w, const float* conv_bias, const float* A_log, const float* dt_bias,
    const float* norm_w, float* conv_state, float* ssm_state, float* out,
    float* scratch_qkv, float* scratch_y,
    int num_k_heads, int num_v_heads, int dk, int dv,
    float eps, float q_scale, cudaStream_t stream, bool tiled_value_heads, int conv_kernel, bool bf16_state,
    bool sigmoid_output_gate)
{
    validate_gdn_shape(conv_kernel, dk, dv, num_k_heads, num_v_heads);
    int q_dim = num_k_heads * dk;
    int v_dim = num_v_heads * dv;
    int conv_dim = 2 * q_dim + v_dim;

    k_unfused_gdn_conv_silu<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
        qkv_proj, conv_w, conv_bias, conv_state, scratch_qkv, conv_dim);

    int norm_threads = std::min(256, std::max(32, ((dk + 31) / 32) * 32));
    k_unfused_gdn_l2norm<<<num_k_heads, norm_threads, 0, stream>>>(scratch_qkv, num_k_heads, dk, q_scale);
    k_unfused_gdn_l2norm<<<num_k_heads, norm_threads, 0, stream>>>(scratch_qkv + q_dim, num_k_heads, dk, 1.0f);

    if (bf16_state) {
        k_unfused_gdn_state_step<true><<<num_v_heads, dv, 0, stream>>>(
            scratch_qkv, a, b, A_log, dt_bias, ssm_state, scratch_y,
            num_k_heads, num_v_heads, dk, dv, tiled_value_heads);
    } else {
        k_unfused_gdn_state_step<false><<<num_v_heads, dv, 0, stream>>>(
            scratch_qkv, a, b, A_log, dt_bias, ssm_state, scratch_y,
            num_k_heads, num_v_heads, dk, dv, tiled_value_heads);
    }

    int out_threads = std::min(256, std::max(32, ((dv + 31) / 32) * 32));
    k_gdn_decode_gated_norm<<<num_v_heads, out_threads, 0, stream>>>(
        scratch_y, z, norm_w, out, num_v_heads, dv, eps, sigmoid_output_gate);
}

void gdn_verify_record_f32(
    const float* qkv_proj, int qkv_stride, const float* z, int z_stride,
    const float* a, int a_stride, const float* b, int b_stride,
    const float* conv_w, const float* conv_bias, const float* A_log, const float* dt_bias,
    const float* norm_w, const float* conv_state, const float* ssm_state,
    float* out, GdnReplayLayerView records,
    int W, int num_k_heads, int num_v_heads, int dk, int dv,
    float eps, float q_scale, bool tiled_value_heads, int conv_kernel, cudaStream_t stream, bool bf16,
    bool sigmoid_output_gate, float* y_raw_scratch, BlockQ8_1* out_q8_1)
{
    validate_gdn_shape(conv_kernel, dk, dv, num_k_heads, num_v_heads);
    if (W < 1 || W > 8) throw std::invalid_argument("GDN verify record width must be in [1, 8]");
    if (out_q8_1 && (out || !y_raw_scratch || dk != 128 || dv != 128 ||
                     reinterpret_cast<uintptr_t>(out_q8_1) % alignof(BlockQ8_1) != 0)) {
        throw std::invalid_argument("GDN verify Q8_1 output requires split-dv scratch and aligned blocks");
    }
    if (y_raw_scratch && dk == 128 && dv == 128) {
        const size_t smem = (static_cast<size_t>(W) * (128 + 128 + 32 + 2) +
                             2 * static_cast<size_t>(kVerifyKTiles) * 32 * 2) * sizeof(float);
        const dim3 grid(num_v_heads, kVerifyDvSplits);
        if (bf16) {
            k_gdn_verify_record_split_dv<true><<<grid, 128, smem, stream>>>(
                qkv_proj, qkv_stride, a, a_stride, b, b_stride, conv_w, conv_bias,
                A_log, dt_bias, conv_state, ssm_state, y_raw_scratch, records,
                W, num_k_heads, num_v_heads, q_scale, tiled_value_heads);
        } else {
            k_gdn_verify_record_split_dv<false><<<grid, 128, smem, stream>>>(
                qkv_proj, qkv_stride, a, a_stride, b, b_stride, conv_w, conv_bias,
                A_log, dt_bias, conv_state, ssm_state, y_raw_scratch, records,
                W, num_k_heads, num_v_heads, q_scale, tiled_value_heads);
        }
        const auto gate_blocks = (static_cast<int64_t>(W) * num_v_heads + kGdnGateWarps - 1) / kGdnGateWarps;
        auto launch_gate = [&](auto* dst) {
            const auto addresses = reinterpret_cast<uintptr_t>(y_raw_scratch) | reinterpret_cast<uintptr_t>(z) |
                                   reinterpret_cast<uintptr_t>(norm_w) | reinterpret_cast<uintptr_t>(dst);
            auto launch = [&]<bool Aligned>() {
                k_gdn_prefill_gated_rmsnorm<Aligned><<<static_cast<unsigned>(gate_blocks), kGdnGateWarps * 32, 0, stream>>>(
                    y_raw_scratch, z, z_stride, norm_w, dst, W, num_v_heads, dv, eps, sigmoid_output_gate);
            };
            if (addresses % alignof(float4) == 0 && z_stride % 4 == 0) launch.template operator()<true>();
            else launch.template operator()<false>();
        };
        if (out_q8_1) launch_gate(out_q8_1);
        else launch_gate(out);
        return;
    }
    const bool split_k4 = dk > 64 && (dv % 32 == 0) && dv <= 128;
    const int threads = split_k4
        ? (4 * dv)
        : std::min(256, std::max(32, ((std::max(dk, dv) + 31) / 32) * 32));
    const size_t smem = (32 + 2 * static_cast<size_t>(W) * dk + static_cast<size_t>(W) * dv +
                         2 * static_cast<size_t>(W) + (split_k4 ? 4 * static_cast<size_t>(dv) : 0)) * sizeof(float);
    if (dk <= 64) {
        if (bf16)
            k_gdn_verify_record<64, 1, true><<<num_v_heads, threads, smem, stream>>>(
                qkv_proj, qkv_stride, z, z_stride, a, a_stride, b, b_stride, conv_w, conv_bias,
                A_log, dt_bias, norm_w, conv_state, ssm_state, out, records,
                W, num_k_heads, num_v_heads, dk, dv, eps, q_scale, tiled_value_heads, sigmoid_output_gate);
        else
            k_gdn_verify_record<64, 1><<<num_v_heads, threads, smem, stream>>>(
                qkv_proj, qkv_stride, z, z_stride, a, a_stride, b, b_stride, conv_w, conv_bias,
                A_log, dt_bias, norm_w, conv_state, ssm_state, out, records,
                W, num_k_heads, num_v_heads, dk, dv, eps, q_scale, tiled_value_heads, sigmoid_output_gate);
    } else if (split_k4 && dk == 128 && dv == 128 && !bf16) {
        k_gdn_verify_record<128, 4, false, true><<<num_v_heads, threads, smem, stream>>>(
            qkv_proj, qkv_stride, z, z_stride, a, a_stride, b, b_stride, conv_w, conv_bias,
            A_log, dt_bias, norm_w, conv_state, ssm_state, out, records,
            W, num_k_heads, num_v_heads, dk, dv, eps, q_scale, tiled_value_heads, sigmoid_output_gate);
    } else if (split_k4) {
        if (bf16)
            k_gdn_verify_record<128, 4, true><<<num_v_heads, threads, smem, stream>>>(
                qkv_proj, qkv_stride, z, z_stride, a, a_stride, b, b_stride, conv_w, conv_bias,
                A_log, dt_bias, norm_w, conv_state, ssm_state, out, records,
                W, num_k_heads, num_v_heads, dk, dv, eps, q_scale, tiled_value_heads, sigmoid_output_gate);
        else
            k_gdn_verify_record<128, 4><<<num_v_heads, threads, smem, stream>>>(
                qkv_proj, qkv_stride, z, z_stride, a, a_stride, b, b_stride, conv_w, conv_bias,
                A_log, dt_bias, norm_w, conv_state, ssm_state, out, records,
                W, num_k_heads, num_v_heads, dk, dv, eps, q_scale, tiled_value_heads, sigmoid_output_gate);
    } else {
        if (bf16)
            k_gdn_verify_record<128, 1, true><<<num_v_heads, threads, smem, stream>>>(
                qkv_proj, qkv_stride, z, z_stride, a, a_stride, b, b_stride, conv_w, conv_bias,
                A_log, dt_bias, norm_w, conv_state, ssm_state, out, records,
                W, num_k_heads, num_v_heads, dk, dv, eps, q_scale, tiled_value_heads, sigmoid_output_gate);
        else
            k_gdn_verify_record<128, 1><<<num_v_heads, threads, smem, stream>>>(
                qkv_proj, qkv_stride, z, z_stride, a, a_stride, b, b_stride, conv_w, conv_bias,
                A_log, dt_bias, norm_w, conv_state, ssm_state, out, records,
                W, num_k_heads, num_v_heads, dk, dv, eps, q_scale, tiled_value_heads, sigmoid_output_gate);
    }
}

void gdn_replay_fold_f32(
    float* conv_state, float* ssm_state, const GdnReplayLayerView& records,
    const int* commit_columns, int num_k_heads, int num_v_heads, int dk, int dv,
    bool tiled_value_heads, int conv_kernel, cudaStream_t stream, bool bf16)
{
    validate_gdn_shape(conv_kernel, dk, dv, num_k_heads, num_v_heads);
    const bool vec4 = !bf16 && (dk % kReplayVec4Rows == 0) && (dv == 128) &&
        (reinterpret_cast<uintptr_t>(ssm_state) % alignof(float4) == 0) &&
        (reinterpret_cast<uintptr_t>(records.delta) % alignof(float4) == 0);
    if (vec4) {
        const dim3 grid(num_v_heads, dk / kReplayVec4Rows);
        k_gdn_replay_fold_vec4<<<grid, 32 * kReplayVec4Warps, 0, stream>>>(
            ssm_state, records.khat, records.delta, records.alpha, commit_columns,
            num_k_heads, num_v_heads, dk, tiled_value_heads);
    } else {
        const dim3 grid(num_v_heads, (dk + kReplayRows - 1) / kReplayRows);
        if (bf16)
            k_gdn_replay_fold<__nv_bfloat16><<<grid, dv, 0, stream>>>(
                reinterpret_cast<__nv_bfloat16*>(ssm_state), records.khat, records.delta, records.alpha,
                commit_columns, num_k_heads, num_v_heads, dk, dv, tiled_value_heads);
        else
            k_gdn_replay_fold<float><<<grid, dv, 0, stream>>>(
                ssm_state, records.khat, records.delta, records.alpha, commit_columns,
                num_k_heads, num_v_heads, dk, dv, tiled_value_heads);
    }
    const int conv_dim = 2 * num_k_heads * dk + num_v_heads * dv;
    k_gdn_replay_conv_tail<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
        conv_state, records.conv_record, commit_columns, conv_dim);
}

size_t gated_deltanet_prefill_scratch_floats(int M, int nk, int nv, int dk, int dv) {
    if (M <= 0) return 0;
    const size_t chunks = (static_cast<size_t>(M) + kGdnChunk - 1) / kGdnChunk;
    const size_t qk_floats = chunks * kGdnChunk * 2 * nk * dk;
    const size_t value_floats = static_cast<size_t>(M) * nv * dv;
    return 1 + qk_floats + value_floats + chunks * nv * kGdnCoeffStride;
}

size_t gdn_grouped_scratch_floats(int rows, int step, int nk, int nv, int dk, int dv) {
    if (step != kGdnPromptStep || rows <= step || rows % step || dk != 128 || dv != 128 ||
        nk <= 0 || nv <= 0 || nv % nk || rows / step > 65535) return 0;
    // The two Q/K operands are zero-padded in shared memory. Values are
    // contiguous, but each eight-row solve still needs a full coefficient tile.
    return 1 + static_cast<size_t>(rows) * (size_t{2} * nk * dk + static_cast<size_t>(nv) * dv) +
           static_cast<size_t>(rows / step) * nv * kGdnCoeffStride;
}

int fused_gated_deltanet_prefill(
    const float* qkv_proj, int qkv_stride,
    const float* z, int z_stride,
    const float* a, int a_stride,
    const float* b, int b_stride,
    const float* conv_w, const float* conv_bias, const float* A_log, const float* dt_bias,
    const float* norm_w, float* conv_state, float* ssm_state, GdnOutput out,
    int M, int num_k_heads, int num_v_heads, int dk, int dv,
    float eps, float q_scale, cudaStream_t stream, float* scratch, size_t scratch_floats, bool tiled_value_heads, int conv_kernel, int sm_count,
    bool bf16_state, bool sigmoid_output_gate, int recurrence_rows)
{
    validate_gdn_shape(conv_kernel, dk, dv, num_k_heads, num_v_heads);
    if (M <= 0) return 0;
    const bool grouped = recurrence_rows != 0;
    const size_t required = grouped
        ? gdn_grouped_scratch_floats(M, recurrence_rows, num_k_heads, num_v_heads, dk, dv)
        : gated_deltanet_prefill_scratch_floats(M, num_k_heads, num_v_heads, dk, dv);
    if (grouped && (!required || !out.q8_1 || bf16_state || !scratch || scratch_floats < required))
        throw std::invalid_argument("Grouped GDN prefill requires a compatible packed output and workspace");
    const int step = grouped ? kGdnPromptStep : kGdnChunk;
    const int64_t chunk_count = (static_cast<int64_t>(M) + step - 1) / step;
    const int64_t preprocessing_rows = (static_cast<int64_t>(M) + kGdnConvTile - 1) / kGdnConvTile;
    // BF16 state rounds after every token, which the chunkwise and r1 register
    // paths cannot express; both stay disabled and the generic path is used.
    const bool chunked = !bf16_state && scratch && M >= 4 && dv % kGdnStateTile == 0 &&
        (dk == 64 || dk == 128) &&
        scratch_floats >= required;
    if (out.q8_1 && (!chunked || out.f32 || !gdn_can_pack_output(M, dk, dv, bf16_state) ||
                     reinterpret_cast<uintptr_t>(out.q8_1) % alignof(BlockQ8_1) != 0)) {
        throw std::invalid_argument("GDN prefill Q8_1 output requires aligned blocks and chunkwise scratch");
    }
    if (chunked) {
        constexpr int64_t max_grid_y = 65535;
        const auto gate_blocks = (static_cast<int64_t>(M) * num_v_heads + kGdnGateWarps - 1) / kGdnGateWarps;
        if (chunk_count > max_grid_y || preprocessing_rows > max_grid_y || gate_blocks > std::numeric_limits<int>::max())
            throw std::invalid_argument("GDN prefill exceeds CUDA grid limits");
        const int v_dim = num_v_heads * dv;
        const int nk = num_k_heads, nv = num_v_heads;
        const int packed_rows = static_cast<int>(chunk_count * step);
        const size_t value_count = static_cast<size_t>(M) * v_dim;
        // The caller only needs to provide float alignment for scratch.
        auto* packed = reinterpret_cast<uint2*>(scratch + (reinterpret_cast<uintptr_t>(scratch) % alignof(uint2) != 0));
        float* values = reinterpret_cast<float*>(packed + static_cast<size_t>(packed_rows) * nk * dk);
        auto* coefficients = reinterpret_cast<unsigned*>(values + value_count);
        const auto v_tiles = (static_cast<int64_t>(v_dim) + dk - 1) / dk;
        const dim3 preprocessing(static_cast<unsigned>(2LL * nk + v_tiles), static_cast<unsigned>(preprocessing_rows));
        const dim3 chunks(nv, static_cast<unsigned>(chunk_count));
        const bool wide = dv % kGdnWideStateTile == 0;
        // Value tiles are independent, but recurrence chunks are not. Split
        // each wide CTA into two half-sized CTAs only when this cuts critical
        // tail-wave work. Halving both the width and warps preserves StateRows
        // and all per-column MMA accumulation order.
        const int64_t wide_ctas = static_cast<int64_t>(nv) * (dv / kGdnWideStateTile);
        const auto waves = [sm_count](int64_t ctas) { return (ctas + sm_count - 1) / sm_count; };
        const bool compact = !grouped && wide && chunk_count >= kGdnChunk && sm_count > 1 &&
            waves(2 * wide_ctas) < 2 * waves(wide_ctas);
        auto launch_chunks = [&]<int DK>() {
            k_gdn_prefill_prepare<DK><<<preprocessing, 128, 0, stream>>>(
                qkv_proj, qkv_stride, conv_w, conv_bias, conv_state, packed, values, M, packed_rows, nk, v_dim, q_scale);
            auto solve = [&]<int Step>() {
                k_gdn_chunk_coefficients<DK, Step><<<chunks, 128, 0, stream>>>(
                    packed, a, a_stride, b, b_stride, A_log, dt_bias, coefficients, M, packed_rows, nk, nv, tiled_value_heads);
            };
            if constexpr (DK == 128) {
                if (grouped) {
                    solve.template operator()<kGdnPromptStep>();
                    k_gdn_chunkwise_ssm<DK, kGdnWideStateTile, kGdnStateThreads, kGdnPromptStep>
                        <<<dim3(nv, dv / kGdnWideStateTile), kGdnStateThreads, 0, stream>>>(
                            packed, values, coefficients, ssm_state, M, packed_rows, nk, nv, dv, tiled_value_heads);
                    return;
                }
            }
            solve.template operator()<kGdnChunk>();
            // Amortize the warp-local state across long runs of complete
            // chunks. Preserve the compact launch when it saves a tail wave.
            if (DK == 128 && wide && !compact && M == packed_rows && chunk_count >= kGdnChunk) {
                k_gdn_resident_state<<<dim3(nv, dv / kGdnWideStateTile), 128, 0, stream>>>(
                    packed, values, coefficients, ssm_state, M, nk, nv, dv, tiled_value_heads);
                return;
            }
            auto launch_state = [&]<int V, int Threads>() {
                k_gdn_chunkwise_ssm<DK, V, Threads><<<dim3(nv, dv / V), Threads, 0, stream>>>(
                    packed, values, coefficients, ssm_state, M, packed_rows, nk, nv, dv, tiled_value_heads);
            };
            if (compact) launch_state.template operator()<kGdnStateTile, kGdnStateThreads / 2>();
            else if (wide) launch_state.template operator()<kGdnWideStateTile, kGdnStateThreads>();
            else launch_state.template operator()<kGdnStateTile, kGdnStateThreads>();
        };
        if (dk == 64) launch_chunks.operator()<64>();
        else launch_chunks.operator()<128>();
        auto launch_gate = [&](auto* dst) {
            const auto addresses = reinterpret_cast<uintptr_t>(values) | reinterpret_cast<uintptr_t>(z) |
                                   reinterpret_cast<uintptr_t>(norm_w) | reinterpret_cast<uintptr_t>(dst);
            auto launch = [&]<bool Aligned>() {
                k_gdn_prefill_gated_rmsnorm<Aligned><<<static_cast<unsigned>(gate_blocks), kGdnGateWarps * 32, 0, stream>>>(
                    values, z, z_stride, norm_w, dst, M, nv, dv, eps, sigmoid_output_gate);
            };
            if (addresses % alignof(float4) == 0 && z_stride % 4 == 0) launch.template operator()<true>();
            else launch.template operator()<false>();
        };
        if (out.q8_1) launch_gate(out.q8_1);
        else launch_gate(out.f32);
        return wide && !compact ? kGdnWideStateTile : kGdnStateTile;
    }
    if (!bf16_state && num_k_heads == num_v_heads && dk == dv && dk <= 128) {
        int threads = std::min(256, std::max(32, ((dk + 31) / 32) * 32));
        size_t smem_bytes = (32 + 2 * static_cast<size_t>(dk)) * sizeof(float);
        if (dk <= 64) {
            k_fused_gated_deltanet_prefill_r1<64><<<num_k_heads, threads, smem_bytes, stream>>>(
                qkv_proj, qkv_stride, z, z_stride, a, a_stride, b, b_stride,
                conv_w, conv_bias, A_log, dt_bias, norm_w, conv_state, ssm_state, out.f32,
                M, num_k_heads, dk, eps, q_scale, sigmoid_output_gate);
        } else {
            k_fused_gated_deltanet_prefill_r1<128><<<num_k_heads, threads, smem_bytes, stream>>>(
                qkv_proj, qkv_stride, z, z_stride, a, a_stride, b, b_stride,
                conv_w, conv_bias, A_log, dt_bias, norm_w, conv_state, ssm_state, out.f32,
                M, num_k_heads, dk, eps, q_scale, sigmoid_output_gate);
        }
        return 0;
    }
    int threads = std::min(256, std::max(32, ((std::max(dk, dv) + 31) / 32) * 32));
    size_t smem_bytes = (32 + 2 * static_cast<size_t>(dk) + static_cast<size_t>(dv)) * sizeof(float);
    auto launch_generic = [&]<bool BF16>() {
        if (dk <= 64) {
            k_fused_gated_deltanet_prefill_generic<64, BF16><<<num_k_heads, threads, smem_bytes, stream>>>(
                qkv_proj, qkv_stride, z, z_stride, a, a_stride, b, b_stride,
                conv_w, conv_bias, A_log, dt_bias, norm_w, conv_state, ssm_state, out.f32,
                M, num_k_heads, num_v_heads, dk, dv, eps, q_scale, tiled_value_heads, sigmoid_output_gate);
        } else {
            k_fused_gated_deltanet_prefill_generic<128, BF16><<<num_k_heads, threads, smem_bytes, stream>>>(
                qkv_proj, qkv_stride, z, z_stride, a, a_stride, b, b_stride,
                conv_w, conv_bias, A_log, dt_bias, norm_w, conv_state, ssm_state, out.f32,
                M, num_k_heads, num_v_heads, dk, dv, eps, q_scale, tiled_value_heads, sigmoid_output_gate);
        }
    };
    if (bf16_state) launch_generic.template operator()<true>();
    else launch_generic.template operator()<false>();
    return 0;
}

int fused_gated_deltanet_prefill_f32(
    const float* qkv_proj, int qkv_stride, const float* z, int z_stride,
    const float* a, int a_stride, const float* b, int b_stride,
    const float* conv_w, const float* conv_bias, const float* A_log, const float* dt_bias,
    const float* norm_w, float* conv_state, float* ssm_state, float* out,
    int M, int num_k_heads, int num_v_heads, int dk, int dv,
    float eps, float q_scale, cudaStream_t stream, float* scratch, size_t scratch_floats,
    bool tiled_value_heads, int conv_kernel, int sm_count, bool bf16_state, bool sigmoid_output_gate)
{
    return fused_gated_deltanet_prefill(qkv_proj, qkv_stride, z, z_stride, a, a_stride, b, b_stride,
        conv_w, conv_bias, A_log, dt_bias, norm_w, conv_state, ssm_state, {out}, M,
        num_k_heads, num_v_heads, dk, dv, eps, q_scale, stream, scratch, scratch_floats,
        tiled_value_heads, conv_kernel, sm_count, bf16_state, sigmoid_output_gate);
}

namespace {

template <bool BF16>
__global__ void k_kda_forward(
    const float* __restrict__ qkv_proj, int qkv_stride,
    const float* __restrict__ z, int z_stride,
    const float* __restrict__ a, int a_stride,
    const float* __restrict__ b, int b_stride,
    const float* __restrict__ conv_w, const float* __restrict__ conv_bias,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    const float* __restrict__ norm_w,
    float* __restrict__ conv_state, float* __restrict__ ssm_state, float* __restrict__ out,
    int rows, int num_heads, int D, float eps)
{
    extern __shared__ float smem[];
    float* red = smem;            // [32]
    float* q_sh = red + 32;       // [D]
    float* k_sh = q_sh + D;       // [D]
    float* v_sh = k_sh + D;       // [D]
    float* g_sh = v_sh + D;       // [D]

    const int h = blockIdx.x;
    if (h >= num_heads) return;
    const int tid = threadIdx.x;
    const int qkv_h_dim = num_heads * D;
    const float q_scale = rsqrtf(static_cast<float>(D));
    const float decay_rate = expf(A_log[h]);
    const int64_t s_base = static_cast<int64_t>(h) * D * D;

    auto conv_silu_step = [&](const float* row_qkv, int ch) -> float {
        float* cs = conv_state + static_cast<size_t>(ch) * 3;
        const float* cw = conv_w + static_cast<size_t>(ch) * 4;
        const float cur = row_qkv[ch];
        float acc = cs[0] * cw[0] + cs[1] * cw[1] + cs[2] * cw[2] + cur * cw[3];
        if (conv_bias) acc += conv_bias[ch];
        cs[0] = cs[1];
        cs[1] = cs[2];
        cs[2] = cur;
        return silu_f(acc);
    };

    for (int t = 0; t < rows; ++t) {
        const float* row_qkv = qkv_proj + static_cast<size_t>(t) * qkv_stride;
        const float* row_z = z + static_cast<size_t>(t) * z_stride;
        const float* row_a = a + static_cast<size_t>(t) * a_stride;
        const float* row_b = b + static_cast<size_t>(t) * b_stride;
        float* row_out = out + static_cast<size_t>(t) * qkv_h_dim;

        float q_sq = 0.0f, k_sq = 0.0f;
        for (int i = tid; i < D; i += blockDim.x) {
            const float qv = conv_silu_step(row_qkv, h * D + i);
            const float kv = conv_silu_step(row_qkv, qkv_h_dim + h * D + i);
            const float vv = conv_silu_step(row_qkv, 2 * qkv_h_dim + h * D + i);
            q_sh[i] = qv;
            k_sh[i] = kv;
            v_sh[i] = vv;
            q_sq += qv * qv;
            k_sq += kv * kv;
            g_sh[i] = expf(-decay_rate * softplus_f(row_a[h * D + i] + dt_bias[h * D + i]));
        }
        const float q_inv = rsqrtf(block_reduce_sum(q_sq, red) + 1e-6f) * q_scale;
        __syncthreads();
        const float k_inv = rsqrtf(block_reduce_sum(k_sq, red) + 1e-6f);
        for (int i = tid; i < D; i += blockDim.x) {
            q_sh[i] *= q_inv;
            k_sh[i] *= k_inv;
        }
        __syncthreads();

        const float beta = 1.0f / (1.0f + expf(-row_b[h]));
        float y_sq = 0.0f;
        for (int j = tid; j < D; j += blockDim.x) {
            float kv_mem = 0.0f;
            for (int i = 0; i < D; ++i) {
                const float s_val = gdn_state_load(ssm_state, s_base + static_cast<int64_t>(i) * D + j, BF16) * g_sh[i];
                kv_mem = fmaf(s_val, k_sh[i], kv_mem);
            }
            const float delta = (v_sh[j] - kv_mem) * beta;
            float y_j = 0.0f;
            for (int i = 0; i < D; ++i) {
                const float s_val = gdn_state_load(ssm_state, s_base + static_cast<int64_t>(i) * D + j, BF16) * g_sh[i];
                const float s_new = fmaf(k_sh[i], delta, s_val);
                gdn_state_store(ssm_state, s_base + static_cast<int64_t>(i) * D + j, s_new, BF16);
                y_j = fmaf(s_new, q_sh[i], y_j);
            }
            v_sh[j] = y_j;
            y_sq += y_j * y_j;
        }
        const float y_inv = rsqrtf(block_reduce_sum(y_sq, red) / static_cast<float>(D) + eps);
        __syncthreads();
        for (int j = tid; j < D; j += blockDim.x) {
            const float z_val = row_z[h * D + j];
            row_out[h * D + j] = (v_sh[j] * y_inv * norm_w[j]) * (1.0f / (1.0f + expf(-z_val)));
        }
        __syncthreads();
    }
}

}  // namespace

void kda_forward_f32(const float* qkv_proj, int qkv_stride,
                     const float* z, int z_stride,
                     const float* a, int a_stride,
                     const float* b, int b_stride,
                     const float* conv_w, const float* conv_bias,
                     const float* A_log, const float* dt_bias, const float* norm_w,
                     float* conv_state, float* ssm_state, float* out,
                     int rows, int num_heads, int head_dim, float eps, bool bf16_state, cudaStream_t stream) {
    if (rows <= 0 || num_heads <= 0 || head_dim <= 0)
        throw std::invalid_argument("Invalid KDA recurrence dimensions");
    const size_t smem = (32 + 4 * static_cast<size_t>(head_dim)) * sizeof(float);
    if (smem > 48u * 1024u)
        throw std::invalid_argument("KDA head_dim exceeds static 48 KiB shared-memory budget");
    const int threads = std::min(256, std::max(32, ((head_dim + 31) / 32) * 32));
    if (bf16_state) {
        k_kda_forward<true><<<num_heads, threads, smem, stream>>>(
            qkv_proj, qkv_stride, z, z_stride, a, a_stride, b, b_stride,
            conv_w, conv_bias, A_log, dt_bias, norm_w, conv_state, ssm_state, out,
            rows, num_heads, head_dim, eps);
    } else {
        k_kda_forward<false><<<num_heads, threads, smem, stream>>>(
            qkv_proj, qkv_stride, z, z_stride, a, a_stride, b, b_stride,
            conv_w, conv_bias, A_log, dt_bias, norm_w, conv_state, ssm_state, out,
            rows, num_heads, head_dim, eps);
    }
}

}  // namespace fusionrt::cuda_ops
