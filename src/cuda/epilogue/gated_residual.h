#pragma once
#ifdef FUSIONRT_ENABLE_CUDA
#include <cuda_runtime_api.h>

#include <cstdint>
#include <vector>

#include "fusionrt/types.h"

namespace fusionrt::cuda_ops {

// 1. Expand single embedding stream x_in[M, H] -> S-stream residual x_streams[M, S, H]
//    Each stream s in [0, S) receives x_in (or scaled by optional init_scale[S], default 1.0).
void gated_residual_expand_f32(const float* x_in, float* x_streams,
                               const float* init_scale,
                               int M, int S, int H, cudaStream_t stream);
void gated_residual_expand_bf16(const float* x_in, uint16_t* x_streams,
                                const float* init_scale,
                                int M, int S, int H, cudaStream_t stream);

// 2. Pre-sublayer Gated Residual Mix (O(1) fused per token):
//    Given x_streams[M, S, H], computes RMSNorm per stream with preserved offset norm (1.0f + norm_w[h])
//    when offset_norm == true (never pre-fold 1+w into low-bit weights!), otherwise norm_w[h].
//    Applies per-token stream weights alpha_pre[M, S] to produce the single sublayer input:
//      sublayer_in[m, h] = sum_{s=0..S-1} alpha_pre[m, s] * norm_x[m, s, h]
//    Note: alpha_pre may be computed dynamically from low-rank gate projections outside or passed directly.
//    If norm_w == nullptr, skips RMSNorm (identity).
void gated_residual_pre_mix_f32(const float* x_streams, const float* norm_w,
                                const float* alpha_pre, float* sublayer_in,
                                int M, int S, int H, float eps, bool offset_norm,
                                cudaStream_t stream);

// 3. Post-sublayer Gated Residual Combine (O(1) fused per token):
//    Updates S-stream residual out-of-place or in-place safely:
//      x_out[m, s, h] = sum_{j=0..S-1} H_res[m, s, j] * x_in[m, j, h] + beta_post[m, s] * sublayer_out[m, h]
//    Requires S <= 8 (registers hold all S values per (m, h) so x_out == x_in in-place is 100% race-free!).
void gated_residual_combine_f32(const float* x_in, const float* sublayer_out,
                                const float* H_res, const float* beta_post,
                                float* x_out, int M, int S, int H, cudaStream_t stream);

// 4. Final HC Mixer:
//    Reduces S-stream x_streams[M, S, H] into sample_hidden[M, H] using weights final_w[S]
//    (or uniform 1/S when final_w == nullptr), WITHOUT modifying x_streams (so MTP conditioning
//    continues to read the exact pre-mixer S-stream residual!).
void gated_residual_final_mix_f32(const float* x_streams, const float* final_w,
                                  float* sample_hidden, int M, int S, int H, cudaStream_t stream);

// Qwen4Exp HyperConnection + PLE + MTP-HC primitives (exact upstream qwen4exp.cpp math):
// 1. Grouped RMSNorm across hc streams: x[M, hc, H], w[hc, H] (pre-folded 1+gamma) -> out[M, hc*H]
void hc_grouped_rmsnorm_f32(const float* x, const float* w, float* out,
                            int M, int hc, int H, float eps, cudaStream_t stream);
void hc_grouped_rmsnorm_bf16_to_f32(const uint16_t* x, const float* w, float* out,
                                    int M, int hc, int H, float eps, cudaStream_t stream);

// 2. Scale combined [lo(n_lo), inject(hc)] by 1/hc, apply SiLU to lo -> lo_silu[M, n_lo] & inject_out[M, hc]
//    If inject_out == nullptr, treats input as [M, n_lo] only (output_hc_down path).
void hc_scale_silu_split_f32(const float* lo_inject, float* lo_silu, float* inject_out,
                             int M, int n_lo, int hc, float scale, cudaStream_t stream);

// 3. Pre-sublayer gated mean: out[m, h] = (1/hc) * sum_c xn[m, c, h] * sigmoid(gate[m, c, h])
void hc_pre_gated_mean_f32(const float* xn, const float* gate, float* out,
                           int M, int hc, int H, cudaStream_t stream);

// 4. Post-sublayer residual inject (in-place on res_hc):
//    res_hc[m, c, h] += block_out[m, h] * (2.0f * sigmoid(inject[m, c]))
void hc_post_inject_f32(float* res_hc, const float* block_out, const float* inject,
                        int M, int hc, int H, cudaStream_t stream);
void hc_post_inject_bf16(uint16_t* res_hc, const float* block_out, const float* inject,
                         int M, int hc, int H, cudaStream_t stream);

// The fused mix reconstructs the normalized value using the original, rounded
// residual and one inverse RMS per stream, instead of materializing FP32 rows.
struct HcReadRows {
    const float* residual = nullptr;     // [rows, streams, width] (when FP32)
    const float* norm = nullptr;         // [streams, width]
    const float* inverse_rms = nullptr;  // [rows, streams]
    const uint16_t* residual_bf16 = nullptr; // [rows, streams, width] (when BF16)
};

// Optionally apply a preceding sublayer's write before the grouped norm. Both
// preceding inputs are present or both null; injection is already scaled.
void hc_norm_pack_q8_1(float* residual, const float* norm, const float* previous_out,
                       const float* previous_inject, float* inverse_rms, void* packed,
                       int rows, int streams, int width, float eps, cudaStream_t stream);
void hc_norm_pack_q8_1_bf16(uint16_t* residual, const float* norm, const float* previous_out,
                            const float* previous_inject, float* inverse_rms, void* packed,
                            int rows, int streams, int width, float eps, cudaStream_t stream);

// Pack the scaled SiLU of the low-rank rows, and split out the scaled injection.
void hc_scale_silu_pack_q8_1(const float* down, void* packed, float* inject,
                             int rows, int streams, int rank, bool decode, cudaStream_t stream);

// Full groups of eight rows. Preserve the per-tile GEMV reduction order.
void shared_q4a_groups8(const void* packed, const void* weights, float* output,
                        int rows, int n, int k, cudaStream_t stream);
void shared_gate_groups8(const float* input, const float* weights, float* output,
                         int rows, int k, cudaStream_t stream);
void hc_down_groups8(const void* packed, const void* down, float* low, int rows, int channels,
                     int width, cudaStream_t stream);
void hc_up_groups8(const void* packed, const void* up, HcReadRows input, float* mixed,
                   int rows, int width, cudaStream_t stream);
void hc_up_mmq_q8_a(const void* packed, const void* up, HcReadRows input, float* mixed,
                     int rows, int width, cudaStream_t stream);
void hc_up_gemv_q8_a(const void* packed, const void* up, HcReadRows input, float* mixed,
                     int width, cudaStream_t stream, int rows = 1);

#ifdef __CUDACC__
__device__ __forceinline__ float hc_normalized_value(HcReadRows input, int row, int stream, int h,
                                                      int streams, int width) {
    const int64_t group = static_cast<int64_t>(row) * streams + stream;
    const float r = input.residual_bf16
        ? __uint_as_float(static_cast<uint32_t>(input.residual_bf16[group * width + h]) << 16)
        : input.residual[group * width + h];
    return r * input.inverse_rms[group] * input.norm[stream * width + h];
}
#endif

// 5. PLE per-stream signed-sqrt-sigmoid gate applied to broadcast value:
//    s[m, c] = dot(key[m, c], query[m, c]) / sqrt(H)
//    g[m, c] = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))
//    gated[m, c, h] = value[m, h] * g[m, c]
void ple_gate_value_f32(const float* key, const float* query, const float* value, float* gated,
                        int M, int hc, int H, cudaStream_t stream);

// 6. PLE causal dilated depthwise conv1d + SiLU + residual add on res_hc[M, C]:
//    conv_w layout is [C, K] (GGUF [K, C] reversed to row-major).
//    conv_state holds trailing (K - 1) * dil rows of C floats and is updated in place.
//    If update_state == false, conv_state is read-only (for speculative verify).
void ple_dilated_conv1d_silu_add_f32(const float* x_norm, const float* conv_w, float* conv_state,
                                     const float* gated, float* res_hc,
                                     int M, int C, int K, int dil, bool update_state,
                                     cudaStream_t stream);
void ple_dilated_conv1d_silu_add_bf16(const float* x_norm, const float* conv_w, float* conv_state,
                                      const float* gated, uint16_t* res_hc,
                                      int M, int C, int K, int dil, bool update_state,
                                      cudaStream_t stream);
void bf16_to_f32_rows(const uint16_t* src, float* dst, int64_t count, cudaStream_t stream);

// 7. MTP HC concat: broadcast e_norm[M, H] across hc streams and concat with h_norm[M, hc, H]
//    -> out[M * hc, 2 * H] where row (m*hc + c) is [e_norm[m, 0..H-1], h_norm[m, c, 0..H-1]].
void mtp_hc_concat_f32(const float* e_norm, const float* h_norm, float* out,
                       int M, int hc, int H, cudaStream_t stream);

// 8. Graph-safe speculative verify QSA indexer block pooling (update_tail=false):
//    reads *pos_dev, combines raw_tail_k[0..tail_len-1] with raw_k[0..M-1],
//    mean-pools complete block_tokens groups, applies optional RMSNorm and RoPE
//    at block_offset + b, and writes pooled_k[block_offset + b] without modifying raw_tail_k.
void qsa_pool_verify_dev_f32(const float* raw_k, float* pooled_k, const float* raw_tail_k,
                             const float* norm_w, const int* pos_dev, int M, int block_tokens,
                             int index_dim, int rope_dim, float eps, bool offset_norm,
                             float rope_theta, cudaStream_t stream);

// hc8: symmetric int8 Hyper-Connection weights with one fp16 scale per row.
// The layout is interchangeable with the FP32 gated-residual inputs, so the
// compact path never changes the surrounding residual-stream math.
struct Hc8Rows {
    std::vector<int8_t> q;        // rows * cols, row-major
    std::vector<uint16_t> scale;  // rows fp16 scales
    int rows = 0;
    int cols = 0;
};

inline float hc8_value(int8_t quant, uint16_t scale_bits) {
    return static_cast<float>(quant) * fp16_to_fp32(scale_bits);
}

// Host-side quantize/read primitives (used by the loader and differential tests).
Hc8Rows hc8_quantize_rows(const float* values, int rows, int cols);
void hc8_dequantize_row(const Hc8Rows& weights, int row, float* out);

// Fused hc8 gated-residual combine, numerically matching gated_residual_combine_f32:
//   x_out[m, s, h] = sum_j hc8(H_res[m, s, j]) * x_in[m, j, h] + beta_post[m, s] * sublayer_out[m, h]
// Requires S <= 8; x_out may alias x_in (all S source streams load first).
void gated_residual_combine_hc8_f32(const float* x_in, const float* sublayer_out,
                                    const int8_t* H_res_q, const uint16_t* H_res_scale,
                                    const float* beta_post, float* x_out,
                                    int M, int S, int H, cudaStream_t stream);

}  // namespace fusionrt::cuda_ops
#endif
