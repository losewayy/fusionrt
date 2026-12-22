#pragma once

#include "fusionrt/cuda/kv_view.h"
#include <cuda_runtime.h>
#include "fusionrt/quant_basis.h"
#include "fusionrt/tensor.h"

namespace fusionrt::cuda_ops {

void rope_f32(float* x, int num_heads, int head_dim, int rot_dim, int pos,
              float theta, bool neox, cudaStream_t stream);

void kv_append_f32(const float* k_in, const float* v_in,
                   float* k_cache, float* v_cache,
                   int num_kv_heads, int head_dim, int pos, int max_seq,
                   cudaStream_t stream);

// GatedDeltaNet decode scratch (when supplied): 2*nk*dk + 2*nv*(dv+1) floats.
// bf16_state stores ssm_state as BF16 elements (half the bytes); the recurrence
// still accumulates in FP32 and only the writeback rounds once (RNE).
#define FUSIONRT_GDN_BF16_STATE 1
void fused_gated_deltanet_step_f32(
    const float* qkv_proj,
    const float* z,
    const float* a,
    const float* b,
    const float* conv_w,
    const float* conv_bias,
    const float* A_log,
    const float* dt_bias,
    const float* norm_w,
    float* conv_state,
    float* ssm_state,
    float* out,
    int num_k_heads, int num_v_heads, int dk, int dv,
    float eps, float q_scale, cudaStream_t stream, float* scratch = nullptr, bool tiled_value_heads = false,
    int conv_kernel = 4, bool bf16_state = false, bool sigmoid_output_gate = false);

// Allocate this many floats to enable chunkwise prefill.
size_t gated_deltanet_prefill_scratch_floats(int M, int nk, int nv, int dk, int dv);
// Returns the selected chunked state tile width, or zero for a scalar fallback.
int fused_gated_deltanet_prefill_f32(
    const float* qkv_proj, int qkv_stride,
    const float* z, int z_stride,
    const float* a, int a_stride,
    const float* b, int b_stride,
    const float* conv_w,
    const float* conv_bias,
    const float* A_log,
    const float* dt_bias,
    const float* norm_w,
    float* conv_state,
    float* ssm_state,
    float* out,
    int M, int num_k_heads, int num_v_heads, int dk, int dv,
    float eps, float q_scale, cudaStream_t stream, float* scratch = nullptr, size_t scratch_floats = 0,
    bool tiled_value_heads = false, int conv_kernel = 4, int sm_count = 0, bool bf16_state = false,
    bool sigmoid_output_gate = false);

void unfused_gated_deltanet_step_f32(
    const float* qkv_proj, const float* z, const float* a, const float* b,
    const float* conv_w, const float* conv_bias, const float* A_log, const float* dt_bias,
    const float* norm_w, float* conv_state, float* ssm_state, float* out,
    float* scratch_qkv, float* scratch_y,
    int num_k_heads, int num_v_heads, int dk, int dv,
    float eps, float q_scale, cudaStream_t stream, bool tiled_value_heads = false, int conv_kernel = 4,
    bool bf16_state = false, bool sigmoid_output_gate = false);

// ReplaySSM: compact per-column transition records for one GDN layer.
struct GdnReplayLayerView {
    float* khat;         // [W, nk*dk] normalized keys
    float* delta;        // [W, nv*dv] FP32 correction vectors
    float* alpha;        // [W, nv]    scalar decays
    float* conv_record;  // [W, conv_dim] raw causal-conv inputs
};

// Width-W (W<=8) verification forward from read-only conv_state/ssm_state.
// When y_raw_scratch ([W, nv*dv]) is supplied for dk==dv==128, dispatches the
// split-dv fast path and writes either out (FP32) or out_q8_1 (aligned BlockQ8_1).
void gdn_verify_record_f32(
    const float* qkv_proj, int qkv_stride, const float* z, int z_stride,
    const float* a, int a_stride, const float* b, int b_stride,
    const float* conv_w, const float* conv_bias, const float* A_log, const float* dt_bias,
    const float* norm_w, const float* conv_state, const float* ssm_state,
    float* out, GdnReplayLayerView records,
    int W, int num_k_heads, int num_v_heads, int dk, int dv,
    float eps, float q_scale, bool tiled_value_heads, int conv_kernel, cudaStream_t stream, bool bf16 = false,
    bool sigmoid_output_gate = false, float* y_raw_scratch = nullptr, BlockQ8_1* out_q8_1 = nullptr);

void gdn_replay_fold_f32(
    float* conv_state, float* ssm_state, const GdnReplayLayerView& records,
    const int* commit_columns, int num_k_heads, int num_v_heads, int dk, int dv,
    bool tiled_value_heads, int conv_kernel, cudaStream_t stream, bool bf16 = false);

// Fused Q/K RMSNorm (optional) + RoPE (full or partial) + KV Cache Append
void fused_qk_norm_rope_kv_append_f32(
    float* q,
    float* k,
    const float* v,
    const float* q_norm_w,
    const float* k_norm_w,
    void* k_cache,
    void* v_cache,
    int num_q_heads, int num_kv_heads, int head_dim, int rot_dim,
    const int* pos_dev, int pos_host, int max_seq,
    float theta, float eps, bool neox, cudaStream_t stream, const float* rotary_factors = nullptr,
    DType kv_dtype = DType::F32, CudaKvView cache = {}, bool v_norm = false);

struct CudaMultimodalRope {
    const int32_t* positions = nullptr;  // [M, 4], temporal/height/width/unused.
    int offset = 0;                     // Text RoPE position minus its physical KV index.
    int temporal_pairs = 0, height_pairs = 0, width_pairs = 0;
};

struct CudaPagedDecodeRow {
    uint8_t** pages;
    int position;
    int length;  // Includes the token being appended.
    int splits;  // Effective Split-K count for this row.
};

struct CudaPagedDecodeBatch {
    const CudaPagedDecodeRow* rows = nullptr;  // Device pointer, in activation row order.
    int count = 1;
    int q_stride = 0;
};

void batched_qk_norm_rope_kv_append_f32(
    float* q,
    float* k,
    const float* v,
    const float* q_norm_w,
    const float* k_norm_w,
    void* k_cache,
    void* v_cache,
    int M, int num_q_heads, int num_kv_heads, int head_dim, int rot_dim,
    int start_pos, int max_seq, float theta, float eps, bool neox, cudaStream_t stream,
    int q_row_stride = 0, int k_row_stride = 0, int v_row_stride = 0,
    const float* rotary_factors = nullptr, DType kv_dtype = DType::F32, CudaKvView cache = {}, bool v_norm = false,
    const int* start_dev = nullptr, CudaMultimodalRope mrope = {}, const CudaPagedDecodeRow* decode_rows = nullptr);

void fused_bias_qk_norm_rope_kv_append_f32(
    float* q, float* k, const float* v, const float* q_norm_w, const float* k_norm_w,
    const float* q_bias, const float* k_bias, const float* v_bias, bool write_k,
    void* k_cache, void* v_cache, int M, int num_q_heads, int num_kv_heads, int head_dim, int rot_dim,
    int start_pos, const int* start_dev, float theta, float eps, bool neox, cudaStream_t stream,
    int q_row_stride, int k_row_stride, int v_row_stride, const float* rotary_factors, DType kv_dtype,
    CudaKvView cache, bool v_norm, CudaMultimodalRope mrope = {}, const CudaPagedDecodeRow* decode_rows = nullptr);

struct GqaDecodeLaunch {
    int splits, populated_splits, keys_per_tile;
    bool grouped;
};

GqaDecodeLaunch gqa_splitk_decode_f32(
    const float* q,
    const void* k_cache,
    const void* v_cache,
    float* out,
    float* partial_out,
    float* partial_ml,
    int num_q_heads, int num_kv_heads, int head_dim,
    const int* kv_len_dev, int kv_len_host, int max_seq,
    float scale, int max_splits, cudaStream_t stream, bool fixed_splits = false,
    DType kv_dtype = DType::F32, BlockQ8_1* q8_out = nullptr, const float* gate = nullptr, CudaKvView cache = {},
    int sliding_window = 0, CudaPagedDecodeBatch batch = {}, const float* attn_sinks = nullptr);

int gqa_paged_decode_row_splits(int q_heads, int kv_heads, int head_dim, int length,
                               int split_capacity, CudaKvView cache, int sliding_window);

void gqa_prefill_causal_f32(
    const float* q,
    const void* k_cache,
    const void* v_cache,
    float* out,
    int M, int num_q_heads, int num_kv_heads, int head_dim,
    int start_pos, int max_seq, float scale, cudaStream_t stream,
    int q_row_stride = 0, DType kv_dtype = DType::F32, CudaKvView cache = {}, int sliding_window = 0,
    bool causal = true, const int* image_bounds = nullptr, const float* attn_sinks = nullptr);

void gqa_prefill_online_f32(const float* q, int q_stride, CudaKvView cache, float* out,
                            int rows, int q_heads, int kv_heads, int head_dim,
                            int start_pos, float scale, cudaStream_t stream, int sliding_window = 0,
                            const int* image_bounds = nullptr, const void* k_cache = nullptr,
                            const void* v_cache = nullptr, int max_seq = 0, bool causal = true);

void mla_attention_f32(const float* q, const float* kv, const float* kv_norm,
                       const Tensor& k_b, const Tensor& v_b, const float* frequencies,
                       float* q_absorbed, float* latent_out, float* out, CudaKvView cache,
                       int rows, int heads, int head_dim, int start_pos, const int* pos_dev,
                       float eps, float scale, float rotary_amplitude, cudaStream_t stream);

size_t mla_attention_splitk_workspace_bytes(int rows, int heads, int rank, int splits);
void mla_attention_splitk_f32(const float* q, const float* kv, const float* kv_norm,
                             const Tensor& k_b, const Tensor& v_b, const float* frequencies,
                             float* q_absorbed, float* latent_out, float* out, CudaKvView cache,
                             int rows, int heads, int head_dim, int start_pos, const int* pos_dev,
                             float eps, float scale, float rotary_amplitude,
                             int splits, float* split_workspace, cudaStream_t stream);

}  // namespace fusionrt::cuda_ops
