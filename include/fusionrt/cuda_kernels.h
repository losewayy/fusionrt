#pragma once

#include "fusionrt/cuda_backend.h"
#include "fusionrt/quant_basis.h"
#include "fusionrt/tensor.h"

#include <utility>

namespace fusionrt::cuda_ops {

void layernorm_f32(const float* x, const float* weight, const float* bias, float* out,
                   int rows, int cols, float eps, cudaStream_t stream);
void rope_2d_f32(float* x, int height, int width, int heads, int dim, float theta,
                 cudaStream_t stream, bool vision_layout = false);
void vision_activation_f32(float* x, int count, bool gelu, bool quick_gelu, cudaStream_t stream);
void vision_merge_f32(const float* x, float* out, int height, int width, int cols, int merge,
                      bool average, cudaStream_t stream);
void clamp_f32(const float* x, float* out, int count, float lo, float hi, cudaStream_t stream);
void vision_standardize_f32(float* x, const float* bias, const float* scale, int rows, int cols, cudaStream_t stream);

// -----------------------------------------------------------------------------
// Unfused Baseline Kernels (for differential & ablation benchmarking)
// -----------------------------------------------------------------------------
void rmsnorm_f32(const float* x, const float* weight, float* y,
                 int rows, int cols, float eps, cudaStream_t stream);
void rmsnorm_mix_f32(const float* x, const float* weight, float* inout, int rows, int cols,
                     float eps, float input_scale, float output_scale, cudaStream_t stream);
void rmsnorm_residual_f32(const float* x, const float* weight, const float* residual, float* out,
                          int rows, int cols, float eps, float output_scale, cudaStream_t stream);

void linear_f32(const float* x, const float* w, float* y,
                int M, int N, int K, cudaStream_t stream);

// Mixed-precision linear: F32 activations, F16/BF16 weights -> F32 outputs (supports M >= 1)
void linear_w_f16_f32(const float* x, const uint16_t* w, float* y,
                      int M, int N, int K, cudaStream_t stream);

void linear_w_bf16_f32(const float* x, const uint16_t* w, float* y,
                       int M, int N, int K, cudaStream_t stream);

void linear_q8_0_unfused(const float* x, const void* w_q8, float* y,
                         int M, int N, int K, void* scratch_f32_w, cudaStream_t stream);

void linear_q4_0_unfused(const float* x, const void* w_q4, float* y,
                         int M, int N, int K, void* scratch_f32_w, cudaStream_t stream);

void rope_f32(float* x, int num_heads, int head_dim, int rot_dim, int pos,
              float theta, bool neox, cudaStream_t stream);

void kv_append_f32(const float* k_in, const float* v_in,
                   float* k_cache, float* v_cache,
                   int num_kv_heads, int head_dim, int pos, int max_seq,
                   cudaStream_t stream);

void scale_f32(float* x, int n, float scale, cudaStream_t stream);
void gemma_ple_gate_f32(const float* gate, const float* inputs, float* out,
                       int rows, int width, int input_stride, int input_offset, cudaStream_t stream);
void gemma_ple_gate_q8_1(const float* gate, const float* inputs, void* out,
                        int rows, int width, int input_stride, int input_offset, cudaStream_t stream);
void softcap_f32(float* x, int n, float cap, cudaStream_t stream);
void geglu_f32(const float* gate, const float* up, float* out, int64_t n, cudaStream_t stream);
void geglu_interleaved_f32(const float* gate_up, float* out, int rows, int inter_dim, cudaStream_t stream);
void geglu_interleaved_q8_1(const float* gate_up, void* q8_out, int M, int inter_dim, cudaStream_t stream);
void swiglu_f32(const float* gate, const float* up, float* out, int64_t n, cudaStream_t stream);
void swiglu_interleaved_f32(const float* gate_up, float* out, int rows, int inter_dim, cudaStream_t stream);
// Q8_1 buffers must be 16-byte aligned, with one block per 32 columns.
void quantize_x_q8_1(const float* x, const float* res_b, const float* norm_w, float* res_out,
                     void* q8_out, int M, int K, float eps, cudaStream_t stream);
void swiglu_interleaved_q8_1(const float* gate_up, void* q8_out, int M, int inter_dim, cudaStream_t stream);
void gemv_q4_a_q8_1(const void* x_q8, const void* w_q4_a, float* y, int N, int K, cudaStream_t stream,
                   GemvGeometry geometry = {});
void gemv_q8_a_q8_1(const void* x_q8, const void* w_q8_a, float* y, int N, int K, cudaStream_t stream,
                   GemvGeometry geometry = {});
void gemv_q6_k_q8_1(const void* x_q8, const void* w_q6_k, float* y, int N, int K, cudaStream_t stream,
                   GemvGeometry geometry = {});
void gemv_q4_k_q8_1(const void* x_q8, const void* w_q4_k, float* y, int N, int K, cudaStream_t stream,
                   GemvGeometry geometry = {});
void gemv_q4_ka_q8_1(const void* x, const void* w, float* y, int N, int K, cudaStream_t stream,
                     GemvGeometry geometry = {});
void gemv_q6_a_q8_1(const void* x, const void* w, float* y, int N, int K, cudaStream_t stream,
                     GemvGeometry geometry = {});
void gemv_q5_ka_q8_1(const void* x, const void* w, float* y, int N, int K, cudaStream_t stream,
                      GemvGeometry geometry);
void gemv_batched_q5_ka_q8_1(const void* x, const void* w, float* y, int M, int N, int K,
                              cudaStream_t stream, GemvGeometry geometry);
void linear_q5_ka_f32(const float* x, const void* w, float* y, int M, int N, int K, cudaStream_t stream);
void gemv_q5_k_q8_1(const void* x_q8, const void* w_q5_k, float* y, int N, int K, cudaStream_t stream,
                   GemvGeometry geometry = {});

bool gemv_batched_q8_1(const void* x, const void* w, DType dtype, float* y, int M, int N, int K,
                       cudaStream_t stream, GemvGeometry geometry, bool cache_activations);
bool gemv_batched_q8_1(const void* x, const void* w, DType dtype, float* y, int M, int N, int K,
                       cudaStream_t stream, GemvGeometry geometry, bool cache_activations, bool& used_mma);
bool gemv_batched_q8_1_indexed(const void* x, const void* w, DType dtype, const int32_t* row_ids,
                               float* y, int M, int N, int K, cudaStream_t stream);

// Small packed-weight projection with explicit Q8_1 activation precision.
// Returns false for unsupported types or shapes, without writing the output.
bool supports_packed_gemv_q8_1(DType dtype);
bool packed_gemv_q8_1(const void* x, const void* w, DType dtype, float* y, int M, int N, int K,
                      cudaStream_t stream, GemvGeometry geometry = {});

bool project_q4_a_and_q8_a(const void* x, const void* q4, const void* q8, float* y4, float* y8,
                          int M, int N4, int N8, int K, cudaStream_t stream, GemvGeometry geometry);

void mmq_q4_a_q8_1(const void* x_q8, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw = {});
// Q8_A, Q6_K and Q6_A MMQ require nonnegative M and N. An empty output is a no-op.
// Nonempty calls require a positive K divisible by 256 and contiguous device
// buffers aligned to 16 bytes for Q8_1, Q6_A and Q8_A, 2 bytes for Q6_K, and
// 4 bytes for FP32 output. Invalid inputs or a grid exceeding CUDA limits throw.
void mmq_q8_a_q8_1(const void* x_q8, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw = {});
void mmq_q6_k_q8_1(const void* x_q8, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw = {});
void mmq_q4_k_q8_1(const void* x_q8, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw = {});
void mmq_q4_ka_q8_1(const void* x, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw = {});
void mmq_q6_a_q8_1(const void* x, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw = {});
void mmq_q5_ka_q8_1(const void* x, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw);
void mmq_q5_k_q8_1(const void* x_q8, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw = {});
void mmq_tuned_q8_1(const void* x, const void* w, DType dtype, float* y, int M, int N, int K,
                    cudaStream_t stream, const CostHardware& hw, CudaArena* scratch);
std::vector<std::pair<unsigned, int>> mmq_calibration_candidates(DType type, int m);
void launch_mmq_calibration_candidate(DType type, unsigned id, const void* x_q8, const void* w, float* y,
                                      int m, int n, int k, cudaStream_t stream);
// The first inter_dim weight rows are gate and the next inter_dim are up.
void mmq_gated_q8_1(const void* x_q8, const void* w, DType weight_dtype, void* out_q8,
                     int M, int inter_dim, int K, bool geglu, cudaStream_t stream);
void add_residual_f32(const float* a, const float* b, float* out, int n, cudaStream_t stream);
// WDDM input handoff: a single thread publishes a monotonic sequence into
// host-mapped pinned memory with a system-scope fence, so the host can spin on
// the word instead of paying a kernel-mode cudaEventSynchronize per MoE layer.
void moe_doorbell_signal(unsigned int* device_word, unsigned int seq, cudaStream_t stream);
void add_bias_f32(float* out, const float* bias, int rows, int cols, int stride, cudaStream_t stream);
void add_rmsnorm_f32(const float* a, const float* b, const float* norm_w,
                     float* res_out, float* norm_out, int rows, int cols, float eps, cudaStream_t stream);
void fused_add_rmsnorm_linear_q4_a(const float* a, const float* b, const float* norm_w,
                                   const void* weight_q4_a, float* res_out, float* y,
                                   int N, int K, float eps, cudaStream_t stream);
void fused_add_rmsnorm_linear_q8_a(const float* a, const float* b, const float* norm_w,
                                   const void* weight_q8_a, float* res_out, float* y,
                                   int N, int K, float eps, cudaStream_t stream);
void split_q_gate_f32(const float* q_full, float* q_out, float* gate_out, int M, int num_q_heads, int head_dim, cudaStream_t stream, int src_row_stride = 0);
void apply_row_sigmoid_gate_f32(float* values, const float* gate, int rows, int cols, cudaStream_t stream);
void scale_moe_routes_f32(float* weights, const int* indices, const float* scales, int n, cudaStream_t stream);
void apply_sigmoid_gate_f32(float* attn_out, const float* gate, int n, cudaStream_t stream);
void scale_query_irope_f32(float* q, int rows, int q_dim, int q_stride, int start_pos, const int* pos_dev,
                           float attn_scale, float floor_scale, cudaStream_t stream);

inline constexpr int kArgmaxParts = 128;
inline constexpr size_t kArgmaxScratchBytes = kArgmaxParts * (sizeof(float) + sizeof(int32_t));

// When pos is supplied, out_idx[0] is the next input token and the optional
// history occupies out_idx[1..history_size], indexed by the current position.
void argmax_f32(const float* x, int n, int32_t* out_idx, cudaStream_t stream,
                 void* scratch = nullptr, int* pos = nullptr, int* kv_len = nullptr, int history_size = 0);
void argmax_probability_f32(const float* x, int n, const int32_t* idx, float* probability,
                            float* scratch, cudaStream_t stream);

inline constexpr int kTopKMax = 256;
inline constexpr int kTopKParts = 64;
inline constexpr int kTopKMaxRepeatWindow = 256;
inline constexpr size_t kTopKScratchBytes = kTopKParts * kTopKMax * (sizeof(float) + sizeof(int32_t));
inline constexpr size_t topk_batch_scratch_bytes(int rows, int k) {
    return static_cast<size_t>(rows) * static_cast<size_t>(kTopKParts) * static_cast<size_t>(k) *
           (sizeof(float) + sizeof(int32_t));
}
void topk_f32(const float* x, int n, int k, float* out_values, int32_t* out_indices,
              cudaStream_t stream, void* scratch = nullptr);
// Batched GPU Top-K across `rows` rows of length `n` with optional fused
// completion presence_penalty mask (`presence_mask[id] != 0`), sliding-window
// repeat_penalty (`repeat_ids[0..repeat_hist_len-1]` + `extra_seen_ids`),
// and up to `rows - 1` speculative prefix tokens (`extra_seen_ids[0..row-1]`).
void topk_batch_f32(const float* x, int rows, int n, int k, float* out_values, int32_t* out_indices,
                    cudaStream_t stream, void* scratch = nullptr,
                    const uint8_t* presence_mask = nullptr, float presence_penalty = 0.0f,
                    const int32_t* extra_seen_ids = nullptr, int extra_seen_count = -1,
                    const int32_t* row_map = nullptr,
                    const int32_t* repeat_ids = nullptr, int repeat_hist_len = 0,
                    int repeat_window_size = 0, float repeat_penalty = 1.0f);
// Maps *dev_token through optional row_map[0..map_len-1] in place on device and
// optionally records the mapped token into *out_slot (for device-chained drafting).
void map_token_id_i32(int32_t* dev_token, const int32_t* row_map, int map_len,
                      int32_t* out_slot, cudaStream_t stream);
// Computes normalized post-chain distribution (temperature, top_p, min_p) from
// descending top-k scores/ids on device, draws one token with SplitMix64(seed),
// writes out_probs[0..k-1], *out_token, optional *out_next_arg, and optional *out_conf.
void sample_from_topk_f32(const float* in_vals, const int32_t* in_ids, int k,
                          float temperature, float top_p, float min_p, uint64_t seed,
                          float* out_probs, int32_t* out_token, int32_t* out_next_arg,
                          float* out_conf, cudaStream_t stream);

// GPU embedding lookup supporting F32, F16, BF16, Q8_0, Q4_0 tables -> F32 [M, hidden]
void blockwise_hadamard_f32(const float* x, const int8_t* signs, float* out, int rows, int cols,
                            int block, cudaStream_t stream, bool inverse = false,
                            int head_dim = 0, int key_heads = 0);
void fused_rmsnorm_hadamard_f32(const float* x, const float* weight, const int8_t* signs, float* out,
                               int rows, int cols, int block, float eps, cudaStream_t stream);

void blockwise_hadamard_q8_1(const float* x, const int8_t* signs, void* q8_out, int rows, int cols,
                             int block, cudaStream_t stream, bool inverse, int head_dim, int key_heads);
void fused_rmsnorm_hadamard_q8_1(const float* x, const float* weight, const int8_t* signs, void* q8_out,
                                 int rows, int cols, int block, float eps, cudaStream_t stream);

void codec_gemv_f32(const float* x, const void* weight, DType dtype, float* out,
                     int rows, int out_cols, int in_cols, cudaStream_t stream);
constexpr size_t codec_verify_scratch_bytes(int rows, int cols) {
    if (rows < 2 || rows > 8) return 0;
    const int padded = rows == 2 ? 2 : rows <= 4 ? 4 : 8;
    return static_cast<size_t>(cols / 32) * 9 * padded * sizeof(int32_t);
}
void codec_gemv_q8_1(const void* x, const void* weight, DType dtype, float* out,
                     int M, int N, int K, cudaStream_t stream, int* verification_scratch,
                     const float* quantize_rows = nullptr, bool reuse_activation = false);
void hadamard_pack_decode_q8(const float* x, const float* norm, const int8_t* signs, int32_t* packed,
                             int rows, int cols, int block, float eps, int head_dim, int key_heads,
                             const Q8ActivationSpec& spec, cudaStream_t stream);
void ptq_gemv_packed_decode_q8(const int32_t* packed, const void* weights, float* out,
                              int M, int N, int K, cudaStream_t stream);
void ptq_gemv_planar_q8(const int32_t* packed, const void* weights, float* out,
                        int M, int N, int K, cudaStream_t stream, GemvGeometry geometry = {4, 2});
// Four records per K32, each [low Q8 word, high Q8 word, negative integer sum, FP32 scale bits].
constexpr size_t ptq_decode_activation_bytes(int K) {
    return static_cast<size_t>(K / 32) * 4 * 4 * sizeof(int32_t);
}
void hadamard_pack_ptq_decode(const float* x, const float* norm, const int8_t* signs, void* out,
                              int K, int block, float eps, int head_dim, int key_heads, cudaStream_t stream);
bool try_gated_pack_ptq_decode(const float* gate_up, const int8_t* signs, void* out, int K, int block,
                                int head_dim, int key_heads, bool gelu, cudaStream_t stream);
bool try_add_rmsnorm_pack_ptq_decode(const float* a, const float* b, const float* norm, float* residual,
                                     const int8_t* signs, void* out, int K, int block, float eps,
                                     int head_dim, int key_heads, cudaStream_t stream);
void ptq_gemv_soa(const void* x_q8, const void* w, float* y, int N, int K, cudaStream_t stream);
struct alignas(16) BlockQ8MmqD4 {
    int32_t qs[4][8];
    float scales[4];
};
static_assert(sizeof(BlockQ8MmqD4) == 144);
// K-major packs D4 records as [K / 128, M], instead of [M, K / 128].
void hadamard_pack_mmq_q8(const float* x, const float* norm, const int8_t* signs, BlockQ8MmqD4* out,
                          int rows, int cols, int block, float eps, int head_dim, int key_heads,
                          cudaStream_t stream, bool k_major = false);
void ptq_mmq_d4_k_major(const BlockQ8MmqD4* x, const void* w, float* y, int M, int N, int K,
                        cudaStream_t stream, const CostHardware& hw, CudaArena* scratch);
bool mxfp4_native_enabled();
bool mxfp4_native_supported();
size_t mxfp4_native_weight_bytes(int N, int K);
void pack_mxfp4_native_weights(const void* weight, void* packed, int N, int K, cudaStream_t stream);
// Rounds activations to MXFP4 before MMA. Returns false on unsupported configurations.
bool try_mxfp4_native_q8_1(const void* x, const void* weight, float* out, int M, int N, int K,
                          CudaArena& scratch, cudaStream_t stream, const void* prepacked = nullptr);
bool nvfp4_native_supported();
bool try_nvfp4_native_f32(const float* x, const float* norm_w, const void* w, DType w_dtype, float* y,
                          int M, int N, int K, float eps, CudaArena& scratch, cudaStream_t stream);
void codec_mmq_q8_1(const void* x, const void* weight, DType dtype, float* out,
                     int M, int N, int K, cudaStream_t stream, const CostHardware& hw = {},
                     Q8Layout layout = Q8Layout::LegacyAoS);
void codec_dequant_tile_f16(const void* weight, DType dtype, uint16_t* out,
                             int first_row, int rows, int cols, cudaStream_t stream, float weight_scale = 1.f);

void embed_lookup_f32(const void* emb_table, DType table_dtype,
                      const int32_t* token_ids_dev, float* out,
                      int M, int hidden, int vocab_size, cudaStream_t stream, int* invalid_token = nullptr);

// -----------------------------------------------------------------------------
// Fused Hardware-Focused Kernels (sm_120)
// -----------------------------------------------------------------------------

// Fusion 1: Fused Pre-Norm (RMSNorm) + Linear GEMV/GEMM (supports arbitrary M >= 1, F32/F16/BF16/Q8_0/Q4_0)
void fused_rmsnorm_linear_f32(const float* x, const float* norm_w, const float* weight,
                              float* y, int M, int N, int K, float eps, cudaStream_t stream);

void fused_rmsnorm_linear_f16(const float* x, const float* norm_w, const uint16_t* weight_f16,
                              float* y, int M, int N, int K, float eps, cudaStream_t stream);

void fused_rmsnorm_linear_bf16(const float* x, const float* norm_w, const uint16_t* weight_bf16,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream);

void fused_rmsnorm_linear_q8_0(const float* x, const float* norm_w, const void* weight_q8,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream);

void fused_rmsnorm_linear_q4_0(const float* x, const float* norm_w, const void* weight_q4,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream);

void fused_rmsnorm_linear_q4_1(const float* x, const float* norm_w, const void* weight_q4_1,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream);

void fused_rmsnorm_linear_q4_k(const float* x, const float* norm_w, const void* weight_q4_k,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream);

void fused_rmsnorm_linear_q6_k(const float* x, const float* norm_w, const void* weight_q6_k,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream);

void fused_rmsnorm_linear_q4_a(const float* x, const float* norm_w, const void* weight_q4_a,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream);

void fused_rmsnorm_linear_q8_a(const float* x, const float* norm_w, const void* weight_q8_a,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream);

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

// ReplaySSM: compact per-column transition records for one GDN layer. The verify
// forward runs from a read-only S0 and writes these instead of mutating state; the
// fold then collapses the accepted prefix in closed form. Each buffer holds W rows.
struct GdnReplayLayerView {
    float* khat;         // [W, nk*dk] normalized keys
    float* delta;        // [W, nv*dv] FP32 correction vectors
    float* alpha;        // [W, nv]    scalar decays
    float* conv_record;  // [W, conv_dim] raw causal-conv inputs
};

// Width-W (W<=8) verification forward from read-only conv_state/ssm_state. Writes the
// gated readout to out [W, nv*dv] and the transition records; never overwrites S0.
void gdn_verify_record_f32(
    const float* qkv_proj, int qkv_stride, const float* z, int z_stride,
    const float* a, int a_stride, const float* b, int b_stride,
    const float* conv_w, const float* conv_bias, const float* A_log, const float* dt_bias,
    const float* norm_w, const float* conv_state, const float* ssm_state,
    float* out, GdnReplayLayerView records,
    int W, int num_k_heads, int num_v_heads, int dk, int dv,
    float eps, float q_scale, bool tiled_value_heads, int conv_kernel, cudaStream_t stream, bool bf16 = false,
    bool sigmoid_output_gate = false);
// FP32 accumulation throughout; state write-back uses a single RNE round to StateT
// (FP32 today; Track 3 plugs in BF16 storage through the same template). Convolution
// history becomes tail_{K-1}(source.conv || conv_record[0:m]). Graph-friendly: m is a
// device scalar, so this launches inside a captured commit graph without host blocking.
void gdn_replay_fold_f32(
    float* conv_state, float* ssm_state, const GdnReplayLayerView& records,
    const int* commit_columns, int num_k_heads, int num_v_heads, int dk, int dv,
    bool tiled_value_heads, int conv_kernel, cudaStream_t stream, bool bf16 = false);

// Fusion 3: Fused Q/K RMSNorm (optional) + RoPE (full or partial) + KV Cache Append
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

// A layer's device-side binding for one independent decode row. Only the
// page-table pointer varies; page layout and dtype are shared across the batch.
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

// Batched Q/K Norm + RoPE + KV Cache Append. Without decode_rows, M rows are
// consecutive prompt positions in one sequence, as in the prefill path.
void batched_qk_norm_rope_kv_append_f32(
    float* q,                // [M, num_q_heads, head_dim]
    float* k,                // [M, num_kv_heads, head_dim]
    const float* v,          // [M, num_kv_heads, head_dim]
    const float* q_norm_w,   // [head_dim] (nullable)
    const float* k_norm_w,   // [head_dim] (nullable)
    void* k_cache,           // [max_seq, num_kv_heads, head_dim]
    void* v_cache,           // [max_seq, num_kv_heads, head_dim]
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

// Fusion 4: Fused W4/Q8 Dequantize-GEMV/GEMM (supports arbitrary M >= 1)
void fused_gemv_q8_0(const float* x, const void* w_q8, float* y,
                     int M, int N, int K, cudaStream_t stream);

void fused_gemv_q4_0(const float* x, const void* w_q4, float* y,
                     int M, int N, int K, cudaStream_t stream);

void linear_repacked_k_f32(const float* x, const void* w, DType dtype, float* y,
                           int M, int N, int K, cudaStream_t stream);
void linear_q2_k_f32(const float* x, const void* w, float* y,
                     int M, int N, int K, cudaStream_t stream, bool allow_wmma = true);
void fused_gemv_q4_1(const float* x, const void* w_q4_1, float* y,
                     int M, int N, int K, cudaStream_t stream);

void fused_gemv_q4_k(const float* x, const void* w_q4_k, float* y,
                     int M, int N, int K, cudaStream_t stream);

void fused_gemv_q5_k(const float* x, const void* w, float* y, int M, int N, int K, cudaStream_t stream);

void fused_gemv_q6_k(const float* x, const void* w_q6_k, float* y,
                     int M, int N, int K, cudaStream_t stream);

void fused_gemv_q4_a(const float* x, const void* w_q4_a, float* y,
                     int M, int N, int K, cudaStream_t stream);

void fused_gemv_q8_a(const float* x, const void* w_q8_a, float* y,
                     int M, int N, int K, cudaStream_t stream);

void hc_up_pre_gated_mean_q8_a(const float* lo_silu, const float* xn, const void* w_up, float* out,
                               int M, int H, int hc, int K, cudaStream_t stream);

// Prefill cuBLAS FP16 Tensor Core helpers (M >= 16)
void dequantize_to_f16(const void* w, DType dt, uint16_t* out_f16, int N, int K, cudaStream_t stream);
void pack_bf16_gemm_pair(const float* x, const uint16_t* w, uint16_t* x_pair, uint16_t* w_pair,
                         int M, int N, int K, cudaStream_t stream);
void pack_gated_bf16_gemm_pair(const float* x, const uint16_t* w, uint16_t* x_pair, uint16_t* w_pair,
                               int M, int N, int K, const float* input, int stride, int offset, cudaStream_t stream);
void rmsnorm_or_copy_to_f16(const float* x, const float* norm_w, uint16_t* out_f16,
                            int M, int K, float eps, cudaStream_t stream);
void cublas_linear_f16_f32(cublasHandle_t handle, const uint16_t* x_f16, const uint16_t* w_f16,
                           float* y, int M, int N, int K, int output_stride = 0, float alpha = 1.f);

// GQA Flash / Split-K Decode.
// A Q8_1 output requires split scratch (even for one split) and head_dim divisible by 32.
// Contiguous planes are token-major [max_seq, kv_heads, head_dim]. For Q8_0,
// K8V4 and K4V4, each plane has its packed payload first and then one FP16
// scale per 32 channels in the same row order (offset uses max_seq, not live length).
// With batch.rows, output is [B, q_heads, head_dim] FP32, with a single
// shared page layout. Scratch is [B, q_heads, max_splits, head_dim or 2].
// kv_len_host is max(length); kv_len_dev, q8_out and gate must be null.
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

// Batch launch uses max(length) and max(effective splits) for its grid. Each
// row uses its own split count and length to bound reads and reduce partials.
int gqa_paged_decode_row_splits(int q_heads, int kv_heads, int head_dim, int length,
                               int split_capacity, CudaKvView cache, int sliding_window);

// Batched Causal GQA Prefill Attention (M queries at start_pos .. start_pos + M - 1)
void gqa_prefill_causal_f32(
    const float* q,          // [M, num_q_heads, head_dim]
    const void* k_cache,      // [max_seq, num_kv_heads, head_dim]
    const void* v_cache,      // [max_seq, num_kv_heads, head_dim]
    float* out,              // [M, num_q_heads, head_dim]
    int M, int num_q_heads, int num_kv_heads, int head_dim,
    int start_pos, int max_seq, float scale, cudaStream_t stream,
    int q_row_stride = 0, DType kv_dtype = DType::F32, CudaKvView cache = {}, int sliding_window = 0,
    bool causal = true, const int* image_bounds = nullptr, const float* attn_sinks = nullptr);

// Online prefill with FP32 softmax and output accumulation.
// Optional device-side image ranges are [start, end) in absolute KV positions, with -1 for text rows.
// Without cache.pages, k_cache/v_cache use the contiguous plane layout above; cache.dtype is still required.
void gqa_prefill_online_f32(const float* q, int q_stride, CudaKvView cache, float* out,
                            int rows, int q_heads, int kv_heads, int head_dim,
                            int start_pos, float scale, cudaStream_t stream, int sliding_window = 0,
                            const int* image_bounds = nullptr, const void* k_cache = nullptr,
                            const void* v_cache = nullptr, int max_seq = 0, bool causal = true);

// Sparse MoE helper kernels
// The cache has one FP32 plane with rows [normalized latent, rotary key].
void mla_attention_f32(const float* q, const float* kv, const float* kv_norm,
                       const Tensor& k_b, const Tensor& v_b, const float* frequencies,
                       float* q_absorbed, float* latent_out, float* out, CudaKvView cache,
                       int rows, int heads, int head_dim, int start_pos, const int* pos_dev,
                       float eps, float scale, float rotary_amplitude, cudaStream_t stream);

// Workspace is caller-owned and may be null for one split.
size_t mla_attention_splitk_workspace_bytes(int rows, int heads, int rank, int splits);
void mla_attention_splitk_f32(const float* q, const float* kv, const float* kv_norm,
                             const Tensor& k_b, const Tensor& v_b, const float* frequencies,
                             float* q_absorbed, float* latent_out, float* out, CudaKvView cache,
                             int rows, int heads, int head_dim, int start_pos, const int* pos_dev,
                             float eps, float scale, float rotary_amplitude,
                             int splits, float* split_workspace, cudaStream_t stream);

void moe_topk_router_f32(const float* logits, int* topk_idx, float* topk_weight,
                        int num_experts, int top_k, bool norm_topk, cudaStream_t stream,
                        const float* selection_bias = nullptr, bool sigmoid = false, float scale = 1.0f,
                        int groups = 1, int groups_used = 1, int rows = 1);

struct MoeExpertOptions {
    float swiglu_limit = 0.0f;
    float swiglu_alpha = 1.0f;
    float swiglu_up_bias = 0.0f;
    bool scale_input = false;
    const float* gate_up_bias = nullptr;  // [E, 2 * inter]
    const float* down_bias = nullptr;     // [E, hidden]

    bool active() const {
        return swiglu_limit > 0.0f || swiglu_alpha != 1.0f || swiglu_up_bias != 0.0f ||
               scale_input || gate_up_bias != nullptr || down_bias != nullptr;
    }
};

void moe_indexed_swiglu_gemv(
    const float* x, const int* topk_idx, const void* gate_w, DType gate_type,
    const void* up_w, DType up_type, const void* down_w, DType down_type,
    const float* topk_weight, float* out, float* scratch_inter,
    int hidden, int inter, int top_k, int resident, cudaStream_t stream, int first_expert = 0, bool geglu = false,
    const float* gate_scale = nullptr, const float* up_scale = nullptr, const int32_t* expert_to_slot = nullptr,
    int rows = 1, CudaArena* arena = nullptr, MoeExpertOptions expert_opts = {});
void moe_gather_rows(const float* x, const int32_t* routes, float* gathered,
                     int rows, int width, int top_k, cudaStream_t stream);
void moe_merge_residual_f32(const float* gpu, const float* cpu, float* residual, int n,
                            bool add_residual, cudaStream_t stream);
void moe_scatter_add(const float* projected, const int32_t* routes, const float* weights, float* out,
                     int rows, int width, int top_k, cudaStream_t stream);
bool moe_grouped_mmq_fits(const CudaArena& arena, int rows, int hidden, int inter, int top_k, int slots);
void accumulate_moe_route_counts(const int32_t* ids, int routes, int32_t* counts, int experts, cudaStream_t stream);
bool moe_grouped_mmq_f32(const float* x, const int32_t* ids, const float* route_weights,
                          const int32_t* expert_to_slot, const Tensor& gate, const Tensor& up,
                          const Tensor& down, float* output, int rows, int hidden, int inter,
                          int top_k, int experts, bool geglu, CudaArena& arena, cudaStream_t stream,
                          int first_slot = 0);

}  // namespace fusionrt::cuda_ops
