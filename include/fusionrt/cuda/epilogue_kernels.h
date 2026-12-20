#pragma once

#include "fusionrt/cuda_context.h"
#include "fusionrt/quant_basis.h"
#include "fusionrt/tensor.h"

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

void rmsnorm_f32(const float* x, const float* weight, float* y,
                 int rows, int cols, float eps, cudaStream_t stream);
void rmsnorm_mix_f32(const float* x, const float* weight, float* inout, int rows, int cols,
                     float eps, float input_scale, float output_scale, cudaStream_t stream);
void rmsnorm_residual_f32(const float* x, const float* weight, const float* residual, float* out,
                          int rows, int cols, float eps, float output_scale, cudaStream_t stream);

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

void add_residual_f32(const float* a, const float* b, float* out, int n, cudaStream_t stream);
// WDDM input handoff: a single thread publishes a monotonic sequence into
// host-mapped pinned memory with a system-scope fence, so the host can spin on
// the word instead of paying a kernel-mode cudaEventSynchronize per MoE layer.
void moe_doorbell_signal(unsigned int* device_word, unsigned int seq, cudaStream_t stream);
void add_bias_f32(float* out, const float* bias, int rows, int cols, int stride, cudaStream_t stream);
void add_rmsnorm_f32(const float* a, const float* b, const float* norm_w,
                     float* res_out, float* norm_out, int rows, int cols, float eps, cudaStream_t stream);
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

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
// Device control block for CUDA 12.4+ Conditional WHILE Graph native MTP drafting.
struct MtpChainControl {
    int32_t anchor;
    int32_t start_pos;
    int32_t limit;
    int32_t step;
    int32_t executed;
    float spec_p_min;
    float eff_temp;
    float top_p;
    float min_p;
    uint32_t pad;
    uint64_t seeds[8];
};

void mtp_chain_while_init(cudaGraphConditionalHandle handle, MtpChainControl* ctrl,
                          int32_t* dev_args, const float* mtp_seed_src, float* draft_seed_dst,
                          int seed_cols, cudaStream_t stream);

void mtp_chain_while_advance_greedy(cudaGraphConditionalHandle handle, MtpChainControl* ctrl,
                                    int32_t* dev_args, const float* draft_prob,
                                    const float* draft_hidden, float* draft_seed, int seed_cols,
                                    int32_t* chain_tokens, float* chain_confs, cudaStream_t stream);

void mtp_chain_while_sample_and_advance_stoch(
    cudaGraphConditionalHandle handle, MtpChainControl* ctrl, int32_t* dev_args,
    const float* step_vals, const int32_t* step_ids, int k,
    const float* draft_hidden, float* draft_seed, int seed_cols,
    float* chain_probs, float* chain_vals, int32_t* chain_ids,
    int32_t* chain_tokens, float* chain_confs, cudaStream_t stream);
#endif

void blockwise_hadamard_f32(const float* x, const int8_t* signs, float* out, int rows, int cols,
                            int block, cudaStream_t stream, bool inverse = false,
                            int head_dim = 0, int key_heads = 0);
void fused_rmsnorm_hadamard_f32(const float* x, const float* weight, const int8_t* signs, float* out,
                               int rows, int cols, int block, float eps, cudaStream_t stream);

void blockwise_hadamard_q8_1(const float* x, const int8_t* signs, void* q8_out, int rows, int cols,
                             int block, cudaStream_t stream, bool inverse, int head_dim, int key_heads);
void fused_rmsnorm_hadamard_q8_1(const float* x, const float* weight, const int8_t* signs, void* q8_out,
                                 int rows, int cols, int block, float eps, cudaStream_t stream);

// GPU embedding lookup supporting F32, F16, BF16, Q8_0, Q4_0 tables -> F32 [M, hidden]
void embed_lookup_f32(const void* emb_table, DType table_dtype,
                      const int32_t* token_ids_dev, float* out,
                      int M, int hidden, int vocab_size, cudaStream_t stream, int* invalid_token = nullptr);

void moe_gather_rows(const float* x, const int32_t* routes, float* gathered,
                     int rows, int width, int top_k, cudaStream_t stream);
void moe_merge_residual_f32(const float* gpu, const float* cpu, float* residual, int n,
                            bool add_residual, cudaStream_t stream);
void moe_scatter_add(const float* projected, const int32_t* routes, const float* weights, float* out,
                     int rows, int width, int top_k, cudaStream_t stream);
void accumulate_moe_route_counts(const int32_t* ids, int routes, int32_t* counts, int experts, cudaStream_t stream);

}  // namespace fusionrt::cuda_ops
