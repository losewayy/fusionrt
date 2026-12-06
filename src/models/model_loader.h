#pragma once

#include "fusionrt/model_types.h"
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace fusionrt { class ExpertStore; }

namespace fusionrt::model_io {

// Uniform residency class for any checkpoint tensor name (GGUF or Hugging Face).
enum class TensorAccessClass {
    AlwaysHotDense,    // Attention, GDN, Hyper-Connection, router and embedding weights.
    SparseZipfExpert,  // Routed MoE expert matrices selected by a skewed token distribution.
    ElasticState,      // Recurrent / KV state snapshots that grow and shrink with the request.
    ColdTable,         // PLE / n-gram tables backing retrieval rather than per-token matmuls.
};

TensorAccessClass classify_tensor_access(std::string_view name);
const char* tensor_access_class_name(TensorAccessClass access_class);

// Dimensions read from a Hugging Face config.json, including the nested
// text_config used by multimodal Qwen4 MoE checkpoints.
struct HfTextConfig {
    std::string model_type;
    std::string architecture;
    int hidden_size = 0;
    int num_hidden_layers = 0;
    int num_attention_heads = 0;
    int num_key_value_heads = 0;
    int head_dim = 0;
    int intermediate_size = 0;
    int vocab_size = 0;
    int max_position_embeddings = 0;
    int moe_intermediate_size = 0;
    int num_experts = 0;
    int num_experts_per_tok = 0;
    int hc_count = 1;
    int hc_lowrank = 0;
    int indexer_budget = 0;
    int indexer_compress_ratio = 0;
    int indexer_head_dim = 0;
    int indexer_kv_heads = 0;
    int indexer_n_heads = 0;
    int heads_per_ngram = 0;
    int full_attention_interval = 0;
    std::vector<std::string> layer_types;
    bool qwen4_moe = false;
};

bool read_hf_text_config(const std::string& config_path, HfTextConfig& out, std::string* err = nullptr);

struct LoadedLayerRaw {
    int kind = 0;  // 0=dense, 1=gdn, 2=moe
    bool gated_q_attn = false;
    int kv_source_layer = -1;
    int sliding_window = 0;
    int query_heads = 0, kv_heads = 0, head_dim = 0, rotary_dims = 0;
    float rope_theta = 0.0f;
    float output_scale = 1.0f;
    HostTensor attn_post_norm, ffn_post_norm;
    HostTensor ple_gate, ple_projection, ple_post_norm;
    // Dense
    HostTensor attn_norm, q_proj, k_proj, v_proj, qkv_proj, q_norm, k_norm, o_proj, mlp_norm, gate_up, gate, up, down;
    HostTensor q_bias, k_bias, v_bias;
    HostTensor mla_q_a, mla_q_a_norm, mla_kv_a, mla_kv_a_norm, mla_kv_b, mla_k_b, mla_v_b;
    // GDN extras
    HostTensor z_proj, a_proj, b_proj, conv_w, conv_bias, A_log, dt_bias, gdn_norm_w;
    GdnPreviewWeights<HostTensor> preview;
    // MoE extras
    HostTensor router_w, experts_gate_up, experts_up, experts_down, shared_gate_up, shared_down;
    std::shared_ptr<const ExpertStore> expert_store;
    HostTensor router_bias, shared_gate, router_scale, expert_gate_scale, expert_up_scale, expert_down_scale;
    HostTensor routed_norm, dense_post_norm, routed_post_norm;
    bool has_shared = false;
    // Qwen4Exp HyperConnection, QSA indexer, and PLE
    int qsa_compress_ratio = 0;
    bool has_qwen4_ple = false;
    HostTensor hc_attn_norm, hc_attn_down_inject, hc_attn_down, hc_attn_up, hc_attn_inject;
    HostTensor hc_ffn_norm, hc_ffn_down_inject, hc_ffn_down, hc_ffn_up, hc_ffn_inject;
    HostTensor indexer_q_proj, indexer_q_norm, indexer_k_proj, indexer_k_norm;
    HostTensor qwen4_ple_key, qwen4_ple_value, qwen4_ple_norm_key, qwen4_ple_norm_query, qwen4_ple_norm_conv, qwen4_ple_conv1d;
};

struct LoadedModelRaw {
    HybridModelConfig cfg;
    HostTensor tok_embeddings;
    HostTensor final_norm_w;
    HostTensor lm_head_w;
    HostTensor rope_factors;
    HostTensor mtp_projection, mtp_embedding, mtp_enorm, mtp_hnorm, mtp_head_norm, mtp_head;
    HostTensor output_hc_norm, output_hc_down, output_hc_up;
    HostTensor mtp_hc_head_norm, mtp_hc_head_down, mtp_hc_head_up;
    float mtp_projection_scale = 1.f, mtp_head_scale = 1.f;
    GemmaLayerInputWeights<HostTensor> gemma_inputs;
    std::vector<HostTensor> ple_table_views;
    bool hadamard_folded = false;
    std::vector<LoadedLayerRaw> layers;
};


HostTensor make_rand_f32(const std::vector<int64_t>& shape, std::mt19937_64& rng, float scale = 0.05f);
HostTensor make_ones_f32(const std::vector<int64_t>& shape);
HostTensor make_zeros_f32(const std::vector<int64_t>& shape);
HostTensor quantize_host_matrix(const HostTensor&, DType);
inline bool same_weight_basis(const HostTensor& a, const HostTensor& b) {
    return a.desc.hadamard_block == b.desc.hadamard_block && a.hadamard_signs == b.hadamard_signs;
}
HostTensor concat_rows_same_dtype(const std::vector<HostTensor>& parts);
HostTensor stack_expert_matrices(std::vector<HostTensor> mats, int64_t rows, int64_t cols);
HostTensor to_f32_host(const HostTensor&);
bool parse_gguf_model_raw(const std::string&, int max_seq_override, LoadedModelRaw&, std::string* err);
bool parse_safetensors_model_raw(const std::string&, int max_seq_override, LoadedModelRaw&, std::string* err,
                                bool map_experts = false);
bool inspect_model_config(const std::string& path, int max_seq_override, HybridModelConfig& out, std::string* err = nullptr);

}  // namespace fusionrt::model_io
