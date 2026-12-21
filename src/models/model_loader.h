#pragma once

#include "loaded_model_weights.h"
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace fusionrt { class CpuWorkers; }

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
bool attach_gguf_mtp_sidecar(const std::string& path, LoadedModelRaw& out, std::string* err);
enum class ExpertMapping { None, Nvfp4, All };
bool parse_safetensors_model_raw(const std::string&, int max_seq_override, LoadedModelRaw&, std::string* err,
                                ExpertMapping mapping = ExpertMapping::None, CpuWorkers* workers = nullptr);
bool inspect_model_config(const std::string& path, int max_seq_override, HybridModelConfig& out, std::string* err = nullptr);

}  // namespace fusionrt::model_io
