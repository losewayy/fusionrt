#pragma once

#include "fusionrt/tensor.h"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace fusionrt {

enum class OpKind : uint8_t {
    RMSNORM = 0,
    LINEAR = 1,
    FUSED_RMSNORM_LINEAR = 2,
    ADD_RESIDUAL = 3,
    FUSED_ADD_RMSNORM_LINEAR = 4,
    GQA_ATTN_BLOCK = 5,
    GDN_RECURRENT_BLOCK = 6,
    SWIGLU_INTERLEAVED = 7,
    MOE_FFN_BLOCK = 8,
    SWIGLU_Q8_LINEAR = 9,
    FUSED_ADD_RMSNORM = 10,
    SHARED_Q8_PROJECTIONS = 11,
    GEGLU_INTERLEAVED = 12,
    GEGLU_Q8_LINEAR = 13,
    MLA_ATTN_BLOCK = 15,
    GDN_PREVIEW_BLOCK = 16,
    FUSED_RMSNORM_RESIDUAL = 17,
    GEMMA_PLE_PROJECT = 18,
    LOOP_AFFINE_BLEND = 19,
};

inline const char* op_kind_name(OpKind op) {
    switch (op) {
        case OpKind::RMSNORM:                  return "RMSNORM";
        case OpKind::LINEAR:                   return "LINEAR";
        case OpKind::FUSED_RMSNORM_LINEAR:     return "FUSED_RMSNORM_LINEAR";
        case OpKind::ADD_RESIDUAL:             return "ADD_RESIDUAL";
        case OpKind::FUSED_RMSNORM_RESIDUAL:   return "FUSED_RMSNORM_RESIDUAL";
        case OpKind::FUSED_ADD_RMSNORM_LINEAR: return "FUSED_ADD_RMSNORM_LINEAR";
        case OpKind::MLA_ATTN_BLOCK:           return "MLA_ATTN_BLOCK";
        case OpKind::GQA_ATTN_BLOCK:           return "GQA_ATTN_BLOCK";
        case OpKind::GDN_RECURRENT_BLOCK:      return "GDN_RECURRENT_BLOCK";
        case OpKind::GDN_PREVIEW_BLOCK:        return "GDN_PREVIEW_BLOCK";
        case OpKind::SWIGLU_INTERLEAVED:       return "SWIGLU_INTERLEAVED";
        case OpKind::FUSED_ADD_RMSNORM:        return "FUSED_ADD_RMSNORM";
        case OpKind::SHARED_Q8_PROJECTIONS:    return "SHARED_Q8_PROJECTIONS";
        case OpKind::SWIGLU_Q8_LINEAR:         return "SWIGLU_Q8_LINEAR";
        case OpKind::GEGLU_INTERLEAVED:        return "GEGLU_INTERLEAVED";
        case OpKind::GEGLU_Q8_LINEAR:          return "GEGLU_Q8_LINEAR";
        case OpKind::MOE_FFN_BLOCK:            return "MOE_FFN_BLOCK";
        case OpKind::GEMMA_PLE_PROJECT:        return "GEMMA_PLE_PROJECT";
        case OpKind::LOOP_AFFINE_BLEND:        return "LOOP_AFFINE_BLEND";
    }
    return "UNKNOWN";
}

struct ValueMeta {
    int id = -1;
    int cols = 0;
    std::string name;
};

struct AttentionParams {
    int query_heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int rotary_dims = 0;
    int max_context = 0;
    float rope_theta = 0.0f;
    bool gated = false;
    bool rope_neox = false;
    const Tensor* query_norm = nullptr;
    const Tensor* key_norm = nullptr;
    const Tensor* rotary_factors = nullptr;
    int latent_width = 0;
};

struct RecurrentParams {
    int key_heads = 0;
    int value_heads = 0;
    int key_dim = 0;
    int value_dim = 0;
    bool tiled_value_heads = false;
    bool channel_decay = false;
};

struct IRNode {
    int id = -1;
    OpKind op = OpKind::LINEAR;
    bool alive = true;
    std::vector<int> inputs;
    int out = -1;
    int residual_out = -1;
    int output_cols = 0;
    int input_cols = 0;
    float norm_eps = 1e-6f;
    const Tensor* weight = nullptr;
    const Tensor* norm_weight = nullptr;
    const Tensor* bias = nullptr;
    bool share_quantized_activation = false;
    bool output_logits = false;
    bool ple_projection = false;
    int deepstack_index = -1;
    float output_scale = 1.0f;

    // Nonnegative only for CUDA layers whose immutable weights share a transfer window.
    int weight_stage = -1;

    // Attention and recurrent nodes refer to session state by layer index.
    int layer_index = -1;
    AttentionParams attention{};
    RecurrentParams recurrent{};
    std::array<int, 6> input_offsets{};

    const Tensor* packed_weight = nullptr;
    const Tensor* secondary_weight = nullptr;
    int secondary_out = -1;
    std::string tag{};

    // Optional Loop Transformer metadata (virtual state slot, route pinning, affine blend).
    int state_slot = -1;
    int route_pin_slot = -1;
    bool route_pin_write = false;
    float blend_lambda = 1.0f;
    float blend_eps = 1e-6f;
};

struct FusionPassStats {
    int raw_nodes = 0;
    int opt_nodes = 0;
    int sibling_merges = 0;
    int norm_linear_fusions = 0;
    int add_norm_linear_fusions = 0;
};

template <typename T>
struct GemmaLayerInputWeights {
    T token_embeddings{}, projection{}, norm{};
};

struct MiniGraph {
    int input_value = -1;
    int output_value = -1;
    int nextn_hidden = -1;
    int hidden_size = 0;
    float final_logit_softcapping = 0.0f;
    float logit_multiplier = 1.0f;
    bool block_preview = false;
    float moe_coreset_top_p = 0.0f;
    GemmaLayerInputWeights<const Tensor*> gemma_inputs;
    float gemma_input_eps = 0.0f;
    std::vector<ValueMeta> values;
    std::vector<IRNode> nodes;
    FusionPassStats stats;

    int new_value(int cols, std::string name = "");
    int add_node(IRNode node);
    void compact_dead_nodes();
    void validate() const;
    std::string summary() const;
};

inline constexpr bool supports_q8_1_decode(DType dtype) {
    return dtype == DType::Q4_A || dtype == DType::Q8_A || dtype == DType::Q6_K ||
           dtype == DType::Q4_K || dtype == DType::Q5_K ||
           dtype == DType::Q4_KA || dtype == DType::Q5_KA || dtype == DType::Q6_A;
}

inline constexpr bool supports_q8_1_packed_decode(DType dtype) {
    return dtype == DType::IQ2_XXS || dtype == DType::IQ2_XS || dtype == DType::IQ2_S ||
           dtype == DType::IQ3_XXS || dtype == DType::IQ3_S ||
           dtype == DType::IQ4_NL || dtype == DType::IQ4_XS || dtype == DType::MXFP4;
}

inline bool supports_ir_q8_1_weight(const Tensor* w) {
    if (!w || w->hadamard_block) return false;
    if (supports_q8_1_decode(w->dtype)) return true;
    if (!supports_q8_1_packed_decode(w->dtype) || w->ndim != 2) return false;
    const int64_t N = w->shape[0], K = w->shape[1];
    return K > 0 && (K % dtype_block_size(w->dtype) == 0) && N > 0 &&
           static_cast<size_t>(N) * row_nbytes(w->dtype, K) >= (size_t{1} << 20);
}

// Compiler optimization passes:
// 1. Horizontal merge of sibling LINEAR ops sharing a normalized activation and packed weight
// 2. Vertical fusion of RMSNORM -> LINEAR into FUSED_RMSNORM_LINEAR
// 3. Triple fusion of ADD_RESIDUAL -> FUSED_RMSNORM_LINEAR into FUSED_ADD_RMSNORM_LINEAR
// 4. Fuse a single-use SwiGLU with its quantized down projection
void optimize_graph(MiniGraph& graph);

}  // namespace fusionrt
