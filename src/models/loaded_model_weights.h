#pragma once

#include "fusionrt/model_types.h"
#include <memory>
#include <vector>

namespace fusionrt { class ExpertStore; struct MappedQuantizedMatrix; }

namespace fusionrt::model_io {

struct LoadedResidualMixer {
    HostTensor norm, down_inject, down, up, inject;

    bool empty() const {
        return norm.bytes().empty() && down_inject.bytes().empty() && down.bytes().empty() &&
            up.bytes().empty() && inject.bytes().empty();
    }
};

struct LoadedSparseIndexer {
    int compression_ratio = 0;
    HostTensor q_proj, q_norm, k_proj, k_norm;

    bool empty() const {
        return compression_ratio <= 0 && q_proj.bytes().empty() && q_norm.bytes().empty() &&
            k_proj.bytes().empty() && k_norm.bytes().empty();
    }
};

struct LoadedQwen4Ple {
    bool enabled = false;
    HostTensor key, value, norm_key, norm_query, norm_conv, conv1d;
};

struct LoadedQwen4LayerWeights {
    LoadedResidualMixer attention, feed_forward;
    LoadedSparseIndexer indexer;
    LoadedQwen4Ple ple;

    bool empty() const {
        return !ple.enabled && attention.empty() && feed_forward.empty() && indexer.empty();
    }
};

// These groups describe checkpoint tensors, not device storage or kernel layouts.
struct LoadedAttentionWeights {
    bool gated_q_attn = false;
    bool geglu = false;
    bool v_norm = false;
    bool no_rope = false;
    bool full_qk_norm = false;
    int kv_source_layer = -1;
    int sliding_window = 0;
    int query_heads = 0, kv_heads = 0, head_dim = 0, rotary_dims = 0;
    float rope_theta = 0.0f;
    float attention_scale = 0.0f;  // 0 selects 1 / sqrt(head_dim).
    float irope_attn_scale = 0.0f;
    float irope_floor_scale = 0.0f;
    HostTensor attn_norm, attn_post_norm;
    HostTensor q_proj, k_proj, v_proj, qkv_proj, q_norm, k_norm, o_proj;
    HostTensor q_bias, k_bias, v_bias, o_bias, attn_sinks;
};

struct LoadedMlaWeights {
    HostTensor mla_q_a, mla_q_a_norm, mla_kv_a, mla_kv_a_norm, mla_kv_b, mla_k_b, mla_v_b;
    struct DsaIndexer {
        int n_heads = 0;
        int head_dim = 0;
        int rope_dims = 0;
        int topk = 0;
        bool rope_neox = true;
        bool shared = false;
        HostTensor wq_b, wk, k_norm_w, k_norm_b, weights_proj;
    } dsa;
};

struct LoadedFfnWeights {
    HostTensor mlp_norm, ffn_post_norm, gate_up, gate, up, down;
};

struct LoadedGdnWeights {
    HostTensor z_a_proj, z_proj, a_a_proj, a_proj, b_proj, conv_w, conv_bias, A_log, dt_bias, gdn_norm_w;
    GdnPreviewWeights<HostTensor> preview;
};

struct LoadedMoeWeights {
    HostTensor router_w, experts_gate_up, experts_up, experts_down, shared_gate_up, shared_down;
    std::shared_ptr<const ExpertStore> expert_store;
    HostTensor router_bias, router_logit_bias, shared_gate, router_scale, expert_gate_scale, expert_up_scale, expert_down_scale;
    HostTensor experts_gate_up_bias, experts_down_bias;
    HostTensor routed_norm, dense_post_norm, routed_post_norm;
    bool has_shared = false;
};

struct LoadedDeepseekV4Layer {
    int attn_kind = 0;  // 0=sliding, 1=hca, 2=csa
    int compress_rate = 0;
    bool is_hash_moe = false;
    HostTensor tid2eid;  // [vocab_size, top_k] I32
    HostTensor attn_hc_fn, attn_hc_base, attn_hc_scale;
    HostTensor ffn_hc_fn, ffn_hc_base, ffn_hc_scale;
    HostTensor q_a_proj, q_a_norm, q_b_proj;
    HostTensor kv_proj, kv_norm;
    HostTensor o_a_proj, o_b_proj, sinks;
    HostTensor comp_kv_proj, comp_gate_proj, comp_pos_bias, comp_kv_norm;
    HostTensor idx_kv_proj, idx_gate_proj, idx_pos_bias, idx_kv_norm;
    HostTensor idx_q_b_proj, idx_weights_proj;
};

struct LoadedLayerRaw : LoadedAttentionWeights, LoadedMlaWeights, LoadedFfnWeights, LoadedGdnWeights, LoadedMoeWeights {
    int kind = 0;  // 0=dense, 1=gdn, 2=moe
    float output_scale = 1.0f;
    HostTensor ple_gate, ple_projection, ple_post_norm;
    LoadedQwen4LayerWeights qwen4;
    LoadedDeepseekV4Layer dsv4;
};

struct LoadedDeepseekV4ModelWeights {
    HostTensor hc_head_fn, hc_head_base, hc_head_scale;
    HostTensor inv_freq_main, inv_freq_compress;
};

struct LoadedQwen4ModelWeights {
    struct OutputMixer {
        HostTensor norm, down, up;
    };
    OutputMixer output, draft_output;
    std::vector<HostTensor> ple_table_views;
    std::vector<std::shared_ptr<const MappedQuantizedMatrix>> ple_packed_views;
};

struct LoadedVocabularyWeights {
    HostTensor tok_embeddings, embedding_norm_w, final_norm_w, lm_head_w;
};

struct LoadedNextNWeights {
    HostTensor mtp_projection, mtp_embedding, mtp_enorm, mtp_hnorm, mtp_head_norm, mtp_head;
    std::vector<int32_t> mtp_d2t;
    std::shared_ptr<void> mtp_sidecar_owner;
    float mtp_projection_scale = 1.f, mtp_head_scale = 1.f;
};

struct LoadedModelRaw : LoadedVocabularyWeights, LoadedNextNWeights {
    HybridModelConfig cfg;
    std::vector<std::string> checkpoint_paths;
    HostTensor rope_factors;
    GemmaLayerInputWeights<HostTensor> gemma_inputs;
    LoadedQwen4ModelWeights qwen4;
    LoadedDeepseekV4ModelWeights dsv4;
    bool hadamard_folded = false;
    std::vector<LoadedLayerRaw> layers;
};

}  // namespace fusionrt::model_io
