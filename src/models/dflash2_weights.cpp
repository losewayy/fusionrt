#include "dflash2_weights.h"
#include "fusionrt/json.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>

namespace fusionrt {
namespace {

[[noreturn]] void invalid(const std::string& field) {
    throw std::invalid_argument("Invalid DFlash 2 checkpoint: " + field);
}

const JsonValue& required(const JsonValue& parent, const char* name) {
    if (!parent.is_object()) invalid(name);
    const auto& object = parent.as_object();
    const auto it = object.find(name);
    if (it == object.end()) invalid(name);
    return it->second;
}

int integer(const JsonValue& parent, const char* name, int min = 1,
            int max = std::numeric_limits<int>::max()) {
    const auto& field = required(parent, name);
    const auto value = field.as_int();
    if (!field.is_int() || value < min || value > max) invalid(name);
    return static_cast<int>(value);
}

float positive(const JsonValue& parent, const char* name) {
    const float value = static_cast<float>(required(parent, name).as_double());
    if (!std::isfinite(value) || value <= 0) invalid(name);
    return value;
}

bool boolean(const JsonValue& parent, const char* name) {
    const auto& value = required(parent, name);
    if (!value.is_bool()) invalid(name);
    return std::get<bool>(value.val);
}

DFlash2Geometry read_geometry(const JsonValue& root) {
    const auto& architectures = required(root, "architectures");
    if (!architectures.is_array() || architectures.as_array().size() != 1 ||
        !architectures.as_array()[0].is_string() || architectures.as_array()[0].as_string() != "DFlash2DraftModel")
        invalid("architectures must name DFlash2DraftModel");
    const auto& draft = required(root, "dflash_config");
    const auto& mode = required(draft, "attention_mode");
    const auto& activation = required(root, "hidden_act");
    if (!mode.is_string() || mode.as_string() != "gqa" || !activation.is_string() || activation.as_string() != "silu" ||
        boolean(root, "attention_bias") || boolean(root, "has_embed_tokens") || boolean(root, "use_gemma_norm") ||
        !boolean(root, "use_sliding_window") || !boolean(root, "rope_is_neox_style") ||
        required(root, "partial_rotary_factor").as_double() != 1.0 ||
        !required(draft, "final_logit_softcapping").is_null() ||
        !required(draft, "projector_type").is_null() || !required(draft, "attention_value_scale").is_null() ||
        boolean(draft, "attention_sink_bias") || required(draft, "output_multiplier").as_double() != 1.0)
        invalid("unsupported attention, activation, embedding, or RoPE configuration");

    DFlash2Geometry g{};
    g.hidden = integer(root, "hidden_size");
    g.vocab = integer(root, "vocab_size");
    g.query_heads = integer(root, "num_attention_heads");
    g.kv_heads = integer(root, "num_key_value_heads");
    g.head_dim = integer(root, "head_dim");
    g.intermediate = integer(root, "intermediate_size");
    g.width = integer(draft, "block_size", 2);
    g.window = integer(root, "sliding_window");
    g.convolution_taps = integer(draft, "conv_kernel_size", 1, g.width);
    g.convolution_group = integer(draft, "conv_group_size");
    g.selector_rank = integer(draft, "selector_rank");
    g.selector_top_k = integer(draft, "selector_top_k", 1, g.vocab);
    g.mask_id = integer(draft, "mask_token_id", 0, g.vocab - 1);
    g.rms_eps = positive(root, "rms_norm_eps");
    g.rope_theta = positive(root, "rope_theta");
    g.causal = boolean(root, "is_causal");
    if (g.query_heads % g.kv_heads || g.head_dim % 2 || g.hidden % g.convolution_group ||
        static_cast<int64_t>(g.query_heads) * g.head_dim != g.hidden ||
        integer(root, "block_size") != g.width || integer(root, "draft_vocab_size") != g.vocab)
        invalid("inconsistent geometry");

    const auto& taps = required(draft, "target_layer_ids");
    if (!taps.is_array() || taps.as_array().empty()) invalid("target_layer_ids");
    for (const auto& value : taps.as_array()) {
        const auto id = value.as_int();
        if (!value.is_int() || id < 0 || id >= std::numeric_limits<int>::max() ||
            std::find(g.target_layers.begin(), g.target_layers.end(), id) != g.target_layers.end())
            invalid("target_layer_ids must be distinct nonnegative indices");
        g.target_layers.push_back(static_cast<int>(id));
    }
    return g;
}

}  // namespace

DFlash2Weights DFlash2Weights::load(const std::filesystem::path& directory) {
    std::ifstream file(directory / "config.json", std::ios::binary);
    if (!file) invalid("config.json not found");
    const auto config = JsonValue::parse(std::string(std::istreambuf_iterator<char>(file), {}));
    DFlash2Weights weights{};
    weights.geometry = read_geometry(config);
    const auto& g = weights.geometry;

    SafetensorsCheckpoint checkpoint;
    std::string error;
    const auto path = directory.u8string();
    if (!checkpoint.load(std::string(path.begin(), path.end()), &error)) invalid(error);
    const auto tensor = [&](const std::string& name, const std::vector<int64_t>& shape) {
        const auto* entry = checkpoint.find_tensor(name);
        if (!entry || entry->dtype != DType::BF16 || entry->shape != shape) invalid(name + " (expected BF16 and matching shape)");
        return checkpoint.view_tensor(name);
    };

    const auto layer_count = integer(config, "num_hidden_layers");
    if (static_cast<size_t>(layer_count) > checkpoint.size()) invalid("num_hidden_layers");
    const auto& layer_types = required(config, "layer_types");
    if (!layer_types.is_array() || layer_types.as_array().size() != static_cast<size_t>(layer_count) ||
        !std::all_of(layer_types.as_array().begin(), layer_types.as_array().end(), [](const auto& kind) {
            return kind.is_string() && kind.as_string() == "sliding_attention";
        })) invalid("layer_types must all be sliding_attention");

    const int64_t context_cols = static_cast<int64_t>(g.target_layers.size()) * g.hidden;
    const int64_t kv_cols = static_cast<int64_t>(g.kv_heads) * g.head_dim;
    const int64_t dynamic_rows = 2LL * g.convolution_taps * (g.hidden / g.convolution_group);
    weights.context_projection = tensor("fc.weight", {g.hidden, context_cols});
    weights.context_norm = tensor("hidden_norm.weight", {g.hidden});
    weights.output_norm = tensor("norm.weight", {g.hidden});
    weights.selector_projection = tensor("candidate_selector.hidden_projection.weight", {g.selector_rank, g.hidden});
    weights.predecessor_codebook = tensor("candidate_selector.predecessor_codebook", {g.vocab, g.selector_rank});
    weights.successor_codebook = tensor("candidate_selector.successor_codebook", {g.vocab, g.selector_rank});

    weights.layers.reserve(layer_count);
    for (int i = 0; i < layer_count; ++i) {
        const std::string layer = "layers." + std::to_string(i) + ".";
        const auto projection = [&](const char* norm, const char* out, int in, const char* convolution) {
            const std::string conv = layer + convolution;
            return DFlash2Projection{tensor(layer + norm, {g.hidden}), tensor(layer + out, {g.hidden, in}),
                tensor(conv + ".kernel_projection.weight", {dynamic_rows, g.hidden}),
                tensor(conv + ".base_kernel", {2, g.convolution_taps, g.hidden})};
        };
        weights.layers.push_back({
            projection("input_layernorm.weight", "self_attn.o_proj.weight", g.hidden, "attention_conv"),
            projection("post_attention_layernorm.weight", "mlp.down_proj.weight", g.intermediate, "mlp_conv"),
            tensor(layer + "self_attn.q_proj.weight", {g.hidden, g.hidden}),
            tensor(layer + "self_attn.k_proj.weight", {kv_cols, g.hidden}),
            tensor(layer + "self_attn.v_proj.weight", {kv_cols, g.hidden}),
            tensor(layer + "self_attn.q_norm.weight", {g.head_dim}),
            tensor(layer + "self_attn.k_norm.weight", {g.head_dim}),
            tensor(layer + "mlp.gate_proj.weight", {g.intermediate, g.hidden}),
            tensor(layer + "mlp.up_proj.weight", {g.intermediate, g.hidden}),
        });
    }
    return weights;
}

}  // namespace fusionrt
