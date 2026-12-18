#include "model_loader.h"
#include "mapped_expert_batch.h"
#include "../core/cpu_moe.h"
#include <exception>
#include "expert_store.h"
#include "clover_loader.h"
#include "fusionrt/weight_codec.h"
#include "fusionrt/hadamard.h"
#include <unordered_set>
#include <optional>
#include "../core/gdn_shape.h"
#include "../core/ngram_table.h"
#include "fusionrt/gguf.h"
#include "fusionrt/json.h"
#include "fusionrt/safetensors.h"
#include <algorithm>
#include <numeric>
#include <cmath>
#include <climits>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace fusionrt::model_io {

static void validate_gdn_layer(const LoadedLayerRaw& layer, int64_t taps, const GatedDeltaNetConfig& cfg,
                               const std::string& prefix, bool allow_missing_norms = false) {
    validate_gdn_shape(taps, cfg.head_k_dim, cfg.head_v_dim, cfg.num_k_heads, cfg.num_v_heads);
    const int64_t hidden = cfg.hidden_size, heads = cfg.num_v_heads;
    const int64_t value_width = heads * cfg.head_v_dim;
    const int64_t channels = 2LL * cfg.num_k_heads * cfg.head_k_dim + value_width;
    if (channels + value_width + 2 * heads > INT_MAX)
        throw std::invalid_argument("GGUF GDN projection width exceeds supported indexing: " + prefix);
    auto check = [&](const char* name, const HostTensor& tensor, std::initializer_list<int64_t> expected) {
        const auto& d = tensor.desc;
        if (static_cast<size_t>(d.ndim) == expected.size() &&
            std::equal(expected.begin(), expected.end(), d.shape.begin())) return;
        std::ostringstream msg;
        msg << "Invalid GDN tensor shape: " << prefix << name << " expected [";
        const char* separator = "";
        for (int64_t dim : expected) {
            msg << separator << dim;
            separator = ", ";
        }
        msg << "], got [";
        for (int i = 0; i < d.ndim; ++i) msg << (i ? ", " : "") << d.shape[i];
        msg << ']';
        throw std::invalid_argument(msg.str());
    };
    if (layer.conv_w.desc.ndim == 3) check("conv_w", layer.conv_w, {channels, 1, taps});
    else check("conv_w", layer.conv_w, {channels, taps});
    check("conv_bias", layer.conv_bias, {channels});
    check("A_log", layer.A_log, {heads});
    check("dt_bias", layer.dt_bias, {cfg.channel_decay ? value_width : heads});
    check("gdn_norm_w", layer.gdn_norm_w, {cfg.head_v_dim});
    check("qkv_proj", layer.qkv_proj, {channels, hidden});
    if (!layer.z_a_proj.bytes().empty()) {
        const int64_t z_rank = layer.z_a_proj.desc.shape[0];
        check("z_a_proj", layer.z_a_proj, {z_rank, hidden});
        check("z_proj", layer.z_proj, {value_width, z_rank});
    } else {
        check("z_proj", layer.z_proj, {value_width, hidden});
    }
    const int64_t a_rows = cfg.channel_decay ? value_width : heads;
    if (!layer.a_a_proj.bytes().empty()) {
        const int64_t a_rank = layer.a_a_proj.desc.shape[0];
        check("a_a_proj", layer.a_a_proj, {a_rank, hidden});
        check("a_proj", layer.a_proj, {a_rows, a_rank});
    } else {
        check("a_proj", layer.a_proj, {a_rows, hidden});
    }
    check("b_proj", layer.b_proj, {heads, hidden});
    check("o_proj", layer.o_proj, {hidden, value_width});
    if (!allow_missing_norms) {
        check("attn_norm", layer.attn_norm, {hidden});
        check("mlp_norm", layer.mlp_norm, {hidden});
    }
    if (!layer.router_w.bytes().empty()) return;
    if (layer.gate_up.bytes().empty()) {
        check("gate", layer.gate, {cfg.intermediate_size, hidden});
        check("up", layer.up, {cfg.intermediate_size, hidden});
    } else {
        check("gate_up", layer.gate_up, {2LL * cfg.intermediate_size, hidden});
    }
    check("down", layer.down, {hidden, cfg.intermediate_size});
}

HostTensor make_rand_f32(const std::vector<int64_t>& shape, std::mt19937_64& rng, float scale) {
    HostTensor ht = HostTensor::create(shape, DType::F32);
    std::normal_distribution<float> dist(0.0f, scale);
    float* p = ht.data<float>();
    for (int64_t i = 0; i < ht.desc.numel(); ++i) p[i] = dist(rng);
    return ht;
}

HostTensor make_ones_f32(const std::vector<int64_t>& shape) {
    HostTensor ht = HostTensor::create(shape, DType::F32);
    float* p = ht.data<float>();
    for (int64_t i = 0; i < ht.desc.numel(); ++i) p[i] = 1.0f;
    return ht;
}

HostTensor make_zeros_f32(const std::vector<int64_t>& shape) {
    return HostTensor::create(shape, DType::F32);
}

HostTensor quantize_host_matrix(const HostTensor& f32_ht, DType dt) {
    if (dt == DType::F32) return f32_ht;
    std::vector<int64_t> dims(f32_ht.desc.shape.begin(), f32_ht.desc.shape.begin() + f32_ht.desc.ndim);
    HostTensor out = HostTensor::create(dims, dt);
    int64_t cols = dims.back();
    int64_t rows = f32_ht.desc.numel() / cols;
    const float* src = f32_ht.data<float>();
    if (dt == DType::F16) {
        convert_f32_to_f16(src, reinterpret_cast<uint16_t*>(out.storage.data()), f32_ht.desc.numel());
        return out;
    }
    if (dt == DType::BF16) {
        convert_f32_to_bf16(src, reinterpret_cast<uint16_t*>(out.storage.data()), f32_ht.desc.numel());
        return out;
    }
    if (dt == DType::F8_E4M3) {
        for (int64_t i = 0; i < f32_ht.desc.numel(); ++i) out.storage[i] = fp32_to_f8_e4m3(src[i]);
        return out;
    }
    if (dt == DType::Q8_0) {
        auto* dst = reinterpret_cast<BlockQ8_0*>(out.storage.data());
        int64_t nb = cols / 32;
        for (int64_t r = 0; r < rows; ++r) quantize_row_q8_0(src + r * cols, dst + r * nb, cols);
        return out;
    }
    if (dt == DType::Q4_0) {
        auto* dst = reinterpret_cast<BlockQ4_0*>(out.storage.data());
        int64_t nb = cols / 32;
        for (int64_t r = 0; r < rows; ++r) quantize_row_q4_0(src + r * cols, dst + r * nb, cols);
        return out;
    }
    if (dt == DType::Q2_K) {
        auto* dst = out.data<BlockQ2_K>();
        const int64_t blocks = cols / 256;
        for (int64_t r = 0; r < rows; ++r) quantize_row_q2_k(src + r * cols, dst + r * blocks, cols);
        return out;
    }
    if (dt == DType::Q4_A) {
        std::vector<BlockQ4_0> tmp(static_cast<size_t>(cols / 32));
        auto* dst = reinterpret_cast<BlockQ4_A*>(out.storage.data());
        int64_t nsa = cols / 256;
        for (int64_t r = 0; r < rows; ++r) {
            quantize_row_q4_0(src + r * cols, tmp.data(), cols);
            repack_q4_0_to_q4_a(tmp.data(), dst + r * nsa, cols);
        }
        return out;
    }
    if (dt == DType::Q6_A) {
        auto* dst = reinterpret_cast<BlockQ6_A*>(out.storage.data());
        int64_t nsa = cols / 256;
        for (int64_t r = 0; r < rows; ++r) quantize_row_q6_a(src + r * cols, dst + r * nsa, cols);
        return out;
    }
    if (dt == DType::Q8_A) {
        std::vector<BlockQ8_0> tmp(static_cast<size_t>(cols / 32));
        auto* dst = reinterpret_cast<BlockQ8_A*>(out.storage.data());
        int64_t nsa = cols / 256;
        for (int64_t r = 0; r < rows; ++r) {
            quantize_row_q8_0(src + r * cols, tmp.data(), cols);
            repack_q8_0_to_q8_a(tmp.data(), dst + r * nsa, cols);
        }
        return out;
    }
    throw std::runtime_error("Unsupported weight dtype for model quantization");
}

HostTensor concat_rows_same_dtype(const std::vector<HostTensor>& parts) {
    if (parts.empty()) throw std::runtime_error("concat_rows_same_dtype: empty parts");
    DType dt = parts[0].desc.dtype;
    int64_t cols = parts[0].desc.shape[1];
    int64_t total_rows = 0;
    size_t total_bytes = 0;
    for (const auto& p : parts) {
        if (p.desc.dtype != dt || p.desc.ndim != 2 || p.desc.shape[1] != cols || !same_weight_basis(p, parts[0])) {
            throw std::runtime_error("concat_rows_same_dtype: incompatible tensor shapes/dtypes");
        }
        total_rows += p.desc.shape[0];
        total_bytes += p.bytes().size();
    }
    HostTensor out = HostTensor::create({total_rows, cols}, dt);
    out.desc.hadamard_block = parts[0].desc.hadamard_block;
    out.hadamard_signs = parts[0].hadamard_signs;
    size_t off = 0;
    for (const auto& p : parts) {
        std::memcpy(out.storage.data() + off, p.bytes().data(), p.bytes().size());
        off += p.bytes().size();
    }
    return out;
}

HostTensor to_f32_host(const HostTensor& ht) {
    if (ht.desc.hadamard_block)
        throw std::runtime_error("Folded tensor requires a Hadamard-aware operation: " + ht.desc.name);
    if (ht.desc.dtype == DType::F32) return ht;
    std::vector<int64_t> dims(ht.desc.shape.begin(), ht.desc.shape.begin() + ht.desc.ndim);
    HostTensor out = HostTensor::create(dims, DType::F32);
    int64_t n = ht.desc.numel();
    if (ht.desc.dtype == DType::F16) {
        convert_f16_to_f32(reinterpret_cast<const uint16_t*>(ht.bytes().data()), out.data<float>(), n);
    } else if (ht.desc.dtype == DType::BF16) {
        convert_bf16_to_f32(reinterpret_cast<const uint16_t*>(ht.bytes().data()), out.data<float>(), n);
    } else if (is_weight_codec_dtype(ht.desc.dtype)) {
        visit_weight_codec(ht.desc.dtype, [&]<class Codec>() {
            for (int64_t block = 0; block < n / Codec::kBlockSize; ++block)
                Codec::dequant_block(ht.bytes().data() + block * Codec::kBlockBytes,
                                     out.data<float>() + block * Codec::kBlockSize);
        });
    } else {
        int64_t cols = dims.back();
        int64_t rows = n / cols;
        int64_t nb = cols / 32;
        if (ht.desc.dtype == DType::Q8_0) {
            const auto* src = reinterpret_cast<const BlockQ8_0*>(ht.bytes().data());
            for (int64_t r = 0; r < rows; ++r) dequantize_row_q8_0(src + r * nb, out.data<float>() + r * cols, cols);
        } else if (ht.desc.dtype == DType::Q4_0) {
            const auto* src = reinterpret_cast<const BlockQ4_0*>(ht.bytes().data());
            for (int64_t r = 0; r < rows; ++r) dequantize_row_q4_0(src + r * nb, out.data<float>() + r * cols, cols);
        } else if (ht.desc.dtype == DType::Q4_1) {
            const auto* src = reinterpret_cast<const BlockQ4_1*>(ht.bytes().data());
            for (int64_t r = 0; r < rows; ++r) dequantize_row_q4_1(src + r * nb, out.data<float>() + r * cols, cols);
        } else if (ht.desc.dtype == DType::Q2_K) {
            const auto* src = ht.data<BlockQ2_K>();
            for (int64_t r = 0; r < rows; ++r) dequantize_row_q2_k(src + r * (cols / 256), out.data<float>() + r * cols, cols);
        } else if (ht.desc.dtype == DType::Q4_K) {
            int64_t nbk = cols / 256;
            const auto* src = reinterpret_cast<const BlockQ4_K*>(ht.bytes().data());
            for (int64_t r = 0; r < rows; ++r) dequantize_row_q4_k(src + r * nbk, out.data<float>() + r * cols, cols);
        } else if (ht.desc.dtype == DType::Q5_K) {
            int64_t nbk = cols / 256;
            const auto* src = reinterpret_cast<const BlockQ5_K*>(ht.bytes().data());
            for (int64_t r = 0; r < rows; ++r) dequantize_row_q5_k(src + r * nbk, out.data<float>() + r * cols, cols);
        } else if (ht.desc.dtype == DType::Q6_K) {
            int64_t nbk = cols / 256;
            const auto* src = reinterpret_cast<const BlockQ6_K*>(ht.bytes().data());
            for (int64_t r = 0; r < rows; ++r) dequantize_row_q6_k(src + r * nbk, out.data<float>() + r * cols, cols);
        } else if (ht.desc.dtype == DType::Q4_KA) {
            const auto* src = ht.data<BlockQ4_KA>();
            for (int64_t r = 0; r < rows; ++r)
                dequantize_row_q4_ka(src + r * (cols / 256), out.data<float>() + r * cols, cols);
        } else if (ht.desc.dtype == DType::Q6_A) {
            const auto* src = ht.data<BlockQ6_A>();
            for (int64_t r = 0; r < rows; ++r)
                dequantize_row_q6_a(src + r * (cols / 256), out.data<float>() + r * cols, cols);
        } else if (ht.desc.dtype == DType::Q4_A) {
            int64_t nsa = cols / 256;
            const auto* src = reinterpret_cast<const BlockQ4_A*>(ht.bytes().data());
            for (int64_t r = 0; r < rows; ++r) dequantize_row_q4_a(src + r * nsa, out.data<float>() + r * cols, cols);
        } else if (ht.desc.dtype == DType::Q8_A) {
            int64_t nsa = cols / 256;
            const auto* src = reinterpret_cast<const BlockQ8_A*>(ht.bytes().data());
            for (int64_t r = 0; r < rows; ++r) dequantize_row_q8_a(src + r * nsa, out.data<float>() + r * cols, cols);
        } else {
            throw std::runtime_error("Unsupported dtype conversion to F32");
        }
    }
    return out;
}

TensorAccessClass classify_tensor_access(std::string_view name) {
    const auto has = [&](std::string_view needle) { return name.find(needle) != std::string_view::npos; };
    // PLE / n-gram retrieval tables are never streamed through a hot matmul path.
    if (has("per_layer") || has("ple_key") || has("ple_value") || has("ple_norm") || has("ple_conv") ||
        has(".ple.") || has("ngram") || has("n_gram"))
        return TensorAccessClass::ColdTable;
    // Shared experts are always activated; only routed experts skew by token.
    if (has("shexp") || has("shared_expert") || has("shared_experts"))
        return TensorAccessClass::AlwaysHotDense;
    if (has("_exps") || has("experts") || has(".expert.")) return TensorAccessClass::SparseZipfExpert;
    if (has("state") || has("_cache") || has(".cache") || has("cache_")) return TensorAccessClass::ElasticState;
    return TensorAccessClass::AlwaysHotDense;
}

const char* tensor_access_class_name(TensorAccessClass access_class) {
    switch (access_class) {
        case TensorAccessClass::AlwaysHotDense: return "always_hot_dense";
        case TensorAccessClass::SparseZipfExpert: return "sparse_zipf_expert";
        case TensorAccessClass::ElasticState: return "elastic_state";
        case TensorAccessClass::ColdTable: return "cold_table";
    }
    return "unknown";
}

bool read_hf_text_config(const std::string& config_path, HfTextConfig& out, std::string* err) try {
    std::ifstream in(std::filesystem::path(std::u8string(config_path.begin(), config_path.end())),
                     std::ios::binary | std::ios::ate);
    const auto size = in.tellg();
    if (size <= 0 || size > 64 * 1024 * 1024)
        throw std::runtime_error("Cannot open config.json or it is too large");
    std::string contents(static_cast<size_t>(size), '\0');
    in.seekg(0);
    if (!in.read(contents.data(), static_cast<std::streamsize>(contents.size())))
        throw std::runtime_error("Cannot read config.json");
    JsonValue root = JsonValue::parse(contents);
    if (!root.is_object()) throw std::runtime_error("config.json must be a JSON object");
    const auto& top = root.as_object();
    const JsonObject* text = nullptr;
    if (const auto it = top.find("text_config"); it != top.end() && it->second.is_object())
        text = &it->second.as_object();
    const auto lookup = [&](std::string_view key) -> const JsonValue* {
        if (const auto it = top.find(std::string(key)); it != top.end() && !it->second.is_null()) return &it->second;
        if (text) {
            if (const auto it = text->find(std::string(key)); it != text->end() && !it->second.is_null())
                return &it->second;
        }
        return nullptr;
    };
    const auto int_value = [&](std::string_view key) {
        const auto* value = lookup(key);
        if (!value) return 0;
        if (!value->is_number()) throw std::runtime_error("Invalid config.json integer: " + std::string(key));
        const auto number = value->as_int();
        if (number < 0 || number > INT_MAX) throw std::runtime_error("Invalid config.json integer: " + std::string(key));
        return static_cast<int>(number);
    };
    const auto string_value = [&](std::string_view key) {
        const auto* value = lookup(key);
        return value && value->is_string() ? value->as_string() : std::string{};
    };
    out = HfTextConfig{};
    out.model_type = string_value("model_type");
    if (const auto* architectures = lookup("architectures");
        architectures && architectures->is_array() && !architectures->as_array().empty() &&
        architectures->as_array().front().is_string())
        out.architecture = architectures->as_array().front().as_string();
    out.hidden_size = int_value("hidden_size");
    out.num_hidden_layers = int_value("num_hidden_layers");
    out.num_attention_heads = int_value("num_attention_heads");
    out.num_key_value_heads = lookup("num_key_value_heads") ? int_value("num_key_value_heads") : out.num_attention_heads;
    out.head_dim = int_value("head_dim");
    if (!lookup("head_dim") && out.num_attention_heads > 0) out.head_dim = out.hidden_size / out.num_attention_heads;
    out.intermediate_size = int_value("intermediate_size");
    out.vocab_size = int_value("vocab_size");
    out.max_position_embeddings = int_value("max_position_embeddings");
    out.moe_intermediate_size = int_value("moe_intermediate_size");
    out.num_experts = int_value("num_experts");
    if (out.num_experts == 0) out.num_experts = int_value("num_local_experts");
    out.num_experts_per_tok = int_value("num_experts_per_tok");
    out.hc_count = std::max(1, int_value("hc_count"));
    out.hc_lowrank = int_value("hc_lowrank");
    out.indexer_budget = int_value("indexer_budget");
    out.indexer_compress_ratio = int_value("indexer_compress_ratio");
    out.indexer_head_dim = int_value("indexer_head_dim");
    out.indexer_kv_heads = int_value("indexer_kv_heads");
    out.indexer_n_heads = int_value("indexer_n_heads");
    out.heads_per_ngram = int_value("heads_per_ngram");
    out.full_attention_interval = int_value("full_attention_interval");
    if (const auto* types = lookup("layer_types"); types && types->is_array())
        for (const auto& type : types->as_array())
            if (type.is_string()) out.layer_types.push_back(type.as_string());
    out.qwen4_moe = out.model_type == "qwen4_moe" ||
        out.architecture == "Qwen4MoeForConditionalGeneration";
    return true;
} catch (const std::exception& e) {
    if (err) *err = e.what();
    return false;
}

namespace {

struct GgufArchitecture {
    std::string_view name;
    bool rope_neox;
    bool recurrent = false;
};

struct GgufHadamard {
    int block = 0;
    bool gdn_v_grouped = false;
    bool explicit_signs = false;
    std::map<int64_t, std::shared_ptr<const std::vector<int8_t>>> signs;
    std::unordered_set<std::string> pending;

    explicit GgufHadamard(const GgufFile& gf) {
        constexpr std::string_view prefix = "prism.hadamard.";
        const auto& meta = gf.metadata();
        const auto first = meta.lower_bound(std::string(prefix));
        if (first == meta.end() || !first->first.starts_with(prefix)) return;
        const auto version = gf.get_int("prism.hadamard.version");
        const auto tied = gf.get_bool("prism.hadamard.tied_output");
        const auto sign_mode = gf.get_string("prism.hadamard.sign_mode");
        explicit_signs = sign_mode == "explicit";
        if ((version != 1 && version != 2) || (version == 2) != tied ||
            gf.get_string("prism.hadamard.transform") != "normalized-sylvester-walsh-hadamard" ||
            gf.get_string("prism.hadamard.axis") != "input-last-dimension" ||
            (!explicit_signs && sign_mode != "identity"))
            throw std::runtime_error("Unsupported prism.hadamard version, transform, axis or sign mode");
        const auto group = gf.get_int("prism.hadamard.block_size");
        if (group < 64 || group > 1024) throw std::runtime_error("Invalid prism.hadamard.block_size");
        block = static_cast<int>(group);
        validate_hadamard_shape(1, block, block);
        gdn_v_grouped = gf.get_bool("prism.hadamard.gdn_v_grouped");
        auto uints = [&](const std::string& key) {
            std::vector<uint32_t> result;
            if (const auto it = meta.find(key); it != meta.end()) {
                if (const auto* values = std::get_if<std::vector<uint32_t>>(&it->second)) return *values;
                if (const auto* values = std::get_if<std::vector<int32_t>>(&it->second))
                    result.assign(values->begin(), values->end());
            }
            return result;
        };
        if (explicit_signs) parse_signs(uints("prism.hadamard.sign_widths"), uints("prism.hadamard.sign_values"));

        const auto add = [&](const std::string& name) {
            const auto* t = gf.find_tensor(name);
            if (!t || t->shape.size() != 2 || t->shape.back() % block != 0 ||
                (explicit_signs && !signs.contains(t->shape.back())) ||
                !(t->dtype == DType::Q2_0 || t->dtype == DType::PQ2_0 || t->dtype == DType::PTQ1_0) ||
                !pending.insert(name).second)
                throw std::runtime_error("Unsupported or invalid Hadamard-folded tensor: " + name);
        };
        const auto names = gf.get_string_array("prism.hadamard.weight_names");
        const auto inverse = gf.get_string_array("prism.hadamard.inverse_weight_names");
        if (names.empty()) throw std::runtime_error("Missing prism.hadamard.weight_names");
        for (const auto& name : names) {
            if (name == "token_embd.weight")
                throw std::runtime_error("Use prism.hadamard.inverse_weight_names for embeddings");
            add(name);
        }
        for (const auto& name : inverse) {
            if (name != "token_embd.weight") throw std::runtime_error("Unsupported inverse Hadamard lookup: " + name);
            add(name);
        }
        const bool has_output = gf.find_tensor("output.weight") != nullptr;
        if ((tied && (has_output || inverse.empty())) || (!tied && !has_output && !inverse.empty()))
            throw std::runtime_error("Invalid prism.hadamard tied output metadata");
    }

    void parse_signs(const std::vector<uint32_t>& widths, const std::vector<uint32_t>& values) {
        if (widths.empty()) throw std::runtime_error("Missing prism.hadamard.sign_widths");
        size_t offset = 0;
        for (const auto width : widths) {
            if (width == 0 || width % block != 0 || width > values.size() - offset || signs.contains(width))
                throw std::runtime_error("Invalid prism.hadamard sign geometry");
            auto vector = std::make_shared<std::vector<int8_t>>();
            vector->reserve(width);
            for (size_t i = 0; i < width; ++i) {
                const auto value = values[offset++];
                if (value != 1 && value != UINT32_MAX)
                    throw std::runtime_error("prism.hadamard sign must be -1 or 1");
                vector->push_back(value == 1 ? 1 : -1);
            }
            signs.emplace(width, std::move(vector));
        }
        if (offset != values.size()) throw std::runtime_error("prism.hadamard.sign_values length mismatch");
    }

    void attach(HostTensor& tensor, const std::string& name) {
        if (block && pending.erase(name)) {
            tensor.desc.hadamard_block = block;
            if (explicit_signs) tensor.hadamard_signs = signs.at(tensor.desc.shape[tensor.desc.ndim - 1]);
        }
    }
};

constexpr GgufArchitecture supported_architectures[] = {
    {"llama", false}, {"qwen2", true}, {"qwen2moe", true}, {"qwen3", true}, {"qwen3vl", true}, {"qwen3vlmoe", true},
    {"qwen35", true, true}, {"qwen35moe", true, true}, {"qwen4exp", true, true}, {"clover_moe", true, true},
    {"qwen3moe", true}, {"deepseek2", false}, {"mistral", true}, {"mistral3", true}, {"phi3", true},
    {"gemma", true}, {"gemma3", true}, {"gemma4", true}, {"glm4", false},
    {"dense", true}, {"hybrid", true, true}, {"moe", true},
};

HostTensor unit_offset_norm_host(HostTensor t) {
    t = to_f32_host(std::move(t));
    float* ptr = t.data<float>();
    for (int64_t k = 0; k < t.desc.numel(); ++k) ptr[k] += 1.0f;
    return t;
}

std::string normalize_hf_model_arch(std::string_view model_type, std::string_view architecture) {
    if (model_type == "qwen4_moe" || architecture == "Qwen4MoeForConditionalGeneration") return "qwen4exp";
    if (model_type == "qwen2_moe") return "qwen2moe";
    if (model_type == "qwen3_moe") return "qwen3moe";
    if (model_type == "qwen3_vl") return "qwen3vl";
    if (model_type == "qwen3_vl_moe") return "qwen3vlmoe";
    if (model_type == "qwen3_5" || model_type == "qwen3_5_text" || model_type == "qwen3_6" || model_type == "qwen36") return "qwen35";
    if (model_type == "qwen3_5_moe" || model_type == "qwen3_5_moe_text" || model_type == "qwen3_6_moe" || model_type == "qwen36moe") return "qwen35moe";
    if (model_type == "gemma3_text" || model_type == "gemma3" || model_type == "gemma3n") return "gemma3";
    if (model_type == "gemma4_text" || model_type == "gemma4") return "gemma4";
    if (model_type == "llama4" || model_type == "llama4_text") return "llama4";
    if (model_type == "deepseek_v2" || model_type == "deepseek_v3") return "deepseek2";
    if (model_type == "llama_interleaved") return "llama";
    return model_type.empty() ? std::string("llama") : std::string(model_type);
}

// Builds per-pair divisor factors (angle = pos * theta^(-2i/d) / factor[i]) for GQA RoPE scaling.
HostTensor compute_gqa_rope_factors(std::string_view rope_type, double rope_theta, int rot_dim,
                                    double factor, double low_freq_factor, double high_freq_factor,
                                    double original_max_pos, double beta_fast, double beta_slow,
                                    double partial_rotary_factor = 1.0) {
    if (rope_type.empty() || rope_type == "default" || rope_type == "none") return {};
    if (rot_dim < 2 || rot_dim % 2 != 0) throw std::runtime_error("Invalid RoPE rotary dimension for scaling");
    const int pairs = rot_dim / 2;
    auto out = HostTensor::create({pairs}, DType::F32);
    float* dst = out.data<float>();
    if (rope_type == "proportional") {
        const int rot_pairs = static_cast<int>(std::floor(pairs * std::clamp(partial_rotary_factor, 0.0, 1.0)));
        for (int i = 0; i < pairs; ++i)
            dst[i] = i < rot_pairs ? 1.0f : std::numeric_limits<float>::infinity();
        return out;
    }
    if (!(factor > 0.0) || !std::isfinite(factor))
        throw std::runtime_error("Invalid RoPE scaling factor");
    if (rope_type == "linear") {
        for (int i = 0; i < pairs; ++i) dst[i] = static_cast<float>(factor);
        return out;
    }
    if (rope_type == "llama3") {
        if (!(original_max_pos > 0.0) || !(low_freq_factor > 0.0) || !(high_freq_factor > low_freq_factor) ||
            !std::isfinite(low_freq_factor) || !std::isfinite(high_freq_factor))
            throw std::runtime_error("Invalid Llama3 RoPE scaling parameters");
        const double low_wavelen = original_max_pos / low_freq_factor;
        const double high_wavelen = original_max_pos / high_freq_factor;
        for (int i = 0; i < pairs; ++i) {
            const double inv_freq = std::pow(rope_theta, -2.0 * i / rot_dim);
            const double wavelen = 2.0 * std::numbers::pi / inv_freq;
            if (wavelen < high_wavelen) {
                dst[i] = 1.0f;
            } else if (wavelen > low_wavelen) {
                dst[i] = static_cast<float>(factor);
            } else {
                const double smooth = (original_max_pos / wavelen - low_freq_factor) /
                                      (high_freq_factor - low_freq_factor);
                const double new_freq = (1.0 - smooth) * inv_freq / factor + smooth * inv_freq;
                dst[i] = static_cast<float>(inv_freq / new_freq);
            }
        }
        return out;
    }
    if (rope_type == "yarn") {
        if (!(original_max_pos > 0.0) || !(rope_theta > 1.0) || !(beta_slow > 0.0) ||
            !(beta_fast > beta_slow) || !std::isfinite(beta_fast))
            throw std::runtime_error("Invalid YaRN RoPE scaling parameters");
        auto correction = [&](double beta) {
            return rot_dim * std::log(original_max_pos / (2.0 * std::numbers::pi * beta)) /
                   (2.0 * std::log(rope_theta));
        };
        const double low = std::max(0.0, std::floor(correction(beta_fast)));
        const double high = std::min(static_cast<double>(pairs - 1), std::ceil(correction(beta_slow)));
        for (int i = 0; i < pairs; ++i) {
            const double ramp = std::clamp((i - low) / std::max(high - low, 0.001), 0.0, 1.0);
            const double extrap = 1.0 - ramp;
            const double scale = extrap + (1.0 - extrap) / factor;
            dst[i] = static_cast<float>(1.0 / scale);
        }
        return out;
    }
    throw std::runtime_error("Unsupported RoPE scaling type: " + std::string(rope_type));
}

}  // namespace

namespace {

float checkpoint_scale(const HostTensor& tensor) {
    if (tensor.desc.numel() != 1 || (tensor.desc.dtype != DType::F32 && tensor.desc.dtype != DType::F16 &&
        tensor.desc.dtype != DType::BF16))
        throw std::runtime_error("Expected a floating-point scalar weight scale: " + tensor.desc.name);
    const float scale = to_f32_host(tensor).data<float>()[0];
    if (!std::isfinite(scale) || scale <= 0) throw std::runtime_error("Invalid weight scale: " + tensor.desc.name);
    return scale;
}

HostTensor nvfp4_with_scale(HostTensor tensor, float scale) {
    if (scale == 1.f) return tensor;
    const auto& d = tensor.desc;
    auto out = HostTensor::create(std::vector<int64_t>(d.shape.begin(), d.shape.begin() + d.ndim), DType::NVFP4_SCALED);
    out.desc.name = d.name;
    constexpr auto src = dtype_type_size(DType::NVFP4), dst = dtype_type_size(DType::NVFP4_SCALED);
    for (size_t block = 0; block < tensor.bytes().size() / src; ++block) {
        auto* bytes = out.storage.data() + block * dst;
        std::memcpy(bytes, tensor.bytes().data() + block * src, src);
        std::memcpy(bytes + src, &scale, sizeof(scale));
    }
    return out;
}

Nvfp4Triplet safetensors_nvfp4_triplet(const SafetensorsCheckpoint& checkpoint, const std::string& name,
                                     const std::string& packed_name, int64_t rows, int64_t cols) {
    Nvfp4Triplet triplet;
    triplet.prefix = name;
    triplet.weight = packed_name;
    triplet.scale = name + "_scale";
    triplet.rows = rows;
    triplet.cols = cols;
    const auto* packed = checkpoint.find_tensor(packed_name);
    if (packed && packed->shape.size() == 2 && cols <= 0) {
        cols = 2 * packed->shape[1];
        triplet.cols = cols;
    }
    if (!packed || cols <= 0 || cols % 64 || packed->shape != std::vector<int64_t>{rows, cols / 2})
        throw std::runtime_error("Invalid NVFP4 weight or E4M3 block scales: " + name);
    if (checkpoint.find_tensor(name + "_scale_2")) {
        triplet.global_scale = name + "_scale_2";
    } else if (checkpoint.find_tensor(name + "_global_scale")) {
        triplet.global_scale = name + "_global_scale";
        triplet.global_is_inverse = true;
    }
    return triplet;
}

HostTensor pack_safetensors_nvfp4(const SafetensorsCheckpoint& checkpoint, const std::string& name,
                                 const std::string& packed_name, int64_t rows, int64_t cols) {
    auto packed_tensor = pack_nvfp4_triplet_host(checkpoint,
        safetensors_nvfp4_triplet(checkpoint, name, packed_name, rows, cols));
    packed_tensor.desc.name = name;
    return packed_tensor;
}

// Both Safetensors layer parsers use this bank adapter. Only the checkpoint
// layout selects it; expert scheduling never depends on the architecture name.
bool map_safetensors_experts(const SafetensorsCheckpoint& checkpoint, const std::string& prefix,
                            int64_t experts, int64_t hidden, int64_t intermediate, LoadedLayerRaw& layer,
                            CpuWorkers* workers) {
    const auto packed_entry = [&](const std::string& name) {
        const auto* entry = checkpoint.find_tensor(name);
        if (!entry) entry = checkpoint.find_tensor(name + "_packed");
        if (!entry || (entry->dtype != DType::U8 && entry->dtype != DType::I8))
            return static_cast<const SafetensorsEntry*>(nullptr);
        return entry;
    };
    constexpr std::array projections{"gate_proj.weight", "up_proj.weight", "down_proj.weight"};
    std::vector<std::array<const SafetensorsEntry*, 3>> entries(static_cast<size_t>(experts));
    for (int64_t e = 0; e < experts; ++e) {
        const auto base = prefix + std::to_string(e) + ".";
        for (size_t p = 0; p < projections.size(); ++p) {
            auto*& entry = entries[static_cast<size_t>(e)][p];
            entry = packed_entry(base + projections[p]);
            if (!entry) return false;
        }
    }
    ExpertStore::EncodedPlanes planes;
    const std::array projection_scales{&layer.expert_gate_scale, &layer.expert_up_scale, &layer.expert_down_scale};
    std::array<float*, 3> scales{};
    for (size_t p = 0; p < planes.size(); ++p) {
        planes[p].resize(static_cast<size_t>(experts));
        *projection_scales[p] = HostTensor({experts}, DType::F32);
        scales[p] = projection_scales[p]->data<float>();
    }
    // Mapping also validates every scale block. Keep projection order and
    // assign disjoint output slots so overlapping reads cannot reorder experts.
    const auto fill = [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            const auto p = static_cast<size_t>(i / experts);
            const auto e = static_cast<size_t>(i % experts);
            const auto name = prefix + std::to_string(e) + "." + projections[p];
            const auto triplet = safetensors_nvfp4_triplet(checkpoint, name,
                entries[e][p]->name, p == 2 ? hidden : intermediate,
                p == 2 ? intermediate : hidden);
            planes[p][e] = map_nvfp4_triplet(checkpoint, triplet, Nvfp4ScaleStorage::PerProjection);
            scales[p][e] = planes[p][e].global;
        }
    };
    const auto tasks = experts * static_cast<int64_t>(planes.size());
    if (workers && workers->count() > 1 && experts > 1) {
        // Exceptions must not escape a worker. Report the first failing
        // range in checkpoint order, just like serial validation.
        std::vector<std::exception_ptr> failures(static_cast<size_t>(tasks));
        workers->run(tasks, [&](int64_t begin, int64_t end) {
            try { fill(begin, end); }
            catch (...) { failures[static_cast<size_t>(begin)] = std::current_exception(); }
        });
        for (const auto& failure : failures) if (failure) std::rethrow_exception(failure);
    } else {
        fill(0, tasks);
    }
    layer.expert_store = std::make_shared<const ExpertStore>(std::move(planes));
    layer.experts_gate_up.desc = layer.expert_store->plane(0).desc;
    layer.experts_up.desc = layer.expert_store->plane(1).desc;
    layer.experts_down.desc = layer.expert_store->plane(2).desc;
    return true;
}

}  // namespace

bool parse_gguf_model_raw(const std::string& path, int max_seq_override, LoadedModelRaw& out, std::string* err) try {
    GgufFile gf;
    if (!gf.load(path, err, false)) return false;

    const std::string arch = gf.get_string("general.architecture", "llama");
    const auto spec = std::find_if(std::begin(supported_architectures), std::end(supported_architectures),
        [&](const GgufArchitecture& entry) { return entry.name == arch; });
    if (spec == std::end(supported_architectures)) {
        if (err) *err = "Unsupported GGUF architecture: " + arch;
        return false;
    }
    out.cfg.model_architecture = arch;
    const bool gemma3 = arch == "gemma3";
    const bool gemma4 = arch == "gemma4";
    const bool clover = arch == "clover_moe";
    const bool qwen4exp = arch == "qwen4exp";
    const bool gated_shared_moe = arch == "qwen35moe" || clover || qwen4exp;
    const bool qwen_nextn = arch == "qwen35" || arch == "qwen35moe" || qwen4exp;
    const auto clover_decay = clover ? clover_decay_format(gf) : CloverDecay::log;
    const bool deepseek2 = arch == "deepseek2";
    const std::string prefix = arch + ".";
    auto get_arch_int = [&](const std::string& suffix, int64_t def, bool allow_array = false) {
        const auto key = prefix + suffix;
        const auto it = gf.metadata().find(key);
        if (it == gf.metadata().end()) return def;
        return std::visit([&](const auto& value) -> int64_t {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
                if (std::in_range<int64_t>(value)) return static_cast<int64_t>(value);
            } else if constexpr (std::is_same_v<T, std::vector<int32_t>> ||
                                 std::is_same_v<T, std::vector<uint32_t>>) {
                if (allow_array) return def;
            }
            throw std::runtime_error("Invalid GGUF integer metadata: " + key);
        }, it->second);
    };
    auto dimension = [&](const std::string& suffix, int64_t def, int64_t min = 1, int64_t max = INT_MAX,
                         bool allow_array = false) {
        const auto value = get_arch_int(suffix, def, allow_array);
        if (value < min || value > max) throw std::runtime_error("Invalid GGUF dimension: " + prefix + suffix);
        return static_cast<int>(value);
    };
    auto get_arch_float = [&](const std::string& suffix, double def) {
        return gf.get_float(prefix + suffix, def);
    };

    if (gemma4) {
        const bool multimodal = std::any_of(gf.tensors().begin(), gf.tensors().end(), [](const GgufTensorInfo& t) {
            return t.name.starts_with("v.") || t.name.starts_with("a.") || t.name.starts_with("mm.") ||
                t.name.starts_with("vision.") || t.name.starts_with("vision_") || t.name.starts_with("audio.");
        });
        if (multimodal) {
            if (err) *err = "Gemma 4 vision and audio tensors are unsupported";
            return false;
        }
    }

    if (!gf.find_tensor("token_embd.weight")) {
        if (err) *err = "GGUF missing required tensor: token_embd.weight";
        return false;
    }
    if (!qwen4exp && !gf.find_tensor("output_norm.weight")) {
        if (err) *err = "GGUF missing required tensor: output_norm.weight";
        return false;
    }
    if (qwen4exp && (!gf.find_tensor("output_hc_norm.weight") || !gf.find_tensor("output_hc_down.weight") ||
                     !gf.find_tensor("output_hc_up.weight"))) {
        if (err) *err = "GGUF missing required qwen4exp output_hc_{norm,down,up}.weight tensors";
        return false;
    }

    std::optional<GgufHadamard> hadamard;
    try {
        hadamard.emplace(gf);
        if (hadamard->block && (gemma4 || deepseek2 || get_arch_int("expert_count", 0) > 0))
            throw std::runtime_error("Hadamard-folded weights require dense or GDN CUDA projections");
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return false;
    }
    out.hadamard_folded = hadamard->block != 0;
    auto req = [&](const std::string& name) -> HostTensor {
        if (!gf.find_tensor(name)) throw std::runtime_error("GGUF missing required tensor: " + name);
        auto t = gf.view_tensor(name);
        if ((t.desc.dtype == DType::NVFP4 || dtype_is_fp8(t.desc.dtype)) && t.desc.ndim <= 2 && name.ends_with(".weight")) {
            const auto scale_name = name.substr(0, name.size() - 7) + ".scale";
            if (gf.find_tensor(scale_name)) {
                const float scale = checkpoint_scale(gf.view_tensor(scale_name));
                if (t.desc.dtype == DType::NVFP4) t = nvfp4_with_scale(std::move(t), scale);
                else if (scale != 1.f) {
                    t = to_f32_host(t);
                    for (int64_t i = 0; i < t.desc.numel(); ++i) t.data<float>()[i] *= scale;
                }
            }
        }
        hadamard->attach(t, name);
        return t;
    };
    out.tok_embeddings = req("token_embd.weight");
    if (qwen4exp) {
        out.qwen4.output.norm = to_f32_host(req("output_hc_norm.weight"));
        out.qwen4.output.down = req("output_hc_down.weight");
        out.qwen4.output.up = req("output_hc_up.weight");
    } else {
        out.final_norm_w = to_f32_host(gf.view_tensor("output_norm.weight"));
    }
    if (gf.find_tensor("output.weight")) out.lm_head_w = req("output.weight");

    const auto mtp_layers = qwen_nextn ? get_arch_int("nextn_predict_layers", 0) : 0;
    if (mtp_layers > 0 && gf.find_tensor("d2t") &&
        !gf.find_tensor("blk.0.attn_norm.weight") && !gf.find_tensor("blk.0.hc_attn_norm.weight")) {
        if (err) *err = "GGUF contains only a reduced-vocabulary NextN draft head; a standalone model requires the target trunk";
        return false;
    }
    int64_t emb_vocab = out.tok_embeddings.desc.shape[0];
    int64_t emb_hidden = out.tok_embeddings.desc.shape[1];
    const int num_layers = dimension("block_count", 0, 1,
        static_cast<int64_t>(std::min(gf.tensors().size(), static_cast<size_t>(INT_MAX))));
    if (out.tok_embeddings.desc.ndim != 2 || !std::in_range<int>(emb_vocab))
        throw std::runtime_error("Invalid GGUF embedding shape");

    const int H = dimension("embedding_length", emb_hidden, 1, INT_MAX / 2);
    const int nq = dimension("attention.head_count", 8, 1, INT_MAX, gemma4);
    int nkv = dimension("attention.head_count_kv", nq, 1, nq, gemma4);
    int hd = dimension("attention.key_length", H / nq, 1, 1024);
    auto& mla = out.cfg.dense.mla;
    if (deepseek2) {
        hd = dimension("attention.key_length_mla", hd, 1, 1024);
        nkv = 1;
        mla.query_rank = dimension("attention.q_lora_rank", 0, 0);
        mla.latent_rank = dimension("attention.kv_lora_rank", 0);
        mla.rope_dims = dimension("rope.dimension_count", 0, 2, hd - 1);
        mla.value_dim = dimension("attention.value_length_mla", get_arch_int("attention.value_length", 0), 1, 1024);
        mla.leading_dense_layers = dimension("leading_dense_block_count",
            get_arch_int("expert_count", 0) > 0 ? 0 : num_layers, 0, num_layers);
        if (2 * int64_t{mla.latent_rank} + mla.rope_dims > (48 * 1024 - 128) / 4 ||
            int64_t{nq} * (int64_t{hd} + mla.value_dim + mla.latent_width()) > INT_MAX)
            throw std::runtime_error("Invalid DeepSeek MLA dimensions");
    }
    if (2 * (int64_t{nq} + nkv) * hd > INT_MAX)
        throw std::runtime_error("GGUF attention width exceeds supported indexing");
    const int inter = dimension("feed_forward_length", int64_t{H} * 3, 1, INT_MAX / 2, gemma4);
    int ctx_len = dimension("context_length", 4096);
    if (max_seq_override > 0) ctx_len = max_seq_override;
    else ctx_len = std::min(ctx_len, 4096);

    float eps = static_cast<float>(get_arch_float("attention.layer_norm_rms_epsilon", 1e-6));
    float rope_theta = static_cast<float>(get_arch_float("rope.freq_base", 10000.0));
    int rot_dim = dimension("rope.dimension_count", hd, 2, hd);
    float partial_rot = (hd > 0) ? (static_cast<float>(rot_dim) / static_cast<float>(hd)) : 1.0f;

    if (!deepseek2 && get_arch_int("attention.value_length", hd) != hd) {
        if (err) *err = "Distinct GGUF attention key and value lengths are unsupported";
        return false;
    }
    const auto scaling = gf.get_string(prefix + "rope.scaling.type", "none");
    const bool mla_scaled_rope = deepseek2 && (scaling == "linear" || scaling == "yarn");
    const bool gqa_scaled_rope = !deepseek2 && (scaling == "linear" || scaling == "yarn" || scaling == "llama3");
    if (scaling != "none" && !mla_scaled_rope && !gqa_scaled_rope && !gf.find_tensor("rope_freqs.weight")) {
        if (err) *err = "Unsupported GGUF RoPE scaling: " + scaling;
        return false;
    }
    if (out.tok_embeddings.desc.ndim != 2 || H != emb_hidden || nq <= 0 || nkv <= 0 ||
        nq % nkv != 0 || hd <= 0 || inter <= 0 || ctx_len <= 0 || rot_dim < 2 ||
        rot_dim > hd || (rot_dim % 2) != 0 || !std::isfinite(rope_theta) || rope_theta <= 0 ||
        (deepseek2 && (!(eps > 0) || !std::isfinite(eps)))) {
        if (err) *err = "Invalid GGUF attention or embedding dimensions for " + arch;
        return false;
    }

    out.cfg.vocab_size = static_cast<int>(emb_vocab);
    if (mtp_layers < 0 || mtp_layers > 1 || mtp_layers >= num_layers) {
        if (err) *err = "Qwen GGUF supports a single optional NextN block after the trunk";
        return false;
    }
    out.cfg.num_layers = num_layers - static_cast<int>(mtp_layers);
    if (arch == "gemma" || gemma3 || gemma4) {
        out.cfg.embed_scale = std::sqrt(static_cast<float>(H));
    }
    if (gemma4 || gemma3) {
        out.cfg.final_logit_softcapping = static_cast<float>(get_arch_float("final_logit_softcapping", 0.0));
    }
    out.cfg.dense.hidden_size = H;
    out.cfg.dense.num_attention_heads = nq;
    out.cfg.dense.num_key_value_heads = nkv;
    out.cfg.dense.head_dim = hd;
    out.cfg.dense.intermediate_size = inter;
    out.cfg.dense.max_seq_len = ctx_len;
    out.cfg.dense.rms_norm_eps = eps;
    out.cfg.dense.rope_theta = rope_theta;
    out.cfg.dense.partial_rotary_factor = partial_rot;
    out.cfg.dense.rope_neox = spec->rope_neox;
    out.cfg.dense.qk_norm = false;
    if (arch == "qwen3vl" || arch == "qwen35" || arch == "qwen35moe" || qwen4exp) {
        const auto sections = gf.get_int_array(prefix + "rope.dimension_sections");
        if (!sections.empty() || arch == "qwen3vl") {
            if (sections.size() != 4 || sections[3] != 0 ||
                std::any_of(sections.begin(), sections.end(), [rot_dim](auto n) { return n < 0 || n > rot_dim / 2; }) ||
                sections[0] + sections[1] + sections[2] != rot_dim / 2)
                throw std::runtime_error("Invalid interleaved M-RoPE sections for " + arch);
            std::copy_n(sections.begin(), 3, out.cfg.dense.mrope_sections.begin());
        }
    }
    if (qwen4exp) {
        auto& q4 = out.cfg.qwen4exp;
        q4.residual_streams = dimension("hyper_connection.count",
            get_arch_int("residual_streams", 4), 2, 8);
        q4.hc_low_rank = dimension("hyper_connection.low_rank", 256, 1, 4096);
        q4.indexer_head_count = dimension("attention.indexer.head_count", 4, 1, 64);
        q4.indexer_key_length = dimension("attention.indexer.key_length", 128, 1, 512);
        q4.indexer_top_k = dimension("attention.indexer.top_k", 2048, 0, 65536);
        q4.qsa_block_tokens = dimension("qsa.block_tokens", 4, 1, 32);
        const auto compress_ratios = gf.get_int_array(prefix + "attention.compress_ratios");
        for (int64_t r : compress_ratios) {
            if (r > 0) {
                q4.qsa_block_tokens = static_cast<int>(r);
                break;
            }
        }
        q4.qsa_top_k = q4.qsa_block_tokens > 0 ? (q4.indexer_top_k / q4.qsa_block_tokens) : 0;
        const auto ple_layers = gf.get_int_array(prefix + "ple.layers");
        if (!ple_layers.empty()) {
            q4.ple_layers.assign(ple_layers.begin(), ple_layers.end());
            q4.ple_head_dim = dimension("embedding_length_per_layer_input", 128, 1, 4096);
            q4.ple_ngram_size = dimension("ple.ngram_size", 3, 2, 8);
            q4.ple_heads_per_ngram = dimension("ple.heads_per_ngram", 8, 1, 64);
            q4.ple_conv_kernel = dimension("ple.conv_kernel", 4, 1, 16);
            if (ple_layers.size() > 1 && q4.ple_conv_kernel > 1)
                throw std::runtime_error("Qwen4 PLE convolution supports only one PLE layer");
            q4.ple_eos_token_id = dimension("ple.eos_token_id", 248044, 0, INT_MAX);
            q4.ple_image_token_id = dimension("ple.image_token_id", q4.ple_eos_token_id, 0, INT_MAX);
            q4.ple_layer_multipliers = gf.get_uint64_array(prefix + "ple.layer_multipliers");
            q4.ple_head_offsets = gf.get_uint64_array(prefix + "ple.head_offsets");
            q4.ple_head_vocab_sizes = gf.get_uint64_array(prefix + "ple.head_vocab_sizes");
            const auto attach_ple_table = [&](const GgufFile& src_gf, const std::string& src_path) -> bool {
                const auto* t = src_gf.find_tensor("per_layer_token_embd.weight");
                if (!t || t->shape.size() != 2 || t->shape[1] != q4.ple_head_dim) return false;
                q4.ngram_table_path = src_path;
                q4.ple_table_offset = src_gf.data_offset() + t->offset;
                q4.ple_table_rows = static_cast<uint64_t>(t->shape[0]);
                q4.ple_table_dtype = t->dtype;
                if (src_gf.find_tensor("per_layer_token_embd.scale")) {
                    q4.ple_scale = checkpoint_scale(src_gf.view_tensor("per_layer_token_embd.scale"));
                }
                return true;
            };
            bool found_ple = attach_ple_table(gf, path);
            if (!found_ple && !q4.ngram_table_path.empty()) {
                GgufFile shard;
                if (shard.load(q4.ngram_table_path, nullptr, false))
                    found_ple = attach_ple_table(shard, q4.ngram_table_path);
            }
            if (!found_ple) {
                const int64_t split_count = gf.get_int("split.count", 1);
                if (split_count > 1) {
                    const auto pos_tag = path.rfind("-00001-of-");
                    if (pos_tag != std::string::npos) {
                        for (int64_t s = 2; s <= split_count && !found_ple; ++s) {
                            char buf[16];
                            std::snprintf(buf, sizeof(buf), "-%05lld-of-", static_cast<long long>(s));
                            std::string shard_path = path.substr(0, pos_tag) + buf + path.substr(pos_tag + 10);
                            GgufFile shard;
                            if (shard.load(shard_path, nullptr, false))
                                found_ple = attach_ple_table(shard, shard_path);
                        }
                    }
                }
            }
            if (!found_ple) {
                const auto sidecar = discover_ngram_sidecar(path, q4.ngram_table_path);
                if (!sidecar.empty()) {
                    GgufFile shard;
                    if (shard.load(sidecar, nullptr, false)) found_ple = attach_ple_table(shard, sidecar);
                }
            }
            if (!found_ple) {
                if (err) *err = "Qwen4Exp PLE enabled in metadata, but per_layer_token_embd.weight was not found in model or split shards";
                return false;
            }
        }
    } else if (!out.cfg.qwen4exp.ngram_table_path.empty()) {
        out.cfg.qwen4exp.ngram_table_path = discover_ngram_sidecar(path, out.cfg.qwen4exp.ngram_table_path);
    }
    out.cfg.deepstack_layers = arch == "qwen3vl" ? dimension("n_deepstack_layers", 0, 0, out.cfg.num_layers - 1) : 0;
    out.cfg.dense.weight_dtype = out.lm_head_w.bytes().empty() ? out.tok_embeddings.desc.dtype : out.lm_head_w.desc.dtype;

    out.cfg.gdn.hidden_size = H;
    out.cfg.gdn.intermediate_size = inter;
    out.cfg.gdn.rms_norm_eps = eps;
    out.cfg.gdn.tiled_value_heads = arch == "qwen35" || gated_shared_moe;
    out.cfg.gdn.sigmoid_output_gate = qwen4exp;
    out.cfg.gdn.num_k_heads = dimension("ssm.group_count", nkv);
    out.cfg.gdn.num_v_heads = dimension("ssm.time_step_rank", nq);
    out.cfg.gdn.head_k_dim = dimension("ssm.state_size", hd);
    int ssm_inner = dimension("ssm.inner_size", int64_t{nq} * hd);
    out.cfg.gdn.head_v_dim = (out.cfg.gdn.num_v_heads > 0 && ssm_inner >= out.cfg.gdn.num_v_heads && (ssm_inner % out.cfg.gdn.num_v_heads == 0))
        ? (ssm_inner / out.cfg.gdn.num_v_heads)
        : ssm_inner;

    out.cfg.moe.hidden_size = H;
    out.cfg.moe.intermediate_size = dimension("expert_feed_forward_length", inter, 1, INT_MAX / 2);
    out.cfg.moe.num_experts = dimension("expert_count", 0, 0);
    out.cfg.moe.top_k = dimension("expert_used_count", 2);
    out.cfg.moe.norm_topk_prob = gf.get_bool(prefix + "expert_weights_norm",
        gf.get_bool(prefix + "norm_topk_prob", !deepseek2 && arch != "qwen2moe"));
    const int mla_experts = out.cfg.moe.num_experts;
    if (gated_shared_moe) {
        const auto scale = static_cast<float>(get_arch_float("expert_weights_scale", 1.0));
        if (!std::isfinite(scale) || scale < 0) {
            if (err) *err = "Invalid gated MoE expert_weights_scale";
            return false;
        }
        out.cfg.moe.norm_topk_prob = true;
        out.cfg.moe.expert_weights_scale = scale == 0 ? 1.0f : scale;
    } else if (gemma4) {
        out.cfg.moe.norm_topk_prob = true;
    }
    const int shared_experts = deepseek2 ? dimension("expert_shared_count", 0, 0) : 0;
    if (deepseek2) {
        const auto gating = get_arch_int("expert_gating_func", 1);
        const float scale = static_cast<float>(get_arch_float("expert_weights_scale", 1.0));
        if (gating < 0 || gating > 2 || !std::isfinite(scale) || scale < 0 || shared_experts < 0) {
            if (err) *err = "Invalid DeepSeek MoE routing metadata";
            return false;
        }
        out.cfg.moe.sigmoid_router = gating == 2;
        out.cfg.moe.expert_weights_scale = scale == 0 ? 1.0f : scale;
        const auto groups = std::max<int64_t>(1, get_arch_int("expert_group_count", 1));
        const auto groups_used = get_arch_int("expert_group_used_count", groups);
        if (groups > 128 || groups_used < 1 || groups_used > groups ||
            (groups > 1 && (mla_experts % groups != 0 || mla_experts / groups < 2 ||
                            out.cfg.moe.top_k > groups_used * (mla_experts / groups)))) {
            if (err) *err = "Invalid DeepSeek MoE expert groups";
            return false;
        }
        out.cfg.moe.expert_groups = static_cast<int>(groups);
        out.cfg.moe.expert_groups_used = static_cast<int>(groups_used);
    }
    out.cfg.moe.gpu_resident_experts = out.cfg.moe.num_experts;
    out.cfg.moe.rms_norm_eps = eps;

    auto matrix = [](const HostTensor& tensor, int64_t rows, int64_t cols) {
        return tensor.desc.ndim == 2 && tensor.desc.shape[0] == rows && tensor.desc.shape[1] == cols;
    };
    if ((!out.lm_head_w.bytes().empty() && !matrix(out.lm_head_w, emb_vocab, H)) ||
        (!qwen4exp && (out.final_norm_w.desc.ndim != 1 || out.final_norm_w.desc.shape[0] != H))) {
        if (err) *err = "Invalid GGUF output weight or norm shape";
        return false;
    }
    if (qwen4exp) {
        const int64_t hc_dim = static_cast<int64_t>(out.cfg.qwen4exp.residual_streams) * H;
        const int64_t hc_lr = out.cfg.qwen4exp.hc_low_rank;
        if (out.qwen4.output.norm.desc.ndim != 1 || out.qwen4.output.norm.desc.shape[0] != hc_dim ||
            !matrix(out.qwen4.output.down, hc_lr, hc_dim) || !matrix(out.qwen4.output.up, hc_dim, hc_lr)) {
            if (err) *err = "Invalid GGUF qwen4exp output_hc tensor shapes";
            return false;
        }
    }

    bool saw_gdn = false, saw_moe = false;
    out.layers.resize(static_cast<size_t>(num_layers));

    auto layer_int = [&](const std::string& suffix, int index, int fallback) -> int {
        auto meta = gf.metadata().find(prefix + suffix);
        if (meta == gf.metadata().end()) return fallback;
        auto at = [&](const auto& values) {
            if (values.size() != static_cast<size_t>(num_layers)) {
                throw std::runtime_error("Invalid GGUF per-layer array: " + prefix + suffix);
            }
            const int64_t value = values[index];
            if (value < 0 || value > INT_MAX)
                throw std::runtime_error("Invalid GGUF per-layer dimension: " + prefix + suffix);
            return static_cast<int>(value);
        };
        if (const auto* values = std::get_if<std::vector<int32_t>>(&meta->second)) return at(*values);
        if (const auto* values = std::get_if<std::vector<uint32_t>>(&meta->second)) return at(*values);
        if (const auto* values = std::get_if<std::vector<bool>>(&meta->second)) return at(*values);
        if (const auto* value = std::get_if<bool>(&meta->second)) return *value;
        return dimension(suffix, fallback, 0);
    };

    {
        const int64_t ple = gemma4 ? get_arch_int("embedding_length_per_layer_input", 0) : 0;
        if (ple < 0 || ple > std::numeric_limits<int>::max() / num_layers)
            throw std::runtime_error("Invalid Gemma 4 per-layer input width");
        if (ple > 0) {
            auto& weights = out.gemma_inputs;
            weights.token_embeddings = req("per_layer_token_embd.weight");
            weights.projection = req("per_layer_model_proj.weight");
            weights.norm = to_f32_host(req("per_layer_proj_norm.weight"));
            const int64_t width = ple * num_layers;
            if (!matrix(weights.token_embeddings, emb_vocab, width) || !matrix(weights.projection, width, H) ||
                weights.norm.desc.ndim != 1 || weights.norm.desc.shape[0] != ple)
                throw std::runtime_error("Invalid Gemma 4 per-layer input weights");
        }
        const int window = dimension("attention.sliding_window", 0, 0);
        const int shared_kv = gemma4 ? dimension("attention.shared_kv_layers", 0, 0, num_layers - 1) : 0;
        const int swa_hd = gemma4 ? dimension("attention.key_length_swa", hd, 2, 1024) : hd;
        const int swa_rot = gemma4 ? dimension("rope.dimension_count_swa", swa_hd, 2, swa_hd) : rot_dim;
        const float swa_theta = (gemma4 || gemma3)
            ? static_cast<float>(get_arch_float("rope.freq_base_swa", gemma3 ? 10000.0 : rope_theta)) : rope_theta;
        const float gemma3_attn_scale = gemma3 && gf.metadata().contains(prefix + "attention.query_pre_attn_scalar")
            ? 1.0f / std::sqrt(static_cast<float>(get_arch_float("attention.query_pre_attn_scalar", static_cast<double>(hd))))
            : 0.0f;
        if (gemma4 && (window < 0 || shared_kv < 0 || shared_kv >= num_layers || swa_hd < 2 ||
                       get_arch_int("attention.value_length_swa", swa_hd) != swa_hd ||
                       swa_rot < 2 || swa_rot > swa_hd || swa_rot % 2 != 0 ||
                       !(swa_theta > 0) || !std::isfinite(swa_theta) ||
                       !(eps > 0) || !std::isfinite(eps) ||
                       out.cfg.final_logit_softcapping < 0 || !std::isfinite(out.cfg.final_logit_softcapping))) {
            throw std::runtime_error("Invalid Gemma 4 attention or softcapping metadata");
        }
        if (gemma4 && window > 0 && !gf.metadata().contains(prefix + "attention.sliding_window_pattern")) {
            throw std::runtime_error("Gemma 4 GGUF missing attention.sliding_window_pattern");
        }
        int last_kv_source[2] = {-1, -1};
        if (gf.find_tensor("rope_freqs.weight")) {
            out.rope_factors = to_f32_host(req("rope_freqs.weight"));
            if (out.rope_factors.desc.ndim != 1 || out.rope_factors.desc.shape[0] != rot_dim / 2 ||
                std::any_of(out.rope_factors.data<float>(), out.rope_factors.data<float>() + rot_dim / 2,
                            [&](float factor) { return !(factor > 0) || (!gemma4 && !std::isfinite(factor)); })) {
                throw std::runtime_error("Invalid GGUF RoPE frequency factors");
            }
        } else if (gqa_scaled_rope) {
            out.rope_factors = compute_gqa_rope_factors(
                scaling, rope_theta, rot_dim,
                get_arch_float("rope.scaling.factor", 1.0),
                get_arch_float("rope.scaling.low_freq_factor", 1.0),
                get_arch_float("rope.scaling.high_freq_factor", 4.0),
                static_cast<double>(get_arch_int("rope.scaling.original_context_length", get_arch_int("context_length", 4096))),
                get_arch_float("rope.scaling.yarn_beta_fast", 32.0),
                get_arch_float("rope.scaling.yarn_beta_slow", 1.0));
        }
        if (deepseek2) {
            const bool yarn = scaling == "yarn";
            const double factor = mla_scaled_rope ? get_arch_float("rope.scaling.factor", 1.0) : 1.0;
            const double attn_factor = get_arch_float("rope.scaling.attn_factor", 1.0);
            const double log_mul = get_arch_float("rope.scaling.yarn_log_multiplier", 0.0);
            const double ext = yarn ? get_arch_float("rope.scaling.yarn_ext_factor", 1.0) : 0.0;
            const double original = static_cast<double>(get_arch_int("rope.scaling.original_context_length",
                get_arch_int("context_length", 4096)));
            const double beta_fast = get_arch_float("rope.scaling.yarn_beta_fast", 32.0);
            const double beta_slow = get_arch_float("rope.scaling.yarn_beta_slow", 1.0);
            if (!(factor > 0) || !std::isfinite(factor) || !(attn_factor > 0) ||
                !std::isfinite(attn_factor) || !std::isfinite(log_mul) || !std::isfinite(ext) ||
                (yarn && (!(original > 0) || !(rope_theta > 1) ||
                          !(beta_slow > 0) || !(beta_fast > beta_slow) || !std::isfinite(beta_fast)))) {
                throw std::runtime_error("Invalid DeepSeek MLA RoPE scaling");
            }
            // DeepSeek GGUF stores 0.1 * mscale_all_dim. YaRN scales scores and rotary components separately.
            const double log_factor = std::log(factor);
            const double amplitude = attn_factor * (ext != 0 && log_mul == 0 ? 1 + 0.1 * log_factor : 1);
            mla.rope_amplitude = static_cast<float>(amplitude);
            const double score_scale = scaling == "linear" && factor > 1
                ? 1 + 0.1 * log_factor : amplitude * (1 + log_mul * log_factor);
            mla.attention_scale = static_cast<float>(score_scale * score_scale / std::sqrt(hd));
            if (!(mla.attention_scale > 0) || !std::isfinite(mla.attention_scale) ||
                !(mla.rope_amplitude > 0) || !std::isfinite(mla.rope_amplitude)) {
                throw std::runtime_error("Invalid DeepSeek MLA attention scale");
            }
            auto frequencies = HostTensor::create({mla.rope_dims / 2}, DType::F32);
            auto correction = [&](double beta) {
                return mla.rope_dims * std::log(original / (2 * std::numbers::pi * beta)) /
                    (2 * std::log(rope_theta));
            };
            const double low = yarn ? std::max(0.0, std::floor(correction(beta_fast))) : 0.0;
            const double high = yarn ? std::min(mla.rope_dims - 1.0, std::ceil(correction(beta_slow))) : 0.0;
            const float* factors = out.rope_factors.bytes().empty() ? nullptr : out.rope_factors.data<float>();
            for (int i = 0; i < mla.rope_dims / 2; ++i) {
                const double extrapolate = ext * (1 - std::clamp((i - low) / std::max(high - low, 0.001), 0.0, 1.0));
                const double freq = std::pow(rope_theta, -2.0 * i / mla.rope_dims);
                frequencies.data<float>()[i] = static_cast<float>(
                    freq * (extrapolate + (1 - extrapolate) / factor) / (factors ? factors[i] : 1.0f));
            }
            out.rope_factors = std::move(frequencies);
        }
        for (int i = 0; i < num_layers; ++i) {
            const bool mtp = i >= out.cfg.num_layers;
            std::string p = "blk." + std::to_string(i) + ".";
            LoadedLayerRaw& L = out.layers[static_cast<size_t>(i)];
            int layer_nq = nq, layer_nkv = nkv, layer_hd = hd, layer_inter = inter;
            if (gemma4) {
                const int swa = layer_int("attention.sliding_window_pattern", i, 0);
                if (swa < 0 || swa > 1 || (swa && window == 0)) {
                    throw std::runtime_error("Invalid Gemma 4 sliding-window pattern: " + p);
                }
                layer_nq = layer_int("attention.head_count", i, nq);
                layer_nkv = layer_int("attention.head_count_kv", i, nkv);
                layer_hd = swa ? swa_hd : hd;
                layer_inter = layer_int("feed_forward_length", i, inter);
                L.rotary_dims = swa ? swa_rot : rot_dim;
                L.rope_theta = swa ? swa_theta : rope_theta;
                L.sliding_window = swa ? window : 0;
                if (i >= num_layers - shared_kv) {
                    L.kv_source_layer = last_kv_source[swa];
                    if (L.kv_source_layer < 0) throw std::runtime_error("Missing Gemma 4 shared KV source: " + p);
                    const auto& source = out.layers[L.kv_source_layer];
                    if (layer_nkv != 0 && layer_nkv != source.kv_heads) {
                        throw std::runtime_error("Incompatible Gemma 4 shared KV head count: " + p);
                    }
                    layer_nkv = source.kv_heads;
                } else {
                    last_kv_source[swa] = i;
                }
                if (layer_nq <= 0 || layer_nkv <= 0 || layer_nq % layer_nkv != 0 ||
                    2 * (int64_t{layer_nq} + layer_nkv) * layer_hd > INT_MAX ||
                    layer_inter <= 0 || layer_inter > INT_MAX / 2) {
                    throw std::runtime_error("Invalid Gemma 4 layer dimensions: " + p);
                }
                L.query_heads = layer_nq;
                L.kv_heads = layer_nkv;
                L.head_dim = layer_hd;
                L.geglu = true;
                L.v_norm = true;
                L.attention_scale = 1.0f;
                if (i == 0) out.cfg.dense.num_key_value_heads = layer_nkv;
            } else if (gemma3) {
                const bool has_pat = gf.metadata().contains(prefix + "attention.sliding_window_pattern");
                const int swa = has_pat ? layer_int("attention.sliding_window_pattern", i, 0) : ((i + 1) % 6 != 0 ? 1 : 0);
                L.sliding_window = (swa && window > 0) ? window : 0;
                L.rope_theta = swa ? swa_theta : rope_theta;
                L.geglu = true;
                L.attention_scale = gemma3_attn_scale;
            } else if (arch == "gemma") {
                L.geglu = true;
                L.sliding_window = window;
            } else if (window > 0) {
                L.sliding_window = window;
            }

            if (qwen4exp) {
                const int hc = out.cfg.qwen4exp.residual_streams;
                const int hc_dim = hc * H;
                const int hc_lr = out.cfg.qwen4exp.hc_low_rank;
                auto load_hc = [&](const std::string& tag, HostTensor& norm, HostTensor& down_inject,
                                   HostTensor& down, HostTensor& up, HostTensor& inject) {
                    norm = to_f32_host(req(p + tag + "_norm.weight"));
                    up = req(p + tag + "_up.weight");
                    if (norm.desc.ndim != 1 || norm.desc.shape[0] != hc_dim || !matrix(up, hc_dim, hc_lr))
                        throw std::runtime_error("Invalid qwen4exp HC norm/up shape: " + p + tag);
                    if (gf.find_tensor(p + tag + "_down_inject.weight")) {
                        down_inject = req(p + tag + "_down_inject.weight");
                        if (!matrix(down_inject, hc_lr + hc, hc_dim))
                            throw std::runtime_error("Invalid qwen4exp HC down_inject shape: " + p + tag);
                    } else {
                        down = req(p + tag + "_down.weight");
                        inject = req(p + tag + "_inject.weight");
                        if (!matrix(down, hc_lr, hc_dim) || !matrix(inject, hc, hc_dim))
                            throw std::runtime_error("Invalid qwen4exp HC down/inject shape: " + p + tag);
                        if (down.desc.dtype == inject.desc.dtype && same_weight_basis(down, inject)) {
                            down_inject = concat_rows_same_dtype({down, inject});
                            down = HostTensor{};
                            inject = HostTensor{};
                        }
                    }
                };
                load_hc("hc_attn", L.qwen4.attention.norm, L.qwen4.attention.down_inject, L.qwen4.attention.down, L.qwen4.attention.up, L.qwen4.attention.inject);
                load_hc("hc_ffn", L.qwen4.feed_forward.norm, L.qwen4.feed_forward.down_inject, L.qwen4.feed_forward.down, L.qwen4.feed_forward.up, L.qwen4.feed_forward.inject);
                const auto& ple_layers = out.cfg.qwen4exp.ple_layers;
                if (std::find(ple_layers.begin(), ple_layers.end(), i) != ple_layers.end()) {
                    L.qwen4.ple.enabled = true;
                    L.qwen4.ple.key = req(p + "ple_key.weight");
                    L.qwen4.ple.value = req(p + "ple_value.weight");
                    L.qwen4.ple.norm_key = to_f32_host(req(p + "ple_norm_key.weight"));
                    L.qwen4.ple.norm_query = to_f32_host(req(p + "ple_norm_query.weight"));
                    L.qwen4.ple.norm_conv = to_f32_host(req(p + "ple_norm_conv.weight"));
                    L.qwen4.ple.conv1d = to_f32_host(req(p + "ple_conv1d.weight"));
                    const int ple_in_dim = (out.cfg.qwen4exp.ple_ngram_size - 1) * out.cfg.qwen4exp.ple_heads_per_ngram *
                                           out.cfg.qwen4exp.ple_head_dim;
                    if (!matrix(L.qwen4.ple.key, hc_dim, ple_in_dim) || !matrix(L.qwen4.ple.value, H, ple_in_dim) ||
                        L.qwen4.ple.norm_key.desc.numel() != hc_dim || L.qwen4.ple.norm_query.desc.numel() != hc_dim ||
                        L.qwen4.ple.norm_conv.desc.numel() != hc_dim ||
                        L.qwen4.ple.conv1d.desc.numel() != int64_t{hc_dim} * out.cfg.qwen4exp.ple_conv_kernel) {
                        throw std::runtime_error("Invalid qwen4exp PLE tensor shapes: " + p);
                    }
                }
            }

            const bool has_attn = deepseek2 || gf.find_tensor(p + "attn_q.weight") || gf.find_tensor(p + "attn_qkv.weight");
            const bool has_gdn = gf.find_tensor(p + "ssm_conv1d.weight") || gf.find_tensor(p + "gdn_conv.weight");
            if (!deepseek2 && gf.find_tensor(p + "attn_kv_a_mqa.weight")) {
                throw std::runtime_error("GGUF architecture " + arch + " requires multi-head latent attention");
            }
            const bool has_four_norms = gemma4 ||
                (gf.find_tensor(p + "post_attention_norm.weight") && gf.find_tensor(p + "ffn_norm.weight"));
            const bool has_moe = gf.find_tensor(p + "ffn_gate_inp.weight") != nullptr;
            if (deepseek2 && has_moe != (i >= mla.leading_dense_layers)) {
                throw std::runtime_error("DeepSeek MLA layer disagrees with leading_dense_block_count: " + p);
            }
            if (mtp && (!has_attn || has_gdn))
                throw std::runtime_error("Qwen NextN requires a full-attention block: " + p);
            if (has_gdn && !spec->recurrent) throw std::runtime_error("Unexpected GGUF recurrent attention: " + arch);
            if (gated_shared_moe && !has_moe) throw std::runtime_error("Missing gated MoE router: " + p);
            if (!has_attn && !has_gdn && !has_moe) throw std::runtime_error("GGUF layer has no supported attention: " + p);
            if (has_moe) {
                saw_moe = true;
                const auto f32_vector = [&](const std::string& name, int width) {
                    auto t = to_f32_host(req(p + name));
                    if (t.desc.ndim != 1 || t.desc.shape[0] != width ||
                        std::any_of(t.data<float>(), t.data<float>() + width, [](float x) { return !std::isfinite(x); }))
                        throw std::runtime_error("Invalid GGUF vector: " + p + name);
                    return t;
                };
                const auto ff_norm = p + "post_attention_norm.weight";
                if (!qwen4exp) {
                    L.mlp_norm = f32_vector(gated_shared_moe && gf.find_tensor(ff_norm) ? "post_attention_norm.weight" : "ffn_norm.weight", H);
                }
                if (gemma4) {
                    L.routed_norm = f32_vector("pre_ffw_norm_2.weight", H);
                    L.dense_post_norm = f32_vector("post_ffw_norm_1.weight", H);
                    L.routed_post_norm = f32_vector("post_ffw_norm_2.weight", H);
                    L.router_scale = f32_vector("ffn_gate_inp.scale", H);
                    for (int h = 0; h < H; ++h) L.router_scale.data<float>()[h] /= std::sqrt(static_cast<float>(H));
                }
                L.router_w = to_f32_host(req(p + "ffn_gate_inp.weight"));
                if (L.router_w.desc.shape[0] > std::numeric_limits<int>::max())
                    throw std::runtime_error("GGUF expert count exceeds supported indexing: " + p);
                const int E = static_cast<int>(L.router_w.desc.shape[0]);
                if ((!qwen4exp && (L.mlp_norm.desc.ndim != 1 || L.mlp_norm.desc.shape[0] != H)) ||
                    L.router_w.desc.ndim != 2 || L.router_w.desc.shape[1] != H || E < out.cfg.moe.top_k ||
                    out.cfg.moe.top_k <= 0 || ((gemma4 || gated_shared_moe) && E != mla_experts)) {
                    throw std::runtime_error("Unsupported GGUF expert router shape: " + p);
                }
                if (deepseek2) {
                    if (E != mla_experts) {
                        throw std::runtime_error("Invalid DeepSeek MoE router or FFN norm: " + p);
                    }
                    if (gf.find_tensor(p + "exp_probs_b.bias")) {
                        L.router_bias = to_f32_host(req(p + "exp_probs_b.bias"));
                        if (L.router_bias.desc.ndim != 1 || L.router_bias.desc.shape[0] != E ||
                            std::any_of(L.router_bias.data<float>(), L.router_bias.data<float>() + E,
                                        [](float bias) { return !std::isfinite(bias); })) {
                            throw std::runtime_error("Invalid DeepSeek MoE router bias: " + p);
                        }
                    }
                }
                out.cfg.moe.num_experts = E;
                out.cfg.moe.gpu_resident_experts = E;
                if (gf.find_tensor(p + "ffn_gate_up_exps.weight")) {
                    L.experts_gate_up = req(p + "ffn_gate_up_exps.weight");
                    if (L.experts_gate_up.desc.ndim != 3 || L.experts_gate_up.desc.shape[1] > INT_MAX ||
                        L.experts_gate_up.desc.shape[1] % 2 != 0) {
                        throw std::runtime_error("Invalid GGUF packed expert projections: " + p);
                    }
                    out.cfg.moe.intermediate_size = static_cast<int>(L.experts_gate_up.desc.shape[1] / 2);
                } else if (gf.find_tensor(p + "ffn_gate_exps.weight") && gf.find_tensor(p + "ffn_up_exps.weight")) {
                    L.experts_gate_up = req(p + "ffn_gate_exps.weight");
                    L.experts_up = req(p + "ffn_up_exps.weight");
                    const auto& gate = L.experts_gate_up.desc;
                    const auto& up = L.experts_up.desc;
                    if (gate.ndim != 3 || up.ndim != 3 || gate.shape != up.shape) {
                        throw std::runtime_error("Invalid GGUF expert projections: " + p);
                    }
                    if (gate.shape[1] > INT_MAX / 2)
                        throw std::runtime_error("GGUF expert width exceeds supported indexing: " + p);
                    out.cfg.moe.intermediate_size = static_cast<int>(gate.shape[1]);
                } else {
                    std::vector<HostTensor> gu_list, dn_list;
                    int64_t expert_width = get_arch_int("expert_feed_forward_length", 0);
                    for (int e = 0; e < E; ++e) {
                        const std::string es = std::to_string(e);
                        const auto gate = req(p + "ffn_gate." + es + ".weight");
                        const auto up = req(p + "ffn_up." + es + ".weight");
                        const auto down = req(p + "ffn_down." + es + ".weight");
                        if (e == 0 && expert_width == 0 && gate.desc.ndim == 2) expert_width = gate.desc.shape[0];
                        if (expert_width <= 0 || expert_width > std::numeric_limits<int>::max() / 2 ||
                            !matrix(gate, expert_width, H) || !matrix(up, expert_width, H) ||
                            !matrix(down, H, expert_width)) {
                            throw std::runtime_error("Invalid GGUF individual expert FFN shapes: " + p + es);
                        }
                        gu_list.push_back(to_f32_host(gate));
                        gu_list.push_back(to_f32_host(up));
                        dn_list.push_back(to_f32_host(down));
                    }
                    L.experts_gate_up = concat_rows_same_dtype(gu_list);
                    L.experts_gate_up.desc = Tensor::from_shape({E, 2 * expert_width, H}, DType::F32, Backend::CPU);
                    L.experts_down = concat_rows_same_dtype(dn_list);
                    L.experts_down.desc = Tensor::from_shape({E, H, expert_width}, DType::F32, Backend::CPU);
                    out.cfg.moe.intermediate_size = static_cast<int>(expert_width);
                }
                if (L.experts_down.bytes().empty()) L.experts_down = req(p + "ffn_down_exps.weight");
                const int I = out.cfg.moe.intermediate_size;
                if (L.experts_gate_up.desc.ndim != 3 || L.experts_gate_up.desc.shape[0] != E ||
                    L.experts_gate_up.desc.shape[1] != (L.experts_up.bytes().empty() ? 2 * I : I) ||
                    L.experts_gate_up.desc.shape[2] != H ||
                    L.experts_down.desc.ndim != 3 || L.experts_down.desc.shape[0] != E ||
                    L.experts_down.desc.shape[1] != H || L.experts_down.desc.shape[2] != I) {
                    throw std::runtime_error("Invalid GGUF expert FFN shapes: " + p);
                }
                if (I <= 0 || E > std::numeric_limits<int>::max() / std::max<int64_t>(2LL * I, H))
                    throw std::runtime_error("GGUF expert data exceeds supported indexing: " + p);
                if (gf.find_tensor(p + "ffn_gate_up_exps.scale"))
                    L.expert_gate_scale = L.expert_up_scale = f32_vector("ffn_gate_up_exps.scale", E);
                if (gf.find_tensor(p + "ffn_gate_exps.scale"))
                    L.expert_gate_scale = f32_vector("ffn_gate_exps.scale", E);
                if (gf.find_tensor(p + "ffn_up_exps.scale"))
                    L.expert_up_scale = f32_vector("ffn_up_exps.scale", E);
                if (gf.find_tensor(p + "ffn_down_exps.scale"))
                    L.expert_down_scale = f32_vector("ffn_down_exps.scale", E);
                if (L.experts_up.bytes().empty() && L.expert_gate_scale.bytes().empty())
                    L.expert_gate_scale = L.expert_up_scale;
                for (const auto* weight : {&L.experts_gate_up, &L.experts_up, &L.experts_down}) {
                    if (weight->desc.dtype == DType::I32) {
                        throw std::runtime_error("Unsupported GGUF expert weight dtype: " + p);
                    }
                }
                if (gf.find_tensor(p + "ffn_gate_shexp.weight") && gf.find_tensor(p + "ffn_up_shexp.weight") && gf.find_tensor(p + "ffn_down_shexp.weight")) {
                    L.has_shared = true;
                    out.cfg.moe.has_shared_expert = true;
                    auto gate = req(p + "ffn_gate_shexp.weight");
                    auto up = req(p + "ffn_up_shexp.weight");
                    L.shared_down = req(p + "ffn_down_shexp.weight");
                    const int64_t width = deepseek2 ? int64_t{I} * shared_experts :
                        (gated_shared_moe || arch == "qwen2moe") ? get_arch_int("expert_shared_feed_forward_length", L.shared_down.desc.shape[1]) :
                                    L.shared_down.desc.shape[1];
                    if (width <= 0 || width > std::numeric_limits<int>::max() / 2 ||
                        !matrix(gate, width, H) || !matrix(up, width, H) || !matrix(L.shared_down, H, width)) {
                        throw std::runtime_error("Invalid MoE shared expert shapes: " + p);
                    }
                    if (gate.desc.dtype != up.desc.dtype) {
                        gate = quantize_host_matrix(to_f32_host(gate), DType::F16);
                        up = quantize_host_matrix(to_f32_host(up), DType::F16);
                    }
                    L.shared_gate_up = concat_rows_same_dtype({gate, up});
                    out.cfg.moe.shared_intermediate_size = static_cast<int>(L.shared_down.desc.shape[1]);
                } else {
                    out.cfg.moe.has_shared_expert = false;
                }
                if (deepseek2 && shared_experts > 0 && !L.has_shared) {
                    throw std::runtime_error("Missing DeepSeek MoE shared expert weights: " + p);
                }
                if (gated_shared_moe || gf.find_tensor(p + "ffn_gate_inp_shexp.weight")) {
                    if (!L.has_shared) throw std::runtime_error("Incomplete GGUF gated shared expert: " + p);
                    L.shared_gate = f32_vector("ffn_gate_inp_shexp.weight", H);
                    L.shared_gate.desc = L.shared_gate.desc.view({1, H});
                }
                if (!has_attn && !has_gdn) {
                    if (gemma4 || gated_shared_moe) throw std::runtime_error("Missing attention in GGUF MoE block: " + p);
                    L.kind = 2;
                    continue;
                }
            }

            if (has_gdn) {
                L.kind = 1;
                saw_gdn = true;
                if (!qwen4exp) L.attn_norm = to_f32_host(req(p + "attn_norm.weight"));
                if (gf.find_tensor(p + "attn_qkv_gate.weight")) {
                    auto qkvz = req(p + "attn_qkv_gate.weight");
                    const int64_t v_dim = int64_t{out.cfg.gdn.num_v_heads} * out.cfg.gdn.head_v_dim;
                    const int64_t conv_dim = 2LL * out.cfg.gdn.num_k_heads * out.cfg.gdn.head_k_dim + v_dim;
                    if (!matrix(qkvz, conv_dim + v_dim, H))
                        throw std::runtime_error("Invalid GGUF attn_qkv_gate shape: " + p);
                    L.qkv_proj = qkvz.slice_dim0(0, conv_dim);
                    L.z_proj = qkvz.slice_dim0(conv_dim, v_dim);
                } else {
                    L.qkv_proj = gf.find_tensor(p + "attn_qkv.weight") ? req(p + "attn_qkv.weight") : req(p + "gdn_qkv.weight");
                    L.z_proj = gf.find_tensor(p + "attn_gate.weight") ? req(p + "attn_gate.weight") :
                        (gf.find_tensor(p + "ssm_z.weight") ? req(p + "ssm_z.weight") : req(p + "gdn_z.weight"));
                }
                if (gf.find_tensor(p + "ssm_beta_alpha.weight")) {
                    auto ba = req(p + "ssm_beta_alpha.weight");
                    const int64_t nv = out.cfg.gdn.num_v_heads;
                    if (!matrix(ba, 2LL * nv, H))
                        throw std::runtime_error("Invalid GGUF ssm_beta_alpha shape: " + p);
                    L.b_proj = ba.slice_dim0(0, nv);
                    L.a_proj = ba.slice_dim0(nv, nv);
                } else {
                    L.a_proj = gf.find_tensor(p + "ssm_alpha.weight") ? req(p + "ssm_alpha.weight") : req(p + "gdn_a.weight");
                    L.b_proj = gf.find_tensor(p + "ssm_beta.weight") ? req(p + "ssm_beta.weight") : req(p + "gdn_b.weight");
                }
                L.conv_w = to_f32_host(gf.find_tensor(p + "ssm_conv1d.weight") ? gf.view_tensor(p + "ssm_conv1d.weight") :
                    req(p + "gdn_conv.weight"));
                if (gf.find_tensor(p + "ssm_conv1d.bias")) {
                    L.conv_bias = to_f32_host(gf.view_tensor(p + "ssm_conv1d.bias"));
                } else if (gf.find_tensor(p + "gdn_conv.bias")) {
                    L.conv_bias = to_f32_host(gf.view_tensor(p + "gdn_conv.bias"));
                } else {
                    L.conv_bias = make_zeros_f32({L.conv_w.desc.shape[0]});
                }
                if (gf.find_tensor(p + "ssm_a")) {
                    L.A_log = to_f32_host(gf.view_tensor(p + "ssm_a"));
                    if (clover) {
                        normalize_clover_decay(L.A_log, clover_decay);
                    } else {
                        float* ap = L.A_log.data<float>();
                        for (int64_t k = 0; k < L.A_log.desc.numel(); ++k) {
                            if (ap[k] < 0.0f) ap[k] = std::log(std::max(-ap[k], 1e-30f));
                        }
                    }
                } else {
                    L.A_log = to_f32_host(req(p + "gdn_a_log"));
                }
                L.dt_bias = to_f32_host(gf.find_tensor(p + "ssm_dt.bias") ? gf.view_tensor(p + "ssm_dt.bias") : req(p + "gdn_dt_bias"));
                L.gdn_norm_w = to_f32_host(gf.find_tensor(p + "ssm_norm.weight") ? gf.view_tensor(p + "ssm_norm.weight") : req(p + "gdn_norm.weight"));
                L.o_proj = gf.find_tensor(p + "ssm_out.weight") ? req(p + "ssm_out.weight") : req(p + "attn_output.weight");
            } else if (deepseek2) {
                const int nope = hd - mla.rope_dims;
                auto norm = [&](const char* name, int width) {
                    auto t = to_f32_host(req(p + name));
                    if (t.desc.ndim != 1 || t.desc.shape[0] != width) {
                        throw std::runtime_error("Invalid DeepSeek MLA norm shape: " + p + name);
                    }
                    return t;
                };
                L.attn_norm = norm("attn_norm.weight", H);
                if (mla.query_rank > 0) {
                    L.mla_q_a = req(p + "attn_q_a.weight");
                    L.mla_q_a_norm = norm("attn_q_a_norm.weight", mla.query_rank);
                    if (!matrix(L.mla_q_a, mla.query_rank, H)) {
                        throw std::runtime_error("Invalid DeepSeek MLA Q-A shape: " + p);
                    }
                }
                L.q_proj = req(p + (mla.query_rank > 0 ? "attn_q_b.weight" : "attn_q.weight"));
                L.mla_kv_a = req(p + "attn_kv_a_mqa.weight");
                L.mla_kv_a_norm = norm("attn_kv_a_norm.weight", mla.latent_rank);
                L.o_proj = req(p + "attn_output.weight");
                if (!matrix(L.q_proj, nq * hd, mla.query_rank > 0 ? mla.query_rank : H) ||
                    !matrix(L.mla_kv_a, mla.latent_width(), H) || !matrix(L.o_proj, H, nq * mla.value_dim)) {
                    throw std::runtime_error("Invalid DeepSeek MLA projection shapes: " + p);
                }
                if (gf.find_tensor(p + "attn_k_b.weight") || gf.find_tensor(p + "attn_v_b.weight")) {
                    L.mla_k_b = req(p + "attn_k_b.weight");
                    L.mla_v_b = req(p + "attn_v_b.weight");
                    const auto& k = L.mla_k_b.desc;
                    const auto& v = L.mla_v_b.desc;
                    if (k.ndim != 3 || k.shape[0] != nq || k.shape[1] != mla.latent_rank || k.shape[2] != nope ||
                        v.ndim != 3 || v.shape[0] != nq || v.shape[1] != mla.value_dim || v.shape[2] != mla.latent_rank) {
                        throw std::runtime_error("Invalid DeepSeek MLA split KV-B shapes: " + p);
                    }
                } else {
                    L.mla_kv_b = req(p + "attn_kv_b.weight");
                    if (!matrix(L.mla_kv_b, nq * (nope + mla.value_dim), mla.latent_rank)) {
                        throw std::runtime_error("Invalid DeepSeek MLA combined KV-B shape: " + p);
                    }
                }
            } else {
                L.kind = 0;
                if (!qwen4exp) L.attn_norm = to_f32_host(req(p + "attn_norm.weight"));
                auto norm = [&](const std::string& name, int width) {
                    auto t = to_f32_host(req(p + name));
                    if (t.desc.ndim != 1 || t.desc.shape[0] != width) {
                        throw std::runtime_error("Invalid Gemma 4 normalization or scale shape: " + p + name);
                    }
                    return t;
                };
                if (!qwen4exp && (L.attn_norm.desc.ndim != 1 || L.attn_norm.desc.shape[0] != H)) {
                    throw std::runtime_error("Invalid GGUF attention norm shape: " + p);
                }
                if (has_four_norms) {
                    L.attn_post_norm = norm(gf.find_tensor(p + "post_attention_norm.weight")
                        ? "post_attention_norm.weight" : "attn_post_norm.weight", H);
                    if (gemma4 || gf.find_tensor(p + "post_ffw_norm.weight") || gf.find_tensor(p + "ffn_post_norm.weight")) {
                        L.ffn_post_norm = norm(gf.find_tensor(p + "post_ffw_norm.weight")
                            ? "post_ffw_norm.weight" : "ffn_post_norm.weight", H);
                    }
                }
                if (gemma4) {
                    if (gf.find_tensor(p + "layer_output_scale.weight")) {
                        L.output_scale = norm("layer_output_scale.weight", 1).data<float>()[0];
                        if (!std::isfinite(L.output_scale)) throw std::runtime_error("Invalid Gemma 4 output scale: " + p);
                    }
                    if (ple > 0) {
                        L.ple_gate = req(p + "inp_gate.weight");
                        L.ple_projection = req(p + "proj.weight");
                        L.ple_post_norm = norm("post_norm.weight", H);
                        if (!matrix(L.ple_gate, ple, H) || !matrix(L.ple_projection, H, ple))
                            throw std::runtime_error("Invalid Gemma 4 per-layer projection shapes: " + p);
                    }
                }
                const bool owns_kv = L.kv_source_layer < 0;
                const int q_dim = layer_nq * layer_hd;
                const int kv_dim = layer_nkv * layer_hd;
                if (gf.find_tensor(p + "attn_qkv.weight")) {
                    L.qkv_proj = req(p + "attn_qkv.weight");
                    // Split q, k, v host slices for unfused/Vulkan paths
                    if (L.qkv_proj.desc.ndim != 2 || L.qkv_proj.desc.shape[1] != H ||
                        L.qkv_proj.desc.shape[0] != q_dim + 2 * kv_dim) {
                        throw std::runtime_error("Invalid GGUF packed QKV shape: " + p + "attn_qkv.weight");
                    }
                    L.q_proj = L.qkv_proj.slice_dim0(0, q_dim);
                    if (owns_kv) {
                        L.k_proj = L.qkv_proj.slice_dim0(q_dim, kv_dim);
                        L.v_proj = L.qkv_proj.slice_dim0(q_dim + kv_dim, kv_dim);
                    }
                } else {
                    L.q_proj = req(p + "attn_q.weight");
                    if (owns_kv) {
                        L.k_proj = req(p + "attn_k.weight");
                        if (!gemma4 || gf.find_tensor(p + "attn_v.weight")) L.v_proj = req(p + "attn_v.weight");
                    }
                    L.gated_q_attn = !gemma4 && L.q_proj.desc.shape[0] == static_cast<int64_t>(2 * q_dim);
                    if (L.gated_q_attn) out.cfg.dense.gated_q_attn = true;
                    if (!matrix(L.q_proj, L.gated_q_attn ? 2 * q_dim : q_dim, H) ||
                        (owns_kv && !matrix(L.k_proj, kv_dim, H)) ||
                        (!L.v_proj.bytes().empty() && !matrix(L.v_proj, kv_dim, H))) {
                        throw std::runtime_error("Invalid GGUF QKV projection shapes: " + p);
                    }
                }
                auto bias = [&](const char* name, int64_t width) {
                    auto key = p + name;
                    if (!gf.find_tensor(key)) return HostTensor{};
                    auto tensor = req(key);
                    if (tensor.desc.ndim != 1 || tensor.desc.shape[0] != width) {
                        throw std::runtime_error("Invalid GGUF bias shape: " + key);
                    }
                    return to_f32_host(tensor);
                };
                L.q_bias = bias("attn_q.bias", L.q_proj.desc.shape[0]);
                if (owns_kv) L.k_bias = bias("attn_k.bias", L.k_proj.desc.shape[0]);
                if (!L.v_proj.bytes().empty()) L.v_bias = bias("attn_v.bias", L.v_proj.desc.shape[0]);
                const bool has_q_norm = gf.find_tensor(p + "attn_q_norm.weight") != nullptr;
                const bool has_k_norm = gf.find_tensor(p + "attn_k_norm.weight") != nullptr;
                if (gemma4) {
                    L.q_norm = norm("attn_q_norm.weight", layer_hd);
                    if (owns_kv) L.k_norm = norm("attn_k_norm.weight", layer_hd);
                    out.cfg.dense.qk_norm = true;
                } else if (has_q_norm != has_k_norm) throw std::runtime_error("Incomplete GGUF Q/K normalization: " + p);
                if (!gemma4 && has_q_norm) {
                    out.cfg.dense.qk_norm = true;
                    L.q_norm = to_f32_host(gf.view_tensor(p + "attn_q_norm.weight"));
                    L.k_norm = to_f32_host(gf.view_tensor(p + "attn_k_norm.weight"));
                    if (L.q_norm.desc.ndim != 1 || L.k_norm.desc.ndim != 1 ||
                        L.q_norm.desc.shape[0] != layer_hd || L.k_norm.desc.shape[0] != layer_hd) {
                        throw std::runtime_error("Invalid GGUF Q/K normalization shape: " + p);
                    }
                }
                L.o_proj = req(p + "attn_output.weight");
                if (!matrix(L.o_proj, H, q_dim)) throw std::runtime_error("Invalid GGUF attention output shape: " + p);
                if (qwen4exp) {
                    L.qwen4.indexer.compression_ratio = layer_int("attention.compress_ratios", i, out.cfg.qwen4exp.qsa_block_tokens);
                    if (gf.find_tensor(p + "indexer.q_proj.weight")) {
                        const auto ratios = gf.get_int_array(prefix + "attention.compress_ratios");
                        if (dimension("qsa.block_tokens", 4, 1, 32) != 4 ||
                            L.qwen4.indexer.compression_ratio != 4 ||
                            std::any_of(ratios.begin(), ratios.end(), [](int64_t ratio) {
                                return ratio != 0 && ratio != 4;
                            }))
                            throw std::runtime_error("Qwen4 QSA indexers require a uniform compression_ratio of 4: " + p);
                        const int idx_h = out.cfg.qwen4exp.indexer_head_count;
                        const int idx_d = out.cfg.qwen4exp.indexer_key_length;
                        L.qwen4.indexer.q_proj = req(p + "indexer.q_proj.weight");
                        L.qwen4.indexer.k_proj = req(p + "indexer.k_proj.weight");
                        L.qwen4.indexer.q_norm = to_f32_host(req(p + "indexer.q_norm.weight"));
                        L.qwen4.indexer.k_norm = to_f32_host(req(p + "indexer.k_norm.weight"));
                        if (!matrix(L.qwen4.indexer.q_proj, int64_t{idx_h} * idx_d, H) ||
                            !matrix(L.qwen4.indexer.k_proj, idx_d, H) ||
                            L.qwen4.indexer.q_norm.desc.numel() != idx_d ||
                            L.qwen4.indexer.k_norm.desc.numel() != idx_d) {
                            throw std::runtime_error("Invalid qwen4exp indexer tensor shapes: " + p);
                        }
                    }
                }
            }
            if (has_moe && !gemma4) {
                if (L.kind == 1) validate_gdn_layer(L, get_arch_int("ssm.conv_kernel", 4), out.cfg.gdn, p, qwen4exp);
                continue;
            }
            L.mlp_norm = to_f32_host(!has_four_norms && gf.find_tensor(p + "post_attention_norm.weight")
                ? gf.view_tensor(p + "post_attention_norm.weight") : req(p + "ffn_norm.weight"));
            if (L.kind != 1 && (L.mlp_norm.desc.ndim != 1 || L.mlp_norm.desc.shape[0] != H)) {
                throw std::runtime_error("Invalid GGUF FFN norm shape: " + p);
            }
            if (gf.find_tensor(p + "ffn_gate_up.weight")) {
                L.gate_up = req(p + "ffn_gate_up.weight");
            } else {
                auto up = req(p + "ffn_up.weight");
                if (!gf.find_tensor(p + "ffn_gate.weight") && up.desc.shape[0] == 2 * layer_inter) {
                    L.gate_up = std::move(up);  // Phi-3 stores gate and up in one tensor.
                } else {
                    auto gate = req(p + "ffn_gate.weight");
                    if (gate.desc.dtype == up.desc.dtype && same_weight_basis(gate, up)) {
                        L.gate_up = concat_rows_same_dtype({gate, up});
                    } else {
                        L.gate = std::move(gate);
                        L.up = std::move(up);
                    }
                }
            }
            L.down = req(p + "ffn_down.weight");
            const bool valid_gate_up = L.gate_up.bytes().empty()
                ? matrix(L.gate, layer_inter, H) && matrix(L.up, layer_inter, H)
                : matrix(L.gate_up, 2 * layer_inter, H);
            if (!valid_gate_up || !matrix(L.down, H, layer_inter)) {
                throw std::runtime_error("Invalid GGUF FFN projection shapes: " + p);
            }
            if (L.kind == 1) {
                validate_gdn_layer(L, get_arch_int("ssm.conv_kernel", 4), out.cfg.gdn, p);
                if (hadamard->gdn_v_grouped && out.cfg.gdn.tiled_value_heads && L.o_proj.desc.hadamard_block) {
                    L.o_proj.desc.hadamard_head_dim = out.cfg.gdn.head_v_dim;
                    L.o_proj.desc.hadamard_key_heads = out.cfg.gdn.num_k_heads;
                }
            }
        }
        if (mtp_layers) {
            const std::string nextn = "blk." + std::to_string(out.cfg.num_layers) + ".nextn.";
            auto weights = [&](const std::string& name, int64_t rows, int64_t cols, bool optional) {
                const auto key = nextn + name + ".weight";
                if (optional && !gf.find_tensor(key)) return HostTensor{};
                auto t = req(key);
                if (!matrix(t, rows, cols)) throw std::runtime_error("Invalid Qwen NextN matrix: " + key);
                return t;
            };
            auto norm = [&](const std::string& name, bool optional, int64_t expected_width = -1) {
                const auto key = nextn + name + ".weight";
                if (optional && !gf.find_tensor(key)) return HostTensor{};
                auto t = to_f32_host(req(key));
                const int64_t width = expected_width > 0 ? expected_width : H;
                if (t.desc.ndim != 1 || t.desc.shape[0] != width)
                    throw std::runtime_error("Invalid Qwen NextN norm: " + key);
                return t;
            };
            const int64_t hc_dim = qwen4exp ? static_cast<int64_t>(out.cfg.qwen4exp.residual_streams) * H : H;
            out.mtp_projection = weights("eh_proj", H, 2LL * H, false);
            out.mtp_embedding = weights("embed_tokens", emb_vocab, H, true);
            out.mtp_head = weights("shared_head_head", emb_vocab, H, true);
            out.mtp_enorm = norm("enorm", false, H);
            out.mtp_hnorm = norm("hnorm", false, hc_dim);
            out.mtp_head_norm = norm("shared_head_norm", true, H);
            if (qwen4exp) {
                const int64_t hc_lr = out.cfg.qwen4exp.hc_low_rank;
                out.qwen4.draft_output.norm = norm("hc_head_norm", false, hc_dim);
                out.qwen4.draft_output.down = weights("hc_head_down", hc_lr, hc_dim, false);
                out.qwen4.draft_output.up = weights("hc_head_up", hc_dim, hc_lr, false);
            }
            const auto scale = [&](std::string_view name) {
                const auto key = nextn + std::string(name) + ".scale";
                if (!gf.find_tensor(key)) return 1.f;
                const auto t = to_f32_host(req(key));
                if (t.desc.ndim != 1 || t.desc.shape[0] != 1 || !std::isfinite(t.data<float>()[0]))
                    throw std::runtime_error("Invalid Qwen NextN scale: " + key);
                return t.data<float>()[0];
            };
            out.mtp_projection_scale = scale("eh_proj");
            if (!out.mtp_head.bytes().empty()) out.mtp_head_scale = scale("shared_head_head");
        }
    }

    if (clover) load_clover_preview(gf, path, out);

    if (!hadamard->pending.empty()) {
        if (err) *err = "Hadamard-folded tensor has no supported projection: " + *hadamard->pending.begin();
        return false;
    }
    if (saw_gdn) out.cfg.arch = "hybrid";
    else if (saw_moe) out.cfg.arch = "moe";
    else out.cfg.arch = "dense";
    return true;
} catch (const std::exception& e) {
    if (err) *err = e.what();
    return false;
}

bool attach_gguf_mtp_sidecar(const std::string& path, LoadedModelRaw& out, std::string* err) try {
    auto gf_ptr = std::make_shared<GgufFile>();
    auto& gf = *gf_ptr;
    if (!gf.load(path, err, false)) return false;

    const std::string arch = gf.get_string("general.architecture", "");
    const bool qwen_nextn = arch == "qwen35" || arch == "qwen35moe" || arch == "qwen4exp";
    if (!qwen_nextn) {
        if (err) *err = "Unsupported MTP sidecar GGUF architecture: " + arch;
        return false;
    }
    const std::string prefix = arch + ".";
    auto get_arch_int = [&](const std::string& key, int64_t def) -> int64_t {
        return gf.get_int(prefix + key, def);
    };
    const int64_t mtp_layers = get_arch_int("nextn_predict_layers", 0);
    const int64_t total_blocks = get_arch_int("block_count", 0);
    if (mtp_layers != 1 || total_blocks < 1) {
        if (err) *err = "MTP sidecar GGUF must define nextn_predict_layers=1 and block_count>=1";
        return false;
    }
    const int blk_idx = static_cast<int>(total_blocks - 1);
    const int H = out.cfg.dense.hidden_size;
    const int nq = out.cfg.dense.num_attention_heads;
    const int nkv = out.cfg.dense.num_key_value_heads;
    const int hd = out.cfg.dense.head_dim;
    if (get_arch_int("embedding_length", H) != H ||
        get_arch_int("attention.head_count", nq) != nq ||
        get_arch_int("attention.head_count_kv", nkv) != nkv) {
        if (err) *err = "MTP sidecar dimensions do not match target model";
        return false;
    }
    const int sidecar_hd = static_cast<int>(get_arch_int("attention.key_length", hd));
    if (sidecar_hd != hd) {
        if (err) *err = "MTP sidecar head_dim does not match target model";
        return false;
    }

    auto req = [&](const std::string& name) -> HostTensor {
        auto t = gf.view_tensor(name);
        if (t.bytes().empty()) throw std::runtime_error("Missing MTP sidecar tensor: " + name);
        return t;
    };
    auto matrix = [](const HostTensor& t, int64_t rows, int64_t cols) {
        return t.desc.ndim == 2 && t.desc.shape[0] == rows && t.desc.shape[1] == cols;
    };
    const std::string p = "blk." + std::to_string(blk_idx) + ".";
    const std::string nextn = p + "nextn.";

    LoadedLayerRaw L;
    L.kind = 0;
    L.kv_source_layer = -1;
    L.attn_norm = to_f32_host(req(p + "attn_norm.weight"));
    if (L.attn_norm.desc.ndim != 1 || L.attn_norm.desc.shape[0] != H)
        throw std::runtime_error("Invalid MTP sidecar attn_norm shape");
    const int q_dim = nq * hd;
    const int kv_dim = nkv * hd;
    L.q_proj = req(p + "attn_q.weight");
    L.k_proj = req(p + "attn_k.weight");
    L.v_proj = req(p + "attn_v.weight");
    L.gated_q_attn = L.q_proj.desc.shape[0] == static_cast<int64_t>(2 * q_dim);
    if (!matrix(L.q_proj, L.gated_q_attn ? 2 * q_dim : q_dim, H) ||
        !matrix(L.k_proj, kv_dim, H) || !matrix(L.v_proj, kv_dim, H))
        throw std::runtime_error("Invalid MTP sidecar QKV shapes");
    if (gf.find_tensor(p + "attn_q_norm.weight")) {
        L.q_norm = to_f32_host(req(p + "attn_q_norm.weight"));
        L.k_norm = to_f32_host(req(p + "attn_k_norm.weight"));
        if (L.q_norm.desc.ndim != 1 || L.q_norm.desc.shape[0] != hd ||
            L.k_norm.desc.ndim != 1 || L.k_norm.desc.shape[0] != hd)
            throw std::runtime_error("Invalid MTP sidecar Q/K norm shapes");
    }
    L.o_proj = req(p + "attn_output.weight");
    if (!matrix(L.o_proj, H, q_dim))
        throw std::runtime_error("Invalid MTP sidecar attn_output shape");
    L.mlp_norm = to_f32_host(gf.find_tensor(p + "post_attention_norm.weight")
        ? req(p + "post_attention_norm.weight") : req(p + "ffn_norm.weight"));
    if (L.mlp_norm.desc.ndim != 1 || L.mlp_norm.desc.shape[0] != H)
        throw std::runtime_error("Invalid MTP sidecar FFN norm shape");
    if (gf.find_tensor(p + "ffn_gate_up.weight")) {
        L.gate_up = req(p + "ffn_gate_up.weight");
    } else {
        auto gate = req(p + "ffn_gate.weight");
        auto up = req(p + "ffn_up.weight");
        if (gate.desc.dtype == up.desc.dtype && same_weight_basis(gate, up)) {
            L.gate_up = concat_rows_same_dtype({gate, up});
        } else {
            L.gate = std::move(gate);
            L.up = std::move(up);
        }
    }
    L.down = req(p + "ffn_down.weight");
    const int64_t inter = L.down.desc.shape[1];
    const bool valid_ffn = L.gate_up.bytes().empty()
        ? (matrix(L.gate, inter, H) && matrix(L.up, inter, H))
        : matrix(L.gate_up, 2 * inter, H);
    if (!valid_ffn || !matrix(L.down, H, inter))
        throw std::runtime_error("Invalid MTP sidecar FFN shapes");

    out.mtp_projection = req(nextn + "eh_proj.weight");
    if (!matrix(out.mtp_projection, H, 2LL * H))
        throw std::runtime_error("Invalid MTP sidecar eh_proj shape");
    out.mtp_enorm = to_f32_host(req(nextn + "enorm.weight"));
    out.mtp_hnorm = to_f32_host(req(nextn + "hnorm.weight"));
    out.mtp_head_norm = gf.find_tensor(nextn + "shared_head_norm.weight")
        ? to_f32_host(req(nextn + "shared_head_norm.weight"))
        : (gf.find_tensor("output_norm.weight") ? to_f32_host(req("output_norm.weight")) : HostTensor{});
    if (out.mtp_enorm.desc.ndim != 1 || out.mtp_enorm.desc.shape[0] != H ||
        out.mtp_hnorm.desc.ndim != 1 || out.mtp_hnorm.desc.shape[0] != H ||
        (!out.mtp_head_norm.bytes().empty() && (out.mtp_head_norm.desc.ndim != 1 || out.mtp_head_norm.desc.shape[0] != H)))
        throw std::runtime_error("Invalid MTP sidecar NextN norm shapes");
    // Reuse the target model's token embeddings instead of loading a duplicate table.
    out.mtp_embedding = {};
    out.mtp_projection_scale = 1.f;
    out.mtp_head_scale = 1.f;
    out.mtp_d2t.clear();

    const HostTensor head_t = gf.find_tensor(nextn + "shared_head_head.weight")
        ? req(nextn + "shared_head_head.weight")
        : (gf.find_tensor("output.weight") ? req("output.weight") : HostTensor{});
    if (!head_t.bytes().empty()) {
        if (head_t.desc.ndim != 2 || head_t.desc.shape[1] != H)
            throw std::runtime_error("Invalid MTP sidecar output head shape");
        out.mtp_head = head_t;
    } else {
        out.mtp_head = {};
    }

    if (gf.find_tensor("d2t")) {
        auto d2t_t = req("d2t");
        if (d2t_t.desc.ndim != 1 || d2t_t.desc.dtype != DType::I32)
            throw std::runtime_error("MTP sidecar d2t must be a 1D I32 tensor");
        const int64_t dv = d2t_t.desc.shape[0];
        if (!out.mtp_head.bytes().empty() && out.mtp_head.desc.shape[0] != dv)
            throw std::runtime_error("MTP sidecar d2t length does not match output head rows");
        const auto* raw_d2t = reinterpret_cast<const int32_t*>(d2t_t.bytes().data());
        bool is_delta = false;
        for (int64_t i = 0; i < dv; ++i) {
            if (raw_d2t[i] < 0) { is_delta = true; break; }
        }
        out.mtp_d2t.resize(static_cast<size_t>(dv));
        for (int64_t i = 0; i < dv; ++i) {
            const int64_t mapped = is_delta ? (i + static_cast<int64_t>(raw_d2t[i])) : static_cast<int64_t>(raw_d2t[i]);
            if (mapped < 0 || mapped >= out.cfg.vocab_size)
                throw std::runtime_error("MTP sidecar d2t entry out of target vocab range");
            out.mtp_d2t[static_cast<size_t>(i)] = static_cast<int32_t>(mapped);
        }
    } else if (!out.mtp_head.bytes().empty() && out.mtp_head.desc.shape[0] != out.cfg.vocab_size) {
        throw std::runtime_error("MTP sidecar reduced-vocab head requires a d2t mapping tensor");
    }

    if (out.layers.size() > static_cast<size_t>(out.cfg.num_layers))
        out.layers.resize(static_cast<size_t>(out.cfg.num_layers));
    out.layers.push_back(std::move(L));
    out.mtp_sidecar_owner = std::move(gf_ptr);
    std::fprintf(stderr, "MTP sidecar attached: %s (blk.%d, head=%lld, %s)\n",
                 path.c_str(), blk_idx,
                 static_cast<long long>(out.mtp_head.bytes().empty() ? out.cfg.vocab_size : out.mtp_head.desc.shape[0]),
                 out.mtp_d2t.empty() ? "full-vocab" : "d2t-remapped");
    return true;
} catch (const std::exception& e) {
    if (err) *err = e.what();
    return false;
}

bool parse_safetensors_model_raw(const std::string& path, int max_seq_override, LoadedModelRaw& out,
                                std::string* err, bool map_experts, CpuWorkers* workers) try {
    SafetensorsCheckpoint sf;
    if (!sf.load(path, err)) return false;

    const std::filesystem::path p(std::u8string(path.begin(), path.end()));
    const auto cfg_path = (std::filesystem::is_directory(p) ? p : p.parent_path()) / "config.json";
    if (!std::filesystem::exists(cfg_path)) {
        if (err) *err = "Safetensors directory missing required config.json next to " + path;
        return false;
    }

    JsonObject cobj;
    try {
        std::ifstream ifs(cfg_path);
        std::ostringstream ss;
        ss << ifs.rdbuf();
        JsonValue cv = JsonValue::parse(ss.str());
        if (!cv.is_object()) throw std::runtime_error("config.json must be a JSON object");
        cobj = cv.as_object();
    } catch (const std::exception& e) {
        if (err) *err = std::string("Failed parsing config.json: ") + e.what();
        return false;
    }

    // Multimodal checkpoints nest the text dimensions under text_config.
    const JsonObject* text_config = nullptr;
    if (const auto it = cobj.find("text_config"); it != cobj.end() && it->second.is_object())
        text_config = &it->second.as_object();
    const auto lookup_value = [&](const std::string& k) -> const JsonValue* {
        if (const auto it = cobj.find(k); it != cobj.end() && !it->second.is_null()) return &it->second;
        if (text_config) {
            if (const auto it = text_config->find(k); it != text_config->end() && !it->second.is_null())
                return &it->second;
        }
        return nullptr;
    };
    auto get_int = [&](const std::string& k, int def) {
        const auto* value = lookup_value(k);
        if (!value) return def;
        if (!value->is_int() || value->as_int() < 0 || value->as_int() > INT_MAX)
            throw std::runtime_error("Invalid config.json dimension: " + k);
        return static_cast<int>(value->as_int());
    };
    auto get_flt = [&](const std::string& k, float def) {
        const auto* value = lookup_value(k);
        return value ? static_cast<float>(value->as_double(def)) : def;
    };
    auto get_bool = [&](const std::string& k, bool def) {
        const auto* value = lookup_value(k);
        return value && value->is_bool() ? std::get<bool>(value->val) : def;
    };

    std::string model_type = "llama";
    if (const auto* value = lookup_value("model_type"); value && value->is_string())
        model_type = value->as_string();
    std::string architecture;
    if (const auto* value = lookup_value("architectures"); value && value->is_array() &&
        !value->as_array().empty() && value->as_array().front().is_string())
        architecture = value->as_array().front().as_string();
    const std::string norm_arch = normalize_hf_model_arch(model_type, architecture);
    const bool qwen4_moe = norm_arch == "qwen4exp";
    bool geglu_act = false;
    if (!qwen4_moe) {
        const JsonValue* act_val = lookup_value("hidden_activation");
        if (!act_val) act_val = lookup_value("hidden_act");
        if (act_val && act_val->is_string()) {
            const auto& act = act_val->as_string();
            if (act == "silu") geglu_act = false;
            else if (act == "gelu_pytorch_tanh" || act == "gelu" || act == "gelu_new") geglu_act = true;
            else throw std::runtime_error("Unsupported Safetensors FFN activation: " + act);
        }
    }
    const JsonObject* rope_parameters = &cobj;
    const JsonObject* swa_rope_parameters = nullptr;
    if (const auto* value = lookup_value("rope_parameters"); value) {
        if (!value->is_object()) {
            if (!qwen4_moe) throw std::runtime_error("Invalid Safetensors rope_parameters");
        } else {
            const auto& obj = value->as_object();
            const auto full_it = obj.find("full_attention");
            if (full_it != obj.end() && full_it->second.is_object()) {
                rope_parameters = &full_it->second.as_object();
                if (const auto swa_it = obj.find("sliding_attention");
                    swa_it != obj.end() && swa_it->second.is_object()) {
                    swa_rope_parameters = &swa_it->second.as_object();
                }
            } else {
                rope_parameters = &obj;
            }
        }
    }
    const JsonObject* rope_scaling_obj = nullptr;
    if (const auto* value = lookup_value("rope_scaling"); value && value->is_object()) {
        rope_scaling_obj = &value->as_object();
    }
    const auto obj_number = [](const JsonObject* obj, const char* key, float fallback) -> float {
        if (!obj) return fallback;
        const auto it = obj->find(key);
        if (it == obj->end() || it->second.is_null()) return fallback;
        if (!it->second.is_number()) throw std::runtime_error(std::string("Invalid Safetensors ") + key);
        return static_cast<float>(it->second.as_double());
    };
    const auto obj_string = [](const JsonObject* obj, const char* key, std::string_view fallback) -> std::string {
        if (!obj) return std::string(fallback);
        const auto it = obj->find(key);
        if (it == obj->end() || it->second.is_null()) return std::string(fallback);
        return it->second.is_string() ? it->second.as_string() : std::string(fallback);
    };
    const auto rope_number = [&](const char* key, float fallback) {
        return obj_number(rope_parameters, key, fallback);
    };
    int global_sliding_window = 0;
    if (!qwen4_moe) {
        const auto* sw_val = lookup_value("sliding_window");
        if (!sw_val) sw_val = lookup_value("sliding_window_size");
        if (sw_val && !sw_val->is_null()) {
            const bool use_swa = !lookup_value("use_sliding_window") || get_bool("use_sliding_window", true);
            if (!sw_val->is_int() || sw_val->as_int() < 0 || sw_val->as_int() > INT_MAX)
                throw std::runtime_error("Invalid Safetensors sliding_window");
            if (use_swa) global_sliding_window = static_cast<int>(sw_val->as_int());
        }
    }
    const int attn_chunk_size = get_int("attention_chunk_size", 0);
    std::vector<std::string> layer_types;
    if (const auto* lt_val = lookup_value("layer_types"); lt_val && lt_val->is_array()) {
        for (const auto& elem : lt_val->as_array())
            if (elem.is_string()) layer_types.push_back(elem.as_string());
    } else if (const auto* hlp = lookup_value("hybrid_layer_pattern"); hlp && hlp->is_array()) {
        for (const auto& elem : hlp->as_array())
            if (elem.is_int()) layer_types.push_back(elem.as_int() != 0 ? "sliding_attention" : "full_attention");
    }
    int H = get_int("hidden_size", 0);
    int num_layers = get_int("num_hidden_layers", 0);
    int nq = get_int("num_attention_heads", 0);
    int nkv = get_int("num_key_value_heads", nq);
    int hd = get_int("head_dim", (nq > 0) ? (H / nq) : 0);
    const bool is_mla = lookup_value("kv_lora_rank") != nullptr && get_int("kv_lora_rank", 0) > 0;
    if (is_mla) {
        const int nope_d = get_int("qk_nope_head_dim", 0);
        const int rope_d = get_int("qk_rope_head_dim", 0);
        if (nope_d > 0 && rope_d > 0) hd = nope_d + rope_d;
    }
    int inter = get_int("intermediate_size", get_int("moe_intermediate_size", 0));
    int vocab = get_int("vocab_size", 0);
    if (H <= 0 || num_layers <= 0 || static_cast<size_t>(num_layers) > sf.size() ||
        nq <= 0 || nkv <= 0 || nq % nkv != 0 || hd <= 0 || nq > INT_MAX / hd ||
        (inter <= 0 && !qwen4_moe) || inter > INT_MAX / 2 || vocab <= 0) {
        if (err) *err = "config.json missing required model dimensions (hidden_size/num_hidden_layers/num_attention_heads/intermediate_size/vocab_size)";
        return false;
    }

    if (qwen4_moe) {
        // Qwen4 tensor dimensions come from the nested text_config; shapes are
        // re-derived from the actual tensors during loading below.
        HfTextConfig hf;
        std::string hf_error;
        const auto cfg_utf8 = cfg_path.u8string();
        if (!read_hf_text_config(std::string(cfg_utf8.begin(), cfg_utf8.end()), hf, &hf_error))
            throw std::runtime_error("Failed parsing Qwen4 text_config: " + hf_error);
        auto& q4 = out.cfg.qwen4exp;
        q4.residual_streams = std::max(1, hf.hc_count);
        q4.hc_low_rank = hf.hc_lowrank;
        q4.qsa_block_tokens = get_int("indexer_compress_ratio", 4);
        q4.indexer_head_count = hf.indexer_n_heads;
        q4.indexer_key_length = hf.indexer_head_dim;
        q4.indexer_top_k = hf.indexer_budget;
        q4.qsa_top_k = q4.qsa_block_tokens > 0 ? q4.indexer_top_k / q4.qsa_block_tokens : 0;
        q4.ple_heads_per_ngram = hf.heads_per_ngram;
        out.cfg.model_architecture = "qwen4exp";
    }

    const auto find_weight_entry = [&](const std::string& name) -> const SafetensorsEntry* {
        if (const auto* e = sf.find_tensor(name)) return e;
        if (const auto* e = sf.find_tensor(name + "_packed")) return e;
        if (name.ends_with(".weight"))
            return sf.find_tensor(name.substr(0, name.size() - 7) + "_blocks");
        return nullptr;
    };
    const auto has_weight = [&](const std::string& name) {
        return find_weight_entry(name) != nullptr;
    };
    const auto scaled_fp8 = [&](HostTensor weight, const std::string& name) {
        const auto* entry = sf.find_tensor(name + "_scale_inv");
        if (!entry) entry = sf.find_tensor(name + "_scale");
        if (!entry && name.ends_with(".weight"))
            entry = sf.find_tensor(name.substr(0, name.size() - 7) + ".scale");
        if (!entry) return weight;
        const auto sidecar = sf.view_tensor(entry->name);
        if (sidecar.desc.numel() == 1) {
            const float scale = entry->is_e8m0 ? e8m0_to_f32(sidecar.bytes()[0]) : checkpoint_scale(sidecar);
            if (!std::isfinite(scale) || scale <= 0.0f)
                throw std::runtime_error("Invalid FP8 weight scale: " + entry->name);
            if (scale == 1.f) return weight;
            auto f32 = to_f32_host(weight);
            for (int64_t i = 0; i < f32.desc.numel(); ++i) f32.data<float>()[i] *= scale;
            return f32;
        }
        if (weight.desc.ndim != 2 ||
            (!entry->is_e8m0 && sidecar.desc.dtype != DType::F32 &&
             sidecar.desc.dtype != DType::BF16 && sidecar.desc.dtype != DType::F16))
            throw std::runtime_error("Invalid FP8 scale tensor: " + entry->name);
        const auto rows = weight.desc.shape[0], cols = weight.desc.shape[1];
        int64_t row_block = 0, col_block = 0;
        if (const auto* q = lookup_value("quantization_config"); q && q->is_object()) {
            const auto& config = q->as_object();
            if (const auto it = config.find("weight_block_size"); it != config.end()) {
                const auto& block = it->second.as_array();
                if (block.size() != 2 || !block[0].is_int() || !block[1].is_int() ||
                    block[0].as_int() <= 0 || block[1].as_int() <= 0)
                    throw std::runtime_error("Invalid FP8 weight_block_size");
                row_block = block[0].as_int();
                col_block = block[1].as_int();
            }
        }
        if (row_block <= 0 || col_block <= 0) {
            if (entry->shape.size() == 2 && entry->shape[0] > 0 && entry->shape[1] > 0) {
                if (rows % entry->shape[0] != 0 || cols % entry->shape[1] != 0)
                    throw std::runtime_error("FP8 scale shape without weight_block_size must evenly divide weight shape: " + entry->name);
                row_block = rows / entry->shape[0];
                col_block = cols / entry->shape[1];
            } else {
                row_block = 1;
                col_block = cols;
            }
        }
        const int64_t rs = 1 + (rows - 1) / row_block, cs = 1 + (cols - 1) / col_block;
        int64_t shard_groups = 1, shard_rows = rows, shard_rs = rs;
        const bool standard_shape = entry->shape == std::vector<int64_t>{rs, cs} ||
                                    (cs == 1 && entry->shape == std::vector<int64_t>{rs});
        if (!standard_shape) {
            int multi_block_matches = 0;
            bool single_block_match = false;
            int64_t single_g = 0, single_sr = 0;
            if (entry->shape.size() == 2 && entry->shape[1] == cs && entry->shape[0] > rs) {
                // Both the weight and scale rows are split into equal groups.
                const auto groups = std::gcd(rows, entry->shape[0]);
                const auto consider = [&](int64_t g) {
                    if (g > 1) {
                        const int64_t sr = rows / g;
                        const int64_t srs = 1 + (sr - 1) / row_block;
                        if (g * srs == entry->shape[0]) {
                            if (srs >= 2) {
                                shard_groups = g;
                                shard_rows = sr;
                                shard_rs = srs;
                                ++multi_block_matches;
                            } else {
                                single_g = g;
                                single_sr = sr;
                                single_block_match = true;
                            }
                        }
                    }
                };
                for (int64_t d = 1; d <= groups / d; ++d) {
                    if (groups % d != 0) continue;
                    consider(d);
                    if (d != groups / d) consider(groups / d);
                }
            }
            if (multi_block_matches > 1)
                throw std::runtime_error("Ambiguous sharded FP8 scale layout: " + entry->name);
            if (multi_block_matches == 0) {
                if (single_block_match) {
                    shard_groups = single_g;
                    shard_rows = single_sr;
                    shard_rs = 1;
                } else {
                    throw std::runtime_error("FP8 scale shape disagrees with weight_block_size: " + entry->name);
                }
            }
        }
        HostTensor scales;
        if (entry->is_e8m0) {
            scales = HostTensor::create({sidecar.desc.numel()}, DType::F32);
            const auto raw_bytes = sidecar.bytes();
            for (int64_t i = 0; i < sidecar.desc.numel(); ++i)
                scales.data<float>()[i] = e8m0_to_f32(raw_bytes[static_cast<size_t>(i)]);
        } else {
            scales = to_f32_host(sidecar);
        }
        for (int64_t i = 0; i < scales.desc.numel(); ++i) {
            const float value = scales.data<float>()[i];
            if (!std::isfinite(value) || value <= 0) throw std::runtime_error("Invalid FP8 weight scale: " + entry->name);
        }
        auto f32 = to_f32_host(weight);
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t sr_idx = shard_groups == 1
                ? (r / row_block)
                : ((r / shard_rows) * shard_rs + (r % shard_rows) / row_block);
            for (int64_t c = 0; c < cols; ++c)
                f32.data<float>()[r * cols + c] *= scales.data<float>()[sr_idx * cs + c / col_block];
        }
        return f32;
    };
    const auto req = [&](const std::string& name, std::initializer_list<int64_t> dimensions = {}) {
        const auto* entry = sf.find_tensor(name);
        const auto* packed = entry ? entry : sf.find_tensor(name + "_packed");
        if (!packed && name.ends_with(".weight")) {
            const auto stem = name.substr(0, name.size() - 7);
            const auto* blk = sf.find_tensor(stem + "_blocks");
            const auto* scl = sf.find_tensor(stem + "_scales");
            if (blk && scl && blk->dtype == DType::U8 && scl->dtype == DType::U8 &&
                blk->shape.size() == 3 && scl->shape.size() == 2 &&
                blk->shape[0] == scl->shape[0] && blk->shape[1] == scl->shape[1] && blk->shape[2] == 16) {
                const int64_t rows = blk->shape[0], cols = blk->shape[1] * 32;
                if (dimensions.size() == 2 &&
                    (*dimensions.begin() != rows || *(dimensions.begin() + 1) != cols))
                    throw std::runtime_error("MXFP4 shape disagrees with config.json: " + name);
                auto mxfp4 = pack_mxfp4_matrix_host(sf.view_tensor_bytes(blk->name),
                                                    sf.view_tensor_bytes(scl->name), {rows, cols});
                mxfp4.desc.name = name;
                return mxfp4;
            }
        }
        if (packed && (packed->dtype == DType::U8 || packed->dtype == DType::I8)) {
            const int64_t rows = dimensions.size() == 2 ? *dimensions.begin()
                : (packed->shape.size() == 2 ? packed->shape[0] : 0);
            const int64_t cols = dimensions.size() == 2 ? *(dimensions.begin() + 1)
                : (packed->shape.size() == 2 && packed->shape[1] <= INT64_MAX / 2 ? 2 * packed->shape[1] : 0);
            if (name.ends_with(".weight") && packed->shape.size() == 2 &&
                rows > 0 && cols > 0 && cols % 32 == 0 &&
                packed->shape[0] == rows && packed->shape[1] * 2 == cols) {
                const auto* mxfp4_scale = sf.find_tensor(name.substr(0, name.size() - 7) + ".scale");
                if (mxfp4_scale && mxfp4_scale->is_e8m0 &&
                    mxfp4_scale->shape == std::vector<int64_t>{rows, cols / 32}) {
                    auto mxfp4 = pack_mxfp4_matrix_host(sf.view_tensor_bytes(packed->name),
                                                        sf.view_tensor_bytes(mxfp4_scale->name), {rows, cols});
                    mxfp4.desc.name = name;
                    return mxfp4;
                }
            }
            if (dimensions.size() == 2)
                return pack_safetensors_nvfp4(sf, name, packed->name, *dimensions.begin(), *(dimensions.begin() + 1));
            if (dimensions.size() != 0 || packed->shape.size() != 2 || packed->shape[1] > INT64_MAX / 2)
                throw std::runtime_error("NVFP4 requires a matrix: " + name);
            return pack_safetensors_nvfp4(sf, name, packed->name, packed->shape[0], 2 * packed->shape[1]);
        }
        if (!entry) throw std::runtime_error("Safetensors missing required tensor: " + name);
        if (dimensions.size() && !std::equal(dimensions.begin(), dimensions.end(),
                                            entry->shape.begin(), entry->shape.end()))
            throw std::runtime_error("Safetensors shape disagrees with config.json: " + name);
        if (dtype_is_fp8(entry->dtype)) return scaled_fp8(sf.view_tensor(name), name);
        if (entry->dtype != DType::F32 && entry->dtype != DType::F16 && entry->dtype != DType::BF16)
            throw std::runtime_error("Unsupported Safetensors model weight dtype: " + name);
        return sf.view_tensor(name);
    };
    // Mixed projections cannot share a packed matrix view.
    const auto combine = [&](std::vector<HostTensor> tensors) {
        if (std::any_of(tensors.begin(), tensors.end(), [&](const auto& tensor) {
            return tensor.desc.dtype != tensors.front().desc.dtype;
        })) for (auto& tensor : tensors) tensor = to_f32_host(tensor);
        return concat_rows_same_dtype(tensors);
    };
    // Multimodal Qwen4 checkpoints wrap the decoder as model.language_model.
    if (qwen4_moe) {
        const std::string qbase = sf.find_tensor("model.language_model.embed_tokens.weight")
            ? "model.language_model."
            : (sf.find_tensor("model.embed_tokens.weight") ? "model." : "model.language_model.");
        auto& q4 = out.cfg.qwen4exp;
        const auto matrix = [](const HostTensor& t, int64_t rows, int64_t cols) {
            return t.desc.ndim == 2 && t.desc.shape[0] == rows && t.desc.shape[1] == cols;
        };
        // NVFP4 weights are packed two values per byte along the input axis.
        const auto entry_cols = [](const SafetensorsEntry* e) -> int64_t {
            if (!e || e->shape.size() != 2) return -1;
            if (e->dtype == DType::U8 || e->dtype == DType::I8) {
                if (e->shape[1] > INT64_MAX / 2) return -1;
                return 2 * e->shape[1];
            }
            return e->shape[1];
        };

        out.tok_embeddings = req(qbase + "embed_tokens.weight", {vocab, H});
        if (has_weight("lm_head.weight")) out.lm_head_w = req("lm_head.weight", {vocab, H});
        else if (has_weight(qbase + "lm_head.weight")) out.lm_head_w = req(qbase + "lm_head.weight", {vocab, H});
        else if (!get_bool("tie_word_embeddings", true))
            throw std::runtime_error("Qwen4 Safetensors missing lm_head.weight");

        const std::string mixer = qbase + "hyper_connection_mixer.";
        auto unit_offset_norm = [](HostTensor t) { return unit_offset_norm_host(std::move(t)); };
        out.qwen4.output.norm = unit_offset_norm(req(mixer + "hc_norm.weight"));
        out.qwen4.output.down = req(mixer + "input_mix_weight_down.weight");
        out.qwen4.output.up = req(mixer + "input_mix_weight_up.weight");
        if (out.qwen4.output.norm.desc.ndim != 1 || out.qwen4.output.norm.desc.shape[0] % H != 0 ||
            out.qwen4.output.up.desc.ndim != 2 || out.qwen4.output.down.desc.ndim != 2)
            throw std::runtime_error("Invalid Qwen4 hyper_connection_mixer shapes");
        const int64_t hc = out.qwen4.output.norm.desc.shape[0] / H;
        const int64_t hc_dim = hc * H;
        const int64_t hc_lr = out.qwen4.output.up.desc.shape[1];
        if (hc < 2 || hc > 16 || hc_lr <= 0 || hc_lr > INT_MAX ||
            !matrix(out.qwen4.output.up, hc_dim, hc_lr) || !matrix(out.qwen4.output.down, hc_lr, hc_dim))
            throw std::runtime_error("Invalid Qwen4 hyper_connection_mixer shapes");
        q4.residual_streams = static_cast<int>(hc);
        q4.hc_low_rank = static_cast<int>(hc_lr);

        int ctx_len = get_int("max_position_embeddings", get_int("model_max_length", 4096));
        if (ctx_len <= 0) throw std::runtime_error("Invalid config.json context length");
        if (max_seq_override > 0) ctx_len = max_seq_override;
        else ctx_len = std::min(ctx_len, 4096);

        out.cfg.vocab_size = vocab;
        out.cfg.num_layers = num_layers;
        out.cfg.dense.hidden_size = H;
        out.cfg.dense.num_attention_heads = nq;
        out.cfg.dense.num_key_value_heads = nkv;
        out.cfg.dense.head_dim = hd;
        out.cfg.dense.intermediate_size = inter;
        out.cfg.dense.max_seq_len = ctx_len;
        out.cfg.dense.rms_norm_eps = get_flt("rms_norm_eps", 1e-6f);
        out.cfg.dense.rope_theta = rope_number("rope_theta", get_flt("rope_theta", 1000000.0f));
        out.cfg.dense.partial_rotary_factor = rope_number("partial_rotary_factor", 1.0f);
        (void)out.cfg.dense.rotary_dims();
        if (const auto it = rope_parameters->find("mrope_section"); it != rope_parameters->end() && it->second.is_array()) {
            const auto& arr = it->second.as_array();
            if (arr.size() >= 3 && arr[0].is_int() && arr[1].is_int() && arr[2].is_int()) {
                out.cfg.dense.mrope_sections = {static_cast<int>(arr[0].as_int()),
                                                static_cast<int>(arr[1].as_int()),
                                                static_cast<int>(arr[2].as_int())};
            }
        }
        out.cfg.dense.rope_neox = true;
        out.cfg.dense.qk_norm = true;
        out.cfg.dense.weight_dtype = out.lm_head_w.bytes().empty() ? out.tok_embeddings.desc.dtype
                                                                  : out.lm_head_w.desc.dtype;

        auto& g = out.cfg.gdn;
        g.hidden_size = H;
        g.intermediate_size = inter;
        g.rms_norm_eps = out.cfg.dense.rms_norm_eps;
        // HuggingFace Qwen4 Safetensors stores grouped value heads [kh * ratio + r],
        // whereas GGUF reorders them to tiled [r * nk + kh].
        g.tiled_value_heads = false;
        g.sigmoid_output_gate = true;
        g.num_k_heads = get_int("linear_num_key_heads", get_int("num_k_heads", nkv));
        g.num_v_heads = get_int("linear_num_value_heads", get_int("num_v_heads", nq));
        g.head_k_dim = get_int("linear_key_head_dim", get_int("head_k_dim", hd));
        g.head_v_dim = get_int("linear_value_head_dim", get_int("head_v_dim", hd));
        g.conv_kernel_size = get_int("linear_conv_kernel_dim", 4);

        auto& m = out.cfg.moe;
        m.hidden_size = H;
        m.intermediate_size = get_int("moe_intermediate_size", 0);
        m.num_experts = get_int("num_experts", get_int("num_local_experts", 0));
        m.top_k = get_int("num_experts_per_tok", 2);
        m.norm_topk_prob = true;
        const float ews = get_flt("expert_weights_scale", 1.0f);
        m.expert_weights_scale = (std::isfinite(ews) && ews > 0) ? ews : 1.0f;
        m.gpu_resident_experts = m.num_experts;
        m.rms_norm_eps = out.cfg.dense.rms_norm_eps;
        m.shared_intermediate_size = 0;
        out.cfg.moe.has_shared_expert = false;

        // Stack per-expert matrices without expanding FP4 to FP32. Mixed unit /
        // non-unit global scales promote to NVFP4_SCALED so the CUDA decoder
        // applies each expert's own scalar.
        auto stack_experts = [&](int64_t experts, int64_t rows, int64_t cols, auto&& load) {
            std::vector<HostTensor> mats;
            mats.reserve(static_cast<size_t>(experts));
            for (int64_t e = 0; e < experts; ++e) {
                mats.push_back(load(e));
                if (mats.back().desc.numel() != rows * cols)
                    throw std::runtime_error("Qwen4 expert geometry mismatch");
            }
            return stack_expert_matrices(std::move(mats), rows, cols);
        };

        bool saw_gdn = false, saw_moe = false, gdn_dims_set = false, expert_width_set = false;
        bool dense_heads_set = false, indexer_dims_set = false;
        MappedExpertBatch expert_batch(workers);
        auto parse_qwen4_layer = [&](const std::string& p, LoadedLayerRaw& L, int layer_idx) {
            const bool gdn_layer = sf.find_tensor(p + "linear_attn.in_proj_qkv.weight") != nullptr;
            const bool qsa_layer = sf.find_tensor(p + "self_attn.q_proj.weight") != nullptr;
            if (gdn_layer == qsa_layer)
                throw std::runtime_error("Qwen4 layer must have exactly one attention family: " + p);

            const auto load_hc = [&](const std::string& tag, HostTensor& norm, HostTensor& down_inject,
                                     HostTensor& down, HostTensor& up, HostTensor& inject) {
                const auto hp = p + tag + ".";
                norm = unit_offset_norm(req(hp + "hc_norm.weight"));
                up = req(hp + "input_mix_weight_up.weight");
                down = req(hp + "input_mix_weight_down.weight");
                inject = req(hp + "block_inject_weight.weight");
                if (norm.desc.ndim != 1 || norm.desc.shape[0] != hc_dim || !matrix(up, hc_dim, hc_lr) ||
                    !matrix(down, hc_lr, hc_dim) || !matrix(inject, hc, hc_dim))
                    throw std::runtime_error("Invalid Qwen4 Hyper-Connection shapes: " + p + tag);
                if (down.desc.dtype == inject.desc.dtype && same_weight_basis(down, inject)) {
                    down_inject = concat_rows_same_dtype({down, inject});
                    down = HostTensor{};
                    inject = HostTensor{};
                }
            };
            load_hc("attn_hyper_connection", L.qwen4.attention.norm, L.qwen4.attention.down_inject,
                    L.qwen4.attention.down, L.qwen4.attention.up, L.qwen4.attention.inject);
            load_hc("mlp_hyper_connection", L.qwen4.feed_forward.norm, L.qwen4.feed_forward.down_inject,
                    L.qwen4.feed_forward.down, L.qwen4.feed_forward.up, L.qwen4.feed_forward.inject);

            if (gdn_layer) {
                L.kind = 1;
                saw_gdn = true;
                L.qkv_proj = req(p + "linear_attn.in_proj_qkv.weight");
                L.z_proj = req(p + "linear_attn.in_proj_z.weight");
                L.a_proj = req(p + "linear_attn.in_proj_a.weight");
                L.b_proj = req(p + "linear_attn.in_proj_b.weight");
                L.o_proj = req(p + "linear_attn.out_proj.weight");
                L.conv_w = to_f32_host(req(p + "linear_attn.conv1d.weight"));
                L.conv_bias = sf.find_tensor(p + "linear_attn.conv1d.bias")
                    ? to_f32_host(req(p + "linear_attn.conv1d.bias"))
                    : make_zeros_f32({L.conv_w.desc.shape[0]});
                L.A_log = to_f32_host(req(p + "linear_attn.A_log"));
                L.dt_bias = to_f32_host(req(p + "linear_attn.dt_bias"));
                L.gdn_norm_w = to_f32_host(req(p + "linear_attn.norm.weight"));

                if (L.qkv_proj.desc.ndim != 2 || L.z_proj.desc.ndim != 2 || L.a_proj.desc.ndim != 2 ||
                    L.o_proj.desc.ndim != 2 || (L.conv_w.desc.ndim != 2 && L.conv_w.desc.ndim != 3))
                    throw std::runtime_error("Invalid Qwen4 GDN tensor rank: " + p);
                const int64_t value_width = L.z_proj.desc.shape[0];
                const int64_t v_heads = L.a_proj.desc.shape[0];
                const int64_t channels = L.conv_w.desc.shape[0];
                if (v_heads <= 0 || value_width % v_heads != 0 || channels <= value_width)
                    throw std::runtime_error("Invalid Qwen4 GDN geometry: " + p);
                const int64_t v_dim = value_width / v_heads;
                const int64_t k_part = channels - value_width;
                int64_t k_heads = g.num_k_heads;
                if (k_heads <= 0 || k_part % (2 * k_heads) != 0) {
                    k_heads = 0;
                    if (g.head_k_dim > 0 && k_part % (2 * g.head_k_dim) == 0) k_heads = k_part / (2 * g.head_k_dim);
                }
                if (k_heads <= 0) throw std::runtime_error("Cannot derive Qwen4 GDN key heads: " + p);
                const int64_t k_dim = k_part / (2 * k_heads);
                if (!gdn_dims_set) {
                    g.num_v_heads = static_cast<int>(v_heads);
                    g.head_v_dim = static_cast<int>(v_dim);
                    g.num_k_heads = static_cast<int>(k_heads);
                    g.head_k_dim = static_cast<int>(k_dim);
                    g.conv_kernel_size = static_cast<int>(L.conv_w.desc.shape[L.conv_w.desc.ndim - 1]);
                    gdn_dims_set = true;
                } else if (g.num_v_heads != v_heads || g.head_v_dim != v_dim ||
                           g.num_k_heads != k_heads || g.head_k_dim != k_dim) {
                    throw std::runtime_error("Inconsistent Qwen4 GDN dimensions: " + p);
                }
            } else {
                L.kind = 0;
                const auto* q_entry = sf.find_tensor(p + "self_attn.q_proj.weight");
                const auto* k_entry = sf.find_tensor(p + "self_attn.k_proj.weight");
                if (!q_entry || q_entry->shape.size() != 2 || entry_cols(q_entry) != H ||
                    !k_entry || k_entry->shape.size() != 2 || entry_cols(k_entry) != H || k_entry->shape[0] <= 0)
                    throw std::runtime_error("Invalid Qwen4 QSA projections: " + p);
                const int64_t q_rows = q_entry->shape[0];
                const int64_t config_q_dim = static_cast<int64_t>(nq) * hd;
                int64_t layer_hd = hd, q_dim = q_rows;
                bool gated = false;
                if (q_rows == 2 * config_q_dim) {
                    q_dim = config_q_dim;
                    gated = true;
                } else if (q_rows != config_q_dim) {
                    if (q_rows % nq != 0)
                        throw std::runtime_error("Invalid Qwen4 QSA head geometry: " + p);
                    layer_hd = q_rows / nq;
                    q_dim = q_rows;
                }
                if (layer_hd <= 0 || k_entry->shape[0] % layer_hd != 0)
                    throw std::runtime_error("Invalid Qwen4 QSA head geometry: " + p);
                const int64_t layer_nkv = k_entry->shape[0] / layer_hd;
                if (!dense_heads_set) {
                    out.cfg.dense.head_dim = static_cast<int>(layer_hd);
                    out.cfg.dense.num_key_value_heads = static_cast<int>(layer_nkv);
                    dense_heads_set = true;
                } else if (out.cfg.dense.head_dim != layer_hd ||
                           out.cfg.dense.num_key_value_heads != layer_nkv) {
                    throw std::runtime_error("Inconsistent Qwen4 QSA head dimensions: " + p);
                }
                L.v_proj = req(p + "self_attn.v_proj.weight", {layer_nkv * layer_hd, H});
                L.q_proj = req(p + "self_attn.q_proj.weight", {q_rows, H});
                L.k_proj = req(p + "self_attn.k_proj.weight", {k_entry->shape[0], H});
                L.o_proj = req(p + "self_attn.o_proj.weight", {H, q_dim});
                L.gated_q_attn = gated;
                out.cfg.dense.gated_q_attn = out.cfg.dense.gated_q_attn || gated;
                if (L.q_proj.desc.dtype != L.k_proj.desc.dtype || L.q_proj.desc.dtype != L.v_proj.desc.dtype) {
                    L.q_proj = to_f32_host(L.q_proj);
                    L.k_proj = to_f32_host(L.k_proj);
                    L.v_proj = to_f32_host(L.v_proj);
                }
                L.q_norm = unit_offset_norm(req(p + "self_attn.q_norm.weight"));
                L.k_norm = unit_offset_norm(req(p + "self_attn.k_norm.weight"));
                if (L.q_norm.desc.numel() != layer_hd || L.k_norm.desc.numel() != layer_hd)
                    throw std::runtime_error("Invalid Qwen4 QSA Q/K norm width: " + p);
                L.qwen4.indexer.compression_ratio = q4.qsa_block_tokens;
                if (const auto* qk = sf.find_tensor(p + "self_attn.indexer.index_qk_proj.weight"); qk) {
                    if (L.qwen4.indexer.compression_ratio != 4)
                        throw std::runtime_error("Qwen4 QSA indexers require compression_ratio = 4: " + p);
                    const bool qk_packed = qk->dtype == DType::U8 || qk->dtype == DType::I8;
                    if (qk->shape.size() != 2 || (qk_packed ? 2 * qk->shape[1] : qk->shape[1]) != H)
                        throw std::runtime_error("Invalid Qwen4 QSA indexer projection: " + p);
                    L.qwen4.indexer.q_norm = unit_offset_norm(req(p + "self_attn.indexer.q_layernorm.weight"));
                    L.qwen4.indexer.k_norm = unit_offset_norm(req(p + "self_attn.indexer.k_layernorm.weight"));
                    const int64_t idx_d = L.qwen4.indexer.q_norm.desc.numel();
                    if (idx_d <= 0 || L.qwen4.indexer.k_norm.desc.numel() != idx_d ||
                        qk->shape[0] <= idx_d || (qk->shape[0] - idx_d) % idx_d != 0)
                        throw std::runtime_error("Invalid Qwen4 QSA indexer geometry: " + p);
                    const int64_t idx_h = (qk->shape[0] - idx_d) / idx_d;
                    if (!indexer_dims_set) {
                        q4.indexer_key_length = static_cast<int>(idx_d);
                        q4.indexer_head_count = static_cast<int>(idx_h);
                        indexer_dims_set = true;
                    } else if (q4.indexer_key_length != idx_d || q4.indexer_head_count != idx_h) {
                        throw std::runtime_error("Inconsistent Qwen4 QSA indexer geometry: " + p);
                    }
                    auto qk_weight = req(p + "self_attn.indexer.index_qk_proj.weight", {qk->shape[0], H});
                    L.qwen4.indexer.q_proj = qk_weight.slice_dim0(0, idx_h * idx_d);
                    L.qwen4.indexer.k_proj = qk_weight.slice_dim0(idx_h * idx_d, idx_d);
                }
            }

            const auto* router = sf.find_tensor(p + "mlp.gate.weight");
            if (!router || router->shape.size() != 2 || entry_cols(router) != H || router->shape[0] <= 0)
                throw std::runtime_error("Missing Qwen4 MoE router: " + p);
            const int64_t experts = router->shape[0];
            if (experts > INT_MAX || (m.num_experts > 0 && m.num_experts != experts) ||
                m.top_k <= 0 || m.top_k > experts)
                throw std::runtime_error("Invalid Qwen4 MoE router geometry: " + p);
            auto router_t = req(p + "mlp.gate.weight", {experts, H});
            L.router_w = router_t.desc.dtype == DType::BF16 ? std::move(router_t) : to_f32_host(router_t);
            saw_moe = true;
            m.num_experts = static_cast<int>(experts);
            m.gpu_resident_experts = static_cast<int>(experts);

            const std::string ep = p + "mlp.experts.";
            if (const auto* stacked_gu = sf.find_tensor(ep + "gate_up_proj"); stacked_gu) {
                if (stacked_gu->shape.size() != 3 || stacked_gu->shape[0] != experts ||
                    stacked_gu->shape[1] <= 0 || (stacked_gu->shape[1] & 1) != 0 ||
                    stacked_gu->shape[2] != H)
                    throw std::runtime_error("Invalid stacked Qwen4 experts: " + p);
                const int64_t expert_width = stacked_gu->shape[1] / 2;
                if (!expert_width_set) {
                    m.intermediate_size = static_cast<int>(expert_width);
                    expert_width_set = true;
                } else if (m.intermediate_size != expert_width) {
                    throw std::runtime_error("Inconsistent Qwen4 expert intermediate size: " + p);
                }
                L.experts_gate_up = req(ep + "gate_up_proj", {experts, 2 * expert_width, H});
                L.experts_down = req(ep + "down_proj", {experts, H, expert_width});
            } else {
                const auto* first_gate = sf.find_tensor(ep + "0.gate_proj.weight");
                if (!first_gate || first_gate->shape.size() != 2 || first_gate->shape[1] > INT64_MAX / 2)
                    throw std::runtime_error("Missing Qwen4 routed experts: " + p);
                const bool packed_gate = first_gate->dtype == DType::U8 || first_gate->dtype == DType::I8;
                int64_t expert_width = first_gate->shape[0];
                if ((packed_gate ? 2 * first_gate->shape[1] : first_gate->shape[1]) != H)
                    throw std::runtime_error("Invalid Qwen4 expert input width: " + p);
                if (expert_width <= 0 || expert_width > INT_MAX / 2)
                    throw std::runtime_error("Invalid Qwen4 expert width: " + p);
                if (!expert_width_set) {
                    m.intermediate_size = static_cast<int>(expert_width);
                    expert_width_set = true;
                } else if (m.intermediate_size != expert_width) {
                    throw std::runtime_error("Inconsistent Qwen4 expert intermediate size: " + p);
                }

                expert_batch.load(map_experts && packed_gate && layer_idx >= 0,
                    [&, ep, experts, expert_width, dst = &L](CpuWorkers* team) {
                        return map_experts && map_safetensors_experts(sf, ep, experts, H, expert_width, *dst, team);
                    },
                    [&, ep, experts, expert_width, dst = &L] {
                        dst->experts_gate_up = stack_experts(experts, expert_width, H, [&](int64_t e) {
                            return req(ep + std::to_string(e) + ".gate_proj.weight", {expert_width, H});
                        });
                        dst->experts_up = stack_experts(experts, expert_width, H, [&](int64_t e) {
                            return req(ep + std::to_string(e) + ".up_proj.weight", {expert_width, H});
                        });
                        dst->experts_down = stack_experts(experts, H, expert_width, [&](int64_t e) {
                            return req(ep + std::to_string(e) + ".down_proj.weight", {H, expert_width});
                        });
                    });
            }

            const std::string shared = p + "mlp.shared_expert.";
            auto shared_gate = req(shared + "gate_proj.weight");
            if (shared_gate.desc.ndim != 2 || shared_gate.desc.shape[1] != H)
                throw std::runtime_error("Invalid Qwen4 shared expert shapes: " + p);
            const int64_t shared_width = shared_gate.desc.shape[0];
            if (shared_width <= 0 || (out.cfg.moe.shared_intermediate_size > 0 &&
                                      out.cfg.moe.shared_intermediate_size != shared_width))
                throw std::runtime_error("Inconsistent Qwen4 shared expert width: " + p);
            L.has_shared = true;
            out.cfg.moe.has_shared_expert = true;
            out.cfg.moe.shared_intermediate_size = static_cast<int>(shared_width);
            L.shared_gate_up = combine({std::move(shared_gate),
                                        req(shared + "up_proj.weight", {shared_width, H})});
            L.shared_down = req(shared + "down_proj.weight", {H, shared_width});
            L.shared_gate = to_f32_host(req(p + "mlp.shared_expert_gate.weight"));
            if (L.shared_gate.desc.numel() != H)
                throw std::runtime_error("Invalid Qwen4 shared expert gate: " + p);
            L.shared_gate.desc = L.shared_gate.desc.view({1, H});

            if (L.kind == 1) validate_gdn_layer(L, g.conv_kernel_size, g, p, true);
            if (sf.find_tensor(p + "ple.key_proj.weight")) {
                L.qwen4.ple.enabled = true;
                L.qwen4.ple.key = req(p + "ple.key_proj.weight");
                L.qwen4.ple.value = req(p + "ple.value_proj.weight");
                L.qwen4.ple.norm_key = unit_offset_norm(req(p + "ple.norm_key.weight"));
                L.qwen4.ple.norm_query = unit_offset_norm(req(p + "ple.norm_query.weight"));
                L.qwen4.ple.norm_conv = unit_offset_norm(req(p + "ple.norm_conv.weight"));
                L.qwen4.ple.conv1d = to_f32_host(req(p + "ple.conv1d.weight"));
                if (layer_idx >= 0) q4.ple_layers.push_back(layer_idx);
                const std::string ple_prefix = p + "ple.ple_embedding.";
                if (q4.ple_table_shards.empty() && sf.find_location(ple_prefix + "ngram_embedding.shard_0.weight")) {
                    q4.ple_ngram_size = get_int("ngram_size", 3);
                    q4.ple_conv_kernel = get_int("ple_conv_kernel_size", 4);
                    q4.ple_eos_token_id = get_int("eos_token_id", 248044);
                    q4.ple_image_token_id = get_int("image_token_id", 248056);
                    const auto to_u64_vec = [](const std::vector<int64_t>& v) {
                        std::vector<uint64_t> out_v;
                        out_v.reserve(v.size());
                        for (int64_t x : v) out_v.push_back(static_cast<uint64_t>(x));
                        return out_v;
                    };
                    q4.ple_layer_multipliers = to_u64_vec(sf.read_i64_array(ple_prefix + "layer_multipliers"));
                    q4.ple_head_offsets = to_u64_vec(sf.read_i64_array(ple_prefix + "ngram_heads_offsets"));
                    q4.ple_head_vocab_sizes = to_u64_vec(sf.read_i64_array(ple_prefix + "ngram_heads_vocab_sizes"));
                    if (sf.find_tensor(ple_prefix + "ngram_embedding.weight_scale")) {
                        const auto s = to_f32_host(req(ple_prefix + "ngram_embedding.weight_scale"));
                        if (s.desc.numel() == 1) q4.ple_scale = s.data<float>()[0];
                    }
                    uint64_t row_cursor = 0;
                    for (int sh = 0;; ++sh) {
                        const auto name = ple_prefix + "ngram_embedding.shard_" + std::to_string(sh) + ".weight";
                        const auto loc = sf.find_location(name);
                        if (!loc) break;
                        if (sh == 0) {
                            q4.ple_head_dim = static_cast<int>(
                                loc->entry->shape.size() >= 2 ? loc->entry->shape[1] : 128);
                            q4.ple_table_dtype = loc->entry->dtype;
                            if (q4.ple_heads_per_ngram <= 0 && !q4.ple_head_offsets.empty() && q4.ple_ngram_size > 1) {
                                q4.ple_heads_per_ngram = static_cast<int>(q4.ple_head_offsets.size()) /
                                                         (q4.ple_ngram_size - 1);
                            }
                        }
                        const uint64_t shard_rows = static_cast<uint64_t>(loc->entry->shape[0]);
                        q4.ple_table_shards.push_back({loc->path, loc->file_offset, row_cursor, shard_rows});
                        if (map_experts) out.qwen4.ple_table_views.push_back(sf.view_tensor(name));
                        row_cursor += shard_rows;
                    }
                    q4.ple_table_rows = row_cursor;
                }
            }
        };

        out.layers.resize(static_cast<size_t>(num_layers));
        for (int i = 0; i < num_layers; ++i) {
            parse_qwen4_layer(qbase + "layers." + std::to_string(i) + ".", out.layers[static_cast<size_t>(i)], i);
        }
        // A subsequent MTP layer may relocate out.layers.
        expert_batch.finish();
        if (sf.find_tensor("mtp.layers.0.mlp.gate.weight") &&
            sf.find_tensor("mtp.fc_embedding.weight") && sf.find_tensor("mtp.fc_hidden.weight")) {
            out.mtp_enorm = unit_offset_norm(req("mtp.pre_fc_norm_embedding.weight", {H}));
            out.mtp_hnorm = unit_offset_norm(req("mtp.pre_fc_norm_hidden.weight", {hc_dim}));
            HostTensor fc_emb = req("mtp.fc_embedding.weight", {H, H});
            HostTensor fc_hid = req("mtp.fc_hidden.weight", {H, H});
            if (fc_emb.desc.dtype != fc_hid.desc.dtype) {
                fc_emb = to_f32_host(fc_emb);
                fc_hid = to_f32_host(fc_hid);
            }
            const DType proj_dt = fc_emb.desc.dtype;
            const size_t half_row = row_nbytes(proj_dt, H);
            out.mtp_projection = HostTensor::create({H, 2 * H}, proj_dt);
            for (int64_t r = 0; r < H; ++r) {
                auto* dst = out.mtp_projection.storage.data() + static_cast<size_t>(r) * (2 * half_row);
                std::memcpy(dst, fc_emb.bytes().data() + static_cast<size_t>(r) * half_row, half_row);
                std::memcpy(dst + half_row, fc_hid.bytes().data() + static_cast<size_t>(r) * half_row, half_row);
            }
            const std::string mtp_mixer = "mtp.hyper_connection_mixer.";
            out.qwen4.draft_output.norm = unit_offset_norm(req(mtp_mixer + "hc_norm.weight", {hc_dim}));
            out.qwen4.draft_output.down = req(mtp_mixer + "input_mix_weight_down.weight", {hc_lr, hc_dim});
            out.qwen4.draft_output.up = req(mtp_mixer + "input_mix_weight_up.weight", {hc_dim, hc_lr});
            out.layers.emplace_back();
            parse_qwen4_layer("mtp.layers.0.", out.layers.back(), -1);
        }
        if (q4.ple_layers.size() > 1 && get_int("ple_conv_kernel_size", 4) > 1)
            throw std::runtime_error("Qwen4 PLE convolution supports only one PLE layer");
        if (!saw_moe) throw std::runtime_error("Qwen4 Safetensors checkpoint has no routed experts");
        if (out.cfg.dense.intermediate_size <= 0) {
            out.cfg.dense.intermediate_size = m.intermediate_size > 0 ? m.intermediate_size
                                                                      : out.cfg.moe.shared_intermediate_size;
        }
        out.cfg.gdn.intermediate_size = out.cfg.dense.intermediate_size;
        out.cfg.arch = saw_gdn ? "hybrid" : "moe";
        return true;
    }

    if (norm_arch == "deepseek_v4") {
        const bool native_v4 = sf.find_tensor("embed.weight") != nullptr;
        const std::string dbase = native_v4 ? "" : "model.";
        const int raw_max_pos = get_int("max_position_embeddings", 4096);
        if (raw_max_pos <= 0) throw std::runtime_error("Invalid DeepSeek-V4 max_position_embeddings");
        const int ctx_len = max_seq_override > 0 ? max_seq_override : std::min(raw_max_pos, 4096);

        out.cfg.model_architecture = "deepseek_v4";
        out.cfg.vocab_size = vocab;
        out.cfg.num_layers = num_layers;
        out.cfg.dense.hidden_size = H;
        out.cfg.dense.num_attention_heads = nq;
        out.cfg.dense.num_key_value_heads = 1;
        out.cfg.dense.head_dim = hd;
        out.cfg.dense.intermediate_size = inter;
        out.cfg.dense.max_seq_len = ctx_len;
        out.cfg.dense.rms_norm_eps = get_flt("rms_norm_eps", 1e-6f);
        out.cfg.dense.rope_neox = false;

        auto& v4 = out.cfg.deepseek_v4;
        v4.hc_mult = get_int("hc_mult", 4);
        v4.hc_sinkhorn_iters = get_int("hc_sinkhorn_iters", 20);
        v4.hc_eps = get_flt("hc_eps", 1e-6f);
        v4.q_lora_rank = get_int("q_lora_rank", 1024);
        v4.o_groups = get_int("o_groups", 8);
        v4.o_lora_rank = get_int("o_lora_rank", 1024);
        v4.sliding_window = global_sliding_window > 0 ? global_sliding_window : get_int("sliding_window", 128);
        v4.index_n_heads = get_int("index_n_heads", 64);
        v4.index_head_dim = get_int("index_head_dim", 128);
        v4.index_topk = get_int("index_topk", 512);
        v4.csa_compress_rate = get_int("compress_rate_csa", 4);
        v4.hca_compress_rate = get_int("compress_rate_hca", 128);
        if (const auto* cr = lookup_value("compress_rates"); cr && cr->is_object()) {
            const auto& cro = cr->as_object();
            if (auto it = cro.find("compressed_sparse_attention"); it != cro.end() && it->second.is_int())
                v4.csa_compress_rate = static_cast<int>(it->second.as_int());
            if (auto it = cro.find("heavily_compressed_attention"); it != cro.end() && it->second.is_int())
                v4.hca_compress_rate = static_cast<int>(it->second.as_int());
        }
        std::vector<int> compress_ratios;
        if (const auto* cr_arr = lookup_value("compress_ratios"); cr_arr && cr_arr->is_array()) {
            for (const auto& elem : cr_arr->as_array())
                if (elem.is_int()) compress_ratios.push_back(static_cast<int>(elem.as_int()));
        }
        const int qk_rope_d = get_int("qk_rope_head_dim", 0);
        const float def_prf = qk_rope_d > 0 ? (static_cast<float>(qk_rope_d) / static_cast<float>(hd)) : (64.0f / 512.0f);
        const float prf = get_flt("partial_rotary_factor", def_prf);
        v4.rope_dim = static_cast<int>(hd * prf) & ~1;
        out.cfg.dense.partial_rotary_factor = static_cast<float>(v4.rope_dim) / static_cast<float>(hd);

        const JsonObject* rp_main = rope_scaling_obj;
        const JsonObject* rp_comp = nullptr;
        if (const auto* rp = lookup_value("rope_parameters"); rp && rp->is_object()) {
            const auto& rpo = rp->as_object();
            if (auto it = rpo.find("main"); it != rpo.end() && it->second.is_object()) rp_main = &it->second.as_object();
            if (auto it = rpo.find("compress"); it != rpo.end() && it->second.is_object()) rp_comp = &it->second.as_object();
        }
        auto build_inv_freq = [&](const JsonObject* obj, double def_theta) {
            const double theta = obj_number(obj, "rope_theta", static_cast<float>(def_theta));
            const float local_prf = obj_number(obj, "partial_rotary_factor", prf);
            const int rdim = static_cast<int>(std::floor(static_cast<double>(hd) * local_prf + 1e-4)) & ~1;
            if (rdim < 2) throw std::runtime_error("Invalid DeepSeek-V4 RoPE dimension");
            const int pairs = rdim / 2;
            const std::string rtype = obj_string(obj, "rope_type", obj_string(obj, "type", "default"));
            auto inv = HostTensor::create({pairs}, DType::F32);
            HostTensor factors;
            if (rtype != "default" && rtype != "none") {
                factors = compute_gqa_rope_factors(
                    rtype, theta, rdim,
                    obj_number(obj, "factor", 1.0f),
                    obj_number(obj, "low_freq_factor", 1.0f),
                    obj_number(obj, "high_freq_factor", 4.0f),
                    obj_number(obj, "original_max_position_embeddings", static_cast<float>(raw_max_pos)),
                    obj_number(obj, "beta_fast", 32.0f),
                    obj_number(obj, "beta_slow", 1.0f),
                    local_prf);
            }
            for (int p = 0; p < pairs; ++p) {
                double f = std::pow(theta, -2.0 * p / rdim);
                if (!factors.bytes().empty()) f /= static_cast<double>(factors.data<float>()[p]);
                inv.data<float>()[p] = static_cast<float>(f);
            }
            return inv;
        };
        out.dsv4.inv_freq_main = build_inv_freq(rp_main, get_flt("rope_theta", 10000.0f));
        out.dsv4.inv_freq_compress = build_inv_freq(rp_comp, get_flt("compress_rope_theta", 160000.0f));

        if (const auto* sf_val = lookup_value("scoring_func"); sf_val && sf_val->is_string()) {
            const auto& s = sf_val->as_string();
            if (s == "sqrtsoftplus") v4.scoring_mode = 0;
            else if (s == "sigmoid") v4.scoring_mode = 1;
            else if (s == "softmax") v4.scoring_mode = 2;
            else throw std::runtime_error("Unsupported DeepSeek-V4 scoring_func: " + s);
        } else {
            v4.scoring_mode = 0;  // sqrtsoftplus
        }

        out.tok_embeddings = req(native_v4 ? "embed.weight" : (dbase + "embed_tokens.weight"), {vocab, H});
        out.final_norm_w = to_f32_host(req(dbase + "norm.weight", {H}));
        if (has_weight("head.weight")) out.lm_head_w = req("head.weight", {vocab, H});
        else if (has_weight("lm_head.weight")) out.lm_head_w = req("lm_head.weight", {vocab, H});
        else if (!get_bool("tie_word_embeddings", false))
            throw std::runtime_error("DeepSeek-V4 Safetensors missing lm_head.weight");
        out.cfg.dense.weight_dtype = out.lm_head_w.bytes().empty() ? out.tok_embeddings.desc.dtype : out.lm_head_w.desc.dtype;

        out.dsv4.hc_head_fn = req(native_v4 ? "hc_head_fn" : (dbase + "hc_head.hc_fn"), {v4.hc_mult, v4.hc_mult * H});
        out.dsv4.hc_head_base = to_f32_host(req(native_v4 ? "hc_head_base" : (dbase + "hc_head.hc_base"), {v4.hc_mult}));
        out.dsv4.hc_head_scale = to_f32_host(req(native_v4 ? "hc_head_scale" : (dbase + "hc_head.hc_scale"), {1}));

        const int E = get_int("n_routed_experts", get_int("num_local_experts", 256));
        const int K = get_int("num_experts_per_tok", 6);
        const int moe_i = get_int("moe_intermediate_size", inter);
        const int num_hash_layers = get_int("num_hash_layers", 0);
        out.cfg.moe.hidden_size = H;
        out.cfg.moe.intermediate_size = moe_i;
        out.cfg.moe.num_experts = E;
        out.cfg.moe.gpu_resident_experts = E;
        out.cfg.moe.top_k = K;
        out.cfg.moe.norm_topk_prob = get_bool("norm_topk_prob", true);
        out.cfg.moe.expert_weights_scale = get_flt("routed_scaling_factor", 1.5f);
        out.cfg.moe.swiglu_limit = get_flt("swiglu_limit", 10.0f);
        out.cfg.moe.rms_norm_eps = out.cfg.dense.rms_norm_eps;
        out.cfg.moe.has_shared_expert = false;
        out.cfg.moe.shared_intermediate_size = moe_i;

        std::vector<std::string> mlp_types;
        if (const auto* mt = lookup_value("mlp_layer_types"); mt && mt->is_array()) {
            for (const auto& elem : mt->as_array())
                if (elem.is_string()) mlp_types.push_back(elem.as_string());
        }

        const int hc_proj_rows = (2 + v4.hc_mult) * v4.hc_mult;
        const int hc_in_cols = v4.hc_mult * H;
        out.layers.resize(static_cast<size_t>(num_layers));
        for (int i = 0; i < num_layers; ++i) {
            const std::string pfx = dbase + "layers." + std::to_string(i) + ".";
            const std::string apfx = pfx + (native_v4 ? "attn." : "self_attn.");
            const std::string fpfx = pfx + (native_v4 ? "ffn." : "mlp.");
            auto& L = out.layers[static_cast<size_t>(i)];
            L.kind = 2;  // MoE layer; attention/KV owned by DeepSeek-V4 state
            L.attn_norm = to_f32_host(req(pfx + (native_v4 ? "attn_norm.weight" : "input_layernorm.weight"), {H}));
            L.mlp_norm = to_f32_host(req(pfx + (native_v4 ? "ffn_norm.weight" : "post_attention_layernorm.weight"), {H}));

            L.dsv4.attn_hc_fn = req(pfx + (native_v4 ? "hc_attn_fn" : "attn_hc.fn"), {hc_proj_rows, hc_in_cols});
            L.dsv4.attn_hc_base = to_f32_host(req(pfx + (native_v4 ? "hc_attn_base" : "attn_hc.base"), {hc_proj_rows}));
            L.dsv4.attn_hc_scale = to_f32_host(req(pfx + (native_v4 ? "hc_attn_scale" : "attn_hc.scale"), {3}));
            L.dsv4.ffn_hc_fn = req(pfx + (native_v4 ? "hc_ffn_fn" : "ffn_hc.fn"), {hc_proj_rows, hc_in_cols});
            L.dsv4.ffn_hc_base = to_f32_host(req(pfx + (native_v4 ? "hc_ffn_base" : "ffn_hc.base"), {hc_proj_rows}));
            L.dsv4.ffn_hc_scale = to_f32_host(req(pfx + (native_v4 ? "hc_ffn_scale" : "ffn_hc.scale"), {3}));

            L.dsv4.q_a_proj = req(apfx + (native_v4 ? "wq_a.weight" : "q_a_proj.weight"), {v4.q_lora_rank, H});
            L.dsv4.q_a_norm = to_f32_host(req(apfx + (native_v4 ? "q_norm.weight" : "q_a_norm.weight"), {v4.q_lora_rank}));
            L.dsv4.q_b_proj = req(apfx + (native_v4 ? "wq_b.weight" : "q_b_proj.weight"), {nq * hd, v4.q_lora_rank});
            L.dsv4.kv_proj = req(apfx + (native_v4 ? "wkv.weight" : "kv_proj.weight"), {hd, H});
            L.dsv4.kv_norm = to_f32_host(req(apfx + "kv_norm.weight", {hd}));
            auto oa_t = req(apfx + (native_v4 ? "wo_a.weight" : "o_a_proj.weight"),
                            {v4.o_groups * v4.o_lora_rank, (nq * hd) / v4.o_groups});
            if (oa_t.desc.dtype != DType::F32 && oa_t.desc.dtype != DType::F16 && oa_t.desc.dtype != DType::BF16)
                oa_t = to_f32_host(std::move(oa_t));
            L.dsv4.o_a_proj = std::move(oa_t);
            L.dsv4.o_b_proj = req(apfx + (native_v4 ? "wo_b.weight" : "o_b_proj.weight"), {H, v4.o_groups * v4.o_lora_rank});
            L.dsv4.sinks = to_f32_host(req(apfx + (native_v4 ? "attn_sink" : "sinks"), {nq}));

            int layer_kind = 0;  // 0 = sliding, 1 = HCA, 2 = CSA
            int layer_cr = 0;
            if (i < static_cast<int>(layer_types.size())) {
                const auto& lt = layer_types[static_cast<size_t>(i)];
                if (lt == "heavily_compressed_attention") { layer_kind = 1; layer_cr = v4.hca_compress_rate; }
                else if (lt == "compressed_sparse_attention") { layer_kind = 2; layer_cr = v4.csa_compress_rate; }
            } else if (i < static_cast<int>(compress_ratios.size()) && compress_ratios[static_cast<size_t>(i)] > 0) {
                layer_cr = compress_ratios[static_cast<size_t>(i)];
                const bool has_idx = has_weight(apfx + (native_v4 ? "indexer.wq_b.weight" : "compressor.indexer.q_b_proj.weight"));
                layer_kind = has_idx ? 2 : 1;
            }
            if (layer_kind == 1) {
                L.dsv4.attn_kind = 1;
                L.dsv4.compress_rate = layer_cr;
                L.dsv4.comp_kv_proj = req(apfx + (native_v4 ? "compressor.wkv.weight" : "compressor.kv_proj.weight"), {hd, H});
                L.dsv4.comp_gate_proj = req(apfx + (native_v4 ? "compressor.wgate.weight" : "compressor.gate_proj.weight"), {hd, H});
                L.dsv4.comp_pos_bias = to_f32_host(req(apfx + (native_v4 ? "compressor.ape" : "compressor.position_bias"), {layer_cr, hd}));
                L.dsv4.comp_kv_norm = to_f32_host(req(apfx + (native_v4 ? "compressor.norm.weight" : "compressor.kv_norm.weight"), {hd}));
            } else if (layer_kind == 2) {
                L.dsv4.attn_kind = 2;
                L.dsv4.compress_rate = layer_cr;
                L.dsv4.comp_kv_proj = req(apfx + (native_v4 ? "compressor.wkv.weight" : "compressor.kv_proj.weight"), {2 * hd, H});
                L.dsv4.comp_gate_proj = req(apfx + (native_v4 ? "compressor.wgate.weight" : "compressor.gate_proj.weight"), {2 * hd, H});
                L.dsv4.comp_pos_bias = to_f32_host(req(apfx + (native_v4 ? "compressor.ape" : "compressor.position_bias"), {layer_cr, 2 * hd}));
                L.dsv4.comp_kv_norm = to_f32_host(req(apfx + (native_v4 ? "compressor.norm.weight" : "compressor.kv_norm.weight"), {hd}));
                const int id = v4.index_head_dim;
                const std::string ipfx = apfx + (native_v4 ? "indexer." : "compressor.indexer.");
                L.dsv4.idx_kv_proj = req(ipfx + (native_v4 ? "compressor.wkv.weight" : "kv_proj.weight"), {2 * id, H});
                L.dsv4.idx_gate_proj = req(ipfx + (native_v4 ? "compressor.wgate.weight" : "gate_proj.weight"), {2 * id, H});
                L.dsv4.idx_pos_bias = to_f32_host(req(ipfx + (native_v4 ? "compressor.ape" : "position_bias"), {layer_cr, 2 * id}));
                L.dsv4.idx_kv_norm = to_f32_host(req(ipfx + (native_v4 ? "compressor.norm.weight" : "kv_norm.weight"), {id}));
                L.dsv4.idx_q_b_proj = req(ipfx + (native_v4 ? "wq_b.weight" : "q_b_proj.weight"), {v4.index_n_heads * id, v4.q_lora_rank});
                L.dsv4.idx_weights_proj = req(ipfx + (native_v4 ? "weights_proj.weight" : "scorer.weights_proj.weight"), {v4.index_n_heads, H});
            }

            // MoE weights (Hash-MoE or TopK-MoE)
            auto router_t = req(fpfx + "gate.weight", {E, H});
            L.router_w = router_t.desc.dtype == DType::BF16 ? std::move(router_t) : to_f32_host(router_t);
            const bool is_hash = (i < static_cast<int>(mlp_types.size()) && mlp_types[static_cast<size_t>(i)] == "hash_moe") ||
                                 (mlp_types.empty() && i < num_hash_layers);
            L.dsv4.is_hash_moe = is_hash;
            if (is_hash) {
                const auto vals = sf.read_i64_array(fpfx + "gate.tid2eid");
                if (vals.size() != static_cast<size_t>(vocab) * static_cast<size_t>(K))
                    throw std::runtime_error("Invalid DeepSeek-V4 tid2eid shape: " + pfx);
                auto t32 = HostTensor::create({vocab, K}, DType::I32);
                for (size_t j = 0; j < vals.size(); ++j) t32.data<int32_t>()[j] = static_cast<int32_t>(vals[j]);
                L.dsv4.tid2eid = std::move(t32);
            } else if (has_weight(fpfx + "gate.e_score_correction_bias")) {
                L.router_bias = to_f32_host(req(fpfx + "gate.e_score_correction_bias", {E}));
            } else if (has_weight(fpfx + "gate.bias")) {
                L.router_bias = to_f32_host(req(fpfx + "gate.bias", {E}));
            }
            if (has_weight(fpfx + "experts.gate_up_proj")) {
                L.experts_gate_up = req(fpfx + "experts.gate_up_proj", {E, 2 * moe_i, H});
                L.experts_down = req(fpfx + "experts.down_proj", {E, H, moe_i});
            } else {
                const bool w123 = has_weight(fpfx + "experts.0.w1.weight");
                std::vector<HostTensor> gates, ups, downs;
                gates.reserve(static_cast<size_t>(E));
                ups.reserve(static_cast<size_t>(E));
                downs.reserve(static_cast<size_t>(E));
                for (int e = 0; e < E; ++e) {
                    const auto ep = fpfx + "experts." + std::to_string(e) + ".";
                    gates.push_back(req(ep + (w123 ? "w1.weight" : "gate_proj.weight"), {moe_i, H}));
                    ups.push_back(req(ep + (w123 ? "w3.weight" : "up_proj.weight"), {moe_i, H}));
                    downs.push_back(req(ep + (w123 ? "w2.weight" : "down_proj.weight"), {H, moe_i}));
                }
                std::vector<HostTensor> interleaved;
                interleaved.reserve(static_cast<size_t>(E) * 2);
                for (int e = 0; e < E; ++e) {
                    interleaved.push_back(std::move(gates[static_cast<size_t>(e)]));
                    interleaved.push_back(std::move(ups[static_cast<size_t>(e)]));
                }
                L.experts_gate_up = combine(std::move(interleaved));
                L.experts_gate_up.desc = Tensor::from_shape({E, 2 * moe_i, H}, L.experts_gate_up.desc.dtype, Backend::CPU);
                L.experts_down = combine(std::move(downs));
                L.experts_down.desc = Tensor::from_shape({E, H, moe_i}, L.experts_down.desc.dtype, Backend::CPU);
            }
            const bool sh_w123 = has_weight(fpfx + "shared_experts.w1.weight");
            const std::string sh_gate_k = fpfx + (sh_w123 ? "shared_experts.w1.weight" : "shared_experts.gate_proj.weight");
            if (const auto* sh_entry = find_weight_entry(sh_gate_k); sh_entry && !sh_entry->shape.empty()) {
                const auto sh_w = sh_entry->shape[0];
                L.has_shared = true;
                out.cfg.moe.has_shared_expert = true;
                L.shared_gate_up = combine({
                    req(sh_gate_k, {sh_w, H}),
                    req(fpfx + (sh_w123 ? "shared_experts.w3.weight" : "shared_experts.up_proj.weight"), {sh_w, H})});
                L.shared_down = req(fpfx + (sh_w123 ? "shared_experts.w2.weight" : "shared_experts.down_proj.weight"), {H, sh_w});
                out.cfg.moe.shared_intermediate_size = static_cast<int>(sh_w);
            }
        }
        out.cfg.arch = "moe";
        return true;
    }
    // Multimodal checkpoints may wrap the decoder under model.language_model. or language_model.model.
    std::string base = "model.";
    for (const char* cand : {"model.", "model.language_model.", "language_model.model.", "language_model.", ""}) {
        const std::string pref(cand);
        if (sf.find_tensor(pref + "embed_tokens.weight") ||
            sf.find_tensor(pref + "layers.0.input_layernorm.weight") ||
            sf.find_tensor(pref + "layers.0.post_attention_layernorm.weight") ||
            sf.find_tensor(pref + "layers.0.linear_attn.conv1d.weight") ||
            sf.find_tensor(pref + "layers.0.self_attn.q_proj.weight") ||
            sf.find_tensor(pref + "layers.0.self_attn.qkv_proj.weight") ||
            sf.find_tensor(pref + "layers.0.self_attn.kv_a_proj_with_mqa.weight")) {
            base = pref;
            break;
        }
    }
    const bool unit_offset_norms = norm_arch == "gemma" || norm_arch == "gemma2" || norm_arch == "gemma3" ||
                                   norm_arch == "qwen35" || norm_arch == "qwen35moe" || norm_arch == "qwen3_next";
    const auto load_st_norm = [&](const std::string& key, int width, bool apply_offset) {
        auto t = width > 0 ? req(key, {width}) : req(key);
        return apply_offset ? unit_offset_norm_host(std::move(t)) : to_f32_host(std::move(t));
    };
    out.cfg.model_architecture = norm_arch;
    if (norm_arch == "gemma" || norm_arch == "gemma2" || norm_arch == "gemma3" || norm_arch == "gemma4") {
        out.cfg.embed_scale = std::sqrt(static_cast<float>(H));
    }
    if (const auto* cap_val = lookup_value("final_logit_softcapping"); cap_val && cap_val->is_number()) {
        const float cap = static_cast<float>(cap_val->as_double());
        if (cap > 0.0f && std::isfinite(cap)) out.cfg.final_logit_softcapping = cap;
    }
    out.tok_embeddings = req(base + "embed_tokens.weight", {vocab, H});
    out.final_norm_w = load_st_norm(base + "norm.weight", H, unit_offset_norms);
    if (has_weight("lm_head.weight")) {
        out.lm_head_w = req("lm_head.weight", {vocab, H});
    } else if (has_weight(base + "lm_head.weight")) {
        out.lm_head_w = req(base + "lm_head.weight", {vocab, H});
    } else if (has_weight("language_model.lm_head.weight")) {
        out.lm_head_w = req("language_model.lm_head.weight", {vocab, H});
    } else if (has_weight("model.language_model.lm_head.weight")) {
        out.lm_head_w = req("model.language_model.lm_head.weight", {vocab, H});
    } else if (!get_bool("tie_word_embeddings", true)) {
        if (err) *err = "Safetensors missing lm_head.weight (and tie_word_embeddings=false)";
        return false;
    }

    const int raw_max_pos = get_int("max_position_embeddings", get_int("model_max_length", 4096));
    if (raw_max_pos <= 0) throw std::runtime_error("Invalid config.json context length");
    const int ctx_len = max_seq_override > 0 ? max_seq_override : std::min(raw_max_pos, 4096);

    out.cfg.vocab_size = vocab;
    out.cfg.num_layers = num_layers;
    out.cfg.dense.hidden_size = H;
    out.cfg.dense.num_attention_heads = nq;
    out.cfg.dense.num_key_value_heads = is_mla ? 1 : nkv;
    out.cfg.dense.head_dim = hd;
    out.cfg.dense.intermediate_size = inter;
    out.cfg.dense.max_seq_len = ctx_len;
    out.cfg.dense.rms_norm_eps = get_flt("rms_norm_eps", get_flt("layernorm_epsilon", 1e-6f));
    out.cfg.dense.rope_theta = rope_number("rope_theta", get_flt("rope_theta", 10000.0f));
    float default_prf = norm_arch == "mimo_v2_flash" ? (1.0f / 3.0f) : 1.0f;
    if (const int rdim = get_int("rotary_dim", 0); rdim > 0 && rdim < hd)
        default_prf = static_cast<float>(rdim) / static_cast<float>(hd);
    out.cfg.dense.partial_rotary_factor = rope_number("partial_rotary_factor", get_flt("partial_rotary_factor", default_prf));
    const int rot_dim_st = out.cfg.dense.rotary_dims();
    const bool default_interleave =
        norm_arch == "glm4" || norm_arch == "deepseek2" || norm_arch == "glm4_moe_lite" ||
        norm_arch == "deepseek_v32" || norm_arch == "glm_moe_dsa" ||
        norm_arch == "ernie4_5_moe" || norm_arch == "llama4" ||
        model_type == "llama_interleaved";
    out.cfg.dense.rope_neox = !get_bool("rope_interleave", default_interleave);
    std::vector<int> no_rope_layers;
    if (const auto* nrl = lookup_value("no_rope_layers"); nrl && nrl->is_array()) {
        for (const auto& elem : nrl->as_array())
            if (elem.is_int()) no_rope_layers.push_back(static_cast<int>(elem.as_int()));
    } else if (const int interval = get_int("no_rope_layer_interval", 0); interval > 0) {
        no_rope_layers.resize(static_cast<size_t>(num_layers), 1);
        for (int li = 0; li < num_layers; ++li)
            if ((li + 1) % interval == 0) no_rope_layers[static_cast<size_t>(li)] = 0;
    }
    out.cfg.dense.qk_norm = false;
    out.cfg.dense.weight_dtype = out.lm_head_w.bytes().empty() ? out.tok_embeddings.desc.dtype : out.lm_head_w.desc.dtype;

    const float swa_rope_theta = swa_rope_parameters
        ? obj_number(swa_rope_parameters, "rope_theta", get_flt("rope_local_base_freq", get_flt("swa_rope_theta", out.cfg.dense.rope_theta)))
        : get_flt("rope_local_base_freq", get_flt("swa_rope_theta", out.cfg.dense.rope_theta));
    const float swa_partial_rotary = swa_rope_parameters
        ? obj_number(swa_rope_parameters, "partial_rotary_factor", out.cfg.dense.partial_rotary_factor)
        : out.cfg.dense.partial_rotary_factor;
    const int swa_nq = get_int("swa_num_attention_heads", nq);
    const int swa_hd = get_int("swa_head_dim", hd);
    int swa_nkv = get_int("swa_num_key_value_heads", 0);
    if (swa_nkv <= 0) {
        for (int li = 0; li < num_layers; ++li) {
            const bool is_swa_l = li < static_cast<int>(layer_types.size())
                ? (layer_types[static_cast<size_t>(li)] == "sliding_attention")
                : (global_sliding_window > 0);
            if (!is_swa_l) continue;
            if (const auto* ke = find_weight_entry(base + "layers." + std::to_string(li) + ".self_attn.k_proj.weight");
                ke && !ke->shape.empty() && swa_hd > 0 && ke->shape[0] % swa_hd == 0) {
                swa_nkv = static_cast<int>(ke->shape[0] / swa_hd);
                break;
            }
        }
        if (swa_nkv <= 0) swa_nkv = nkv;
    }
    const int full_vhd = get_int("v_head_dim", hd);
    const int swa_vhd = get_int("swa_v_head_dim", full_vhd);
    const float attn_value_scale = get_flt("attention_value_scale", 1.0f);
    const bool llama4_qk_norm = get_bool("use_qk_norm", false);
    const bool llama4_irope = get_bool("attn_temperature_tuning", false);
    const float llama4_attn_scale = get_flt("attn_scale", 0.1f);
    const float llama4_floor_scale = get_flt("floor_scale", 8192.0f);
    float query_pre_attn_scale = 0.0f;
    if (lookup_value("query_pre_attn_scalar")) {
        const float qpas = get_flt("query_pre_attn_scalar", static_cast<float>(hd));
        if (!std::isfinite(qpas) || qpas <= 0.0f)
            throw std::runtime_error("Invalid config.json query_pre_attn_scalar");
        query_pre_attn_scale = 1.0f / std::sqrt(qpas);
    }

    // Parse M-RoPE sections if present in rope_parameters or rope_scaling.
    const JsonObject* rope_cfg_src = rope_scaling_obj ? rope_scaling_obj : rope_parameters;
    if (const auto it = rope_cfg_src->find("mrope_section"); it != rope_cfg_src->end() && it->second.is_array()) {
        const auto& arr = it->second.as_array();
        if (arr.size() >= 3 && arr[0].is_int() && arr[1].is_int() && arr[2].is_int()) {
            out.cfg.dense.mrope_sections = {static_cast<int>(arr[0].as_int()),
                                            static_cast<int>(arr[1].as_int()),
                                            static_cast<int>(arr[2].as_int())};
        }
    }

    auto& mla = out.cfg.dense.mla;
    if (is_mla) {
        mla.query_rank = get_int("q_lora_rank", 0);
        mla.latent_rank = get_int("kv_lora_rank", 0);
        mla.rope_dims = get_int("qk_rope_head_dim", 0);
        mla.value_dim = get_int("v_head_dim", hd);
        mla.leading_dense_layers = get_int("first_k_dense_replace", 0);
        if (mla.latent_rank <= 0 || mla.rope_dims < 2 || mla.rope_dims >= hd || mla.value_dim <= 0)
            throw std::runtime_error("Invalid Safetensors DeepSeek MLA dimensions");
        out.cfg.dense.partial_rotary_factor = static_cast<float>(mla.rope_dims) / static_cast<float>(hd);
        const std::string rtype = obj_string(rope_cfg_src, "rope_type", obj_string(rope_cfg_src, "type", "default"));
        const bool yarn = rtype == "yarn";
        const double factor = (rtype == "linear" || yarn) ? obj_number(rope_cfg_src, "factor", 1.0f) : 1.0;
        const double mscale = obj_number(rope_cfg_src, "mscale", 1.0f);
        const double mscale_all = obj_number(rope_cfg_src, "mscale_all_dim", 0.0f);
        const double original = obj_number(rope_cfg_src, "original_max_position_embeddings", static_cast<float>(raw_max_pos));
        const double beta_fast = obj_number(rope_cfg_src, "beta_fast", 32.0f);
        const double beta_slow = obj_number(rope_cfg_src, "beta_slow", 1.0f);
        auto yarn_mscale = [](double f, double m) { return (f <= 1.0 || m <= 0.0) ? 1.0 : (0.1 * m * std::log(f) + 1.0); };
        const double score_s = yarn ? (yarn_mscale(factor, mscale) / yarn_mscale(factor, mscale_all)) : 1.0;
        mla.rope_amplitude = 1.0f;
        mla.attention_scale = static_cast<float>(score_s * score_s / std::sqrt(static_cast<double>(hd)));
        if (!get_bool("mla_use_nope", norm_arch == "kimi_linear")) {
            auto frequencies = HostTensor::create({mla.rope_dims / 2}, DType::F32);
            auto correction = [&](double beta) {
                return mla.rope_dims * std::log(original / (2.0 * std::numbers::pi * beta)) /
                       (2.0 * std::log(static_cast<double>(out.cfg.dense.rope_theta)));
            };
            const double low = yarn ? std::max(0.0, std::floor(correction(beta_fast))) : 0.0;
            const double high = yarn ? std::min(static_cast<double>(mla.rope_dims - 1), std::ceil(correction(beta_slow))) : 0.0;
            for (int ri = 0; ri < mla.rope_dims / 2; ++ri) {
                const double extrap = yarn ? (1.0 - std::clamp((ri - low) / std::max(high - low, 0.001), 0.0, 1.0)) : 0.0;
                const double freq = std::pow(static_cast<double>(out.cfg.dense.rope_theta), -2.0 * ri / mla.rope_dims);
                frequencies.data<float>()[ri] = static_cast<float>(freq * (extrap + (1.0 - extrap) / factor));
            }
            out.rope_factors = std::move(frequencies);
        }
    } else {
        std::string rtype = obj_string(rope_cfg_src, "rope_type", obj_string(rope_cfg_src, "type", "default"));
        if (rtype != "default" && rtype != "none" && rtype != "mrope") {
            out.rope_factors = compute_gqa_rope_factors(
                rtype, out.cfg.dense.rope_theta, rot_dim_st,
                obj_number(rope_cfg_src, "factor", 1.0f),
                obj_number(rope_cfg_src, "low_freq_factor", 1.0f),
                obj_number(rope_cfg_src, "high_freq_factor", 4.0f),
                obj_number(rope_cfg_src, "original_max_position_embeddings", static_cast<float>(raw_max_pos)),
                obj_number(rope_cfg_src, "beta_fast", 32.0f),
                obj_number(rope_cfg_src, "beta_slow", 1.0f),
                out.cfg.dense.partial_rotary_factor);
        }
    }

    out.cfg.gdn.hidden_size = H;
    out.cfg.gdn.intermediate_size = inter;
    out.cfg.gdn.rms_norm_eps = out.cfg.dense.rms_norm_eps;
    out.cfg.gdn.tiled_value_heads = false;  // HF Safetensors stores grouped value heads [kh * ratio + r].
    bool has_kda_layers = false;
    for (int i = 0; i < num_layers; ++i) {
        const std::string lp = base + "layers." + std::to_string(i) + ".";
        if (sf.find_tensor(lp + "self_attn.forget_gate.A_log") || sf.find_tensor(lp + "self_attn.A_log")) {
            has_kda_layers = true;
            break;
        }
    }
    out.cfg.gdn.channel_decay = has_kda_layers;
    out.cfg.gdn.sigmoid_output_gate = has_kda_layers;
    out.cfg.gdn.num_k_heads = get_int("linear_num_key_heads", get_int("linear_num_heads", nkv));
    out.cfg.gdn.num_v_heads = get_int("linear_num_value_heads", get_int("linear_num_heads", nq));
    out.cfg.gdn.head_k_dim = get_int("linear_key_head_dim", get_int("linear_head_dim", hd));
    out.cfg.gdn.head_v_dim = get_int("linear_value_head_dim", get_int("linear_head_dim", hd));
    out.cfg.gdn.conv_kernel_size = get_int("linear_conv_kernel_dim", 4);
    if (const auto* lac = lookup_value("linear_attn_config"); lac && lac->is_object()) {
        const auto& laco = lac->as_object();
        if (auto it = laco.find("num_heads"); it != laco.end() && it->second.is_int()) {
            out.cfg.gdn.num_k_heads = static_cast<int>(it->second.as_int());
            out.cfg.gdn.num_v_heads = static_cast<int>(it->second.as_int());
        }
        if (auto it = laco.find("head_dim"); it != laco.end() && it->second.is_int()) {
            out.cfg.gdn.head_k_dim = static_cast<int>(it->second.as_int());
            out.cfg.gdn.head_v_dim = static_cast<int>(it->second.as_int());
        }
        if (auto it = laco.find("short_conv_kernel_size"); it != laco.end() && it->second.is_int()) {
            out.cfg.gdn.conv_kernel_size = static_cast<int>(it->second.as_int());
        }
    }

    out.cfg.moe.hidden_size = H;
    out.cfg.moe.intermediate_size = get_int("moe_intermediate_size", inter);
    out.cfg.moe.num_experts = get_int("num_experts", get_int("num_local_experts",
        get_int("n_routed_experts", get_int("moe_num_experts", 0))));
    out.cfg.moe.top_k = get_int("num_experts_per_tok", get_int("num_experts_per_token", get_int("moe_k", 2)));
    if (const auto* ntp = lookup_value("norm_topk_prob"); ntp && !ntp->is_bool())
        throw std::runtime_error("Invalid Safetensors norm_topk_prob");
    const bool default_norm_topk = (norm_arch == "mixtral" || norm_arch == "qwen35moe" ||
                                    norm_arch == "qwen3_next" || norm_arch == "glm4_moe" ||
                                    norm_arch == "glm4_moe_lite" || norm_arch == "minimax_m2" ||
                                    norm_arch == "ernie4_5_moe" || norm_arch == "gpt_oss" ||
                                    norm_arch == "mimo_v2_flash" || norm_arch == "deepseek_v32" ||
                                    norm_arch == "glm_moe_dsa" || norm_arch == "kimi_linear");
    out.cfg.moe.norm_topk_prob = get_bool("norm_topk_prob", get_bool("moe_renormalize", default_norm_topk));
    if (const auto* sf_val = lookup_value("scoring_func"); sf_val && sf_val->is_string()) {
        out.cfg.moe.sigmoid_router = sf_val->as_string() == "sigmoid";
    } else if (norm_arch == "glm4_moe" || norm_arch == "glm4_moe_lite" || norm_arch == "minimax_m2" ||
               norm_arch == "mimo_v2_flash" || norm_arch == "llama4" ||
               norm_arch == "deepseek_v32" || norm_arch == "glm_moe_dsa" || norm_arch == "kimi_linear") {
        out.cfg.moe.sigmoid_router = true;
    }
    if (norm_arch == "llama4") {
        out.cfg.moe.scale_expert_input = true;
    }
    if (norm_arch == "gpt_oss") {
        out.cfg.moe.swiglu_limit = get_flt("swiglu_limit", 7.0f);
        out.cfg.moe.swiglu_alpha = 1.702f;
        out.cfg.moe.swiglu_up_bias = 1.0f;
    } else if (const float sl = get_flt("swiglu_limit", 0.0f); sl > 0.0f) {
        out.cfg.moe.swiglu_limit = sl;
    }
    const float rsf = get_flt("routed_scaling_factor", get_flt("expert_weights_scale", 1.0f));
    out.cfg.moe.expert_weights_scale = (std::isfinite(rsf) && rsf > 0.0f) ? rsf : 1.0f;
    if (const int ng = get_int("n_group", get_int("num_expert_group", 0)); ng > 1) {
        out.cfg.moe.expert_groups = ng;
        out.cfg.moe.expert_groups_used = get_int("topk_group", ng);
    }
    out.cfg.moe.gpu_resident_experts = out.cfg.moe.num_experts;
    out.cfg.moe.rms_norm_eps = out.cfg.dense.rms_norm_eps;

    const int dsa_n_heads = get_int("index_n_heads", 0);
    const int dsa_head_dim = get_int("index_head_dim", 0);
    const int dsa_topk = get_int("index_topk", 0);
    std::vector<std::string> indexer_types;
    if (const auto* it_val = lookup_value("indexer_types"); it_val && it_val->is_array()) {
        for (const auto& elem : it_val->as_array())
            if (elem.is_string()) indexer_types.push_back(elem.as_string());
    }

    bool saw_gdn = false, saw_moe = false;
    out.cfg.moe.has_shared_expert = false;
    out.layers.resize(static_cast<size_t>(num_layers));
    for (int i = 0; i < num_layers; ++i) {
        std::string pfx = base + "layers." + std::to_string(i) + ".";
        LoadedLayerRaw& L = out.layers[static_cast<size_t>(i)];
        L.geglu = geglu_act;
        L.attention_scale = query_pre_attn_scale;
        const bool layer_is_swa = i < static_cast<int>(layer_types.size())
            ? (layer_types[static_cast<size_t>(i)] == "sliding_attention")
            : (global_sliding_window > 0);
        L.sliding_window = layer_is_swa ? global_sliding_window : 0;
        if (layer_is_swa && swa_rope_theta != out.cfg.dense.rope_theta) L.rope_theta = swa_rope_theta;
        if (i < static_cast<int>(no_rope_layers.size()) && no_rope_layers[static_cast<size_t>(i)] == 0)
            L.no_rope = true;
        if (!L.no_rope && attn_chunk_size > 0 && L.sliding_window == 0)
            L.sliding_window = -attn_chunk_size;
        if (L.no_rope && llama4_irope) {
            L.irope_attn_scale = llama4_attn_scale;
            L.irope_floor_scale = llama4_floor_scale;
        }
        const int layer_nq = layer_is_swa ? swa_nq : nq;
        const int layer_nkv = layer_is_swa ? swa_nkv : nkv;
        const int layer_hd = layer_is_swa ? swa_hd : hd;
        const int layer_vhd = layer_is_swa ? swa_vhd : full_vhd;
        if (layer_nq != nq) L.query_heads = layer_nq;
        if (layer_nkv != nkv) L.kv_heads = layer_nkv;
        if (layer_hd != hd) L.head_dim = layer_hd;
        if (layer_is_swa && swa_partial_rotary != out.cfg.dense.partial_rotary_factor)
            L.rotary_dims = static_cast<int>(std::floor(static_cast<double>(layer_hd) * swa_partial_rotary + 1e-4)) & ~1;

        const bool kda_nested = sf.find_tensor(pfx + "self_attn.forget_gate.A_log") != nullptr;
        const bool kda_flat = sf.find_tensor(pfx + "self_attn.A_log") != nullptr;
        const bool kda_recurrent = kda_nested || kda_flat;
        const bool recurrent = kda_recurrent || sf.find_tensor(pfx + "linear_attn.conv1d.weight") != nullptr;
        const bool layer_mla = sf.find_tensor(pfx + "self_attn.kv_a_proj_with_mqa.weight") != nullptr;
        const bool pure_post_norm = !sf.find_tensor(pfx + "input_layernorm.weight") &&
                                    !sf.find_tensor(pfx + "pre_feedforward_layernorm.weight") &&
                                    sf.find_tensor(pfx + "post_attention_layernorm.weight") &&
                                    sf.find_tensor(pfx + "post_feedforward_layernorm.weight");
        if (pure_post_norm) {
            // OLMo 2/3 pure post-norm block (no pre-attention or pre-FFN norm)
            L.attn_post_norm = load_st_norm(pfx + "post_attention_layernorm.weight", H, false);
            L.ffn_post_norm = load_st_norm(pfx + "post_feedforward_layernorm.weight", H, false);
        } else {
            L.attn_norm = load_st_norm(pfx + "input_layernorm.weight", recurrent ? 0 : H, unit_offset_norms);
            if (sf.find_tensor(pfx + "pre_feedforward_layernorm.weight")) {
                // Gemma 2/3/4 4-norm block
                L.attn_post_norm = load_st_norm(pfx + "post_attention_layernorm.weight", H, unit_offset_norms);
                L.mlp_norm = load_st_norm(pfx + "pre_feedforward_layernorm.weight", H, unit_offset_norms);
                if (sf.find_tensor(pfx + "post_feedforward_layernorm.weight"))
                    L.ffn_post_norm = load_st_norm(pfx + "post_feedforward_layernorm.weight", H, unit_offset_norms);
            } else if (sf.find_tensor(pfx + "post_self_attn_layernorm.weight")) {
                // GLM-4 4-norm block
                L.attn_post_norm = load_st_norm(pfx + "post_self_attn_layernorm.weight", H, false);
                L.mlp_norm = load_st_norm(pfx + "post_attention_layernorm.weight", H, false);
                if (sf.find_tensor(pfx + "post_mlp_layernorm.weight"))
                    L.ffn_post_norm = load_st_norm(pfx + "post_mlp_layernorm.weight", H, false);
            } else {
                L.mlp_norm = load_st_norm(pfx + "post_attention_layernorm.weight", recurrent ? 0 : H, unit_offset_norms);
            }
        }

        const auto* mlp_router = sf.find_tensor(pfx + "mlp.gate.weight");
        const auto* mlp_router2 = sf.find_tensor(pfx + "mlp.router.weight");
        const auto* ff_router = sf.find_tensor(pfx + "feed_forward.router.weight");
        const auto* bsm_router = sf.find_tensor(pfx + "block_sparse_moe.gate.weight");
        const auto* router = mlp_router ? mlp_router : (mlp_router2 ? mlp_router2 : (ff_router ? ff_router : bsm_router));
        const std::string moe_pfx = mlp_router || mlp_router2 ? (pfx + "mlp.")
            : (ff_router ? (pfx + "feed_forward.") : (pfx + "block_sparse_moe."));
        const std::string router_name = (mlp_router2 || ff_router) ? "router" : "gate";

        if (recurrent) {
            L.kind = 1;
            saw_gdn = true;
            if (kda_recurrent) {
                const int kh = out.cfg.gdn.num_v_heads;
                const int kd = out.cfg.gdn.head_k_dim;
                const int qkv_h = kh * kd;
                const std::string fg_pfx = kda_nested ? (pfx + "self_attn.forget_gate.") : (pfx + "self_attn.");
                L.qkv_proj = concat_rows_same_dtype({
                    req(pfx + "self_attn.q_proj.weight", {qkv_h, H}),
                    req(pfx + "self_attn.k_proj.weight", {qkv_h, H}),
                    req(pfx + "self_attn.v_proj.weight", {qkv_h, H})});
                if (sf.find_tensor(pfx + "self_attn.conv1d.weight")) {
                    L.conv_w = to_f32_host(req(pfx + "self_attn.conv1d.weight"));
                } else {
                    auto qc = to_f32_host(req(pfx + "self_attn.q_conv1d.weight"));
                    auto kc = to_f32_host(req(pfx + "self_attn.k_conv1d.weight"));
                    auto vc = to_f32_host(req(pfx + "self_attn.v_conv1d.weight"));
                    if (qc.desc.ndim != 3 || kc.desc.ndim != 3 || vc.desc.ndim != 3 ||
                        qc.desc.shape[0] != qkv_h || kc.desc.shape[0] != qkv_h || vc.desc.shape[0] != qkv_h ||
                        qc.desc.shape[1] != 1 || kc.desc.shape[1] != 1 || vc.desc.shape[1] != 1 ||
                        qc.desc.shape[2] != kc.desc.shape[2] || qc.desc.shape[2] != vc.desc.shape[2])
                        throw std::runtime_error("Invalid KDA q/k/v_conv1d shapes: " + pfx);
                    const int64_t kw = qc.desc.shape[2];
                    L.conv_w = HostTensor::create({3 * qkv_h, 1, kw}, DType::F32);
                    const size_t part_bytes = static_cast<size_t>(qkv_h * kw) * sizeof(float);
                    std::memcpy(L.conv_w.storage.data(), qc.bytes().data(), part_bytes);
                    std::memcpy(L.conv_w.storage.data() + part_bytes, kc.bytes().data(), part_bytes);
                    std::memcpy(L.conv_w.storage.data() + 2 * part_bytes, vc.bytes().data(), part_bytes);
                }
                L.conv_bias = sf.find_tensor(pfx + "self_attn.conv1d.bias")
                    ? to_f32_host(sf.view_tensor(pfx + "self_attn.conv1d.bias"))
                    : make_zeros_f32({L.conv_w.desc.shape[0]});
                auto alog = to_f32_host(req(fg_pfx + "A_log"));
                if (alog.desc.numel() != kh) throw std::runtime_error("Invalid KDA A_log shape: " + pfx);
                alog.desc = alog.desc.view({kh});
                L.A_log = std::move(alog);
                L.dt_bias = to_f32_host(req(fg_pfx + "dt_bias", {qkv_h}));
                L.a_a_proj = req(fg_pfx + "f_a_proj.weight", {kd, H});
                L.a_proj = req(fg_pfx + "f_b_proj.weight", {qkv_h, kd});
                L.b_proj = req(pfx + "self_attn.b_proj.weight", {kh, H});
                L.z_a_proj = req(pfx + "self_attn.g_a_proj.weight", {kd, H});
                L.z_proj = req(pfx + "self_attn.g_b_proj.weight", {qkv_h, kd});
                L.gdn_norm_w = to_f32_host(req(pfx + "self_attn.o_norm.weight", {kd}));
                L.o_proj = req(pfx + "self_attn.o_proj.weight", {H, qkv_h});
            } else if (has_weight(pfx + "linear_attn.in_proj_qkvz.weight") && has_weight(pfx + "linear_attn.in_proj_ba.weight")) {
                // Qwen3-Next packs [Q, K, V, Z] per key-head group in in_proj_qkvz and [b, a] in in_proj_ba.
                const int nk = out.cfg.gdn.num_k_heads;
                const int nv = out.cfg.gdn.num_v_heads;
                const int dk = out.cfg.gdn.head_k_dim;
                const int dv = out.cfg.gdn.head_v_dim;
                if (nk <= 0 || nv <= 0 || nv % nk != 0 || dk <= 0 || dv <= 0)
                    throw std::runtime_error("Invalid Qwen3-Next GDN dimensions: " + pfx);
                const int ratio = nv / nk;
                const int v_blk = ratio * dv;
                const int grp_qkvz = 2 * dk + 2 * v_blk;
                auto qkvz = req(pfx + "linear_attn.in_proj_qkvz.weight", {static_cast<int64_t>(nk) * grp_qkvz, H});
                auto ba = req(pfx + "linear_attn.in_proj_ba.weight", {static_cast<int64_t>(nk) * 2 * ratio, H});
                std::vector<HostTensor> q_parts, k_parts, v_parts, z_parts, b_parts, a_parts;
                for (int kh = 0; kh < nk; ++kh) {
                    const int64_t off = static_cast<int64_t>(kh) * grp_qkvz;
                    q_parts.push_back(qkvz.slice_dim0(off, dk));
                    k_parts.push_back(qkvz.slice_dim0(off + dk, dk));
                    v_parts.push_back(qkvz.slice_dim0(off + 2 * dk, v_blk));
                    z_parts.push_back(qkvz.slice_dim0(off + 2 * dk + v_blk, v_blk));
                    const int64_t ba_off = static_cast<int64_t>(kh) * 2 * ratio;
                    b_parts.push_back(ba.slice_dim0(ba_off, ratio));
                    a_parts.push_back(ba.slice_dim0(ba_off + ratio, ratio));
                }
                std::vector<HostTensor> qkv_all;
                qkv_all.reserve(q_parts.size() + k_parts.size() + v_parts.size());
                for (auto& t : q_parts) qkv_all.push_back(std::move(t));
                for (auto& t : k_parts) qkv_all.push_back(std::move(t));
                for (auto& t : v_parts) qkv_all.push_back(std::move(t));
                L.qkv_proj = concat_rows_same_dtype(qkv_all);
                L.z_proj = concat_rows_same_dtype(z_parts);
                L.b_proj = concat_rows_same_dtype(b_parts);
                L.a_proj = concat_rows_same_dtype(a_parts);
            } else {
                L.qkv_proj = req(pfx + "linear_attn.in_proj_qkv.weight");
                L.z_proj = req(pfx + "linear_attn.in_proj_z.weight");
                L.a_proj = req(pfx + "linear_attn.in_proj_a.weight");
                L.b_proj = req(pfx + "linear_attn.in_proj_b.weight");
            }
            if (!kda_recurrent) {
                L.conv_w = to_f32_host(req(pfx + "linear_attn.conv1d.weight"));
                L.conv_bias = sf.find_tensor(pfx + "linear_attn.conv1d.bias")
                    ? to_f32_host(sf.view_tensor(pfx + "linear_attn.conv1d.bias"))
                    : make_zeros_f32({L.conv_w.desc.shape[0]});
                L.A_log = to_f32_host(req(pfx + "linear_attn.A_log"));
                L.dt_bias = to_f32_host(req(pfx + "linear_attn.dt_bias"));
                L.gdn_norm_w = to_f32_host(req(pfx + "linear_attn.norm.weight"));
                L.o_proj = req(pfx + "linear_attn.out_proj.weight");
            }
        } else if (layer_mla) {
            L.kind = 0;
            const int nope = hd - mla.rope_dims;
            if (mla.query_rank > 0) {
                L.mla_q_a = req(pfx + "self_attn.q_a_proj.weight", {mla.query_rank, H});
                L.mla_q_a_norm = to_f32_host(req(pfx + "self_attn.q_a_layernorm.weight", {mla.query_rank}));
                L.q_proj = req(pfx + "self_attn.q_b_proj.weight", {nq * hd, mla.query_rank});
            } else {
                L.q_proj = req(pfx + "self_attn.q_proj.weight", {nq * hd, H});
            }
            L.mla_kv_a = req(pfx + "self_attn.kv_a_proj_with_mqa.weight", {mla.latent_width(), H});
            L.mla_kv_a_norm = to_f32_host(req(pfx + "self_attn.kv_a_layernorm.weight", {mla.latent_rank}));
            L.mla_kv_b = req(pfx + "self_attn.kv_b_proj.weight", {nq * (nope + mla.value_dim), mla.latent_rank});
            L.o_proj = req(pfx + "self_attn.o_proj.weight", {H, nq * mla.value_dim});
            const bool shared_dsa = i < static_cast<int>(indexer_types.size()) &&
                                    indexer_types[static_cast<size_t>(i)] == "shared";
            if (shared_dsa && dsa_topk > 0) {
                L.dsa.shared = true;
                L.dsa.topk = dsa_topk;
            } else if (dsa_n_heads > 0 && dsa_head_dim > 0 && dsa_topk > 0 &&
                       has_weight(pfx + "self_attn.indexer.wq_b.weight")) {
                L.dsa.n_heads = dsa_n_heads;
                L.dsa.head_dim = dsa_head_dim;
                L.dsa.rope_dims = mla.rope_dims;
                L.dsa.topk = dsa_topk;
                L.dsa.rope_neox = (norm_arch == "deepseek_v32");
                const int q_in = mla.query_rank > 0 ? mla.query_rank : H;
                L.dsa.wq_b = req(pfx + "self_attn.indexer.wq_b.weight", {dsa_n_heads * dsa_head_dim, q_in});
                L.dsa.wk = req(pfx + "self_attn.indexer.wk.weight", {dsa_head_dim, H});
                L.dsa.k_norm_w = to_f32_host(req(pfx + "self_attn.indexer.k_norm.weight", {dsa_head_dim}));
                if (has_weight(pfx + "self_attn.indexer.k_norm.bias"))
                    L.dsa.k_norm_b = to_f32_host(req(pfx + "self_attn.indexer.k_norm.bias", {dsa_head_dim}));
                L.dsa.weights_proj = req(pfx + "self_attn.indexer.weights_proj.weight", {dsa_n_heads, H});
            }
        } else {
            L.kind = 0;
            const int q_dim = layer_nq * layer_hd;
            const int kv_dim = layer_nkv * layer_hd;
            const int v_dim_raw = layer_nkv * layer_vhd;
            const int o_dim_raw = layer_nq * layer_vhd;
            if (has_weight(pfx + "self_attn.qkv_proj.weight")) {
                L.qkv_proj = req(pfx + "self_attn.qkv_proj.weight", {q_dim + 2 * kv_dim, H});
                L.q_proj = L.qkv_proj.slice_dim0(0, q_dim);
                L.k_proj = L.qkv_proj.slice_dim0(q_dim, kv_dim);
                L.v_proj = L.qkv_proj.slice_dim0(q_dim + kv_dim, kv_dim);
            } else {
                const auto* q_entry = sf.find_tensor(pfx + "self_attn.q_proj.weight");
                if (!q_entry) q_entry = sf.find_tensor(pfx + "self_attn.q_proj.weight_packed");
                L.gated_q_attn = q_entry && !q_entry->shape.empty() && q_entry->shape[0] == static_cast<int64_t>(2 * q_dim);
                if (L.gated_q_attn) out.cfg.dense.gated_q_attn = true;
                L.q_proj = req(pfx + "self_attn.q_proj.weight", {L.gated_q_attn ? 2 * q_dim : q_dim, H});
                L.k_proj = req(pfx + "self_attn.k_proj.weight", {kv_dim, H});
                L.v_proj = req(pfx + "self_attn.v_proj.weight", {v_dim_raw, H});
                if (attn_value_scale != 1.0f || layer_vhd != layer_hd) {
                    auto vf = to_f32_host(L.v_proj);
                    if (attn_value_scale != 1.0f) {
                        for (int64_t idx = 0; idx < vf.desc.numel(); ++idx) vf.data<float>()[idx] *= attn_value_scale;
                    }
                    if (layer_vhd < layer_hd) {
                        auto vp = make_zeros_f32({kv_dim, H});
                        for (int h = 0; h < layer_nkv; ++h) {
                            std::memcpy(vp.data<float>() + static_cast<size_t>(h) * layer_hd * H,
                                        vf.data<float>() + static_cast<size_t>(h) * layer_vhd * H,
                                        static_cast<size_t>(layer_vhd) * H * sizeof(float));
                        }
                        L.v_proj = std::move(vp);
                    } else if (layer_vhd == layer_hd) {
                        L.v_proj = std::move(vf);
                    } else {
                        throw std::runtime_error("Unsupported v_head_dim > head_dim: " + pfx);
                    }
                }
                if (L.q_proj.desc.dtype != L.k_proj.desc.dtype || L.q_proj.desc.dtype != L.v_proj.desc.dtype) {
                    L.q_proj = to_f32_host(L.q_proj);
                    L.k_proj = to_f32_host(L.k_proj);
                    L.v_proj = to_f32_host(L.v_proj);
                }
            }
            const auto optional_vector = [&](const char* name, int width, bool apply_offset = false) {
                const auto key = pfx + name;
                return has_weight(key) ? load_st_norm(key, width, apply_offset) : HostTensor{};
            };
            L.q_bias = optional_vector("self_attn.q_proj.bias", L.gated_q_attn ? 2 * q_dim : q_dim);
            L.k_bias = optional_vector("self_attn.k_proj.bias", kv_dim);
            L.v_bias = optional_vector("self_attn.v_proj.bias", kv_dim);
            L.o_bias = optional_vector("self_attn.o_proj.bias", H);
            L.attn_sinks = optional_vector("self_attn.sinks", layer_nq);
            if (L.attn_sinks.bytes().empty())
                L.attn_sinks = optional_vector("self_attn.attention_sink_bias", layer_nq);
            const auto* qn_entry = sf.find_tensor(pfx + "self_attn.q_norm.weight");
            const auto* kn_entry = sf.find_tensor(pfx + "self_attn.k_norm.weight");
            if (qn_entry && kn_entry) {
                const bool full_qk = qn_entry->shape.size() == 1 && kn_entry->shape.size() == 1 &&
                                     qn_entry->shape[0] == q_dim && kn_entry->shape[0] == kv_dim &&
                                     (layer_nq > 1 || layer_nkv > 1);
                L.full_qk_norm = full_qk;
                L.q_norm = load_st_norm(pfx + "self_attn.q_norm.weight", full_qk ? q_dim : layer_hd, unit_offset_norms);
                L.k_norm = load_st_norm(pfx + "self_attn.k_norm.weight", full_qk ? kv_dim : layer_hd, unit_offset_norms);
                if (!full_qk) out.cfg.dense.qk_norm = true;
            } else if ((qn_entry != nullptr) != (kn_entry != nullptr)) {
                throw std::runtime_error("Incomplete Safetensors Q/K normalization: " + pfx);
            } else if (llama4_qk_norm && !L.no_rope) {
                L.q_norm = make_ones_f32({layer_hd});
                L.k_norm = make_ones_f32({layer_hd});
                out.cfg.dense.qk_norm = true;
            }
            L.o_proj = req(pfx + "self_attn.o_proj.weight", {H, o_dim_raw});
            if (layer_vhd < layer_hd) {
                auto of = to_f32_host(L.o_proj);
                auto op = make_zeros_f32({H, q_dim});
                for (int r = 0; r < H; ++r) {
                    for (int h = 0; h < layer_nq; ++h) {
                        std::memcpy(op.data<float>() + static_cast<size_t>(r) * q_dim + static_cast<size_t>(h) * layer_hd,
                                    of.data<float>() + static_cast<size_t>(r) * o_dim_raw + static_cast<size_t>(h) * layer_vhd,
                                    static_cast<size_t>(layer_vhd) * sizeof(float));
                    }
                }
                L.o_proj = std::move(op);
            }
        }

        if (router) {
            saw_moe = true;
            const auto experts = router->shape[0];
            if (experts <= 0 || experts > INT_MAX ||
                (out.cfg.moe.num_experts && experts != out.cfg.moe.num_experts) ||
                out.cfg.moe.top_k <= 0 || out.cfg.moe.top_k > experts)
                throw std::runtime_error("Invalid Safetensors MoE router geometry: " + pfx);
            const int E = static_cast<int>(experts);
            auto router_t = req(moe_pfx + router_name + ".weight", {E, H});
            L.router_w = router_t.desc.dtype == DType::BF16 ? std::move(router_t) : to_f32_host(router_t);
            if (has_weight(moe_pfx + router_name + ".bias")) {
                L.router_logit_bias = to_f32_host(req(moe_pfx + router_name + ".bias", {E}));
            }
            if (has_weight(moe_pfx + "gate.e_score_correction_bias")) {
                L.router_bias = to_f32_host(req(moe_pfx + "gate.e_score_correction_bias", {E}));
            } else if (has_weight(moe_pfx + "e_score_correction_bias")) {
                L.router_bias = to_f32_host(req(moe_pfx + "e_score_correction_bias", {E}));
            } else if (has_weight(moe_pfx + "moe_statics.e_score_correction_bias") ||
                       has_weight(moe_pfx + "gate.moe_statics.e_score_correction_bias")) {
                const std::string key = has_weight(moe_pfx + "moe_statics.e_score_correction_bias")
                    ? (moe_pfx + "moe_statics.e_score_correction_bias")
                    : (moe_pfx + "gate.moe_statics.e_score_correction_bias");
                auto rb = to_f32_host(req(key));
                if (rb.desc.numel() != E) throw std::runtime_error("Invalid ERNIE router correction bias: " + pfx);
                rb.desc = rb.desc.view({E});
                L.router_bias = std::move(rb);
            }
            const auto packed_gate_name = moe_pfx + "experts.gate_up_proj";
            const auto packed_down_name = moe_pfx + "experts.down_proj";
            const auto* packed_gate = sf.find_tensor(packed_gate_name);
            const auto* packed_down_e = sf.find_tensor(packed_down_name);
            const auto* mxfp4_gate_blocks = sf.find_tensor(packed_gate_name + "_blocks");
            const auto* mxfp4_gate_scales = sf.find_tensor(packed_gate_name + "_scales");
            const auto* mxfp4_down_blocks = sf.find_tensor(packed_down_name + "_blocks");
            const auto* mxfp4_down_scales = sf.find_tensor(packed_down_name + "_scales");
            const bool packed_mxfp4 = mxfp4_gate_blocks && mxfp4_gate_scales && mxfp4_down_blocks && mxfp4_down_scales;
            const bool packed_down = packed_down_e != nullptr;
            if ((packed_gate != nullptr) != packed_down)
                throw std::runtime_error("Incomplete packed Safetensors expert weights: " + pfx);
            if (!packed_gate && !packed_mxfp4 && experts > static_cast<int64_t>(sf.size()) / 3)
                throw std::runtime_error("Incomplete Safetensors expert weights: " + pfx);
            const bool mixtral_names = !packed_gate && !packed_mxfp4 && sf.find_tensor(moe_pfx + "experts.0.w1.weight") != nullptr;
            // Transposed 3D experts [E, H, 2*I] / [E, I, H] (mathematically disjoint from [E, 2*I, H] / [E, H, I] for H > 0).
            const bool packed_transposed = packed_gate && packed_gate->shape.size() == 3 &&
                packed_down_e->shape.size() == 3 &&
                packed_gate->shape[1] == H && packed_down_e->shape[2] == H &&
                packed_gate->shape[2] == 2 * packed_down_e->shape[1];
            int64_t inferred_width = 0;
            if (packed_mxfp4) {
                if (mxfp4_gate_blocks->shape.size() == 4 && mxfp4_gate_blocks->shape[0] == E &&
                    mxfp4_gate_blocks->shape[1] % 2 == 0)
                    inferred_width = mxfp4_gate_blocks->shape[1] / 2;
            } else if (packed_gate) {
                if (packed_transposed) inferred_width = packed_down_e->shape[1];
                else if (packed_gate->shape.size() == 3 && packed_gate->shape[1] % 2 == 0)
                    inferred_width = packed_gate->shape[1] / 2;
            } else {
                const auto first_gate_name = moe_pfx + (mixtral_names ? "experts.0.w1.weight" : "experts.0.gate_proj.weight");
                const auto* first_gate = sf.find_tensor(first_gate_name);
                if (!first_gate) first_gate = sf.find_tensor(first_gate_name + "_packed");
                if (first_gate) inferred_width = first_gate->shape[0];
            }
            if (inferred_width <= 0 || inferred_width > INT_MAX / 2)
                throw std::runtime_error("Invalid Safetensors expert geometry: " + pfx);
            const int64_t inter_e = get_int("moe_intermediate_size", static_cast<int>(inferred_width));
            if (inter_e <= 0 || inter_e != inferred_width || inter_e > INT_MAX / out.cfg.moe.top_k)
                throw std::runtime_error("Invalid Safetensors expert intermediate size: " + pfx);
            out.cfg.moe.num_experts = E;
            out.cfg.moe.gpu_resident_experts = E;
            out.cfg.moe.intermediate_size = static_cast<int>(inter_e);
            const bool interleaved_gu = norm_arch == "gpt_oss";
            if (packed_mxfp4) {
                if (H % 32 != 0 || inter_e % 32 != 0 ||
                    mxfp4_gate_blocks->dtype != DType::U8 || mxfp4_gate_scales->dtype != DType::U8 ||
                    mxfp4_down_blocks->dtype != DType::U8 || mxfp4_down_scales->dtype != DType::U8 ||
                    mxfp4_gate_blocks->shape != std::vector<int64_t>{E, 2 * inter_e, H / 32, 16} ||
                    mxfp4_gate_scales->shape != std::vector<int64_t>{E, 2 * inter_e, H / 32} ||
                    mxfp4_down_blocks->shape != std::vector<int64_t>{E, H, inter_e / 32, 16} ||
                    mxfp4_down_scales->shape != std::vector<int64_t>{E, H, inter_e / 32})
                    throw std::runtime_error("Invalid Safetensors MXFP4 expert geometry: " + pfx);
                L.experts_gate_up = pack_mxfp4_matrix_host(
                    sf.view_tensor_bytes(mxfp4_gate_blocks->name),
                    sf.view_tensor_bytes(mxfp4_gate_scales->name),
                    {E, 2 * inter_e, H}, interleaved_gu);
                L.experts_down = pack_mxfp4_matrix_host(
                    sf.view_tensor_bytes(mxfp4_down_blocks->name),
                    sf.view_tensor_bytes(mxfp4_down_scales->name),
                    {E, H, inter_e}, false);
            } else if (packed_gate && packed_transposed) {
                auto gu_raw = req(packed_gate_name, {E, H, 2 * inter_e});
                auto dn_raw = req(packed_down_name, {E, inter_e, H});
                const auto transpose_3d = [&](const HostTensor& src, int64_t out_rows, int64_t out_cols, bool deinterleave) {
                    const DType dt = (src.desc.dtype == DType::BF16 || src.desc.dtype == DType::F16) ? src.desc.dtype : DType::F32;
                    HostTensor in = (dt == src.desc.dtype) ? src : to_f32_host(src);
                    HostTensor dst = HostTensor::create({E, out_rows, out_cols}, dt);
                    const size_t elem = dtype_type_size(dt);
                    const int64_t half_r = out_rows / 2;
                    for (int e = 0; e < E; ++e) {
                        const uint8_t* sp = in.bytes().data() + static_cast<size_t>(e) * static_cast<size_t>(out_cols * out_rows) * elem;
                        uint8_t* dp = dst.storage.data() + static_cast<size_t>(e) * static_cast<size_t>(out_rows * out_cols) * elem;
                        if (deinterleave) {
                            for (int64_t r = 0; r < half_r; ++r) {
                                for (int64_t c = 0; c < out_cols; ++c) {
                                    std::memcpy(dp + static_cast<size_t>(r * out_cols + c) * elem,
                                                sp + static_cast<size_t>(c * out_rows + 2 * r) * elem, elem);
                                    std::memcpy(dp + static_cast<size_t>((half_r + r) * out_cols + c) * elem,
                                                sp + static_cast<size_t>(c * out_rows + 2 * r + 1) * elem, elem);
                                }
                            }
                        } else {
                            for (int64_t r = 0; r < out_rows; ++r)
                                for (int64_t c = 0; c < out_cols; ++c)
                                    std::memcpy(dp + static_cast<size_t>(r * out_cols + c) * elem,
                                                sp + static_cast<size_t>(c * out_rows + r) * elem, elem);
                        }
                    }
                    return dst;
                };
                L.experts_gate_up = transpose_3d(gu_raw, 2 * inter_e, H, interleaved_gu);
                L.experts_down = transpose_3d(dn_raw, H, inter_e, false);
            } else if (packed_gate) {
                L.experts_gate_up = req(packed_gate_name, {E, 2 * inter_e, H});
                L.experts_down = req(packed_down_name, {E, H, inter_e});
            } else if (mixtral_names || !map_experts || !map_safetensors_experts(sf, moe_pfx + "experts.", E, H, inter_e, L, workers)) {
                std::vector<HostTensor> gates, ups, downs;
                for (int e = 0; e < E; ++e) {
                    const auto ep = moe_pfx + "experts." + std::to_string(e) + ".";
                    gates.push_back(req(ep + (mixtral_names ? "w1.weight" : "gate_proj.weight"), {inter_e, H}));
                    ups.push_back(req(ep + (mixtral_names ? "w3.weight" : "up_proj.weight"), {inter_e, H}));
                    downs.push_back(req(ep + (mixtral_names ? "w2.weight" : "down_proj.weight"), {H, inter_e}));
                }
                const auto expert_tensor = [&](std::vector<HostTensor> weights, int64_t rows, int64_t cols) {
                    auto result = combine(std::move(weights));
                    result.desc = Tensor::from_shape({E, rows, cols}, result.desc.dtype, Backend::CPU);
                    return result;
                };
                const auto gate_dtype = gates.front().desc.dtype;
                const auto same_dtype = [gate_dtype](const HostTensor& weight) { return weight.desc.dtype == gate_dtype; };
                if (std::ranges::all_of(gates, same_dtype) && std::ranges::all_of(ups, same_dtype)) {
                    std::vector<HostTensor> interleaved;
                    interleaved.reserve(static_cast<size_t>(E) * 2);
                    for (int e = 0; e < E; ++e) {
                        interleaved.push_back(std::move(gates[e]));
                        interleaved.push_back(std::move(ups[e]));
                    }
                    L.experts_gate_up = expert_tensor(std::move(interleaved), 2 * inter_e, H);
                } else {
                    L.experts_gate_up = expert_tensor(std::move(gates), inter_e, H);
                    L.experts_up = expert_tensor(std::move(ups), inter_e, H);
                }
                L.experts_down = expert_tensor(std::move(downs), H, inter_e);
            }
            if (has_weight(moe_pfx + "experts.gate_up_proj_bias")) {
                auto gb_raw = to_f32_host(req(moe_pfx + "experts.gate_up_proj_bias", {E, 2 * inter_e}));
                if (interleaved_gu) {
                    auto gb_out = HostTensor::create({E, 2 * inter_e}, DType::F32);
                    for (int e = 0; e < E; ++e) {
                        const float* sb = gb_raw.data<float>() + static_cast<size_t>(e) * (2 * inter_e);
                        float* db = gb_out.data<float>() + static_cast<size_t>(e) * (2 * inter_e);
                        for (int64_t r = 0; r < inter_e; ++r) {
                            db[r] = sb[2 * r];
                            db[inter_e + r] = sb[2 * r + 1];
                        }
                    }
                    L.experts_gate_up_bias = std::move(gb_out);
                } else {
                    L.experts_gate_up_bias = std::move(gb_raw);
                }
            }
            if (has_weight(moe_pfx + "experts.down_proj_bias")) {
                L.experts_down_bias = to_f32_host(req(moe_pfx + "experts.down_proj_bias", {E, H}));
            }
            const auto shared_pfx = sf.find_tensor(moe_pfx + "shared_expert.gate_proj.weight") ||
                                    sf.find_tensor(moe_pfx + "shared_expert.gate_proj.weight_packed")
                ? (moe_pfx + "shared_expert.")
                : (sf.find_tensor(moe_pfx + "shared_experts.gate_proj.weight") ||
                   sf.find_tensor(moe_pfx + "shared_experts.gate_proj.weight_packed")
                    ? (moe_pfx + "shared_experts.")
                    : std::string{});
            if (shared_pfx.empty() && norm_arch == "qwen2moe")
                throw std::runtime_error("Safetensors Qwen2 MoE requires the shared expert: " + pfx);
            if (!shared_pfx.empty()) {
                const auto shared_gate_key = shared_pfx + "gate_proj.weight";
                const auto* shared_gate = sf.find_tensor(shared_gate_key);
                if (!shared_gate) shared_gate = sf.find_tensor(shared_gate_key + "_packed");
                const auto width = shared_gate->shape[0];
                const int expected_sh = get_int("shared_expert_intermediate_size", static_cast<int>(width));
                if (width <= 0 || width > INT_MAX / 2 || (shared_pfx.ends_with("shared_expert.") && width != expected_sh))
                    throw std::runtime_error("Invalid Safetensors shared expert geometry: " + pfx);
                L.has_shared = true;
                out.cfg.moe.has_shared_expert = true;
                L.shared_gate_up = combine({
                    req(shared_gate_key, {width, H}),
                    req(shared_pfx + "up_proj.weight", {width, H})});
                L.shared_down = req(shared_pfx + "down_proj.weight", {H, width});
                out.cfg.moe.shared_intermediate_size = static_cast<int>(L.shared_down.desc.shape[1]);
                if (has_weight(moe_pfx + "shared_expert_gate.weight"))
                    L.shared_gate = to_f32_host(req(moe_pfx + "shared_expert_gate.weight", {1, H}));
            }
        } else if (const auto* ff_entry = find_weight_entry(pfx + "feed_forward.gate_proj.weight");
                   ff_entry && !ff_entry->shape.empty()) {
            const int ff_inter = static_cast<int>(ff_entry->shape[0]);
            L.gate_up = combine({req(pfx + "feed_forward.gate_proj.weight", {ff_inter, H}),
                                 req(pfx + "feed_forward.up_proj.weight", {ff_inter, H})});
            L.down = req(pfx + "feed_forward.down_proj.weight", {H, ff_inter});
        } else if (has_weight(pfx + "mlp.gate_up_proj.weight")) {
            L.gate_up = req(pfx + "mlp.gate_up_proj.weight", {2 * inter, H});
            L.down = req(pfx + "mlp.down_proj.weight", {H, inter});
        } else {
            L.gate_up = combine({req(pfx + "mlp.gate_proj.weight", {inter, H}), req(pfx + "mlp.up_proj.weight", {inter, H})});
            L.down = req(pfx + "mlp.down_proj.weight", {H, inter});
        }
        if (recurrent) validate_gdn_layer(L, out.cfg.gdn.conv_kernel_size, out.cfg.gdn, pfx);
    }
    if (saw_gdn) out.cfg.arch = "hybrid";
    else if (saw_moe) out.cfg.arch = "moe";
    else out.cfg.arch = "dense";
    return true;
} catch (const std::exception& e) {
    if (err) *err = e.what();
    return false;
}

HostTensor stack_expert_matrices(std::vector<HostTensor> mats, int64_t rows, int64_t cols) {
    if (mats.empty()) throw std::runtime_error("Cannot stack empty expert matrix list");
    const int64_t experts = static_cast<int64_t>(mats.size());
    for (const auto& t : mats) {
        if (t.desc.numel() != rows * cols)
            throw std::runtime_error("Qwen4 expert geometry mismatch");
    }
    bool quantized = true, scaled = false;
    for (const auto& t : mats) {
        quantized &= t.desc.dtype == DType::NVFP4 || t.desc.dtype == DType::NVFP4_SCALED;
        scaled |= t.desc.dtype == DType::NVFP4_SCALED;
    }
    if (quantized) {
        const auto target = scaled ? DType::NVFP4_SCALED : DType::NVFP4;
        HostTensor stacked = HostTensor::create({experts, rows, cols}, target);
        const size_t blocks = static_cast<size_t>(rows * cols / 64);
        const size_t dst_block = dtype_type_size(target);
        for (int64_t e = 0; e < experts; ++e) {
            const auto& src = mats[static_cast<size_t>(e)];
            const auto* bytes = src.bytes().data();
            auto* expert_dst = stacked.storage.data() + static_cast<size_t>(e) * blocks * dst_block;
            if (src.desc.dtype == target) {
                std::memcpy(expert_dst, bytes, blocks * dst_block);
                continue;
            }
            const bool src_scaled = src.desc.dtype == DType::NVFP4_SCALED;
            const size_t src_block = src_scaled ? 40 : 36;
            for (size_t b = 0; b < blocks; ++b) {
                auto* dst = expert_dst + b * dst_block;
                std::memcpy(dst, bytes + b * src_block, 36);
                if (target == DType::NVFP4_SCALED) {
                    const float one = 1.0f;
                    std::memcpy(dst + 36, src_scaled ? bytes + b * src_block + 36
                                                     : reinterpret_cast<const uint8_t*>(&one), sizeof(float));
                }
            }
        }
        return stacked;
    }
    DType dt = mats.front().desc.dtype;
    for (const auto& t : mats) if (t.desc.dtype != dt) { dt = DType::F32; break; }
    if (dt == DType::F32) for (auto& t : mats) t = to_f32_host(t);
    HostTensor stacked = HostTensor::create({experts, rows, cols}, dt);
    const size_t per = static_cast<size_t>(rows * cols) * dtype_type_size(dt) / dtype_block_size(dt);
    for (int64_t e = 0; e < experts; ++e) {
        const auto bytes = mats[static_cast<size_t>(e)].bytes();
        if (bytes.size() != per) throw std::runtime_error("Qwen4 expert byte size mismatch");
        std::memcpy(stacked.storage.data() + static_cast<size_t>(e) * per, bytes.data(), per);
    }
    return stacked;
}

bool inspect_model_config(const std::string& path, int max_seq_override, HybridModelConfig& out, std::string* err) try {
    const std::filesystem::path p(std::u8string(path.begin(), path.end()));
    auto ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (ext == ".gguf") {
        GgufFile gf;
        if (!gf.load(path, err, false)) return false;
        const std::string arch = gf.get_string("general.architecture", "llama");
        const std::string prefix = arch + ".";
        const bool qwen_nextn = arch == "qwen35" || arch == "qwen35moe" || arch == "qwen4exp";
        const int64_t raw_layers = gf.get_int(prefix + "block_count", 0);
        const int64_t mtp_layers = qwen_nextn ? gf.get_int(prefix + "nextn_predict_layers", 0) : 0;
        const auto* emb = gf.find_tensor("token_embd.weight");
        const int vocab = emb && emb->shape.size() == 2 ? static_cast<int>(emb->shape[0]) : 0;
        if (raw_layers <= 0 || vocab <= 0) {
            if (err) *err = "GGUF metadata missing layer count or token_embd.weight";
            return false;
        }
        int ctx_len = static_cast<int>(gf.get_int(prefix + "context_length", 4096));
        if (ctx_len <= 0) ctx_len = 4096;
        ctx_len = max_seq_override > 0 ? max_seq_override : std::min(ctx_len, 4096);
        const int experts = static_cast<int>(gf.get_int(prefix + "expert_count", 0));
        const bool has_ssm = gf.get_int(prefix + "ssm.inner_size", 0) > 0;
        out.model_architecture = arch;
        out.num_layers = static_cast<int>(raw_layers - mtp_layers);
        out.vocab_size = vocab;
        out.arch = has_ssm ? "hybrid" : experts > 0 ? "moe" : "dense";
        out.dense.max_seq_len = ctx_len;
        out.dense.hidden_size = static_cast<int>(gf.get_int(prefix + "embedding_length", out.dense.hidden_size));
        out.moe.num_experts = experts;
        if (const int64_t b = gf.get_int(prefix + "block_size", gf.get_int(prefix + "diffusion.block_size", 0)); b > 0)
            out.block_diffusion.block_size = static_cast<int>(b);
        return true;
    }

    const auto cfg_path = (std::filesystem::is_directory(p) ? p : p.parent_path()) / "config.json";
    if (!std::filesystem::exists(cfg_path)) {
        if (err) *err = "Safetensors directory missing required config.json next to " + path;
        return false;
    }
    const auto cfg_utf8 = cfg_path.u8string();
    HfTextConfig hf;
    if (!read_hf_text_config(std::string(cfg_utf8.begin(), cfg_utf8.end()), hf, err)) return false;
    if (hf.num_hidden_layers <= 0 || hf.vocab_size <= 0 || hf.hidden_size <= 0) {
        if (err) *err = "config.json missing required model dimensions";
        return false;
    }
    int ctx_len = hf.max_position_embeddings > 0 ? hf.max_position_embeddings : 4096;
    ctx_len = max_seq_override > 0 ? max_seq_override : std::min(ctx_len, 4096);
    out.model_architecture = hf.qwen4_moe ? "qwen4exp" : (!hf.model_type.empty() ? hf.model_type : "llama");
    out.num_layers = hf.num_hidden_layers;
    out.vocab_size = hf.vocab_size;
    const bool has_gdn = std::find(hf.layer_types.begin(), hf.layer_types.end(), "linear_attention") != hf.layer_types.end();
    out.arch = has_gdn ? "hybrid" : hf.num_experts > 0 ? "moe" : "dense";
    out.dense.max_seq_len = ctx_len;
    out.dense.hidden_size = hf.hidden_size;
    out.moe.num_experts = hf.num_experts;
    return true;
} catch (const std::exception& e) {
    if (err) *err = e.what();
    return false;
}

}  // namespace fusionrt::model_io
