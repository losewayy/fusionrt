#include "model_loader_internal.h"
#include "fusionrt/weight_codec.h"
#include "fusionrt/hadamard.h"
#include "../core/gdn_shape.h"
#include "fusionrt/gguf.h"
#include "fusionrt/json.h"
#include <algorithm>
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

void validate_gdn_layer(const LoadedLayerRaw& layer, int64_t taps, const GatedDeltaNetConfig& cfg,
                        const std::string& prefix, bool allow_missing_norms) {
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

double yarn_mscale(double factor, double multiplier) {
    return factor > 1.0 ? 1.0 + 0.1 * multiplier * std::log(factor) : 1.0;
}

void apply_gqa_yarn_amplitude(LoadedLayerRaw& layer, double amplitude, int head_dim, int rotary_dims) {
    if (layer.no_rope || amplitude == 1.0) return;
    // Full RoPE scales Q and K uniformly, so fold both factors into QK scores.
    if (rotary_dims != head_dim || (layer.rotary_dims && layer.rotary_dims != head_dim))
        throw std::runtime_error("YaRN attention scaling requires full-head RoPE");
    const double base = layer.attention_scale > 0 ? layer.attention_scale : 1.0 / std::sqrt(head_dim);
    const float scale = static_cast<float>(base * amplitude * amplitude);
    if (!(amplitude > 0.0) || !(scale > 0.0f) || !std::isfinite(scale))
        throw std::runtime_error("Invalid YaRN attention scale");
    layer.attention_scale = scale;
}

// Builds per-pair divisor factors (angle = pos * theta^(-2i/d) / factor[i]) for GQA RoPE scaling.
HostTensor compute_gqa_rope_factors(std::string_view rope_type, double rope_theta, int rot_dim,
                                    double factor, double low_freq_factor, double high_freq_factor,
                                    double original_max_pos, double beta_fast, double beta_slow,
                                    double partial_rotary_factor, double yarn_ext) {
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
            const double extrap = (1.0 - ramp) * yarn_ext;
            const double scale = extrap + (1.0 - extrap) / factor;
            if (!(scale > 0.0) || !std::isfinite(scale))
                throw std::runtime_error("Invalid YaRN frequency scale");
            dst[i] = static_cast<float>(1.0 / scale);
        }
        return out;
    }
    throw std::runtime_error("Unsupported RoPE scaling type: " + std::string(rope_type));
}

float checkpoint_scale(const HostTensor& tensor) {
    if (tensor.desc.numel() != 1 || (tensor.desc.dtype != DType::F32 && tensor.desc.dtype != DType::F16 &&
        tensor.desc.dtype != DType::BF16))
        throw std::runtime_error("Expected a floating-point scalar weight scale: " + tensor.desc.name);
    const float scale = to_f32_host(tensor).data<float>()[0];
    if (!std::isfinite(scale) || scale <= 0) throw std::runtime_error("Invalid weight scale: " + tensor.desc.name);
    return scale;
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
        if (!gf.load_checkpoint(path, err)) return false;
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
