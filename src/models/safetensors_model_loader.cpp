#include "model_loader_internal.h"
#include "mapped_expert_batch.h"
#include "../core/cpu_moe.h"
#include <exception>
#include "expert_store.h"
#include "fusionrt/weight_codec.h"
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

namespace {

HostTensor unit_offset_norm_host(HostTensor t) {
    t = to_f32_host(std::move(t));
    float* ptr = t.data<float>();
    for (int64_t k = 0; k < t.desc.numel(); ++k) ptr[k] += 1.0f;
    return t;
}

std::string normalize_hf_model_arch(std::string_view model_type, std::string_view architecture) {
    if (model_type == "qwen4_moe" || architecture == "Qwen4MoeForConditionalGeneration") return "qwen4exp";
    if (model_type == "muse_glimmer_text") return "muse_glimmer";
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
                            CpuWorkers* workers, ExpertMapping mapping) {
    const auto* first = checkpoint.find_tensor(prefix + "0.gate_proj.weight");
    const bool channel = mapping == ExpertMapping::All && first && first->dtype == DType::F8_E4M3 &&
        hidden % dtype_block_size(DType::F8_E4M3_SCALED) == 0 &&
        intermediate % dtype_block_size(DType::F8_E4M3_SCALED) == 0;
    const auto packed_entry = [&](const std::string& name) {
        const auto* entry = checkpoint.find_tensor(name);
        if (channel) {
            const auto* s = checkpoint.find_tensor(name + "_scale");
            if (entry && entry->dtype == DType::F8_E4M3 && s && s->dtype == DType::F32 &&
                !checkpoint.find_tensor(name + "_scale_inv") && s->shape.size() == 2 && s->shape[1] == 1)
                return entry;
            return static_cast<const SafetensorsEntry*>(nullptr);
        }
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
        if (channel) continue;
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
            if (channel) {
                planes[p][e] = map_channel_fp8(checkpoint, name, p == 2 ? hidden : intermediate,
                                             p == 2 ? intermediate : hidden);
                continue;
            }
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

bool parse_safetensors_model_raw(const std::string& path, int max_seq_override, LoadedModelRaw& out,
                                std::string* err, ExpertMapping mapping, CpuWorkers* workers) try {
    const bool map_experts = mapping != ExpertMapping::None;
    SafetensorsCheckpoint sf;
    if (!sf.load(path, err)) return false;

    const std::filesystem::path p(std::u8string(path.begin(), path.end()));
    const auto cfg_path = (std::filesystem::is_directory(p) ? p : p.parent_path()) / "config.json";
    if (!std::filesystem::exists(cfg_path)) {
        if (err) *err = "Safetensors directory missing required config.json next to " + path;
        return false;
    }

    out.checkpoint_paths = sf.paths();
    const auto add_path = [&](const std::filesystem::path& file) {
        const auto name = file.u8string();
        out.checkpoint_paths.emplace_back(name.begin(), name.end());
    };
    add_path(cfg_path);
    for (const auto& tokenizer : {cfg_path.parent_path() / "tokenizer.json",
                                  cfg_path.parent_path() / "tokenizer-compat" / "tokenizer.json"}) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(tokenizer, ec)) {
            add_path(tokenizer);
            break;
        }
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
    const bool glimmer = norm_arch == "muse_glimmer";
    const bool llama4 = norm_arch == "llama4";
    const bool smollm3 = norm_arch == "smollm3";
    const int attn_chunk_size = get_int("attention_chunk_size", llama4 ? 8192 : 0);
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

    // Llama4TextConfig and SmolLM3Config use 0 for NoPE and 1 for RoPE.
    // Both default to NoPE on every fourth layer, with different attention masks.
    const auto* rope_mask = lookup_value("no_rope_layers");
    if (rope_mask && !rope_mask->is_array())
        throw std::runtime_error("Invalid Safetensors no_rope_layers");
    if (llama4 && rope_mask && rope_mask->as_array().empty()) rope_mask = nullptr;
    const int rope_interval = rope_mask ? 0 : get_int("no_rope_layer_interval", llama4 || smollm3 ? 4 : 0);
    if (llama4 || smollm3) {
        if (const auto* types = lookup_value("layer_types"); types &&
            (!types->is_array() || types->as_array().size() != static_cast<size_t>(num_layers) ||
             layer_types.size() != types->as_array().size()))
            throw std::runtime_error("Expected one layer_types string per layer");
        if (rope_mask && rope_mask->as_array().size() != static_cast<size_t>(num_layers))
            throw std::runtime_error("Expected one no_rope_layers entry per layer");
        if (!rope_mask && !rope_interval)
            throw std::runtime_error("Invalid Safetensors no_rope_layer_interval");
    }
    // MuseGlimmerTextModel uses one rotary table. A zero entry disables it for that layer.
    const auto* layer_theta = glimmer ? lookup_value("layer_rope_theta") : nullptr;
    if (layer_theta && (!layer_theta->is_array() || layer_theta->as_array().size() != static_cast<size_t>(num_layers)))
        throw std::runtime_error("Expected one layer_rope_theta entry per layer");
    const auto glimmer_full = [&](int layer) { return (num_layers - 1 - layer) % 4 == 0; };
    const auto no_rope_at = [&](int layer) {
        if (layer_theta) {
            const auto& theta = layer_theta->as_array()[layer];
            if (!theta.is_number() || !std::isfinite(theta.as_double()) || theta.as_double() < 0)
                throw std::runtime_error("Invalid layer_rope_theta entry");
            return theta.as_double() == 0;
        }
        if (glimmer) return glimmer_full(layer);
        if (!rope_mask) return rope_interval > 0 && (layer + 1) % rope_interval == 0;
        if (static_cast<size_t>(layer) >= rope_mask->as_array().size()) return false;
        const auto& entry = rope_mask->as_array()[static_cast<size_t>(layer)];
        if (entry.is_bool()) return !std::get<bool>(entry.val);
        if (!entry.is_int()) throw std::runtime_error("Invalid Safetensors no_rope_layers entry");
        return entry.as_int() == 0;
    };

    // Transformers expands compact Qwen configs before constructing attention.
    // Use the same schedule for KV shape inference and execution. Qwen3-MoE
    // has no layer boundary. Defaults follow Qwen2Config, Qwen3Config and Qwen2MoeConfig.
    const bool qwen_schedule = norm_arch == "qwen2" || norm_arch == "qwen3" || norm_arch == "qwen2moe";
    // Transformers Gemma3TextConfig, Olmo3Config and GptOssConfig place
    // full attention at each one-based period boundary unless layers are explicit.
    const bool gemma3_text = model_type == "gemma3" || model_type == "gemma3_text";
    int full_period = 0;
    if (layer_types.empty()) {
        if (gemma3_text) {
            full_period = get_int("sliding_window_pattern", 6);
            if (!full_period) throw std::runtime_error("Invalid Safetensors sliding_window_pattern");
        } else if (norm_arch == "olmo3") full_period = 4;
        else if (norm_arch == "gpt_oss") full_period = 2;
    }
    int global_sliding_window = 0;
    if (!qwen4_moe) {
        const auto* sw_val = lookup_value("sliding_window");
        if (!sw_val) sw_val = lookup_value("sliding_window_size");
        const bool enabled = get_bool("use_sliding_window", !smollm3 && (!qwen_schedule || !layer_types.empty()));
        if (sw_val && !sw_val->is_null()) {
            if (!sw_val->is_int() || sw_val->as_int() < 0 || sw_val->as_int() > INT_MAX)
                throw std::runtime_error("Invalid Safetensors sliding_window");
            if (enabled) global_sliding_window = static_cast<int>(sw_val->as_int());
        } else if (enabled && !cobj.contains("sliding_window") &&
                   !(text_config && text_config->contains("sliding_window"))) {
            // Preserve an explicit null. Missing values use the upstream window sizes.
            if (glimmer) global_sliding_window = 2048;
            else if (norm_arch == "gpt_oss") global_sliding_window = 128;
            else if (qwen_schedule || gemma3_text || norm_arch == "olmo3") global_sliding_window = 4096;
        }
    }
    const bool infer_schedule = qwen_schedule && global_sliding_window > 0 && layer_types.empty();
    const int window_boundary = infer_schedule ? get_int("max_window_layers", 28) : 0;
    const auto uses_window = [&](int layer) {
        if (layer < static_cast<int>(layer_types.size()))
            return layer_types[static_cast<size_t>(layer)] == "sliding_attention";
        if (glimmer) return global_sliding_window > 0 && !glimmer_full(layer);
        if (smollm3) return global_sliding_window > 0 && no_rope_at(layer);
        if (full_period) return global_sliding_window > 0 && (layer + 1) % full_period != 0;
        if (!infer_schedule) return global_sliding_window > 0;
        if (norm_arch == "qwen2moe") return layer < window_boundary && layer % 2 == 0;
        return layer >= window_boundary;
    };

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
                const auto* first_gate = find_weight_entry(ep + "0.gate_proj.weight");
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

                expert_batch.load(map_experts && (packed_gate || first_gate->dtype == DType::F8_E4M3) &&
                                      layer_idx >= 0,
                    [&, ep, experts, expert_width, dst = &L](CpuWorkers* team) {
                        return map_experts && map_safetensors_experts(sf, ep, experts, H, expert_width, *dst, team, mapping);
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
                    const auto global = ple_prefix + "ngram_embedding.weight_scale_2";
                    uint64_t row_cursor = 0;
                    for (int sh = 0;; ++sh) {
                        const auto name = ple_prefix + "ngram_embedding.shard_" + std::to_string(sh) + ".weight";
                        const auto loc = sf.find_location(name);
                        if (!loc) break;
                        const auto& entry = *loc->entry;
                        const bool packed = entry.dtype == DType::U8 || entry.dtype == DType::I8;
                        const int factor = packed ? 2 : 1;
                        if (entry.shape.size() != 2 || entry.shape[0] <= 0 || entry.shape[1] <= 0 ||
                            entry.shape[1] > INT_MAX / factor)
                            throw std::runtime_error("Invalid PLE table shard: " + name);
                        const int width = static_cast<int>(entry.shape[1]) * factor;
                        const auto dtype = packed ? DType::NVFP4 : entry.dtype;
                        if (sh == 0) {
                            q4.ple_head_dim = width;
                            q4.ple_table_dtype = dtype;
                            if (q4.ple_heads_per_ngram <= 0 && !q4.ple_head_offsets.empty() && q4.ple_ngram_size > 1) {
                                q4.ple_heads_per_ngram = static_cast<int>(q4.ple_head_offsets.size()) /
                                                         (q4.ple_ngram_size - 1);
                            }
                        }
                        const uint64_t shard_rows = static_cast<uint64_t>(loc->entry->shape[0]);
                        q4.ple_table_shards.push_back({loc->path, loc->file_offset, row_cursor, shard_rows});
                        if (width != q4.ple_head_dim || dtype != q4.ple_table_dtype)
                            throw std::runtime_error("Inconsistent PLE table shard: " + name);
                        if (packed) {
                            auto triplet = safetensors_nvfp4_triplet(sf, name, name, entry.shape[0], width);
                            if (!triplet.global_scale.empty() || !sf.find_tensor(global))
                                throw std::runtime_error("Expected shared NVFP4 PLE global scale: " + global);
                            triplet.global_scale = global;
                            auto ple_matrix = map_nvfp4_triplet(sf, triplet, Nvfp4ScaleStorage::PerProjection);
                            q4.ple_scale = ple_matrix.global;
                            out.qwen4.ple_packed_views.push_back(
                                std::make_shared<const MappedQuantizedMatrix>(std::move(ple_matrix)));
                        } else if (map_experts) {
                            out.qwen4.ple_table_views.push_back(sf.view_tensor(name));
                        }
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
    const bool qwen_gdn = norm_arch == "qwen35" || norm_arch == "qwen35moe" || norm_arch == "qwen3_next";
    const bool unit_offset_norms = norm_arch == "gemma" || norm_arch == "gemma2" || norm_arch == "gemma3" || qwen_gdn;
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
    const auto positive = [&](const char* key, float fallback) {
        const float value = get_flt(key, fallback);
        if (!(value > 0 && std::isfinite(value))) throw std::runtime_error(std::string("Invalid ") + key);
        return value;
    };
    // MuseGlimmerTextConfig defaults. Only the decoder block norms are centered.
    const float qk_scale = glimmer ? positive("qk_scale_factor", 3.87f) : 1.f;
    if (glimmer) {
        out.embedding_norm_w = make_ones_f32({H});
        out.cfg.dense.post_norm_eps = positive("post_norm_eps", 1e-8f);
        out.cfg.logit_multiplier = positive("output_multiplier", 0.19611613513818404f);
        out.cfg.final_logit_softcapping = positive("final_logit_softcapping", 20.f);
    }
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
    // Transformers Glm4Config and Glm4MoeConfig share half-head RoPE but use different RMSNorm epsilons.
    const bool glm4 = norm_arch == "glm4";
    const bool glm4_moe = norm_arch == "glm4_moe";
    const float default_eps = glm4 ? 1.5625e-7f : (glm4_moe || glimmer) ? 1e-5f : 1e-6f;
    out.cfg.dense.rms_norm_eps = get_flt("rms_norm_eps", get_flt("layernorm_epsilon", default_eps));
    out.cfg.dense.rope_theta = rope_number("rope_theta", get_flt("rope_theta", 10000.0f));
    float default_prf = norm_arch == "mimo_v2_flash" ? (1.0f / 3.0f) : 1.0f;
    // HF Qwen3.5 (dense and MoE) and Qwen3-Next default to quarter-head RoPE.
    if (qwen_gdn) default_prf = 0.25f;
    if (glm4 || glm4_moe) default_prf = 0.5f;
    if (const int rdim = get_int("rotary_dim", 0); rdim > 0 && rdim <= hd)
        default_prf = static_cast<float>(rdim) / static_cast<float>(hd);
    out.cfg.dense.partial_rotary_factor = rope_number("partial_rotary_factor", get_flt("partial_rotary_factor", default_prf));
    const int rot_dim_st = out.cfg.dense.rotary_dims();
    const bool default_interleave =
        glm4 || norm_arch == "deepseek2" || norm_arch == "glm4_moe_lite" ||
        norm_arch == "deepseek_v32" || norm_arch == "glm_moe_dsa" ||
        norm_arch == "ernie4_5_moe" || norm_arch == "llama4" ||
        model_type == "llama_interleaved";
    out.cfg.dense.rope_neox = !get_bool("rope_interleave", default_interleave);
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
            if (!uses_window(li)) continue;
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
    const bool llama4_qk_norm = get_bool("use_qk_norm", llama4);
    const bool llama4_irope = get_bool("attn_temperature_tuning", llama4);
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

    double yarn_amplitude = 1.0;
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
            const double original = obj_number(rope_cfg_src, "original_max_position_embeddings",
                                               static_cast<float>(raw_max_pos));
            const double factor = obj_number(rope_cfg_src, "factor",
                rtype == "yarn" && original > 0 ? static_cast<float>(raw_max_pos / original) : 1.0f);
            out.rope_factors = compute_gqa_rope_factors(
                rtype, out.cfg.dense.rope_theta, rot_dim_st,
                factor,
                obj_number(rope_cfg_src, "low_freq_factor", 1.0f),
                obj_number(rope_cfg_src, "high_freq_factor", 4.0f),
                original,
                obj_number(rope_cfg_src, "beta_fast", 32.0f),
                obj_number(rope_cfg_src, "beta_slow", 1.0f),
                out.cfg.dense.partial_rotary_factor);
            if (rtype == "yarn") {
                const auto it = rope_cfg_src->find("attention_factor");
                if (it != rope_cfg_src->end() && !it->second.is_null()) {
                    yarn_amplitude = obj_number(rope_cfg_src, "attention_factor", 1.0f);
                } else if (factor > 1.0) {
                    // Transformers _compute_yarn_parameters scales both sin and cos.
                    const double m = obj_number(rope_cfg_src, "mscale", 0.0f);
                    const double all = obj_number(rope_cfg_src, "mscale_all_dim", 0.0f);
                    yarn_amplitude = m && all ? yarn_mscale(factor, m) / yarn_mscale(factor, all)
                                              : yarn_mscale(factor);
                }
                if (!(yarn_amplitude > 0.0) || !std::isfinite(yarn_amplitude))
                    throw std::runtime_error("Invalid Safetensors YaRN attention factor");
            }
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
                                    norm_arch == "qwen3_next" || glm4_moe ||
                                    norm_arch == "glm4_moe_lite" || norm_arch == "minimax_m2" ||
                                    norm_arch == "ernie4_5_moe" || norm_arch == "gpt_oss" ||
                                    norm_arch == "mimo_v2_flash" || norm_arch == "deepseek_v32" ||
                                    norm_arch == "glm_moe_dsa" || norm_arch == "kimi_linear");
    out.cfg.moe.norm_topk_prob = get_bool("norm_topk_prob", get_bool("moe_renormalize", default_norm_topk));
    if (const auto* sf_val = lookup_value("scoring_func"); sf_val && sf_val->is_string()) {
        out.cfg.moe.sigmoid_router = sf_val->as_string() == "sigmoid";
    } else if (glm4_moe || norm_arch == "glm4_moe_lite" || norm_arch == "minimax_m2" ||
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
        const bool layer_is_swa = uses_window(i);
        L.sliding_window = layer_is_swa ? global_sliding_window : 0;
        if (layer_is_swa && swa_rope_theta != out.cfg.dense.rope_theta) L.rope_theta = swa_rope_theta;
        L.no_rope = no_rope_at(i);
        const bool chunked = llama4 && static_cast<size_t>(i) < layer_types.size()
            ? layer_types[static_cast<size_t>(i)] == "chunked_attention" : !L.no_rope;
        if (chunked && attn_chunk_size > 0 && L.sliding_window == 0)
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

        if (!L.no_rope && yarn_amplitude != 1.0 && layer_is_swa && swa_rope_parameters)
            throw std::runtime_error("YaRN attention scaling requires uniform RoPE parameters");
        apply_gqa_yarn_amplitude(L, yarn_amplitude, layer_hd, rot_dim_st);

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
            L.attn_norm = load_st_norm(pfx + "input_layernorm.weight", recurrent ? 0 : H, unit_offset_norms || glimmer);
            if (sf.find_tensor(pfx + "pre_feedforward_layernorm.weight")) {
                // Gemma 2/3/4 4-norm block
                L.attn_post_norm = load_st_norm(pfx + "post_attention_layernorm.weight", H, unit_offset_norms || glimmer);
                L.mlp_norm = load_st_norm(pfx + "pre_feedforward_layernorm.weight", H, unit_offset_norms || glimmer);
                if (sf.find_tensor(pfx + "post_feedforward_layernorm.weight"))
                    L.ffn_post_norm = load_st_norm(pfx + "post_feedforward_layernorm.weight", H, unit_offset_norms || glimmer);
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
                if (glimmer) {
                    if (L.gated_q_attn || q_dim > INT_MAX / 2)
                        throw std::runtime_error("Invalid split attention gate dimensions: " + pfx);
                    // Reuse the per-head [query, gate] layout without unpacking quantized rows.
                    auto gate = req(pfx + "self_attn.gate_proj.weight", {q_dim, H});
                    std::vector<HostTensor> heads;
                    for (int h = 0; h < layer_nq; ++h) {
                        heads.push_back(L.q_proj.slice_dim0(h * layer_hd, layer_hd));
                        heads.push_back(gate.slice_dim0(h * layer_hd, layer_hd));
                    }
                    L.q_proj = combine(std::move(heads));
                    out.cfg.dense.gated_q_attn = L.gated_q_attn = true;
                }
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
            } else if (glimmer || (llama4_qk_norm && !L.no_rope)) {
                L.q_norm = make_ones_f32({layer_hd});
                if (glimmer) std::fill_n(L.q_norm.data<float>(), layer_hd, qk_scale);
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
            } else if (mixtral_names || !map_experts || !map_safetensors_experts(sf, moe_pfx + "experts.", E, H, inter_e, L, workers, mapping)) {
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

}  // namespace fusionrt::model_io
