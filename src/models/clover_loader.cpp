#include "clover_loader.h"
#include "model_loader.h"
#include "fusionrt/safetensors.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <limits>
#include <stdexcept>

namespace fusionrt::model_io {
namespace {

constexpr std::array<const char*, 4> gguf_names{
    "ssm_conv1d.weight_right", "ssm_bd_logit_scale.weight", "ssm_bd_history.bias", "ssm_bd_history.weight"};
constexpr std::array<const char*, 4> hf_names{
    "conv_right_weight", "bd_softmax_logit_scale", "bd_softmax_history_bias", "bd_softmax_history_c"};
constexpr int preview_block_size = 32;

size_t inline_preview_count(const GgufFile& gguf) {
    return std::count_if(gguf.tensors().begin(), gguf.tensors().end(), [](const auto& t) {
        return std::any_of(gguf_names.begin(), gguf_names.end(), [&](const char* s) { return t.name.ends_with(s); });
    });
}

bool is_clover_preview(const GgufFile& gguf) {
    return gguf.get_string("general.name") == "Clover-35B-A3B-Preview";
}

std::string utf8_path(const std::filesystem::path& path) {
    auto s = path.u8string();
    return {s.begin(), s.end()};
}

HostTensor checked_f32(HostTensor src, DType expected, const std::vector<int64_t>& shape, const std::string& name) {
    const auto& d = src.desc;
    if (d.dtype != expected || d.ndim != static_cast<int>(shape.size()) ||
        !std::equal(shape.begin(), shape.end(), d.shape.begin()))
        throw std::runtime_error("Invalid Clover preview weight: " + name);
    auto out = to_f32_host(src);
    if (!std::all_of(out.data<float>(), out.data<float>() + out.desc.numel(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("Nonfinite Clover preview weight: " + name);
    return out;
}

HostTensor tile_v_heads(const HostTensor& src, const GatedDeltaNetConfig& cfg, bool convolution) {
    const int nk = cfg.num_k_heads, nv = cfg.num_v_heads, group = nv / nk;
    const int qk = convolution ? 2 * nk * cfg.head_k_dim : 0;
    const int channels_per_head = convolution ? cfg.head_v_dim : 1;
    const int taps = convolution ? cfg.conv_kernel_size - 1 : 1;
    const int width = channels_per_head * taps;
    auto dst = HostTensor::create(convolution ? std::vector<int64_t>{qk + nv * channels_per_head, taps}
                                              : std::vector<int64_t>{nv}, DType::F32);
    const float* from = src.data<float>();
    float* to = dst.data<float>();
    std::copy_n(from, qk * taps, to);
    for (int h = 0; h < nv; ++h) {
        const int tiled = (h % group) * nk + h / group;
        std::copy_n(from + qk * taps + h * width, width, to + qk * taps + tiled * width);
    }
    return dst;
}

}  // namespace

CloverDecay clover_decay_format(const GgufFile& gguf) {
    if (gguf.metadata().contains("clover_moe.ssm_a_format")) {
        const auto format = gguf.get_string("clover_moe.ssm_a_format");
        if (format == "a_log") return CloverDecay::log;
        if (format == "negative_exp") return CloverDecay::negative_exp;
        throw std::runtime_error("Invalid clover_moe.ssm_a_format (expected a_log or negative_exp)");
    }
    // AtomicChat's stripped release kept the old block keys but stores -exp(A_log).
    if (is_clover_preview(gguf) && gguf.tensors().size() == 733 && gguf.file_bytes() == 15512189824ULL &&
        gguf.get_int("clover_moe.expert_shared_count") == 1)
        return CloverDecay::negative_exp;
    if (inline_preview_count(gguf)) return CloverDecay::log;  // Original block-aware converter.
    if (!gguf.metadata().contains("clover_moe.block_size")) return CloverDecay::negative_exp;  // Upstream AR export.
    throw std::runtime_error("Unknown Clover ssm_a layout; set clover_moe.ssm_a_format in the GGUF");
}

void normalize_clover_decay(HostTensor& t, CloverDecay format) {
    for (int64_t i = 0; i < t.desc.numel(); ++i) {
        auto& a = t.data<float>()[i];
        if (!std::isfinite(a) || (format == CloverDecay::negative_exp && !(a < 0.0f)))
            throw std::runtime_error("Invalid Clover ssm_a value for declared layout: " + t.desc.name);
        if (format == CloverDecay::negative_exp) a = std::log(-a);
        if (!std::isfinite(std::exp(a)))
            throw std::runtime_error("Clover ssm_a exponent overflows: " + t.desc.name);
    }
}

void load_clover_preview(const GgufFile& gguf, const std::string& path, LoadedModelRaw& model) {
    const auto embedded = inline_preview_count(gguf);
    SafetensorsFile convolution, scalars;
    if (!embedded) {
        const auto dir = std::filesystem::path(std::u8string(path.begin(), path.end())).parent_path();
        const auto conv_path = dir / "bd_gdn_conv_right_weight.safetensors";
        const auto scalar_path = dir / "bd_gdn_softmax_scalars.safetensors";
        const bool has_conv = std::filesystem::exists(conv_path), has_scalars = std::filesystem::exists(scalar_path);
        if (!has_conv && !has_scalars) return;
        if (!has_conv || !has_scalars)
            throw std::runtime_error("Missing Clover companion: " + utf8_path(has_conv ? scalar_path : conv_path));
        std::string error;
        if (!convolution.load(utf8_path(conv_path), &error) || !scalars.load(utf8_path(scalar_path), &error))
            throw std::runtime_error("Invalid Clover companions: " + error);
    }
    const auto& cfg = model.cfg.gdn;
    const int taps = cfg.conv_kernel_size - 1;
    const int64_t channels = 2LL * cfg.num_k_heads * cfg.head_k_dim + int64_t{cfg.num_v_heads} * cfg.head_v_dim;
    const auto recurrent = std::count_if(model.layers.begin(), model.layers.end(), [](const auto& l) { return l.kind == 1; });
    if (!recurrent || cfg.num_v_heads > 65535 || !cfg.tiled_value_heads ||
        (!embedded && (convolution.tensors().size() != static_cast<size_t>(recurrent) ||
                       scalars.tensors().size() != static_cast<size_t>(3 * recurrent))))
        throw std::runtime_error("Clover preview weights do not cover the recurrent layers");
    const bool known = is_clover_preview(gguf);
    const auto integer = [&](const char* key, int64_t fallback) {
        if (!gguf.metadata().contains(key)) return fallback;
        constexpr auto invalid = std::numeric_limits<int64_t>::min();
        const auto value = gguf.get_int(key, invalid);
        if (value == invalid) throw std::runtime_error(std::string("Invalid Clover integer metadata: ") + key);
        return value;
    };
    const auto real = [&](const char* key, double fallback) {
        if (!gguf.metadata().contains(key)) return fallback;
        const auto value = gguf.get_float(key, std::numeric_limits<double>::quiet_NaN());
        if (!std::isfinite(value)) throw std::runtime_error(std::string("Invalid Clover float metadata: ") + key);
        return value;
    };
    const auto block = integer("clover_moe.block_size", known ? preview_block_size : 0);
    const auto eos = integer("tokenizer.ggml.eos_token_id", -1);
    const auto padding = integer("tokenizer.ggml.padding_token_id", -1);
    const auto mask = integer("tokenizer.ggml.mask_token_id", known ? 151669 : -1);
    bool coreset = known;
    if (const auto it = gguf.metadata().find("clover_moe.moe_block_coreset_enabled"); it != gguf.metadata().end()) {
        const auto* enabled = std::get_if<bool>(&it->second);
        if (!enabled) throw std::runtime_error("Invalid Clover moe_block_coreset_enabled metadata");
        coreset = *enabled;
    }
    const auto top_p = real("clover_moe.moe_block_coreset_top_p", 0.9);
    const auto threshold = real("clover_moe.denoising_threshold", 0.95);
    if (block < 1 || block > BlockDiffusionConfig::max_block_size ||
        block * model.cfg.vocab_size > std::numeric_limits<int>::max() ||
        mask < 0 || mask >= model.cfg.vocab_size || mask == eos || mask == padding ||
        (coreset && (!(top_p > 0 && top_p <= 1) || model.cfg.moe.num_experts > 1024)) ||
        !(threshold >= 0 && threshold <= 1))
        throw std::runtime_error("Invalid Clover block diffusion metadata");

    size_t inline_count = 0;
    for (size_t i = 0; i < model.layers.size(); ++i) {
        auto& layer = model.layers[i];
        if (layer.kind != 1) continue;
        auto& w = layer.preview;
        const std::array<HostTensor*, 4> weights{&w.right_conv, &w.logit_scale, &w.history_bias, &w.history_length};
        for (size_t j = 0; j < weights.size(); ++j) {
            const auto number = std::to_string(i);
            if (embedded) {
                const std::string name = "blk." + number + "." + gguf_names[j];
                if (!gguf.find_tensor(name)) throw std::runtime_error("Missing Clover preview weight: " + name);
                *weights[j] = checked_f32(gguf.view_tensor(name), DType::F32, j == 0 ?
                    std::vector<int64_t>{channels, taps} : std::vector<int64_t>{cfg.num_v_heads}, name);
                ++inline_count;
            } else {
                const std::string name = "model.layers." + number + ".linear_attn." + hf_names[j];
                const auto& sf = j == 0 ? convolution : scalars;
                if (!sf.find_tensor(name)) throw std::runtime_error("Missing Clover companion weight: " + name);
                auto src = checked_f32(sf.read_tensor(name), DType::BF16, j == 0 ?
                    std::vector<int64_t>{channels, 1, taps} : std::vector<int64_t>{cfg.num_v_heads}, name);
                *weights[j] = tile_v_heads(src, cfg, j == 0);
            }
        }
    }
    if (embedded != inline_count)
        throw std::runtime_error("Unexpected Clover preview tensors outside recurrent layers");
    auto& bd = model.cfg.block_diffusion;
    bd.block_size = static_cast<int>(block);
    bd.mask_token = static_cast<int32_t>(mask);
    // The released generation config treats the padding token (<|endoftext|>) as a second EOS.
    if (known) {
        if (padding >= 0 && padding < model.cfg.vocab_size) bd.alternate_eos = static_cast<int32_t>(padding);
        if (model.cfg.vocab_size > 248069) bd.think_end_token = 248069;
        bd.presence_penalty = 0.9f;
        bd.repetition_penalty = 1.05f;
    }
    bd.confidence_threshold = static_cast<float>(threshold);
    bd.coreset_top_p = coreset ? static_cast<float>(top_p) : 0.0f;
}

}  // namespace fusionrt::model_io
