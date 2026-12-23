#include "agent_reasoning.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace fusionrt::agent {
namespace {

bool contains_ci(std::string_view haystack, std::string_view needle) {
    if (needle.empty() || haystack.size() < needle.size()) return false;
    auto eq = [](unsigned char a, unsigned char b) {
        return std::tolower(a) == std::tolower(b);
    };
    return std::search(haystack.begin(), haystack.end(), needle.begin(), needle.end(), eq) != haystack.end();
}

bool model_name_contains_ci(const ModelSamplingDefaults& model, std::string_view needle) {
    return contains_ci(model.name, needle) || contains_ci(model.basename, needle) || contains_ci(model.finetune, needle);
}

bool is_synthetic_arch(std::string_view arch) {
    return arch.empty() || arch == "dense" || arch == "hybrid" || arch == "moe";
}

struct Profile {
    ReasoningTemplate kind = ReasoningTemplate::generic;
    const char* name = "generic";
    const char* default_effort = "none";
    int32_t close_id = -1;
    std::string_view low_instruction{}, xhigh_instruction{};
    bool can_disable_thinking = true;
};

// Qwen3.8 derivatives share the Qwen3.5 tokenizer. Use the model's literal
// instructions, which may differ between fine-tunes. Never evaluate Jinja.
std::string_view instruction(std::string_view tmpl, std::string_view prefix) {
    const auto pos = tmpl.find(prefix);
    if (pos == tmpl.npos || !pos || (tmpl[pos - 1] != '\'' && tmpl[pos - 1] != '"')) return {};
    const char quote = tmpl[pos - 1];
    size_t i = pos;
    while (i < tmpl.size()) {
        if (tmpl[i] == '\\' && i + 1 < tmpl.size()) { i += 2; continue; }
        if (tmpl[i] == quote) return tmpl.substr(pos, i - pos);
        ++i;
    }
    return {};
}

Profile profile(const BpeTokenizer& tokenizer) {
    const auto format = tokenizer.chat_format();
    const auto kind = tokenizer.chat_template_kind();
    const auto tmpl = tokenizer.chat_template();
    const auto has = [&](std::string_view value) { return tmpl.find(value) != tmpl.npos; };
    // Leave the numeric strength mapping in the embedded Jinja template.
    if (format == ChatFormat::jinja && tokenizer.recipient_template() && has("reasoning_effort_map") &&
        has("reasoning_effort | default('xhigh'") && has("'low'") && has("'medium'") && has("'high'")) {
        return {ReasoningTemplate::recipient, "recipient", "xhigh", -1, {}, {}, false};
    }
    if (format == ChatFormat::turn && kind == ChatTemplateKind::gemma4 &&
        tokenizer.token_id("<|think|>") >= 0 && tokenizer.token_id("<|channel>") >= 0 &&
        tokenizer.token_id("<channel|>") >= 0) {
        return {ReasoningTemplate::gemma4, "gemma4", "off", tokenizer.token_id("<channel|>")};
    }
    if (format == ChatFormat::deepseek) {
        const auto ds_close = tokenizer.token_id("</think>");
        if (tokenizer.token_id("<think>") >= 0 && ds_close >= 0 &&
            (tmpl.empty() || has("<think>") || has("thinking"))) {
            return {ReasoningTemplate::deepseek, "deepseek", "on", ds_close, {}, {}, false};
        }
        return {};
    }
    if (format == ChatFormat::mistral) {
        const auto m_close = tokenizer.token_id("[/THINK]");
        if (tokenizer.token_id("[THINK]") >= 0 && m_close >= 0) {
            return {ReasoningTemplate::mistral, "mistral", "on", m_close, {}, {}, true};
        }
        return {};
    }
    if (format == ChatFormat::glm) {
        const auto g_close = tokenizer.token_id("</think>");
        if (tokenizer.token_id("<think>") >= 0 && g_close >= 0 && (tmpl.empty() || has("<think>"))) {
            return {ReasoningTemplate::glm, "glm", "on", g_close, {}, {}, true};
        }
        return {};
    }
    if (format == ChatFormat::harmony) {
        const auto h_close = tokenizer.token_id("<|end|>");
        if (tokenizer.token_id("<|channel|>") >= 0 && h_close >= 0) {
            return {ReasoningTemplate::harmony, "harmony", "medium", h_close, {}, {}, false};
        }
        return {};
    }
    const bool embedded_qwen4 = format == ChatFormat::jinja && kind == ChatTemplateKind::qwen4 &&
        tokenizer.chat_template_source() != ChatTemplateSource::cli_file && has("Reasoning effort is set to ") &&
        has("reasoning_effort") && has("enable_thinking");
    if (format != ChatFormat::chatml && !embedded_qwen4) return {};
    const auto close_id = tokenizer.token_id("</think>");
    if (kind == ChatTemplateKind::qwen4 && tokenizer.token_id("<think>") >= 0 && close_id >= 0)
        return {ReasoningTemplate::qwen4, "qwen4", "high", close_id};

    if (has("reasoning_effort") && has("medium") && has("enable_thinking")) {
        const auto low = instruction(tmpl, "Reasoning effort is set to low.");
        const auto xhigh = instruction(tmpl, "Reasoning effort is set to xhigh.");
        if (!low.empty() && !xhigh.empty())
            return {ReasoningTemplate::qwen38, "qwen38", "xhigh", close_id, low, xhigh};
    }
    // The Qwen3.5 2B template opts in; Clover and other versions opt out.
    // Look at the generation branch only: the history often contains both tags.
    const auto generation = tmpl.rfind("add_generation_prompt");
    const auto tail = generation == tmpl.npos ? tmpl : tmpl.substr(generation);
    const auto emits = [&](std::string_view value) { return tail.find(value) != tail.npos; };
    const bool opens = emits("'<think>\\n'") || emits("\"<think>\\n\"") ||
                       emits("'<think>\n'") || emits("\"<think>\n\"");
    if (kind == ChatTemplateKind::qwen35 && (opens || emits("enable_thinking is true"))) {
        const bool opt_in = emits("enable_thinking is true") && !emits("enable_thinking is undefined") &&
                            emits("</think>");
        return {ReasoningTemplate::qwen35, "qwen35", opt_in ? "off" : "on", close_id};
    }
    // Qwen3 emits its own opening tag. A vocabulary alone (e.g. Qwen3-VL
    // Instruct) is insufficient evidence that the template has this switch.
    if (emits("enable_thinking") && emits("<think>") && emits("</think>"))
        return {ReasoningTemplate::qwen3, "qwen3", "on", close_id};
    return {};
}

std::string_view enabled_effort(const Profile& model, std::string_view requested) {
    if (model.kind == ReasoningTemplate::recipient) {
        if (requested == "minimal") return "low";
        if (requested == "low" || requested == "medium" || requested == "high") return requested;
        return model.default_effort;
    }
    if (model.kind == ReasoningTemplate::harmony) {
        if (requested == "low" || requested == "minimal") return "low";
        if (requested == "high" || requested == "xhigh" || requested == "max") return "high";
        return "medium";
    }
    if (model.kind != ReasoningTemplate::qwen4 && model.kind != ReasoningTemplate::qwen38) return "on";
    if (requested == "low" || requested == "minimal") return "low";
    if (requested == "xhigh" || requested == "max") return "xhigh";
    if (requested == "medium" && model.kind == ReasoningTemplate::qwen38) return "medium";
    return model.default_effort;
}

}  // namespace

JsonObject SamplingResolution::to_json(const SamplingParams& s) const {
    auto clean = [](float v) -> double {
        const double d = static_cast<double>(v);
        const double r = std::round(d * 10000.0) / 10000.0;
        return std::abs(d - r) <= 1e-5 ? r : d;
    };
    return {{"temperature", clean(s.temperature)},
            {"top_p", clean(s.top_p)},
            {"top_k", s.top_k},
            {"min_p", clean(s.min_p)},
            {"presence_penalty", clean(s.presence_penalty)},
            {"repeat_penalty", clean(s.repeat_penalty)},
            {"source", source}};
}

SamplingResolution apply_sampling_defaults(SamplingParams& s, const JsonObject& body, const AgentPrompt& prompt,
                                           const ModelSamplingDefaults& model,
                                           const ServeBehaviorDefaults* server_overrides) {
    // Precedence: client request > server CLI override > mode-aware model native config / family preset > safe fallback.
    // A single generation_config.json or GGUF general.sampling.* describes one default mode. When the request
    // stays in the default mode, native metadata takes priority per field and family presets fill gaps.
    // When the request flips thinking or vision mode, mode-specific family presets adapt accordingly.
    const bool vision = !prompt.images.empty();
    const bool thinking = prompt.thinking_enabled;
    const std::string_view arch = model.architecture;

    ModelSamplingDefaults preset_d;
    bool has_preset = false;
    bool mode_switched = false;
    const auto set_preset = [&](float temperature, float top_p, int top_k, float min_p, float presence, float repeat) {
        preset_d.temperature = temperature;
        preset_d.top_p = top_p;
        preset_d.top_k = top_k;
        preset_d.min_p = min_p;
        preset_d.presence_penalty = presence;
        preset_d.repeat_penalty = repeat;
        has_preset = true;
    };

    if (prompt.reasoning_template == ReasoningTemplate::qwen4 || arch == "qwen4exp") {
        if (thinking) set_preset(1.0f, 0.95f, 20, 0.0f, 0.0f, 1.0f);
        else {
            set_preset(0.7f, 0.8f, 20, 0.0f, 1.5f, 1.0f);
            mode_switched = true;
        }
    } else if (prompt.reasoning_template == ReasoningTemplate::qwen38) {
        if (thinking) set_preset(1.0f, 0.95f, 20, 0.0f, 0.0f, 1.0f);
        else {
            set_preset(0.7f, 0.8f, 20, 0.0f, 1.5f, 1.0f);
            mode_switched = true;
        }
    } else if (arch == "clover_moe") {
        set_preset(1.0f, 1.0f, 0, 0.0f, 0.9f, 1.05f);
    } else if (arch == "qwen35" || arch == "qwen35moe" || prompt.reasoning_template == ReasoningTemplate::qwen35) {
        if (thinking) {
            set_preset(vision ? 0.6f : 1.0f, 0.95f, 20, 0.0f, vision ? 0.0f : 1.5f, 1.0f);
            mode_switched = prompt.thinking_opt_in || vision;
        } else if (vision) {
            set_preset(0.7f, 0.8f, 20, 0.0f, 1.5f, 1.0f);
            mode_switched = true;
        } else if (prompt.thinking_opt_in) {
            set_preset(1.0f, 1.0f, 20, 0.0f, 2.0f, 1.0f);
        } else {
            set_preset(0.7f, 0.8f, 20, 0.0f, 1.5f, 1.0f);
            mode_switched = true;
        }
    } else if (arch == "qwen3" || arch == "qwen3moe" || arch == "qwen3_next" || prompt.reasoning_template == ReasoningTemplate::qwen3) {
        if (thinking) {
            set_preset(0.6f, 0.95f, 20, 0.0f, 0.0f, 1.0f);
        } else {
            set_preset(0.7f, 0.8f, 20, 0.0f, 0.0f, 1.0f);
            mode_switched = prompt.reasoning_template == ReasoningTemplate::qwen3;
        }
    } else if (arch == "qwen3vl" || arch == "qwen3vlmoe") {
        if (model_name_contains_ci(model, "thinking") && thinking) {
            set_preset(0.6f, 0.95f, 20, 0.0f, 0.0f, 1.0f);
        } else {
            if (vision) set_preset(0.7f, 0.8f, 20, 0.0f, 1.5f, 1.0f);
            else set_preset(1.0f, 1.0f, 40, 0.0f, 2.0f, 1.0f);
            mode_switched = vision;
        }
    } else if (arch == "qwen2" || arch == "qwen2moe" || arch == "qwen2vl") {
        set_preset(0.7f, 0.8f, 20, 0.0f, 0.0f, 1.05f);
    } else if (prompt.reasoning_template == ReasoningTemplate::gemma4 ||
               arch == "gemma4" || arch == "gemma3" || arch == "gemma2" || arch == "gemma") {
        set_preset(1.0f, 0.95f, 64, 0.0f, 0.0f, 1.0f);
    } else if (arch == "deepseek_v4" || arch == "deepseek_v32" || arch == "kimi_linear") {
        set_preset(1.0f, 0.95f, 0, 0.0f, 0.0f, 1.0f);
    } else if (arch == "deepseek2") {
        set_preset(thinking ? 0.6f : 0.7f, 0.95f, 0, 0.0f, 0.0f, 1.0f);
        mode_switched = !thinking && prompt.reasoning_template == ReasoningTemplate::deepseek;
    } else if (arch == "gpt_oss" || prompt.reasoning_template == ReasoningTemplate::harmony) {
        set_preset(1.0f, 1.0f, 0, 0.0f, 0.0f, 1.0f);
    } else if (arch == "minimax_m2") {
        set_preset(1.0f, 0.95f, 40, 0.0f, 0.0f, 1.0f);
    } else if (arch == "mimo_v2_flash") {
        set_preset(0.8f, 0.95f, 0, 0.0f, 0.0f, 1.0f);
    } else if (arch == "seed_oss") {
        set_preset(1.1f, 0.95f, 0, 0.0f, 0.0f, 1.0f);
    } else if (arch == "ernie4_5_moe") {
        set_preset(0.8f, 0.8f, 0, 0.0f, 0.0f, 1.0f);
    } else if (arch == "smollm3" || arch == "olmo2" || arch == "olmo3") {
        set_preset(0.6f, 0.95f, 0, 0.0f, 0.0f, 1.0f);
    } else if (arch == "llama" || arch == "llama4") {
        set_preset(0.6f, 0.9f, 0, 0.0f, 0.0f, 1.0f);
    } else if (arch == "mistral" || arch == "phi3") {
        set_preset(0.7f, 0.95f, 0, 0.0f, 0.0f, 1.0f);
    } else if (arch == "glm4" || arch == "glm4_moe" || arch == "glm4_moe_lite" || arch == "glm_moe_dsa") {
        set_preset(thinking ? 1.0f : 0.7f, 0.95f, 0, 0.0f, 0.0f, 1.0f);
        mode_switched = !thinking && prompt.reasoning_template == ReasoningTemplate::glm;
    }

    ModelSamplingDefaults resolved;
    std::string source = "engine_default";
    const bool explicit_no_sample = model.do_sample.has_value() && !*model.do_sample && !mode_switched;
    if (explicit_no_sample) {
        resolved = model;
        resolved.temperature = 0.0f;
        source = "model_metadata";
    } else if (mode_switched && has_preset) {
        resolved = preset_d;
        resolved.repeat_last_n = model.repeat_last_n;
        source = "family_preset";
    } else if (has_preset || model.has_any_sampling()) {
        resolved = preset_d;
        if (model.temperature) resolved.temperature = model.temperature;
        if (model.top_p) resolved.top_p = model.top_p;
        if (model.top_k) resolved.top_k = model.top_k;
        if (model.min_p) resolved.min_p = model.min_p;
        if (model.presence_penalty) resolved.presence_penalty = model.presence_penalty;
        if (model.repeat_penalty) resolved.repeat_penalty = model.repeat_penalty;
        if (model.repeat_last_n) resolved.repeat_last_n = model.repeat_last_n;
        if (!has_preset && !is_synthetic_arch(arch)) {
            if (!resolved.top_p) resolved.top_p = 0.95f;
            if (!resolved.top_k) resolved.top_k = 40;
            if (!resolved.min_p) resolved.min_p = thinking ? 0.0f : 0.05f;
            if (!resolved.presence_penalty) resolved.presence_penalty = 0.0f;
            if (!resolved.repeat_penalty) resolved.repeat_penalty = 1.0f;
        }
        if (!resolved.temperature && (!is_synthetic_arch(arch) || model.top_p || model.top_k || model.min_p ||
                                      (model.do_sample.has_value() && *model.do_sample))) {
            // Partial metadata on an unknown model (e.g. top_p or do_sample=true without temperature):
            // avoid silently collapsing to greedy temperature=0.0.
            resolved.temperature = (model.do_sample.has_value() && *model.do_sample)
                ? 1.0f : (thinking ? 0.6f : 0.7f);
        }
        source = model.has_any_sampling() ? "model_metadata" : "family_preset";
    } else if (!is_synthetic_arch(arch)) {
        // Real model without sampling metadata or known family: avoid silent greedy collapse.
        resolved.temperature = thinking ? 0.6f : 0.7f;
        resolved.top_p = 0.95f;
        resolved.top_k = 40;
        resolved.min_p = thinking ? 0.0f : 0.05f;
        resolved.presence_penalty = 0.0f;
        resolved.repeat_penalty = 1.0f;
        source = "fallback";
    }

    // Greedy safety: when model metadata requests greedy decoding (do_sample=false or
    // temperature<=0), suppress default family-preset penalties unless metadata itself sets them.
    if (resolved.temperature && *resolved.temperature <= 0.0f) {
        if (!model.presence_penalty) resolved.presence_penalty = 0.0f;
        if (!model.repeat_penalty) resolved.repeat_penalty = 1.0f;
    }

    bool server_applied = false;
    bool server_asks_greedy = false;
    if (server_overrides) {
        if (server_overrides->temperature) {
            resolved.temperature = server_overrides->temperature;
            server_applied = true;
            server_asks_greedy = *server_overrides->temperature <= 0.0f;
        }
        if (server_overrides->top_k) { resolved.top_k = server_overrides->top_k; server_applied = true; }
        if (server_overrides->top_p) { resolved.top_p = server_overrides->top_p; server_applied = true; }
        if (server_overrides->min_p) { resolved.min_p = server_overrides->min_p; server_applied = true; }
        if (server_overrides->presence_penalty) {
            resolved.presence_penalty = server_overrides->presence_penalty;
            server_applied = true;
        }
        if (server_overrides->repeat_penalty) {
            resolved.repeat_penalty = server_overrides->repeat_penalty;
            server_applied = true;
        }
        if (server_asks_greedy) {
            if (!server_overrides->presence_penalty) resolved.presence_penalty = 0.0f;
            if (!server_overrides->repeat_penalty) resolved.repeat_penalty = 1.0f;
        }
        if (server_applied) source = "server_cli";
    }

    const bool req_temp = !field(body, "temperature").is_null();
    const bool req_top_k = !field(body, "top_k").is_null();
    const bool req_top_p = !field(body, "top_p").is_null();
    const bool req_min_p = !field(body, "min_p").is_null();
    const bool req_pres = !field(body, "presence_penalty").is_null();
    const bool req_rep = !field(body, "repeat_penalty").is_null() || !field(body, "repetition_penalty").is_null();
    const bool req_asks_greedy = req_temp && s.temperature <= 0.0f;

    if (resolved.temperature && !req_temp) s.temperature = *resolved.temperature;
    if (resolved.top_k && !req_top_k) s.top_k = *resolved.top_k;
    if (resolved.top_p && !req_top_p) s.top_p = *resolved.top_p;
    if (resolved.min_p && !req_min_p) s.min_p = *resolved.min_p;
    // Greedy safety: when the request explicitly selects temperature=0, do not inject default
    // presence/repeat penalties from metadata or family presets unless explicitly requested.
    if (resolved.presence_penalty && !req_pres && !req_asks_greedy) s.presence_penalty = *resolved.presence_penalty;
    if (resolved.repeat_penalty && !req_rep && !req_asks_greedy) s.repeat_penalty = *resolved.repeat_penalty;
    if (resolved.repeat_last_n) s.repeat_last_n = *resolved.repeat_last_n;

    if (req_temp || req_top_k || req_top_p || req_min_p || req_pres || req_rep) {
        source = (req_temp && (source == "engine_default" || req_asks_greedy)) ? "request" : ("request+" + source);
    }
    return {std::move(source)};
}

JsonObject reasoning_capabilities(const BpeTokenizer& tokenizer) {
    const auto model = profile(tokenizer);
    const char* mode = "effort";
    JsonArray efforts;
    switch (model.kind) {
        case ReasoningTemplate::qwen4: efforts = {"off", "low", "high", "xhigh"}; break;
        case ReasoningTemplate::qwen38: efforts = {"off", "low", "medium", "xhigh"}; break;
        case ReasoningTemplate::recipient: efforts = {"low", "medium", "high", "xhigh"}; break;
        case ReasoningTemplate::harmony: efforts = {"low", "medium", "high"}; break;
        case ReasoningTemplate::generic: mode = "none"; break;
        default: mode = "toggle"; efforts = {"off", "on"}; break;
    }
    return {{"template", model.name}, {"mode", mode}, {"efforts", std::move(efforts)},
            {"default_effort", model.default_effort}, {"supports_budget", model.close_id >= 0}};
}

JsonObject model_behavior_summary(const BpeTokenizer& tokenizer,
                                  const ServeBehaviorDefaults* server_defaults,
                                  bool block_diffusion) {
    auto reasoning = reasoning_capabilities(tokenizer);
    if (block_diffusion) reasoning["supports_budget"] = false;
    AgentRequest probe_req;
    probe_req.messages.push_back({Role::user, {std::string("Q")}});
    const auto probe = render_prompt(probe_req, tokenizer, {}, server_defaults);
    SamplingParams default_sampling;
    const auto sampling_res = apply_sampling_defaults(default_sampling, {}, probe, tokenizer.sampling_defaults(), server_defaults);
    JsonObject out{
        {"chat_format", chat_format_name(tokenizer.chat_format())},
        {"template_kind", chat_template_kind_name(tokenizer.chat_template_kind())},
        {"template_source", chat_template_source_name(tokenizer.chat_template_source())},
        {"tool_syntax", tool_syntax_name(probe.tool_syntax)},
        {"reasoning", std::move(reasoning)},
        {"effective_default_reasoning", probe.reasoning.at("effective_effort")},
        {"effective_default_reasoning_source", probe.reasoning.at("source")},
        {"sampling_defaults", sampling_res.to_json(default_sampling)},
    };
    const auto warn = tokenizer.chat_template_warning();
    if (!warn.empty()) out["template_warning"] = warn;
    return out;
}

std::string format_behavior_banner(const JsonObject& behavior) {
    const auto& sd = behavior.at("sampling_defaults").as_object();
    const auto& rc = behavior.at("reasoning").as_object();
    char buf[512];
    std::snprintf(buf, sizeof(buf),
        "behavior: format=%s kind=%s source=%s tools=%s reasoning=%s(%s/%s) "
        "sampling=temp=%.2g top_p=%.2g top_k=%lld min_p=%.2g pres=%.2g rep=%.2g (source=%s)",
        behavior.at("chat_format").as_string().c_str(),
        behavior.at("template_kind").as_string().c_str(),
        behavior.at("template_source").as_string().c_str(),
        behavior.at("tool_syntax").as_string().c_str(),
        rc.at("template").as_string().c_str(),
        behavior.at("effective_default_reasoning").as_string().c_str(),
        behavior.at("effective_default_reasoning_source").as_string().c_str(),
        sd.at("temperature").as_double(),
        sd.at("top_p").as_double(),
        static_cast<long long>(sd.at("top_k").as_int()),
        sd.at("min_p").as_double(),
        sd.at("presence_penalty").as_double(),
        sd.at("repeat_penalty").as_double(),
        sd.at("source").as_string().c_str());
    return buf;
}

ReasoningPlan prepare_reasoning(const AgentRequest& request, const BpeTokenizer& tokenizer, AgentPrompt& prompt,
                                const ServeBehaviorDefaults* server_defaults) {
    const auto model = profile(tokenizer);
    const auto& params = request.generation;
    std::string requested = params.reasoning_effort;
    ThinkingMode mode = params.thinking_mode;
    bool from_server_default = false;
    if (mode == ThinkingMode::auto_default && server_defaults) {
        if (server_defaults->enable_thinking.has_value()) {
            mode = *server_defaults->enable_thinking ? ThinkingMode::enabled : ThinkingMode::disabled;
            from_server_default = true;
        }
        if (!server_defaults->reasoning_effort.empty()) {
            requested = server_defaults->reasoning_effort;
            if (requested == "off" || requested == "none") mode = ThinkingMode::disabled;
            else if (mode != ThinkingMode::disabled) mode = ThinkingMode::enabled;
            from_server_default = true;
        }
    }
    const bool forced_tool = request.choice == Choice::required || request.choice == Choice::named;
    std::string_view effective = model.default_effort;
    const char* source = "default";
    if (model.kind == ReasoningTemplate::generic) {
        source = "unsupported";
    } else if ((params.json || forced_tool) && model.can_disable_thinking) {
        effective = "off";
        source = params.json ? "json" : "forced_tool";
    } else if (mode == ThinkingMode::disabled) {
        if (model.kind == ReasoningTemplate::recipient)
            throw std::invalid_argument("This template requires reasoning effort low, medium, high or xhigh");
        effective = "off";
        source = from_server_default ? "server_cli" : (requested == "off" || requested == "none" ? "effort" : "toggle");
    } else if (mode == ThinkingMode::enabled) {
        effective = enabled_effort(model, requested);
        if (from_server_default) source = "server_cli";
        else if (!requested.empty()) source = requested == effective ? "effort" : "alias";
        else source = params.thinking_budget ? "budget" : "toggle";
    }

    const bool enabled = effective != "off" && effective != "none";
    const char* fallback = "auto";
    if (mode == ThinkingMode::disabled) fallback = "off";
    if (mode == ThinkingMode::enabled && !params.thinking_budget) fallback = "on";
    prompt.reasoning_template = model.kind;
    prompt.thinking_enabled = enabled;
    prompt.thinking_opt_in = std::string_view(model.default_effort) == "off";
    prompt.think_close_id = model.close_id;
    prompt.thinking_budget = enabled && model.close_id >= 0 ? params.thinking_budget : 0;
    prompt.reasoning = {{"template", model.name}, {"source", source}, {"enabled", enabled},
                        {"requested_effort", requested.empty() ? fallback : requested},
                        {"requested_budget_tokens", params.thinking_budget},
                        {"effective_effort", std::string(effective)}, {"budget_tokens", prompt.thinking_budget}};

    ReasoningPlan plan;
    switch (model.kind) {
        case ReasoningTemplate::qwen4:
            plan.system_instruction = "Reasoning effort is set to " + std::string(effective) + ".";
            plan.history_prefix = "<think></think>";
            plan.generation_prefix = enabled ? "<think>" : plan.history_prefix;
            prompt.open_thought = enabled;
            break;
        case ReasoningTemplate::qwen38:
            if (effective == "low") plan.system_instruction = model.low_instruction;
            if (effective == "xhigh") plan.system_instruction = model.xhigh_instruction;
            // The native medium setting has no system instruction.
            [[fallthrough]];
        case ReasoningTemplate::qwen35:
        case ReasoningTemplate::qwen3:
            // A decoder budget requires an open initial thought. With no cap,
            // preserve Qwen3's native decision to emit the opening tag itself.
            prompt.open_thought = enabled && (model.kind != ReasoningTemplate::qwen3 || prompt.thinking_budget > 0);
            if (!enabled) {
                plan.history_prefix = plan.generation_prefix = "<think>\n\n</think>\n\n";
            } else if (prompt.open_thought) plan.generation_prefix = "<think>\n";
            break;
        case ReasoningTemplate::gemma4:
            if (enabled) plan.system_instruction = "<|think|>\n";
            prompt.open_thought = prompt.thinking_budget > 0;
            if (prompt.open_thought) plan.generation_prefix = "<|channel>thought\n";
            break;
        case ReasoningTemplate::deepseek:
        case ReasoningTemplate::glm:
            prompt.open_thought = enabled;
            plan.generation_prefix = enabled ? "<think>\n" : "<think>\n\n</think>\n";
            break;
        case ReasoningTemplate::mistral:
            prompt.open_thought = enabled && prompt.thinking_budget > 0;
            if (prompt.open_thought) plan.generation_prefix = "[THINK]";
            break;
        case ReasoningTemplate::harmony:
            plan.system_instruction = "Reasoning: " + std::string(effective);
            prompt.open_thought = prompt.thinking_budget > 0 || params.json.has_value();
            if (prompt.open_thought) plan.generation_prefix = "<|channel|>analysis<|message|>";
            break;
        case ReasoningTemplate::recipient:
        case ReasoningTemplate::generic:
            break;
    }
    return plan;
}

}  // namespace fusionrt::agent
