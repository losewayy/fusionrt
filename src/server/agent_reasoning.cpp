#include "agent_reasoning.h"

namespace fusionrt::agent {
namespace {

struct Profile {
    ReasoningTemplate kind = ReasoningTemplate::generic;
    const char* name = "generic";
    const char* default_effort = "none";
    int32_t close_id = -1;
    std::string_view low_instruction{}, xhigh_instruction{};
};

// Qwen3.8 derivatives share the Qwen3.5 tokenizer. Use the model's literal
// instructions, which may differ between fine-tunes. Never evaluate Jinja.
std::string_view instruction(std::string_view tmpl, std::string_view prefix) {
    const auto pos = tmpl.find(prefix);
    if (pos == tmpl.npos || !pos || (tmpl[pos - 1] != '\'' && tmpl[pos - 1] != '"')) return {};
    const auto end = tmpl.find(tmpl[pos - 1], pos);
    if (end == tmpl.npos) return {};
    return tmpl.substr(pos, end - pos);
}

Profile profile(const BpeTokenizer& tokenizer) {
    const auto format = tokenizer.chat_format();
    const auto kind = tokenizer.chat_template_kind();
    const auto tmpl = tokenizer.chat_template();
    const auto has = [&](std::string_view value) { return tmpl.find(value) != tmpl.npos; };
    if (format == ChatFormat::turn && kind == ChatTemplateKind::gemma4 &&
        tokenizer.token_id("<|think|>") >= 0 && tokenizer.token_id("<|channel>") >= 0 &&
        tokenizer.token_id("<channel|>") >= 0) {
        return {ReasoningTemplate::gemma4, "gemma4", "off", tokenizer.token_id("<channel|>")};
    }
    if (format != ChatFormat::chatml) return {};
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
    if (model.kind != ReasoningTemplate::qwen4 && model.kind != ReasoningTemplate::qwen38) return "on";
    if (requested == "low" || requested == "minimal") return "low";
    if (requested == "xhigh" || requested == "max") return "xhigh";
    if (requested == "medium" && model.kind == ReasoningTemplate::qwen38) return "medium";
    return model.default_effort;
}

}  // namespace

void apply_sampling_defaults(SamplingParams& s, const JsonObject& body, const AgentPrompt& prompt,
                             const ModelSamplingDefaults& model) {
    // A model file usually describes one mode. Use the model card for mode-specific
    // choices that a single generation_config cannot express, then honor request overrides.
    auto d = model;
    const bool vision = !prompt.images.empty();
    const bool thinking = prompt.thinking_enabled;
    const auto preset = [&](float temperature, float top_p, int top_k, float presence) {
        d.temperature = temperature;
        d.top_p = top_p;
        d.top_k = top_k;
        d.min_p = 0.f;
        d.presence_penalty = presence;
        d.repeat_penalty = 1.f;
    };
    if (prompt.reasoning_template == ReasoningTemplate::qwen4) {
        if (thinking) preset(1.f, 0.95f, 20, 0.f);
        else preset(0.7f, 0.8f, 20, 1.5f);
    } else if (model.architecture == "qwen3" && prompt.reasoning_template == ReasoningTemplate::qwen3) {
        if (thinking && !model.temperature) preset(0.6f, 0.95f, 20, 0.f);
        if (!thinking) preset(0.7f, 0.8f, 20, 0.f);
    } else if (model.architecture == "qwen35" && prompt.thinking_opt_in && !model.temperature &&
               prompt.reasoning_template == ReasoningTemplate::qwen35) {
        if (thinking) preset(vision ? 0.6f : 1.f, 0.95f, 20, vision ? 0.f : 1.5f);
        else if (vision) preset(0.7f, 0.8f, 20, 1.5f);
        else preset(1.f, 1.f, 20, 2.f);
    } else if (model.architecture == "qwen3vl" && !model.temperature &&
               model.name.find("Instruct") != std::string::npos) {
        if (vision) preset(0.7f, 0.8f, 20, 1.5f);
        else preset(1.f, 1.f, 40, 2.f);
    }
    if (d.temperature && field(body, "temperature").is_null()) s.temperature = *d.temperature;
    if (d.top_k && field(body, "top_k").is_null()) s.top_k = *d.top_k;
    if (d.top_p && field(body, "top_p").is_null()) s.top_p = *d.top_p;
    if (d.min_p && field(body, "min_p").is_null()) s.min_p = *d.min_p;
    if (d.presence_penalty && field(body, "presence_penalty").is_null()) s.presence_penalty = *d.presence_penalty;
    if (d.repeat_penalty && field(body, "repeat_penalty").is_null() && field(body, "repetition_penalty").is_null())
        s.repeat_penalty = *d.repeat_penalty;
    if (d.repeat_last_n) s.repeat_last_n = *d.repeat_last_n;
}

JsonObject reasoning_capabilities(const BpeTokenizer& tokenizer) {
    const auto model = profile(tokenizer);
    const char* mode = "effort";
    JsonArray efforts;
    switch (model.kind) {
        case ReasoningTemplate::qwen4: efforts = {"off", "low", "high", "xhigh"}; break;
        case ReasoningTemplate::qwen38: efforts = {"off", "low", "medium", "xhigh"}; break;
        case ReasoningTemplate::generic: mode = "none"; break;
        default: mode = "toggle"; efforts = {"off", "on"}; break;
    }
    return {{"template", model.name}, {"mode", mode}, {"efforts", std::move(efforts)},
            {"default_effort", model.default_effort}, {"supports_budget", model.close_id >= 0}};
}

ReasoningPlan prepare_reasoning(const AgentRequest& request, const BpeTokenizer& tokenizer, AgentPrompt& prompt) {
    const auto model = profile(tokenizer);
    const auto& params = request.generation;
    const auto& requested = params.reasoning_effort;
    const bool forced_tool = request.choice == Choice::required || request.choice == Choice::named;
    std::string_view effective = model.default_effort;
    const char* source = "default";
    if (model.kind == ReasoningTemplate::generic) {
        source = "unsupported";
    } else if (params.json || forced_tool) {
        effective = "off";
        source = params.json ? "json" : "forced_tool";
    } else if (params.thinking_mode == ThinkingMode::disabled) {
        effective = "off";
        source = requested == "off" || requested == "none" ? "effort" : "toggle";
    } else if (params.thinking_mode == ThinkingMode::enabled) {
        effective = enabled_effort(model, requested);
        if (!requested.empty()) source = requested == effective ? "effort" : "alias";
        else source = params.thinking_budget ? "budget" : "toggle";
    }

    const bool enabled = effective != "off" && effective != "none";
    const char* fallback = "auto";
    if (params.thinking_mode == ThinkingMode::disabled) fallback = "off";
    if (params.thinking_mode == ThinkingMode::enabled && !params.thinking_budget) fallback = "on";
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
        case ReasoningTemplate::generic:
            break;
    }
    return plan;
}

}  // namespace fusionrt::agent
