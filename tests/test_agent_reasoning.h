#pragma once

#include "agent.h"
#include "jinja_template.h"
#include "test_temp_directory.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <random>

namespace fusionrt::test {

inline BpeTokenizer reasoning_tokenizer(std::string pre, std::string tmpl) {
    TestTempDirectory tmp{"reasoning"};
    const auto path = (tmp.dir / "model.gguf").string();
    std::vector<std::string> tokens{"<pad>", "<bos>", "<|im_end|>", "<|im_start|>", "<think>", "</think>",
        "<|turn>", "<turn|>", "<|think|>", "<|channel>", "<channel|>", "\xC4\xA0", "\xC4\x8A"};
    for (int b = 33; b <= 126; ++b) tokens.emplace_back(1, static_cast<char>(b));
    const std::map<std::string, GgufMetaValue> meta{
        {"tokenizer.ggml.model", std::string(pre == "gemma4" ? "gemma4" : "gpt2")},
        {"tokenizer.ggml.pre", pre}, {"tokenizer.ggml.tokens", tokens},
        {"tokenizer.ggml.bos_token_id", uint32_t{1}}, {"tokenizer.ggml.eos_token_id", uint32_t{2}},
        {"tokenizer.chat_template", tmpl}};
    GgufFile gguf;
    BpeTokenizer tokenizer;
    std::string error;
    if (!GgufFile::write_v3(path, meta, {}, &error) || !gguf.load(path, &error) || !tokenizer.load_from_gguf(gguf))
        throw std::runtime_error("Reasoning tokenizer: " + error);
    return tokenizer;
}

inline void test_native_reasoning() {
    using namespace agent;
    const auto check = [](bool ok, const char* label) {
        if (!ok) throw std::runtime_error(std::string("Native reasoning: ") + label);
    };
    const auto parse = [](const char* json, Protocol protocol = Protocol::chat) {
        return parse_request(JsonValue::parse(json).as_object(), protocol);
    };
    const auto chat = [](std::string effort = "") {
        JsonObject body{{"messages", JsonArray{JsonObject{{"role", "user"}, {"content", "Q"}}}}};
        if (!effort.empty()) body["reasoning_effort"] = effort;
        return parse_request(body, Protocol::chat);
    };
    {
        auto embedded = reasoning_tokenizer("qwen4",
            "Reasoning effort is set to {{ reasoning_effort }}. <think>{% if not enable_thinking %}</think>{% endif %}");
        std::string error;
        check(embedded.set_chat_template_override("jinja", false, &error), "Select embedded Qwen4 template");
        auto req = chat("max");
        req.generation.thinking_budget = 33;
        const auto active = render_prompt(req, embedded);
        check(active.text == "Reasoning effort is set to xhigh. <think>" && active.open_thought &&
              active.thinking_budget == 33 && active.think_close_id == embedded.token_id("</think>") &&
              active.reasoning.at("effective_effort").as_string() == "xhigh", "Embedded effort and budget");
        req.generation.json.emplace();
        const auto json = render_prompt(req, embedded);
        check(json.text == "Reasoning effort is set to off. <think></think>" && !json.open_thought &&
              json.thinking_budget == 0 && !json.thinking_enabled, "Embedded JSON overrides effort");
        auto custom = reasoning_tokenizer("qwen4", "{{ reasoning_effort }}");
        check(custom.set_chat_template_override("jinja", false, &error) &&
              render_prompt(chat("max"), custom).text == "max", "Unrecognized templates retain raw arguments");
    }
    const auto qwen4 = reasoning_tokenizer("qwen4", "<|im_start|>assistant\n<think>");
    {
        const auto off = render_prompt(chat("off"), qwen4);
        const auto explicit_body = JsonValue::parse(R"({"temperature":0,"top_k":7,"presence_penalty":0})").as_object();
        auto overrides = parse_generation(explicit_body, "max_tokens").sampling;
        apply_sampling_defaults(overrides, explicit_body, off);
        check(overrides.greedy() && overrides.top_k == 7 && overrides.top_p == 0.8f,
              "explicit zero and partial sampling overrides survive");
        SamplingParams penalty;
        apply_sampling_defaults(penalty, {}, off);
        penalty.temperature = 0;
        penalty.prompt_tokens = 1;
        const float scores[] = {1.f, 2.f};
        std::mt19937_64 rng(42);
        check(Sampler::sample(scores, 2, {0, 1}, penalty, rng) == 0,
              "presence penalty applies to generated tokens only");
    }
    {
        ModelSamplingDefaults metadata;
        metadata.temperature = 0.8f;
        metadata.top_k = 64;
        metadata.min_p = 0.f;
        SamplingParams params;
        apply_sampling_defaults(params, {}, {}, metadata);
        check(params.top_k == 64 && params.temperature == 0.8f && params.min_p == 0.f,
              "model sampling metadata is independent of the chat template");
        metadata.architecture = "qwen3";
        metadata.temperature.reset();
        AgentPrompt q3;
        q3.reasoning_template = ReasoningTemplate::qwen3;
        q3.thinking_enabled = true;
        apply_sampling_defaults(params, {}, q3, metadata);
        check(params.temperature == 0.6f, "Qwen3 can generate its own opening tag");
    }
    const auto capabilities = reasoning_capabilities(qwen4);
    check(capabilities.at("mode").as_string() == "effort" &&
          capabilities.at("efforts").dump(0) == R"(["off","low","high","xhigh"])" &&
          capabilities.at("default_effort").as_string() == "high" && std::get<bool>(capabilities.at("supports_budget").val),
          "Qwen4 advertises its own levels and default");
    for (const auto& [input, actual] : std::array<std::pair<const char*, const char*>, 9>{{
             {"", "high"}, {"none", "off"}, {"off", "off"}, {"minimal", "low"}, {"low", "low"},
             {"medium", "high"}, {"high", "high"}, {"xhigh", "xhigh"}, {"max", "xhigh"}}}) {
        const auto req = chat(input);
        const auto prompt = render_prompt(req, qwen4);
        const auto system = std::string("<|im_start|>system\nReasoning effort is set to ") + actual + ".<|im_end|>\n";
        const bool enabled = std::string_view(actual) != "off";
        auto sampling = req.generation.sampling;
        apply_sampling_defaults(sampling, {}, prompt);
        check(sampling.temperature == (enabled ? 1.f : 0.7f) && sampling.top_k == 20 &&
              sampling.top_p == (enabled ? 0.95f : 0.8f) && sampling.min_p == 0.f &&
              sampling.presence_penalty == (enabled ? 0.f : 1.5f) && sampling.repeat_penalty == 1.f,
              "Qwen4 sampling follows effective thinking mode");
        check(req.generation.reasoning_effort == input && prompt.reasoning.at("effective_effort").as_string() == actual &&
              prompt.open_thought == enabled && prompt.thinking_budget == 0 && prompt.system_prefix_chars == system.size() &&
              prompt.text == system + "<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n<think>" +
                             (enabled ? "" : "</think>"), "Qwen4 native system, aliases and tight prefill");
    }
    // All protocols carry the original effort and a separate hard cap.
    for (const auto& req : {
        parse(R"({"messages":[{"role":"user","content":"Q"}],"chat_template_kwargs":{"reasoning_effort":"low"},"thinking_budget":33})"),
        parse(R"({"input":"Q","reasoning":{"effort":"low","budget_tokens":33}})", Protocol::responses),
        parse(R"({"messages":[{"role":"user","content":"Q"}],"thinking":{"type":"adaptive","budget_tokens":33},"output_config":{"effort":"low"}})", Protocol::messages)
    }) {
        const auto first = render_prompt(req, qwen4);
        check(req.generation.reasoning_effort == "low" && first.thinking_budget == 33 && first.open_thought &&
              first.text.starts_with("<|im_start|>system\nReasoning effort is set to low."), "independent cap and effort");
    }
    const auto tool = parse(R"({
        "messages":[{"role":"system","content":"sys"},{"role":"user","content":"Q"},
          {"role":"assistant","reasoning_content":" why ","content":null,"tool_calls":[
            {"type":"function","id":"a","function":{"name":"f","arguments":"{}"}},
            {"type":"function","id":"b","function":{"name":"f","arguments":"{}"}}]},
          {"role":"tool","tool_call_id":"b","content":"second"},
          {"role":"tool","tool_call_id":"a","content":"first"}],
        "tools":[{"type":"function","function":{"name":"f"}}],"reasoning_effort":"xhigh"})");
    const auto tool_prompt = render_prompt(tool, qwen4);
    check(tool_prompt.text.starts_with("<|im_start|>system\nReasoning effort is set to xhigh.\n\n# Tools") &&
          tool_prompt.text.substr(0, tool_prompt.system_prefix_chars).ends_with("<|im_start|>system\nsys<|im_end|>\n") &&
          tool_prompt.text.find("<think>why</think><tool_call>\n<function=f>\n") != std::string::npos &&
          tool_prompt.text.find("<|im_start|>tool\nfirst\n<|im_end|>\n<|im_start|>tool\nsecond\n<|im_end|>") != std::string::npos,
          "Qwen4 tools, system boundary, call order and native tool turns");
    auto forced = tool;
    forced.choice = Choice::required;
    const auto required = render_prompt(forced, qwen4);
    check(required.call_prefix == "<tool_call>\n" && required.text.ends_with("<think></think><tool_call>\n"),
          "required tool prefill must not split the BPE token at the start of a function name");
    forced.choice = Choice::named;
    forced.tool_name = "f";
    const auto named = render_prompt(forced, qwen4);
    check(!named.open_thought && named.text.ends_with("<think></think><tool_call>\n<function=f>\n") &&
          named.reasoning.at("effective_effort").as_string() == "off", "forced tool closes the thought");
    std::string argument;
    ToolParser tool_parser(forced, named, [](std::string_view) {}, [&](ToolCall call) {
        argument = call.arguments.at("key").as_string();
    });
    tool_parser.push("<parameter=key>\n 75001 &amp; \n</parameter>\n</function>\n</tool_call>");
    tool_parser.finish();
    check(argument == " 75001 &amp; ", "Qwen4 tool parameters preserve literal text");
    const auto json = render_prompt(parse(R"({"input":"Q","reasoning":{"effort":"high","budget_tokens":123},
        "text":{"format":{"type":"json_object"}}})", Protocol::responses), qwen4);
    check(!json.open_thought && json.thinking_budget == 0 && json.text.ends_with("<think></think>") &&
          json.reasoning.at("source").as_string() == "json", "JSON mode overrides thought and cap");
    for (const auto& req : {
        parse(R"({"messages":[{"role":"user","content":"Q"}],"reasoning_effort":"off","thinking_budget":55})"),
        parse(R"({"input":"Q","reasoning":{"effort":"low","enabled":false,"budget_tokens":55}})", Protocol::responses),
        parse(R"({"messages":[{"role":"user","content":"Q"}],"thinking":{"type":"adaptive","budget_tokens":55},"output_config":{"effort":"off"}})", Protocol::messages)
    }) {
        const auto prompt = render_prompt(req, qwen4);
        check(prompt.reasoning.at("requested_budget_tokens").as_int() == 55 && prompt.thinking_budget == 0 &&
              !prompt.open_thought && prompt.text.starts_with("<|im_start|>system\nReasoning effort is set to off."),
              "explicit opt-out takes priority over a cap");
    }

    const auto qwen38 = reasoning_tokenizer("qwen35",
        "enable_thinking reasoning_effort ('xhigh', 'medium', 'low') "
        "'Reasoning effort is set to low. Short.' 'Reasoning effort is set to xhigh. Long.' "
        "add_generation_prompt '<think>\\n'");
    check(reasoning_capabilities(qwen38).at("efforts").dump(0) == R"(["off","low","medium","xhigh"])" &&
          render_prompt(chat(), qwen38).text.starts_with("<|im_start|>system\nReasoning effort is set to xhigh. Long.") &&
          render_prompt(chat("low"), qwen38).text.starts_with("<|im_start|>system\nReasoning effort is set to low. Short.") &&
          render_prompt(chat("medium"), qwen38).text.starts_with("<|im_start|>user\nQ") &&
          render_prompt(chat("off"), qwen38).text.ends_with("<think>\n\n</think>\n\n"),
          "Qwen3.8/Bonsai use the template's native instruction literals and neutral medium");
    const auto qwen35 = reasoning_tokenizer("qwen35",
        "add_generation_prompt enable_thinking is defined and enable_thinking is true '<think>\\n' else '<think>\\n\\n</think>\\n\\n'");
    const auto qwen3 = reasoning_tokenizer("qwen2",
        "add_generation_prompt enable_thinking is false '<think>\\n\\n</think>\\n\\n'");
    check(!render_prompt(chat(), qwen35).open_thought && render_prompt(chat("on"), qwen35).open_thought &&
          render_prompt(chat("low"), qwen35).thinking_budget == 0 &&
          reasoning_capabilities(qwen35).at("mode").as_string() == "toggle" &&
          render_prompt(chat("on"), qwen3).text.ends_with("<|im_start|>assistant\n") &&
          render_prompt(chat("off"), qwen3).text.ends_with("<think>\n\n</think>\n\n"),
          "Qwen3 and Qwen3.5 generation branches differ");
    const auto capped = parse(R"({"input":"Q","reasoning":{"budget_tokens":50}})", Protocol::responses);
    check(render_prompt(capped, qwen3).open_thought && render_prompt(capped, qwen3).thinking_budget == 50,
          "explicit Qwen3 cap prefills the thought");
    const auto plain = reasoning_tokenizer("qwen2", "<|im_start|>assistant\n");
    check(reasoning_capabilities(plain).at("mode").as_string() == "none" &&
          render_prompt(capped, plain).thinking_budget == 0 && render_prompt(chat("high"), plain).text == render_prompt(chat(), plain).text,
          "plain ChatML does not inherit controls from its vocabulary");

    const auto gemma = reasoning_tokenizer("gemma4", "<|turn>model\n");
    const auto enabled = chat("on");
    const auto first = render_prompt(enabled, gemma);
    check(first.text == "<|turn>system\n<|think|>\n<turn|>\n<|turn>user\nQ<turn|>\n<|turn>model\n" &&
          !first.open_thought && first.think_close_id == gemma.token_id("<channel|>") &&
          render_prompt(chat(), gemma).text.starts_with("<|turn>user\n") &&
          render_prompt(capped, gemma).text.ends_with("<|turn>model\n<|channel>thought\n"),
          "Gemma4 switch, default and decoder cap");
    std::string text, thought;
    const std::string output = "<|channel>thought\nwhy\n<channel|>yes";
    ToolParser parser(enabled, first, [&](std::string_view s) { text += s; }, [](ToolCall) {},
                      [&](std::string_view s) { thought += s; });
    for (const auto c : output) parser.push(std::string_view(&c, 1));
    parser.finish();
    auto second = enabled;
    second.messages.push_back({Role::assistant, {Thought{thought}, text}});
    second.messages.push_back({Role::user, {std::string("Q2")}});
    check(text == "yes" && thought == "why\n" && render_prompt(second, gemma).text.starts_with(first.text + output),
          "Gemma4 split channel markers, parsing and replay");

    // Unified sampling resolution: family presets, mode switches, precedence, greedy safety & HF/GGUF metadata normalization.
    {
        // Greedy safety (GREEDY_DROPS): explicit temperature=0 drops default presence/repeat penalties unless explicitly requested.
        const auto off = render_prompt(chat("off"), qwen4);
        const auto greedy_only = JsonValue::parse(R"({"temperature":0})").as_object();
        auto greedy_s = parse_generation(greedy_only, "max_tokens").sampling;
        const auto g_res = apply_sampling_defaults(greedy_s, greedy_only, off);
        check(greedy_s.greedy() && greedy_s.presence_penalty == 0.f && greedy_s.repeat_penalty == 1.f &&
              g_res.source == "request",
              "explicit temperature=0 drops default penalties to remain pure greedy");

        // Server CLI override beats family preset & model metadata, while client request still wins over server CLI.
        ServeBehaviorDefaults srv;
        srv.temperature = 0.55f;
        srv.top_k = 12;
        ModelSamplingDefaults gemma_meta;
        gemma_meta.architecture = "gemma4";
        gemma_meta.temperature = 1.0f;
        gemma_meta.top_k = 64;
        SamplingParams srv_s;
        const auto srv_res = apply_sampling_defaults(srv_s, {}, {}, gemma_meta, &srv);
        check(srv_s.temperature == 0.55f && srv_s.top_k == 12 && srv_s.top_p == 0.95f && srv_res.source == "server_cli",
              "server CLI overrides model metadata while preserving unset metadata/preset fields");
        const auto req_body = JsonValue::parse(R"({"temperature":0.25})").as_object();
        auto req_s = parse_generation(req_body, "max_tokens").sampling;
        apply_sampling_defaults(req_s, req_body, {}, gemma_meta, &srv);
        check(req_s.temperature == 0.25f && req_s.top_k == 12, "client request wins over server CLI override");

        // Family presets & safe non-greedy fallback when GGUF strips general.sampling.*.
        auto check_family = [&](const char* arch, bool thinking, float exp_t, float exp_p, int exp_k, const char* src, const char* label) {
            ModelSamplingDefaults m;
            m.architecture = arch;
            AgentPrompt p;
            p.thinking_enabled = thinking;
            SamplingParams s;
            const auto r = apply_sampling_defaults(s, {}, p, m);
            check(std::abs(s.temperature - exp_t) < 1e-4f && std::abs(s.top_p - exp_p) < 1e-4f &&
                  s.top_k == exp_k && r.source == src, label);
        };
        check_family("gemma4", false, 1.0f, 0.95f, 64, "family_preset", "Gemma4 default sampling preset");
        check_family("qwen3moe", true, 0.6f, 0.95f, 20, "family_preset", "Qwen3-MoE thinking preset");
        check_family("qwen35moe", true, 1.0f, 0.95f, 20, "family_preset", "Qwen3.5-MoE thinking preset");
        check_family("deepseek2", true, 0.6f, 0.95f, 0, "family_preset", "DeepSeek2 thinking preset");
        check_family("deepseek_v32", true, 1.0f, 0.95f, 0, "family_preset", "DeepSeek-V3.2 preset");
        check_family("deepseek_v4", true, 1.0f, 0.95f, 0, "family_preset", "DeepSeek-V4 preset");
        check_family("gpt_oss", false, 1.0f, 1.0f, 0, "family_preset", "GPT-OSS preset");
        check_family("minimax_m2", true, 1.0f, 0.95f, 40, "family_preset", "MiniMax-M2 preset");
        check_family("mimo_v2_flash", false, 0.8f, 0.95f, 0, "family_preset", "MiMo-V2-Flash non-thinking preset");
        check_family("mimo_v2_flash", true, 0.8f, 0.95f, 0, "family_preset", "MiMo-V2-Flash thinking preset");
        check_family("seed_oss", false, 1.1f, 0.95f, 0, "family_preset", "Seed-OSS preset");
        check_family("ernie4_5_moe", false, 0.8f, 0.8f, 0, "family_preset", "ERNIE-4.5 preset");
        check_family("smollm3", false, 0.6f, 0.95f, 0, "family_preset", "SmolLM3 preset");
        check_family("olmo3", false, 0.6f, 0.95f, 0, "family_preset", "OLMo3 preset");
        check_family("glm_moe_dsa", true, 1.0f, 0.95f, 0, "family_preset", "GLM-5 DSA thinking preset");
        check_family("kimi_linear", false, 1.0f, 0.95f, 0, "family_preset", "Kimi-Linear preset");
        check_family("llama4", false, 0.6f, 0.9f, 0, "family_preset", "Llama-4 preset");
        check_family("llama", false, 0.6f, 0.9f, 0, "family_preset", "Llama3 preset");
        check_family("mistral", false, 0.7f, 0.95f, 0, "family_preset", "Mistral preset");
        check_family("phi3", false, 0.7f, 0.95f, 0, "family_preset", "Phi3/4 preset");
        check_family("unknown_future_arch", false, 0.7f, 0.95f, 40, "fallback", "Unknown real arch non-greedy fallback");
        check_family("unknown_future_arch", true, 0.6f, 0.95f, 40, "fallback", "Unknown real arch thinking fallback");

        // Partial sampling metadata on unknown arch (e.g. top_p only, or do_sample=true only) must not collapse to temp=0
        // and must fill unspecified sampling fields cleanly from the safe fallback.
        {
            ModelSamplingDefaults partial_top_p;
            partial_top_p.architecture = "unknown_future_arch";
            partial_top_p.top_p = 0.9f;
            SamplingParams ps;
            const auto pr = apply_sampling_defaults(ps, {}, {}, partial_top_p);
            check(std::abs(ps.temperature - 0.7f) < 1e-4f && std::abs(ps.top_p - 0.9f) < 1e-4f &&
                  ps.top_k == 40 && std::abs(ps.min_p - 0.05f) < 1e-4f && pr.source == "model_metadata",
                  "Partial metadata (top_p without temperature) avoids silent greedy collapse and fills unset defaults");

            ModelSamplingDefaults partial_dosample;
            partial_dosample.architecture = "unknown_future_arch";
            partial_dosample.do_sample = true;
            SamplingParams ds;
            apply_sampling_defaults(ds, {}, {}, partial_dosample);
            check(std::abs(ds.temperature - 1.0f) < 1e-4f && ds.top_k == 40,
                  "Partial metadata (do_sample=true without temperature) defaults temperature to 1.0");

            // do_sample=true without temperature on a known family preserves the family preset temperature (not forced 1.0).
            ModelSamplingDefaults llama_dosample;
            llama_dosample.architecture = "llama";
            llama_dosample.do_sample = true;
            SamplingParams ls;
            apply_sampling_defaults(ls, {}, {}, llama_dosample);
            check(std::abs(ls.temperature - 0.6f) < 1e-4f,
                  "do_sample=true without temperature preserves verified family preset temperature");
        }

        // Qwen3.8 preserves metadata in thinking mode (e.g. Bonsai min_p=0.05) and switches cleanly when thinking is off.
        ModelSamplingDefaults bonsai_meta;
        bonsai_meta.architecture = "qwen35";
        bonsai_meta.temperature = 1.0f;
        bonsai_meta.top_p = 0.95f;
        bonsai_meta.top_k = 20;
        bonsai_meta.min_p = 0.05f;
        SamplingParams b_think, b_off;
        apply_sampling_defaults(b_think, {}, render_prompt(chat("xhigh"), qwen38), bonsai_meta);
        apply_sampling_defaults(b_off, {}, render_prompt(chat("off"), qwen38), bonsai_meta);
        check(b_think.temperature == 1.0f && b_think.min_p == 0.05f && b_think.top_k == 20,
              "Qwen3.8/Bonsai thinking preserves GGUF metadata fields");
        check(b_off.temperature == 0.7f && b_off.top_p == 0.8f && b_off.presence_penalty == 1.5f && b_off.min_p == 0.f,
              "Qwen3.8/Bonsai non-thinking switches to non-thinking preset");

        // HF JSON metadata: text_config.model_type normalization, array chat_template, repeat_penalty alias, do_sample=false.
        TestTempDirectory hf_tmp{"hf_sampling_meta"};
        auto write_text = [](const std::filesystem::path& p, std::string_view content) {
            std::ofstream out(p, std::ios::binary);
            out.write(content.data(), static_cast<std::streamsize>(content.size()));
        };
        write_text(hf_tmp.dir / "tokenizer.json", R"({
            "version":"1.0",
            "added_tokens":[{"id":0,"content":"<|endoftext|>","special":true},{"id":1,"content":"<|im_start|>","special":true},{"id":2,"content":"<|im_end|>","special":true}],
            "model":{"type":"BPE","vocab":{"<|endoftext|>":0,"<|im_start|>":1,"<|im_end|>":2,"hi":3},"merges":[]}
        })");
        write_text(hf_tmp.dir / "config.json", R"({"text_config":{"model_type":"qwen3_5_moe","eos_token_id":0}})");
        write_text(hf_tmp.dir / "generation_config.json", R"({"do_sample":false,"temperature":1.0,"repeat_penalty":1.05})");
        write_text(hf_tmp.dir / "tokenizer_config.json", R"({
            "chat_template":[{"name":"alt","template":"alt"},{"name":"default","template":"<|im_start|>user\n<|im_end|>"}]
        })");
        BpeTokenizer hf_tok;
        std::string hf_err;
        check(hf_tok.load_from_json((hf_tmp.dir / "tokenizer.json").string(), &hf_err), "HF metadata fixture loads");
        const auto& hd = hf_tok.sampling_defaults();
        check(hd.architecture == "qwen35moe" && !hd.name.empty() && hd.do_sample == false &&
              hd.temperature == 0.0f && hd.repeat_penalty == 1.05f &&
              hf_tok.chat_template_source() == ChatTemplateSource::tokenizer_config &&
              hf_tok.chat_template().find("<|im_end|>") != std::string_view::npos &&
              hf_tok.is_end_of_generation(0) && hf_tok.is_end_of_generation(2),
              "HF metadata normalizes text_config arch, array chat_template, do_sample=false, and turn-end EOS");

        write_text(hf_tmp.dir / "tokenizer.json", R"({
            "model":{"type":"BPE","vocab":{"<eos>":0,"<turn|>":1,"<|tool_response>":2,"<tool_call|>":3},"merges":[]}
        })");
        write_text(hf_tmp.dir / "config.json", R"({"model_type":"gemma4","eos_token_id":1})");
        write_text(hf_tmp.dir / "tokenizer_config.json", "{}");
        check(hf_tok.load_from_json((hf_tmp.dir / "tokenizer.json").string(), &hf_err) &&
              hf_tok.is_end_of_generation(0) && hf_tok.is_end_of_generation(1) &&
              hf_tok.is_end_of_generation(2) && !hf_tok.is_end_of_generation(3),
              "Gemma4 HF single EOS keeps both turn and tool handoff boundaries");
    }

    // Multi-family chat templates, Gemma4/DeepSeek/Mistral native tools, Jinja2 engine & overrides.
    {
        auto make_tok = [](std::string arch, std::string pre, std::string tmpl, std::vector<std::string> extra_toks) {
            TestTempDirectory tmp{"family_tok"};
            const auto path = (tmp.dir / "m.gguf").string();
            std::vector<std::string> tokens{"<pad>", "<bos>", "<eos>"};
            for (auto& t : extra_toks) tokens.push_back(std::move(t));
            for (int b = 33; b <= 126; ++b) tokens.emplace_back(1, static_cast<char>(b));
            const std::map<std::string, GgufMetaValue> meta{
                {"general.architecture", arch},
                {"tokenizer.ggml.model", std::string(pre == "gemma4" ? "gemma4" : "gpt2")},
                {"tokenizer.ggml.pre", pre},
                {"tokenizer.ggml.tokens", tokens},
                {"tokenizer.ggml.bos_token_id", uint32_t{1}},
                {"tokenizer.ggml.eos_token_id", uint32_t{2}},
                {"tokenizer.chat_template", tmpl}};
            GgufFile gguf;
            BpeTokenizer tok;
            std::string err;
            if (!GgufFile::write_v3(path, meta, {}, &err) || !gguf.load(path, &err) || !tok.load_from_gguf(gguf))
                throw std::runtime_error("Family tokenizer: " + err);
            return tok;
        };

        // 1. Gemma 4 native tool declarations, streaming <|tool_call>call:... parsing, and <|tool_response> replay.
        const auto gemma_tools_tok = make_tok("gemma4", "gemma4", "<|turn>model\n",
            {"<|turn>", "<turn|>", "<|think|>", "<|channel>", "<channel|>",
             "<|tool>", "<tool|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>", "<|\"|>"});
        const auto g4_req = parse(R"({
            "messages":[{"role":"user","content":"Weather in Paris?"},
                        {"role":"assistant","content":null,"tool_calls":[{"type":"function","id":"c1","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\",\"days\":3}"}}]},
                        {"role":"tool","tool_call_id":"c1","content":"{\"temp\":22}"}],
            "tools":[{"type":"function","function":{"name":"get_weather","description":"Fetch weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}]
        })");
        const auto g4_prompt = render_prompt(g4_req, gemma_tools_tok);
        check(g4_prompt.tool_syntax == ToolSyntax::gemma4 &&
              g4_prompt.text.find("<|tool>declaration:get_weather{description:<|\"|>Fetch weather<|\"|>") != std::string::npos &&
              g4_prompt.text.find("<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,days:3}<tool_call|>") != std::string::npos &&
              g4_prompt.text.find("<|tool_response>response:get_weather{temp:22}<tool_response|>") != std::string::npos,
              "Gemma 4 native tool declarations, calls, and responses");
        std::vector<ToolCall> g4_calls;
        ToolParser g4_parser(g4_req, g4_prompt, [](std::string_view) {}, [&](ToolCall c) { g4_calls.push_back(std::move(c)); });
        const std::string g4_stream = "<|tool_call>call:get_weather{city:<|\"|>Tokyo<|\"|>,days:2,flags:[true,null]}<tool_call|>";
        for (char c : g4_stream) g4_parser.push(std::string_view(&c, 1));
        g4_parser.finish();
        check(g4_calls.size() == 1 && g4_calls[0].name == "get_weather" &&
              g4_calls[0].arguments.at("city").as_string() == "Tokyo" &&
              g4_calls[0].arguments.at("days").as_int() == 2 &&
              g4_calls[0].arguments.at("flags").as_array().size() == 2,
              "Gemma 4 streaming <|tool_call> parser handles <|\"> strings, ints, arrays");

        // 2. DeepSeek R1/V3 detection (even if <|im_start|> sits unused in vocab!) + native tool calls.
        const auto ds_tok = make_tok("deepseek2", "deepseek-v3",
            "{{ '<\xef\xbd\x9c" "User\xef\xbd\x9c><\xef\xbd\x9c" "Assistant\xef\xbd\x9c><think>' }}",
            {"<|im_start|>", "<|im_end|>",
             "<\xef\xbd\x9c" "begin\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>",
             "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>",
             "<\xef\xbd\x9c" "User\xef\xbd\x9c>", "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>",
             "<think>", "</think>",
             "<\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "begin\xef\xbd\x9c>",
             "<\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "end\xef\xbd\x9c>"});
        check(ds_tok.chat_format() == ChatFormat::deepseek && ds_tok.chat_template_kind() == ChatTemplateKind::deepseek,
              "DeepSeek template is never hijacked by unused <|im_start|> in vocab");
        const auto ds_prompt = render_prompt(g4_req, ds_tok);
        check(ds_prompt.tool_syntax == ToolSyntax::deepseek && ds_prompt.reasoning_template == ReasoningTemplate::deepseek &&
              ds_prompt.text.find("<\xef\xbd\x9c" "User\xef\xbd\x9c>Weather in Paris?") != std::string::npos &&
              ds_prompt.text.ends_with("<\xef\xbd\x9c" "Assistant\xef\xbd\x9c><think>\n"),
              "DeepSeek native turns and open <think> generation prefix");
        std::vector<ToolCall> ds_calls;
        ToolParser ds_parser(g4_req, ds_prompt, [](std::string_view) {}, [&](ToolCall c) { ds_calls.push_back(std::move(c)); });
        ds_parser.push("thinking</think><\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "begin\xef\xbd\x9c>"
                       "<\xef\xbd\x9c" "tool\xe2\x96\x81" "call\xe2\x96\x81" "begin\xef\xbd\x9c>function"
                       "<\xef\xbd\x9c" "tool\xe2\x96\x81" "sep\xef\xbd\x9c>get_weather\n```json\n{\"city\":\"Rome\"}\n```"
                       "<\xef\xbd\x9c" "tool\xe2\x96\x81" "call\xe2\x96\x81" "end\xef\xbd\x9c>"
                       "<\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "end\xef\xbd\x9c>");
        ds_parser.finish();
        check(ds_calls.size() == 1 && ds_calls[0].arguments.at("city").as_string() == "Rome",
              "DeepSeek streaming native tool call parser");

        // 3. Mistral native [INST] / [THINK] / [AVAILABLE_TOOLS] / [TOOL_CALLS] (JSON array & [ARGS]).
        const auto mis_tok = make_tok("mistral", "tekken", "[INST] [/INST] [TOOL_CALLS]",
            {"[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "</s>"});
        check(mis_tok.chat_format() == ChatFormat::mistral, "Mistral format detection");
        const auto mis_prompt = render_prompt(g4_req, mis_tok);
        check(mis_prompt.tool_syntax == ToolSyntax::mistral && mis_prompt.reasoning_template == ReasoningTemplate::mistral &&
              mis_prompt.text.find("[AVAILABLE_TOOLS]") != std::string::npos &&
              mis_prompt.text.find("[INST]Weather in Paris?[/INST]") != std::string::npos,
              "Mistral native turns and tool definitions");
        std::vector<ToolCall> mis_calls;
        std::string mis_thought;
        ToolParser mis_parser(g4_req, mis_prompt, [](std::string_view) {},
                              [&](ToolCall c) { mis_calls.push_back(std::move(c)); },
                              [&](std::string_view t) { mis_thought += t; });
        mis_parser.push("[THINK]plan[/THINK][TOOL_CALLS][{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Berlin\"}}]");
        mis_parser.finish();
        check(mis_thought == "plan" && mis_calls.size() == 1 && mis_calls[0].arguments.at("city").as_string() == "Berlin",
              "Mistral [THINK] and [TOOL_CALLS] JSON array parser");

        // 4. Phi-3/4, GLM-4, Harmony detection & fallback warning + CLI override.
        const auto phi_tok = make_tok("phi3", "", "", {"<|system|>", "<|user|>", "<|assistant|>", "<|end|>"});
        check(phi_tok.chat_format() == ChatFormat::phi &&
              phi_tok.format_chat_messages({{"user", "hi"}}) == "<|user|>\nhi<|end|>\n<|assistant|>\n",
              "Phi-3/4 architecture+vocab inference when template missing");
        const auto glm_tok = make_tok("glm4", "", "", {"[gMASK]", "<sop>", "<|user|>", "<|assistant|>", "<think>", "</think>"});
        check(glm_tok.chat_format() == ChatFormat::glm &&
              glm_tok.format_chat_messages({{"user", "hi"}}).find("<|user|>\nhi<|assistant|>\n") != std::string::npos,
              "GLM-4 format inference");
        const auto recipient_tok = make_tok("muse_glimmer", "",
            "{{ '<|start|>assistant to=self<|message|><|eom|><|eot|>' }}", {});
        check(recipient_tok.chat_format() == ChatFormat::jinja,
              "Recipient-addressed templates keep embedded Jinja instead of Harmony");
        const auto strength = make_tok("custom", "", R"(
            {%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}
            {%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}
            {{- 'Reasoning strength: ' ~ reasoning_effort_map[reasoning_effort] -}}
            {{- '<|start|>assistant to=self<|message|><|eom|><|eot|>' -}})", {});
        const auto caps = reasoning_capabilities(strength);
        check(caps.at("efforts").dump(0) == R"(["low","medium","high","xhigh"])" &&
              !std::get<bool>(caps.at("supports_budget").val) && caps.at("default_effort").as_string() == "xhigh" &&
              reasoning_capabilities(recipient_tok).at("mode").as_string() == "none",
              "Only recipient templates with a strength map advertise effort control");
        for (const auto& [value, effort, number] : std::vector<std::array<std::string, 3>>{
                 {"", "xhigh", "512"}, {"low", "low", "8"}, {"medium", "medium", "32"},
                 {"high", "high", "256"}, {"xhigh", "xhigh", "512"}, {"minimal", "low", "8"},
                 {"max", "xhigh", "512"}, {"on", "xhigh", "512"}}) {
            const auto result = render_prompt(chat(value), strength);
            check(result.thinking_enabled && !result.open_thought &&
                  result.reasoning.at("effective_effort").as_string() == effort &&
                  result.text.starts_with("Reasoning strength: " + number + "<"),
                  "Recipient effort diagnostics agree with the rendered strength");
        }
        ServeBehaviorDefaults strength_default;
        strength_default.reasoning_effort = "medium";
        check(render_prompt(chat(), strength, {}, &strength_default).text.starts_with("Reasoning strength: 32<") &&
              render_prompt(chat("high"), strength, {}, &strength_default).text.starts_with("Reasoning strength: 256<"),
              "Recipient requests override server effort defaults");
        bool disabled_rejected = false;
        try { (void)render_prompt(chat("off"), strength); }
        catch (const std::invalid_argument&) { disabled_rejected = true; }
        check(disabled_rejected, "Recipient strength cannot be switched off");
        RecipientFilter recipients(recipient_tok.recipient_template());
        std::string visible;
        for (const auto piece : {" to", "=self", "<|message|>", "private", "<|start|>", "assistant to=user",
                                 "<|message|>", "still private", "<|eom|>", "<|start|>", "assistant to=unknown",
                                 "<|message|>", "discard", "<|eom|>", "<|start|>", "assistant", " to=commentary",
                                 "<|message|>", "progress", "<|eom|>", "<|start|>", "assistant", " to", "=user",
                                 "<|message|>", "Paris", "<|eot|>", "discard"})
            if (recipients.visible(piece)) visible += piece;
        check(visible == "progressParis", "Only complete public recipient messages reach the output");
        RecipientFilter direct(true);
        check(!direct.visible(" to=user") && !direct.visible("<|message|>") && direct.visible("ok") &&
              RecipientFilter(false).visible("raw"), "Direct answer and raw text remain visible");
        {
            const auto atem = make_tok("custom", "",
                "{{ '<|start|>assistant to=self<|message|><|eom|><|eot|><atem:function_calls>' }}", {});
            auto request = parse(R"({"messages":[{"role":"user","content":"weather"}],
                "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object",
                "properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}}]})");
            const auto prompt = render_prompt(request, atem);
            check(prompt.tool_syntax == ToolSyntax::atem, "Recipient template advertises ATEM");
            const std::string payload = R"(<atem:function_calls>
<atem:invoke name="lookup">
<atem:parameter name="city">Paris</atem:parameter>
<atem:parameter name="days">2</atem:parameter>
</atem:invoke>
</atem:function_calls>)";
            std::string public_text;
            std::vector<ToolCall> calls;
            auto send = [&](std::string_view name, std::string_view body) {
                ToolParser parser(request, prompt, [&](auto t) { public_text += t; },
                                  [&](ToolCall c) { calls.push_back(std::move(c)); });
                RecipientFilter filter(true, &parser);
                filter.visible(" to=");
                filter.visible(name);
                filter.visible("<|message|>");
                for (char c : body) {
                    std::string_view piece(&c, 1);
                    if (filter.visible(piece)) parser.push(piece);
                }
                filter.end_message();
                parser.finish();
            };
            send("self", payload);
            send("unknown", payload);
            send("lookup", payload.substr(0, payload.size() - 1));
            send("lookup", payload + "extra");
            send("lookup", std::string(payload).replace(payload.find("days"), 4, "city"));
            send("lookup", std::string(payload).replace(payload.find(">2<"), 3, ">bad<"));
            send("lookup", std::string(payload).replace(payload.find("lookup"), 6, "other"));
            send("user", payload);
            check(calls.empty() && public_text == payload, "Only complete addressed invocations become calls");
            send("lookup", payload);
            check(calls.size() == 1 && calls.front().name == "lookup" &&
                  calls.front().arguments.at("city").as_string() == "Paris" &&
                  calls.front().arguments.at("days").as_int() == 2, "ATEM parses typed parameters");
            request.choice = Choice::named;
            request.tool_name = "other";
            send("lookup", payload);
            check(calls.size() == 1, "Named tool choice does not redirect ATEM calls");
            request.choice = Choice::none;
            send("lookup", payload);
            check(calls.size() == 1, "Disabled tools stay disabled for ATEM");
        }
        const auto har_tok = make_tok("gptoss", "", "", {"<|start|>", "<|message|>", "<|channel|>", "<|end|>", "<|return|>"});
        check(har_tok.chat_format() == ChatFormat::harmony &&
              reasoning_capabilities(har_tok).at("efforts").dump(0) == R"(["low","medium","high"])",
              "Harmony format and effort levels");
        auto unknown_tok = make_tok("custom", "", "", {});
        check(unknown_tok.chat_format() == ChatFormat::plain && !unknown_tok.chat_template_warning().empty(),
              "Unknown model warns clearly on plain fallback");
        std::string ov_err;
        check(unknown_tok.set_chat_template_override("chatml", false, &ov_err) &&
              unknown_tok.chat_format() == ChatFormat::chatml && unknown_tok.chat_template_warning().empty(),
              "Explicit --chat-template override switches format and clears warning");

        // 5. Sandboxed C++20 Jinja2 engine (macros, namespace, loops, filters, tojson, custom .jinja file).
        const std::string jinja_src = R"jinja(
{%- macro tag(role, body) -%}<{{ role|upper }}>{{ body|trim }}</{{ role|upper }}>{%- endmacro -%}
{%- set ns = namespace(seen=0) -%}
{%- for m in messages -%}
{%- set ns.seen = ns.seen + 1 -%}
{{- tag(m.role, m.content) -}}
{%- if not loop.last %}\n{% endif -%}
{%- endfor -%}
{%- if add_generation_prompt and enable_thinking is defined and enable_thinking is true -%}<THINK>{%- endif -%}
)jinja";
        JsonObject jctx{
            {"messages", JsonArray{JsonObject{{"role", "user"}, {"content", "  hello  "}}}},
            {"add_generation_prompt", true},
            {"enable_thinking", true}};
        check(render_jinja_template(jinja_src, jctx) == "<USER>hello</USER><THINK>",
              "Jinja2 evaluator handles macros, namespace, loops, filters, and conditionals");
        const std::string jinja_adv = R"jinja(
{%- for m in items[::-1] -%}
{%- if m is not none and m.get('pos') is not none -%}{{ m.pos }}{%- endif -%}
{%- if loop.previtem and loop.previtem.pos != m.pos -%}-{%- endif -%}
{%- if loop.nextitem -%},{%- endif -%}
{%- endfor -%}|
{%- for x in items | sort(attribute='pos') -%}{{ x.tag }}{%- endfor -%}|
{{- (missing.get('x') if missing is mapping else 'ok') -}}
)jinja";
        JsonObject jadv_ctx{
            {"items", JsonArray{
                JsonObject{{"pos", 2}, {"tag", "b"}},
                JsonObject{{"pos", 1}, {"tag", "a"}},
                JsonObject{{"pos", 3}, {"tag", "c"}}}},
            {"missing", JsonValue(nullptr)}};
        check(render_jinja_template(jinja_adv, jadv_ctx) == "3,1-,2-|abc|ok",
              "Jinja2 evaluator handles negative slice step, loop.previtem/nextitem, |sort(attribute), and short-circuit");
        check(render_jinja_template(
                  "{{ ['b','B','a','b'] | unique | join(',') }}|"
                  "{{ ['b','B','a','b'] | unique(case_sensitive=true) | sort(case_sensitive=true) | join(',') }}|"
                  "{{ (items + items) | unique(false, 'tag') | map(attribute='pos') | join(',') }}|"
                  "{{ [true,1,1.0,0,false,'1',none,9007199254740992,9007199254740993] | unique | length }}", jadv_ctx) == "b,a|B,a,b|2,1,3|6",
              "Jinja unique preserves first occurrences and uses the requested comparison key");
        TestTempDirectory jtmp{"jinja_override"};
        const auto jfile = jtmp.dir / "custom.jinja";
        {
            std::ofstream jf(jfile, std::ios::binary);
            jf << "{%- for m in messages -%}[{{ m.role }}]{{ m.content }}{%- endfor -%}{% if add_generation_prompt %}[asst]{% endif %}";
        }
        check(unknown_tok.set_chat_template_override(jfile.string(), true, &ov_err) &&
              unknown_tok.chat_format() == ChatFormat::jinja &&
              unknown_tok.chat_template_source() == ChatTemplateSource::cli_file &&
              render_prompt(chat(), unknown_tok).text == "[user]Q[asst]",
              "--chat-template-file renders external Jinja template cleanly");

        // 6. Extended thinking controls, preserve_thinking/clear_thinking, server defaults, redacted_thinking & protocol-aware JSON.
        const auto ci_req = parse(R"({"messages":[{"role":"user","content":"Q"}],"reasoning_effort":"High"})");
        check(ci_req.generation.reasoning_effort == "high" && ci_req.generation.thinking_mode == ThinkingMode::enabled,
              "case-insensitive reasoning_effort normalization");
        const auto nt_req = parse(R"({"messages":[{"role":"user","content":"Q"}],"chat_template_kwargs":{"thinking_effort":"no_think"}})");
        check(nt_req.generation.reasoning_effort == "off" && nt_req.generation.thinking_mode == ThinkingMode::disabled,
              "no_think alias and chat_template_kwargs.thinking_effort");
        const auto chat_thinking_obj = parse(R"({"messages":[{"role":"user","content":"Q"}],"thinking":{"type":"enabled","budget_tokens":200}})");
        check(chat_thinking_obj.generation.thinking_mode == ThinkingMode::enabled && chat_thinking_obj.generation.thinking_budget == 200,
              "Anthropic-style thinking object accepted on OpenAI Chat");

        // Server CLI reasoning default vs client override.
        ServeBehaviorDefaults srv_think;
        srv_think.reasoning_effort = "low";
        const auto srv_default_prompt = render_prompt(chat(), qwen4, {}, &srv_think);
        check(srv_default_prompt.reasoning.at("effective_effort").as_string() == "low" &&
              srv_default_prompt.reasoning.at("source").as_string() == "server_cli",
              "server CLI reasoning_effort applies when request omits effort");
        const auto cli_override_prompt = render_prompt(chat("xhigh"), qwen4, {}, &srv_think);
        check(cli_override_prompt.reasoning.at("effective_effort").as_string() == "xhigh" &&
              cli_override_prompt.reasoning.at("source").as_string() == "effort",
              "client reasoning_effort wins over server CLI default");

        // preserve_thinking=false / clear_thinking=true strips assistant thoughts strictly before the last user message.
        const auto clear_req = parse(R"({
            "messages":[
                {"role":"user","content":"U1"},
                {"role":"assistant","reasoning_content":"OLD_THOUGHT","content":"A1"},
                {"role":"user","content":"U2"},
                {"role":"assistant","reasoning_content":"NEW_THOUGHT","content":"A2"}
            ],
            "chat_template_kwargs":{"clear_thinking":true}
        })");
        const auto clear_prompt = render_prompt(clear_req, qwen4);
        check(clear_prompt.text.find("OLD_THOUGHT") == std::string::npos &&
              clear_prompt.text.find("NEW_THOUGHT") != std::string::npos,
              "clear_thinking=true strips pre-last-user reasoning while retaining post-last-user reasoning");

        // Protocol-aware JSON thinking: DeepSeek keeps open_thought=true (think-aware JsonConstraint).
        const auto ds_json = render_prompt(parse(R"({"messages":[{"role":"user","content":"Q"}],"response_format":{"type":"json_object"}})"), ds_tok);
        check(ds_json.open_thought && ds_json.think_close_id >= 0,
              "DeepSeek retains native open thought with think-aware JSON constraint");

        // Anthropic redacted_thinking + OpenAI Chat array tool content accepted cleanly.
        const auto redacted = parse(R"({
            "messages":[
                {"role":"user","content":"hi"},
                {"role":"assistant","content":[{"type":"redacted_thinking","data":"abc"},{"type":"text","text":"ok"}]},
                {"role":"user","content":"next"}
            ]
        })", Protocol::messages);
        check(redacted.messages.size() == 3, "Anthropic redacted_thinking skipped cleanly without 400");
        const auto arr_tool = parse(R"({
            "messages":[
                {"role":"user","content":"go"},
                {"role":"assistant","content":null,"tool_calls":[{"type":"function","id":"t1","function":{"name":"f","arguments":"{}"}}]},
                {"role":"tool","tool_call_id":"t1","content":[{"type":"text","text":"part1"},{"type":"text","text":"part2"}]}
            ],
            "tools":[{"type":"function","function":{"name":"f"}}]
        })");
        check(std::get<ToolResult>(arr_tool.messages.back().content.front()).content == "part1part2",
              "OpenAI Chat array tool result content concatenated cleanly");

        // 7. Model behavior transparency summary & banner.
        const auto q4_summary = model_behavior_summary(qwen4);
        check(q4_summary.at("chat_format").as_string() == "chatml" &&
              q4_summary.at("template_kind").as_string() == "qwen4" &&
              q4_summary.at("tool_syntax").as_string() == "tagged_xml" &&
              q4_summary.at("effective_default_reasoning").as_string() == "high" &&
              q4_summary.at("sampling_defaults").as_object().at("temperature").as_double() == 1.0 &&
              format_behavior_banner(q4_summary).find("tools=tagged_xml") != std::string::npos,
              "model_behavior_summary and banner expose Qwen4 format, tools, reasoning, and sampling");
        const auto g4_summary = model_behavior_summary(gemma_tools_tok);
        check(g4_summary.at("tool_syntax").as_string() == "gemma4" &&
              g4_summary.at("sampling_defaults").as_object().at("top_k").as_int() == 64,
              "model_behavior_summary exposes Gemma4 native tool syntax and top_k=64");

        // 8. Safety guards: Jinja deep nesting, string repetition bounds, Gemma4 deep nesting, and non-silent Jinja error.
        {
            std::string deep_expr;
            for (int i = 0; i < 200; ++i) deep_expr += "(";
            deep_expr += "1";
            for (int i = 0; i < 200; ++i) deep_expr += ")";
            bool threw_depth = false;
            try { (void)render_jinja_template("{{ " + deep_expr + " }}", {}); }
            catch (const JinjaError&) { threw_depth = true; }
            check(threw_depth, "Jinja expression nesting guard prevents stack overflow");

            check(render_jinja_template("{{ 3 * 'ab' }}", {}) == "ababab",
                  "Jinja supports int * string repetition");
            bool threw_rep = false;
            try { (void)render_jinja_template("{{ 'abcdefgh' * 10000000 }}", {}); }
            catch (const JinjaError&) { threw_rep = true; }
            check(threw_rep, "Jinja string repetition rejects oversized output instead of silently clamping");

            // Malformed deeply nested Gemma4 tool call does not overflow the stack.
            std::string deep_g4 = "<|tool_call>call:get_weather";
            for (int i = 0; i < 200; ++i) deep_g4 += "{a:";
            for (int i = 0; i < 200; ++i) deep_g4 += "}";
            deep_g4 += "<tool_call|>";
            std::vector<ToolCall> nested_calls;
            ToolParser nested_parser(g4_req, g4_prompt, [](std::string_view) {},
                                     [&](ToolCall c) { nested_calls.push_back(std::move(c)); });
            nested_parser.push(deep_g4);
            nested_parser.finish();
            check(nested_calls.empty(), "Gemma4 deep nesting guard safely rejects pathological tool call");
        }
    }
}

}  // namespace fusionrt::test
