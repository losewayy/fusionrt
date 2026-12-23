#include "test_agent_reasoning.h"

#include <cmath>
#include <fstream>
#include <iostream>

namespace fusionrt::test {

void test_agent_protocols() {
    using namespace agent;
    auto check = [](bool value, const char* label) {
        if (!value) throw std::runtime_error(std::string("Agent protocol: ") + label);
    };
    auto parse = [](const char* json, Protocol protocol) {
        return parse_request(JsonValue::parse(json).as_object(), protocol);
    };
    auto chat = parse(R"({
        "messages":[{"role":"developer","content":[{"type":"text","text":"Be concise"}]},
            {"role":"user","content":"Calculate"},
            {"role":"assistant","tool_calls":[{"type":"function","id":"a","function":{"name":"calc","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"a","content":"391"}],
        "tools":[{"type":"function","function":{"name":"calc"}}],
        "tool_choice":{"type":"function","function":{"name":"calc"}},
        "stream_options":{"include_usage":true}
    })", Protocol::chat);
    check(chat.choice == Choice::named && chat.tool_name == "calc" && chat.generation.stream_usage &&
          chat.messages[0].role == Role::system && std::get<ToolResult>(chat.messages.back().content[0]).name == "calc",
          "Chat maps developer, named choice and tool result");
    const auto chat_replayed = parse(R"({
        "messages":[{"role":"system","content":"Be concise"},
            {"role":"user","content":"Calculate"},
            {"role":"assistant","reasoning_content":"hidden thought","content":"Checking",
             "tool_calls":[{"type":"function","id":"a","function":{"name":"calc","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"a","content":"391"}]
    })", Protocol::chat);
    const auto responses = parse(R"({"instructions":"Be concise","max_output_tokens":64,"input":[
        {"role":"user","content":[{"type":"input_text","text":"Calculate"}]},
        {"type":"reasoning","id":"rs_b","summary":[],"content":[{"type":"reasoning_text","text":"hidden thought"}]},
        {"type":"message","role":"assistant","content":[{"type":"output_text","text":"Checking"}]},
        {"type":"function_call","name":"calc","call_id":"b","arguments":"{}"},
        {"type":"function_call_output","call_id":"b","output":"391"}]})", Protocol::responses);
    check(responses.generation.max_tokens == 64 &&
          std::get<ToolResult>(responses.messages.back().content[0]).content == "391", "Responses input replay");
    const auto anthropic = parse(R"({"system":[{"type":"text","text":"Be concise"}],"messages":[
        {"role":"user","content":"Calculate"},
        {"role":"assistant","content":[{"type":"thinking","thinking":"hidden thought"},{"type":"text","text":"Checking"},
            {"type":"tool_use","name":"calc","id":"c","input":{}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"c","is_error":true,"content":"Unavailable"}]}
    ]})", Protocol::messages);
    check(std::get<ToolResult>(anthropic.messages.back().content[0]).is_error, "Messages preserves tool failure");
    BpeTokenizer tokenizer;
    tokenizer.init_byte_fallback();
    for (const auto* request : {&chat_replayed, &responses, &anthropic}) {
        const auto rendered = render_prompt(*request, tokenizer);
        check(request->messages.size() == 4 && request->messages[2].content.size() == 3 &&
              std::get<Thought>(request->messages[2].content[0]).text == "hidden thought" &&
              std::get<std::string>(request->messages[2].content[1]) == "Checking" &&
              std::holds_alternative<ToolCall>(request->messages[2].content[2]) &&
              rendered.text.find("<think>\nhidden thought\n</think>\nChecking\n<tool_call>") != std::string::npos &&
              rendered.text.find("<tool_response>") != std::string::npos,
              "Echoed reasoning replays thought before assistant text, tools and tool results");
    }
    {
        auto replay = [&](const std::string& args, Protocol protocol) {
            const auto body = protocol == Protocol::chat
                ? R"({"messages":[{"role":"assistant","tool_calls":[{"type":"function","id":"a","function":{"name":"calc","arguments":)" +
                  args + R"(}}]},{"role":"tool","tool_call_id":"a","content":"391"}]})"
                : R"({"input":[{"type":"function_call","name":"calc","call_id":"a","arguments":)" +
                  args + R"(},{"type":"function_call_output","call_id":"a","output":"391"}]})";
            return parse(body.c_str(), protocol);
        };
        for (auto protocol : {Protocol::chat, Protocol::responses}) {
            const auto direct = replay(R"({"values":[1,{"label":"深圳"}]})", protocol);
            const auto encoded = replay(R"("{\"values\":[1,{\"label\":\"深圳\"}]}")", protocol);
            check(render_prompt(direct, tokenizer).text == render_prompt(encoded, tokenizer).text &&
                  std::get<ToolResult>(direct.messages.back().content[0]).name == "calc",
                  "Object and string arguments replay identically");
            for (auto bad : {"null", "[]", "42", "\"[]\"", "\"{\""}) {
                try {
                    replay(bad, protocol);
                    check(false, "Invalid tool arguments accepted");
                } catch (const std::invalid_argument&) {
                }
            }
        }
    }
    bool rejected = false;
    try {
        parse(R"({"input":[{"type":"function_call_output","call_id":"other","output":"data"}]})", Protocol::responses);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "unknown result ID rejected");

    struct Frame {
        std::string event, data;
    };
    for (const auto protocol : {Protocol::chat, Protocol::responses, Protocol::messages}) {
        std::vector<Frame> frames;
        AgentResponse output(protocol, "sample", "model", 0, true, [&](std::string_view e, std::string_view d) {
            frames.push_back({std::string(e), std::string(d)});
            return true;
        });
        output.start(10, protocol == Protocol::messages ? 8 : 0);
        if (protocol != Protocol::messages) output.set_input_usage(10, 8);
        ToolParser parser(chat, {}, [&](std::string_view text) { output.text(text); },
                          [&](ToolCall call) { output.call(std::move(call)); });
        const std::string generated = "<think>secret</think>ok<tool_call>"
            R"({"name":"calc","arguments":{"text":"</tool_call>"}}</tool_call><tool_ca)";
        for (const char c : generated) parser.push(std::string_view(&c, 1));
        parser.finish();
        output.finish(Finish::stop, 5);
        const auto& blocks = output.result().output;
        check(blocks.size() == 3 && std::get<std::string>(blocks[0]) == "ok" &&
              std::get<ToolCall>(blocks[1]).arguments.at("text").as_string() == "</tool_call>" &&
              std::get<std::string>(blocks[2]) == "<tool_ca",
              "fragmented markup and quoted delimiters");
        const auto& id = std::get<ToolCall>(blocks[1]).id;
        const auto body = output.body().as_object();
        const auto& usage = body.at("usage").as_object();
        if (protocol == Protocol::chat) {
            const auto terminal = JsonValue::parse(frames[frames.size() - 2].data).as_object();
            check(usage.at("prompt_tokens").as_int() == 10 && usage.at("total_tokens").as_int() == 15 &&
                  terminal.at("usage").as_object().at("prompt_tokens_details").as_object().at("cached_tokens").as_int() == 8,
                  "Chat inclusive input and terminal cache usage");
            const auto& choice = body.at("choices").as_array()[0].as_object();
            const auto& message = choice.at("message").as_object();
            check(choice.at("finish_reason").as_string() == "tool_calls" && frames.back().data == "[DONE]" &&
                  message.at("tool_calls").as_array()[0].as_object().at("id").as_string() == id, "Chat completion");
        } else if (protocol == Protocol::responses) {
            const auto terminal = JsonValue::parse(frames.back().data).as_object();
            check(usage.at("input_tokens").as_int() == 10 &&
                  terminal.at("response").as_object().at("usage").as_object().at("input_tokens_details")
                      .as_object().at("cached_tokens").as_int() == 8, "Responses inclusive input and terminal cache usage");
            const auto& call = body.at("output").as_array()[1].as_object();
            check(frames.front().event == "response.created" && frames.back().event == "response.completed" &&
                  call.at("call_id").as_string() == id && call.at("id").as_string() != id, "Responses completion");
        } else {
            const auto start = JsonValue::parse(frames.front().data).as_object();
            const auto& starting_usage = start.at("message").as_object().at("usage").as_object();
            check(usage.at("input_tokens").as_int() == 2 && usage.at("cache_read_input_tokens").as_int() == 8 &&
                  starting_usage.at("input_tokens").as_int() == 2 && starting_usage.at("cache_read_input_tokens").as_int() == 8,
                  "Messages uncached input and cache hit at stream start");
            const auto& call = body.at("content").as_array()[1].as_object();
            check(frames.front().event == "message_start" && frames.back().event == "message_stop" &&
                  body.at("stop_reason").as_string() == "tool_use" && call.at("id").as_string() == id,
                  "Messages completion");
        }

        AgentResponse truncated(protocol, "truncated", "model", 0, false);
        truncated.start(10);
        ToolParser incomplete(chat, {}, [&](std::string_view text) { truncated.text(text); },
                              [&](ToolCall call) { truncated.call(std::move(call)); });
        const std::string tail = R"(<tool_call>{"name":"calc","arguments":{"value":)";
        incomplete.push(R"(<tool_call>{"name":"calc","arguments":{}}</tool_call>)");
        incomplete.push(tail);
        incomplete.finish();
        check(incomplete.truncated_call() && truncated.result().output.size() == 2 &&
              std::get<std::string>(truncated.result().output.back()) == tail, "Incomplete tool call must retain raw text");
        truncated.finish(Finish::truncated_tool_call, 5);
        const auto truncated_body = truncated.body().as_object();
        if (protocol == Protocol::chat)
            check(truncated_body.at("choices").as_array()[0].as_object().at("finish_reason").as_string() == "length",
                  "Chat tool truncation must finish with length");
        else if (protocol == Protocol::responses) {
            const auto& items = truncated_body.at("output").as_array();
            check(truncated_body.at("status").as_string() == "incomplete" &&
                  items.front().as_object().at("status").as_string() == "completed" &&
                  items.back().as_object().at("status").as_string() == "incomplete",
                  "Only the raw tail of a truncated tool call is incomplete");
        } else
            check(truncated_body.at("stop_reason").as_string() == "max_tokens", "Messages tool truncation must be max_tokens");
    }
    for (const bool reasoning : {false, true}) {
        JsonArray done;
        JsonObject terminal;
        AgentResponse partial(Protocol::responses, "limit", "model", 0, false,
            [&](std::string_view event, std::string_view data) {
                if (event == "response.output_item.done" || event == "response.incomplete") {
                    const auto frame = JsonValue::parse(std::string(data)).as_object();
                    if (event == "response.output_item.done") done.push_back(frame.at("item"));
                    else terminal = frame.at("response").as_object();
                }
                return true;
            });
        partial.start(10);
        if (reasoning) partial.thought("unfinished");
        else {
            partial.thought("done");
            partial.call({"", "calc", {}});
            partial.text("unfinished");
        }
        partial.finish(Finish::length, 5);
        const auto body = partial.body().as_object();
        check(done.size() == (reasoning ? 1u : 3u) && done.back().as_object().at("status").as_string() == "incomplete" &&
              JsonValue(done).dump(0) == terminal.at("output").dump(0) &&
              JsonValue(done).dump(0) == body.at("output").dump(0) &&
              body.at("incomplete_details").as_object().at("reason").as_string() == "max_output_tokens",
              "Truncated Responses items must agree across JSON, item.done and the terminal event");
        if (!reasoning)
            check(done[0].as_object().at("status").as_string() == "completed" &&
                  done[1].as_object().at("status").as_string() == "completed", "Preserve prior completed items");
    }
    for (const auto protocol : {Protocol::chat, Protocol::messages}) {
        const bool is_chat = protocol == Protocol::chat;
        for (const std::string_view tail : {"", "text", "thought"}) {
            std::vector<Frame> frames;
            AgentResponse limited(protocol, "limit", "model", 0, false,
                [&](std::string_view event, std::string_view data) {
                    frames.push_back({std::string(event), std::string(data)});
                    return true;
                });
            limited.start(10);
            limited.call({"", "calc", {}});
            if (tail == "text") limited.text("unfinished");
            if (tail == "thought") limited.thought("unfinished");
            limited.finish(Finish::length, 5);
            const auto body = limited.body().as_object();
            check(frames.size() >= 2 && (is_chat ? frames.back().data == "[DONE]" : frames.back().event == "message_stop"),
                  "Missing terminal frame after tool call");
            const auto terminal = JsonValue::parse(frames[frames.size() - 2].data).as_object();
            const auto reason = [&](const JsonObject& obj) {
                return is_chat ? obj.at("choices").as_array().front().as_object().at("finish_reason").as_string()
                               : obj.at("stop_reason").as_string();
            };
            const auto expected = tail.empty() ? (is_chat ? "tool_calls" : "tool_use")
                                               : (is_chat ? "length" : "max_tokens");
            check(reason(body) == expected && reason(is_chat ? terminal : terminal.at("delta").as_object()) == expected &&
                  limited.result().has_calls(),
                  "JSON and SSE must preserve the call and report truncation of any trailing block");
        }
    }
    AgentResponse boundary(Protocol::responses, "boundary", "model", 0, false);
    boundary.call({"", "calc", {}});
    boundary.finish(Finish::length, 5);
    check(boundary.body().as_object().at("status").as_string() == "completed",
          "A complete final tool call remains executable at the length limit");
    int count = 0;
    AgentPrompt llama;
    llama.tool_syntax = ToolSyntax::llama_json;
    ToolParser llama_parser(chat, llama, [](std::string_view) {}, [&](ToolCall) { ++count; });
    llama_parser.push(R"(<|python_tag|>{"name":"calc","parameters":{"number":391}})");
    llama_parser.finish();
    check(count == 1, "Llama native JSON tool call");
    AgentPrompt xml;
    xml.tool_syntax = ToolSyntax::tagged_xml;
    chat.tools.front().parameters = JsonValue::parse(R"({"properties":{
        "count":{"type":"integer"},"text":{"type":"string"},"options":{"type":["object","null"]},
        "enabled":{"type":"boolean"}}})").as_object();
    std::string plain;
    std::vector<ToolCall> calls;
    const auto on_text = [&](std::string_view v) { plain += v; };
    const auto on_call = [&](ToolCall c) { calls.push_back(std::move(c)); };
    ToolParser xml_parser(chat, xml, on_text, on_call);
    const std::string malformed = "<tool_call><function=calc><parameter=count>1.5</parameter></function></tool_call>";
    const std::string generated = malformed + "<tool_call>\n<function=calc>\n"
        "<parameter=text>\r\n  \"</tool_call>&lt;/parameter&gt; &amp;lt;\r\n</parameter>\n"
        "<parameter=count>391</parameter><parameter=enabled>true</parameter>"
        "<parameter=options>{\"nested\":[false,2]}</parameter></function>\n</tool_call>"
        R"(<tool_call>{"name":"calc","arguments":{}}</tool_call>)";
    for (const char c : generated) xml_parser.push(std::string_view(&c, 1));
    xml_parser.finish();
    check(calls.size() == 2 && plain == malformed && !xml_parser.truncated_call(), "XML failure recovery and tagged JSON fallback");
    const auto& args = calls.front().arguments;
    check(args.at("text").as_string() == "  \"</tool_call></parameter> &lt;" && args.at("count").is_int() &&
          args.at("count").as_int() == 391 && std::get<bool>(args.at("enabled").val) &&
          args.at("options").as_object().at("nested").as_array()[1].as_int() == 2, "XML framing and typed values");
    xml.call_prefix = "<tool_call>\n<function=calc>\n";
    plain.clear();
    const std::string broken_tail = "<parameter=text>incomplete";
    ToolParser forced(chat, xml, on_text, on_call);
    forced.push(broken_tail);
    forced.finish();
    check(forced.truncated_call() && calls.size() == 2 && plain == broken_tail, "XML truncation excludes injected prefix");
    ToolParser named(chat, xml, on_text, on_call);
    named.push("</function></tool_call>");
    named.finish();
    check(calls.size() == 3 && calls.back().arguments.empty(), "Forced XML zero-argument tool");
    {
        // Strata-inspired ToolParser resilience: code-fence isolation, quoted
        // </parameter> inside file edits, unambiguous MCP alias, drifted openers,
        // <arguments> JSON body, anyOf + Python booleans.
        AgentRequest rec_req;
        rec_req.tools.push_back({"mcp__fs__edit", "", JsonValue::parse(
            R"({"type":"object","properties":{"content":{"type":"string"},"flag":{"anyOf":[{"type":"boolean"},{"type":"null"}]}}})").as_object()});
        AgentPrompt rec_prompt;
        rec_prompt.tool_syntax = ToolSyntax::tagged_xml;
        rec_prompt.reasoning_template = ReasoningTemplate::qwen4;
        std::vector<ToolCall> rec_calls;
        std::string rec_plain;
        ToolParser rec_parser(rec_req, rec_prompt,
            [&](std::string_view s) { rec_plain += s; },
            [&](ToolCall c) { rec_calls.push_back(std::move(c)); });
        const std::string payload =
            "Example:\n```xml\n<tool_call>\n<function=mcp__fs__edit><parameter=content>ignored</parameter></function>\n</tool_call>\n```\n"
            "<tool_call>\n<function:mcp_fs_edit>\n"
            "<parameter=content>\nline1\n</parameter>\nline2\n</parameter>\n"
            "<parameter=flag>True</parameter>\n"
            "</tool_call>"
            "<tool_call>\n<=functions.mcp__fs__edit>\n<arguments>{\"content\":\"via_args\"}</arguments></function>\n</tool_call>";
        for (size_t i = 0; i < payload.size(); i += 7)
            rec_parser.push(std::string_view(payload).substr(i, std::min<size_t>(7, payload.size() - i)));
        rec_parser.finish();
        check(rec_calls.size() == 2 && !rec_parser.truncated_call(), "ToolParser recovery call count");
        check(rec_calls[0].name == "mcp__fs__edit" &&
              rec_calls[0].arguments.at("content").as_string() == "line1\n</parameter>\nline2" &&
              rec_calls[0].arguments.at("flag").is_bool() && std::get<bool>(rec_calls[0].arguments.at("flag").val),
              "ToolParser quoted </parameter>, alias, missing </function>, and anyOf Python bool");
        check(rec_calls[1].name == "mcp__fs__edit" &&
              rec_calls[1].arguments.at("content").as_string() == "via_args",
              "ToolParser <=functions.NAME> and <arguments> recovery");
        check(rec_plain.find("<tool_call>") != std::string::npos, "Code-fenced <tool_call> must stay literal text");
    }
    {
        // A named choice must not turn another declared tool into an alias.
        auto req = parse(R"({
            "messages":[{"role":"user","content":"Edit"}],
            "tools":[{"type":"function","function":{"name":"mcp__fs__edit"}},
                     {"type":"function","function":{"name":"mcp_fs_edit"}}],
            "tool_choice":{"type":"function","function":{"name":"mcp__fs__edit"}},
            "parallel_tool_calls":false
        })", Protocol::chat);
        const auto parse_calls = [&](ToolSyntax syntax, std::string_view payload, bool stream) {
            AgentPrompt prompt;
            prompt.tool_syntax = syntax;
            std::vector<ToolCall> parsed;
            ToolParser parser(req, prompt, [](std::string_view) {},
                              [&](ToolCall call) { parsed.push_back(std::move(call)); });
            if (stream) {
                for (char c : payload) parser.push(std::string_view(&c, 1));
            } else parser.push(payload);
            parser.finish();
            return parsed;
        };
        constexpr std::string_view other =
            R"(<tool_call>{"name":"mcp_fs_edit","arguments":{"id":1}}</tool_call>)";
        constexpr std::string_view alias =
            "<tool_call><function=mcp.fs.edit><parameter=id>2</parameter></function></tool_call>";
        constexpr std::string_view batch =
            R"([TOOL_CALLS][{"name":"mcp_fs_edit","arguments":{"id":1}},{"name":"mcp__fs__edit","arguments":{"id":3}}])";
        for (bool stream : {false, true}) {
            check(parse_calls(ToolSyntax::tagged_json, other, stream).empty(),
                  "Named choice redirected a different declared tool");
            check(parse_calls(ToolSyntax::tagged_xml, alias, stream).empty(),
                  "Named choice hid an ambiguous alias");
            const auto parsed = parse_calls(ToolSyntax::mistral, batch, stream);
            check(parsed.size() == 1 && parsed.front().name == req.tool_name &&
                  parsed.front().arguments.at("id").as_int() == 3,
                  "Rejected tool consumed the single-call allowance");
        }
        req.choice = Choice::automatic;
        const auto exact = parse_calls(ToolSyntax::tagged_json, other, true);
        check(exact.size() == 1 && exact.front().name == "mcp_fs_edit", "Exact tool name lost to alias");
        req.choice = Choice::named;
        req.tools.pop_back();
        const auto recovered = parse_calls(ToolSyntax::tagged_xml, alias, true);
        check(recovered.size() == 1 && recovered.front().name == req.tool_name,
              "Named choice lost unique alias recovery");

        for (auto protocol : {Protocol::chat, Protocol::responses}) {
            req = parse(protocol == Protocol::chat ? R"({
                "messages":[{"role":"user","content":"Edit"}],
                "tools":[{"type":"function","function":{"name":"mcp__fs__edit"}},
                         {"type":"function","function":{"name":"mcp_fs_edit"}}],
                "tool_choice":{"type":"allowed_tools","allowed_tools":{"mode":"auto",
                    "tools":[{"type":"function","function":{"name":"mcp__fs__edit"}}]}}
            })" : R"({
                "input":"Edit",
                "tools":[{"type":"function","name":"mcp__fs__edit"},{"type":"function","name":"mcp_fs_edit"}],
                "tool_choice":{"type":"allowed_tools","mode":"required",
                    "tools":[{"type":"function","name":"mcp__fs__edit"}]}
            })", protocol);
            check(req.choice == (protocol == Protocol::chat ? Choice::automatic : Choice::required) &&
                  req.tools.size() == 1 && req.tools.front().name == "mcp__fs__edit",
                  "Only allowed declarations should reach the template");
            check(parse_calls(ToolSyntax::tagged_json, other, true).empty() &&
                  parse_calls(ToolSyntax::tagged_xml, alias, false).empty(),
                  "An excluded function must not resolve to an allowed alias");
            const auto permitted = parse_calls(ToolSyntax::mistral, batch, true);
            check(permitted.size() == 1 && permitted.front().arguments.at("id").as_int() == 3,
                  "Only the exact allowed invocation should be published");
        }
        for (auto invalid : {
                 R"({"mode":"required","tools":[]})",
                 R"({"mode":"auto","tools":[{"type":"function","name":"missing"}]})",
                 R"({"mode":"auto","tools":[{"type":"web_search","name":"edit"}]})",
                 R"({"mode":"none","tools":[{"type":"function","name":"edit"}]})"}) {
            auto policy = JsonValue::parse(invalid).as_object();
            policy["type"] = "allowed_tools";
            auto body = JsonValue::parse(R"({"input":"Edit","tools":[{"type":"function","name":"edit"}]})").as_object();
            body["tool_choice"] = std::move(policy);
            bool failed = false;
            try { (void)parse_request(body, Protocol::responses); }
            catch (const std::invalid_argument&) { failed = true; }
            check(failed, "Invalid allowed_tools policy must fail before generation");
        }
    }
    std::cout << "[agent] Request replay, tool extraction, and SSE completion passed\n";
}

static void test_model_behavior_and_jinja_edge_cases() {
    using namespace agent;
    const auto check = [](bool ok, const char* label) {
        if (!ok) throw std::runtime_error(std::string("Model behavior/Jinja edge case: ") + label);
    };
    const auto parse = [](const char* json, Protocol protocol = Protocol::chat) {
        return parse_request(JsonValue::parse(json).as_object(), protocol);
    };
    auto make_family_tok = [](std::string arch, std::string pre, std::string tmpl,
                              std::vector<std::string> specials,
                              uint32_t bos_id = 1, uint32_t eos_id = 2,
                              std::map<std::string, GgufMetaValue> extra_meta = {}) {
        TestTempDirectory tmp{"model_edge"};
        const auto path = (tmp.dir / "m.gguf").string();
        std::vector<std::string> tokens = std::move(specials);
        for (int b = 33; b <= 126; ++b) tokens.emplace_back(1, static_cast<char>(b));
        std::map<std::string, GgufMetaValue> meta{
            {"general.architecture", std::move(arch)},
            {"tokenizer.ggml.model", std::string(pre == "gemma4" ? "gemma4" : "gpt2")},
            {"tokenizer.ggml.pre", std::move(pre)},
            {"tokenizer.ggml.tokens", std::move(tokens)},
            {"tokenizer.ggml.bos_token_id", bos_id},
            {"tokenizer.ggml.eos_token_id", eos_id},
            {"tokenizer.chat_template", std::move(tmpl)},
        };
        for (auto& [k, v] : extra_meta) meta[k] = std::move(v);
        GgufFile gguf;
        BpeTokenizer tok;
        std::string err;
        if (!GgufFile::write_v3(path, meta, {}, &err) || !gguf.load(path, &err) || !tok.load_from_gguf(gguf))
            throw std::runtime_error("Family edge fixture failed: " + err);
        return tok;
    };

    // 1. Partial sampling metadata & partial request override coverage.
    {
        // Partial metadata (top_p / min_p / top_k without temperature) on unknown & omitted architectures.
        {
            ModelSamplingDefaults top_p_unknown;
            top_p_unknown.architecture = "future_arch_v2";
            top_p_unknown.top_p = 0.88f;
            SamplingParams s_off, s_think;
            AgentPrompt p_think;
            p_think.thinking_enabled = true;
            const auto r_off = apply_sampling_defaults(s_off, {}, {}, top_p_unknown);
            const auto r_think = apply_sampling_defaults(s_think, {}, p_think, top_p_unknown);
            check(std::abs(s_off.temperature - 0.7f) < 1e-4f && std::abs(s_off.top_p - 0.88f) < 1e-4f &&
                  s_off.top_k == 40 && std::abs(s_off.min_p - 0.05f) < 1e-4f && r_off.source == "model_metadata",
                  "Unknown arch top_p-only metadata fills non-thinking fallback cleanly");
            check(std::abs(s_think.temperature - 0.6f) < 1e-4f && std::abs(s_think.top_p - 0.88f) < 1e-4f &&
                  s_think.top_k == 40 && std::abs(s_think.min_p - 0.0f) < 1e-4f && r_think.source == "model_metadata",
                  "Unknown arch top_p-only metadata adapts temperature and min_p when thinking is enabled");

            ModelSamplingDefaults top_p_omitted_arch;
            top_p_omitted_arch.top_p = 0.9f;
            SamplingParams s_syn;
            apply_sampling_defaults(s_syn, {}, {}, top_p_omitted_arch);
            check(std::abs(s_syn.temperature - 0.7f) < 1e-4f && std::abs(s_syn.top_p - 0.9f) < 1e-4f,
                  "Omitted-arch top_p-only metadata still avoids greedy collapse");

            ModelSamplingDefaults min_p_only;
            min_p_only.architecture = "future_arch_v2";
            min_p_only.min_p = 0.08f;
            SamplingParams s_minp;
            apply_sampling_defaults(s_minp, {}, {}, min_p_only);
            check(std::abs(s_minp.temperature - 0.7f) < 1e-4f && std::abs(s_minp.min_p - 0.08f) < 1e-4f &&
                  std::abs(s_minp.top_p - 0.95f) < 1e-4f && s_minp.top_k == 40,
                  "min_p-only metadata avoids greedy collapse and preserves min_p");

            ModelSamplingDefaults explicit_zero_temp;
            explicit_zero_temp.architecture = "future_arch_v2";
            explicit_zero_temp.temperature = 0.0f;
            explicit_zero_temp.top_p = 0.9f;
            SamplingParams s_zero;
            apply_sampling_defaults(s_zero, {}, {}, explicit_zero_temp);
            check(s_zero.temperature == 0.0f && std::abs(s_zero.top_p - 0.9f) < 1e-4f,
                  "Explicit metadata temperature=0.0 is preserved without fallback overwrite");

            // Model-metadata greedy (temperature<=0 or do_sample=false) suppresses default preset penalties
            // while preserving explicit metadata or request overrides.
            ModelSamplingDefaults qwen_zero;
            qwen_zero.architecture = "qwen35";
            qwen_zero.temperature = 0.0f;
            SamplingParams s_qz;
            apply_sampling_defaults(s_qz, {}, p_think, qwen_zero);
            check(s_qz.temperature == 0.0f && s_qz.presence_penalty == 0.0f && s_qz.repeat_penalty == 1.0f,
                  "Metadata temperature=0.0 suppresses Qwen3.5 thinking preset presence_penalty=1.5");

            ModelSamplingDefaults qwen_zero_meta_pres = qwen_zero;
            qwen_zero_meta_pres.presence_penalty = 0.4f;
            SamplingParams s_qzm;
            apply_sampling_defaults(s_qzm, {}, p_think, qwen_zero_meta_pres);
            check(s_qzm.temperature == 0.0f && std::abs(s_qzm.presence_penalty - 0.4f) < 1e-4f &&
                  s_qzm.repeat_penalty == 1.0f,
                  "Metadata temperature=0.0 preserves explicit metadata presence_penalty");

            const auto pres_req = JsonValue::parse(R"({"presence_penalty":0.6})").as_object();
            auto s_qzr = parse_generation(pres_req, "max_tokens").sampling;
            apply_sampling_defaults(s_qzr, pres_req, p_think, qwen_zero);
            check(s_qzr.temperature == 0.0f && std::abs(s_qzr.presence_penalty - 0.6f) < 1e-4f &&
                  s_qzr.repeat_penalty == 1.0f,
                  "Metadata temperature=0.0 preserves explicit request presence_penalty override");

            ModelSamplingDefaults qwen_no_sample;
            qwen_no_sample.architecture = "qwen35";
            qwen_no_sample.do_sample = false;
            SamplingParams s_qns;
            s_qns.presence_penalty = 0.8f;
            s_qns.repeat_penalty = 1.2f;
            apply_sampling_defaults(s_qns, {}, p_think, qwen_no_sample);
            check(s_qns.temperature == 0.0f && s_qns.presence_penalty == 0.0f && s_qns.repeat_penalty == 1.0f,
                  "Metadata do_sample=false suppresses default penalties");

            ModelSamplingDefaults qwen_no_sample_meta = qwen_no_sample;
            qwen_no_sample_meta.presence_penalty = 0.3f;
            qwen_no_sample_meta.repeat_penalty = 1.1f;
            SamplingParams s_qnsm;
            apply_sampling_defaults(s_qnsm, {}, p_think, qwen_no_sample_meta);
            check(s_qnsm.temperature == 0.0f && std::abs(s_qnsm.presence_penalty - 0.3f) < 1e-4f &&
                  std::abs(s_qnsm.repeat_penalty - 1.1f) < 1e-4f,
                  "Metadata do_sample=false preserves explicit metadata penalties");

            ModelSamplingDefaults qwen2_zero;
            qwen2_zero.architecture = "qwen2";
            qwen2_zero.temperature = 0.0f;
            SamplingParams s_q2z;
            apply_sampling_defaults(s_q2z, {}, {}, qwen2_zero);
            check(s_q2z.temperature == 0.0f && s_q2z.repeat_penalty == 1.0f,
                  "Metadata temperature=0.0 suppresses Qwen2 preset repeat_penalty=1.05");
        }

        // Partial HTTP request (top_p without temperature) across all 6 target families.
        struct FamilyPartialCase {
            const char* arch;
            bool thinking;
            float expected_temp;
            int expected_top_k;
        };
        const auto partial_req_body = JsonValue::parse(R"({"top_p":0.85})").as_object();
        for (const auto& fc : std::array<FamilyPartialCase, 6>{{
                 {"gemma4", false, 1.0f, 64},
                 {"deepseek_v4", true, 1.0f, 0},
                 {"llama", false, 0.6f, 0},
                 {"mistral", false, 0.7f, 0},
                 {"phi3", false, 0.7f, 0},
                 {"glm_moe_dsa", true, 1.0f, 0},
             }}) {
            ModelSamplingDefaults m;
            m.architecture = fc.arch;
            AgentPrompt p;
            p.thinking_enabled = fc.thinking;
            auto s = parse_generation(partial_req_body, "max_tokens").sampling;
            const auto res = apply_sampling_defaults(s, partial_req_body, p, m);
            check(std::abs(s.temperature - fc.expected_temp) < 1e-4f && std::abs(s.top_p - 0.85f) < 1e-4f &&
                  s.top_k == fc.expected_top_k && res.source == "request+family_preset",
                  "Partial client top_p request preserves each family's native temperature");
        }

        // Server CLI partial override (top_p without temperature) preserves family temperature.
        {
            ServeBehaviorDefaults srv;
            srv.top_p = 0.92f;
            ModelSamplingDefaults llama_m;
            llama_m.architecture = "llama";
            SamplingParams s;
            const auto res = apply_sampling_defaults(s, {}, {}, llama_m, &srv);
            check(std::abs(s.temperature - 0.6f) < 1e-4f && std::abs(s.top_p - 0.92f) < 1e-4f &&
                  res.source == "server_cli",
                  "Server CLI partial top_p override preserves family temperature");
        }

        // GLM4 & DeepSeek2 thinking-off mode switch overrides thinking metadata with non-thinking preset.
        {
            ModelSamplingDefaults glm_meta;
            glm_meta.architecture = "glm4";
            glm_meta.temperature = 1.0f;
            AgentPrompt glm_off;
            glm_off.reasoning_template = ReasoningTemplate::glm;
            glm_off.thinking_enabled = false;
            SamplingParams s_glm;
            const auto r_glm = apply_sampling_defaults(s_glm, {}, glm_off, glm_meta);
            check(std::abs(s_glm.temperature - 0.7f) < 1e-4f && r_glm.source == "family_preset",
                  "GLM4 disabling thinking switches away from thinking metadata to 0.7 preset");

            ModelSamplingDefaults ds_meta;
            ds_meta.architecture = "deepseek2";
            ds_meta.temperature = 0.6f;
            AgentPrompt ds_off;
            ds_off.reasoning_template = ReasoningTemplate::deepseek;
            ds_off.thinking_enabled = false;
            SamplingParams s_ds;
            const auto r_ds = apply_sampling_defaults(s_ds, {}, ds_off, ds_meta);
            check(std::abs(s_ds.temperature - 0.7f) < 1e-4f && r_ds.source == "family_preset",
                  "DeepSeek2 disabling thinking switches away from thinking metadata to 0.7 preset");
        }

        // HF generation_config.json with top_p only (no temperature) loaded from disk avoids greedy collapse.
        {
            TestTempDirectory hf_partial{"hf_partial_top_p"};
            auto write_file = [](const std::filesystem::path& p, std::string_view body) {
                std::ofstream out(p, std::ios::binary);
                out.write(body.data(), static_cast<std::streamsize>(body.size()));
            };
            write_file(hf_partial.dir / "tokenizer.json", R"({
                "version":"1.0",
                "added_tokens":[{"id":0,"content":"<|begin_of_text|>","special":true},{"id":1,"content":"<|eot_id|>","special":true}],
                "model":{"type":"BPE","vocab":{"<|begin_of_text|>":0,"<|eot_id|>":1,"hi":2},"merges":[]}
            })");
            write_file(hf_partial.dir / "config.json", R"({"model_type":"custom_unseen_llm","eos_token_id":1})");
            write_file(hf_partial.dir / "generation_config.json", R"({"top_p":0.91})");
            BpeTokenizer tok;
            std::string err;
            check(tok.load_from_json((hf_partial.dir / "tokenizer.json").string(), &err), "HF partial fixture loads");
            SamplingParams s;
            const auto res = apply_sampling_defaults(s, {}, {}, tok.sampling_defaults());
            check(std::abs(s.temperature - 0.7f) < 1e-4f && std::abs(s.top_p - 0.91f) < 1e-4f &&
                  s.top_k == 40 && res.source == "model_metadata",
                  "HF generation_config.json with top_p only resolves non-greedy fallback");
        }
    }

    // 2. Multi-family native protocol, forced-tool, and reasoning edge cases (Gemma4, DeepSeek-V4, Llama3, Mistral, Phi, GLM).
    {
        // Gemma4: thinking + system + tools + parallel <|tool_call> + named forced tool + error tool_response.
        const auto gemma_tok = make_family_tok("gemma4", "gemma4", "<|turn>model\n",
            {"<pad>", "<bos>", "<turn|>", "<|turn>", "<|think|>", "<|channel>", "<channel|>",
             "<|tool>", "<tool|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>", "<|\"|>", "<eos>"});
        check(gemma_tok.is_end_of_generation(gemma_tok.token_id("<eos>")) &&
              gemma_tok.is_end_of_generation(gemma_tok.token_id("<turn|>")) &&
              gemma_tok.is_end_of_generation(gemma_tok.token_id("<|tool_response>")) &&
              !gemma_tok.is_end_of_generation(gemma_tok.token_id("<tool_call|>")) &&
              !gemma_tok.is_end_of_generation(gemma_tok.token_id("<tool_response|>")),
              "Gemma4 stops before tool results without cutting off parallel calls");
        const auto g4_req = parse(R"({
            "messages":[
                {"role":"system","content":"Be precise."},
                {"role":"user","content":"Check weather and time"},
                {"role":"assistant","content":null,"tool_calls":[
                    {"type":"function","id":"c1","function":{"name":"weather","arguments":"{\"city\":\"Paris, FR\"}"}},
                    {"type":"function","id":"c2","function":{"name":"clock","arguments":"{\"tz\":\"UTC\"}"}}
                ]},
                {"role":"tool","tool_call_id":"c1","content":"{\"temp\":21}"},
                {"role":"tool","tool_call_id":"c2","content":"12:00"}
            ],
            "tools":[
                {"type":"function","function":{"name":"weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}},
                {"type":"function","function":{"name":"clock","description":"Get time","parameters":{"type":"object","properties":{"tz":{"type":"string"}}}}}
            ],
            "enable_thinking":true
        })");
        const auto g4_prompt = render_prompt(g4_req, gemma_tok);
        check(g4_prompt.text.starts_with("<|turn>system\n<|think|>\nBe precise.") &&
              g4_prompt.text.find("<|tool>declaration:weather") != std::string::npos &&
              g4_prompt.text.find("<|tool_response>response:weather{temp:21}<tool_response|>"
                                  "<|tool_response>response:clock{value:<|\"|>12:00<|\"|>}<tool_response|>") != std::string::npos,
              "Gemma4 merges thinking tag, system prompt, tools, and consecutive tool responses");

        auto g4_image = g4_req;
        std::get<ToolResult>(g4_image.messages.back().content.front()).images.push_back({0, {}});
        try {
            (void)render_prompt(g4_image, gemma_tok);
            throw std::runtime_error("Gemma4 silently discarded a tool image");
        } catch (const std::invalid_argument&) {}

        auto g4_named = g4_req;
        g4_named.choice = Choice::named;
        g4_named.tool_name = "weather";
        const auto g4_named_prompt = render_prompt(g4_named, gemma_tok);
        check(!g4_named_prompt.open_thought &&
              g4_named_prompt.text.ends_with("<|tool_call>call:weather{"),
              "Gemma4 named tool_choice disables thinking and prefills call prefix");
        std::vector<ToolCall> g4_calls;
        ToolParser g4_named_parser(g4_named, g4_named_prompt, [](std::string_view) {},
                                   [&](ToolCall c) { g4_calls.push_back(std::move(c)); });
        g4_named_parser.push("city:<|\"|>Lyon, FR: 69000<|\"|>}<tool_call|>");
        g4_named_parser.finish();
        check(g4_calls.size() == 1 && g4_calls[0].name == "weather" &&
              g4_calls[0].arguments.at("city").as_string() == "Lyon, FR: 69000",
              "Gemma4 named forced-tool parser handles commas/colons inside <|\"> strings");

        const auto reject_gemma = [&](std::string_view tail, bool truncated) {
            std::string fallback;
            ToolParser parser(g4_named, g4_named_prompt, [&](auto text) { fallback += text; },
                              [&](ToolCall) { check(false, "Gemma4 must not publish an unfinished or ambiguous call"); });
            for (const char c : tail) parser.push(std::string_view(&c, 1));
            parser.finish();
            check(parser.truncated_call() == truncated && fallback == tail,
                  "Gemma4 preserves the generated tail without the forced prefix");
        };
        reject_gemma(R"(city:"Lyon"})", true);
        reject_gemma(R"(city:"Lyon","city":"Paris"}<tool_call|>)", false);
        reject_gemma(R"(args:{a:1,a:2}}<tool_call|>)", false);
        reject_gemma("city:1,   <tool_call|>", false);

        // DeepSeek-V4: forced tool must NOT inject tool prefix into open <think>\n; disabling thinking enables forced prefix.
        const auto dsv4_tok = make_family_tok("deepseek_v4", "deepseek-v3",
            "{{ '<\xef\xbd\x9c" "User\xef\xbd\x9c><\xef\xbd\x9c" "Assistant\xef\xbd\x9c><think>' }}",
            {"<pad>", "<\xef\xbd\x9c" "begin\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>",
             "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>",
             "<\xef\xbd\x9c" "User\xef\xbd\x9c>", "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>",
             "<think>", "</think>",
             "<\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "begin\xef\xbd\x9c>",
             "<\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "end\xef\xbd\x9c>",
             "<\xef\xbd\x9c" "tool\xe2\x96\x81" "call\xe2\x96\x81" "begin\xef\xbd\x9c>",
             "<\xef\xbd\x9c" "tool\xe2\x96\x81" "call\xe2\x96\x81" "end\xef\xbd\x9c>",
             "<\xef\xbd\x9c" "tool\xe2\x96\x81" "sep\xef\xbd\x9c>"});
        const auto ds_req_open = parse(R"({
            "messages":[{"role":"user","content":"Run lookup"}],
            "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],
            "tool_choice":{"type":"function","function":{"name":"lookup"}}
        })");
        const auto ds_open_prompt = render_prompt(ds_req_open, dsv4_tok);
        check(ds_open_prompt.open_thought && ds_open_prompt.call_prefix.empty() &&
              ds_open_prompt.text.ends_with("<\xef\xbd\x9c" "Assistant\xef\xbd\x9c><think>\n"),
              "DeepSeek-V4 open thought never injects forced tool prefix inside <think>");
        const auto ds_req_off = parse(R"({
            "messages":[{"role":"user","content":"Run lookup"}],
            "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],
            "tool_choice":{"type":"function","function":{"name":"lookup"}},
            "enable_thinking":false
        })");
        const auto ds_off_prompt = render_prompt(ds_req_off, dsv4_tok);
        check(!ds_off_prompt.open_thought && !ds_off_prompt.call_prefix.empty() &&
              ds_off_prompt.text.find("<think>\n\n</think>\n<\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "begin\xef\xbd\x9c>") != std::string::npos,
              "DeepSeek-V4 with thinking explicitly disabled injects forced tool prefix after closed thought");
        std::vector<ToolCall> ds_calls;
        ToolParser ds_forced_parser(ds_req_off, ds_off_prompt, [](std::string_view) {},
                                    [&](ToolCall c) { ds_calls.push_back(std::move(c)); });
        ds_forced_parser.push("{\"id\":7}\n```<\xef\xbd\x9c" "tool\xe2\x96\x81" "call\xe2\x96\x81" "end\xef\xbd\x9c>"
                              "<\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "end\xef\xbd\x9c>");
        ds_forced_parser.finish();
        check(ds_calls.size() == 1 && ds_calls[0].name == "lookup" && ds_calls[0].arguments.at("id").as_int() == 7,
              "DeepSeek-V4 forced-tool continuation parses cleanly");

        // Llama3: Cutting Knowledge Date + tools_in_user_message + ipython tool replay + <|python_tag|> call.
        const auto llama3_tok = make_family_tok("llama", "llama-bpe",
            "<|start_header_id|> Cutting Knowledge Date: December 2023 tools_in_user_message",
            {"<pad>", "<|begin_of_text|>", "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>", "<|python_tag|>"});
        const auto l3_req = parse(R"({
            "messages":[
                {"role":"user","content":"Find docs"},
                {"role":"assistant","content":null,"tool_calls":[{"type":"function","id":"t1","function":{"name":"search","arguments":"{\"q\":\"kv\"}"}}]},
                {"role":"tool","tool_call_id":"t1","content":"line1\n\"ok\""}
            ],
            "tools":[{"type":"function","function":{"name":"search","description":"Search","parameters":{"type":"object"}}}]
        })");
        const auto l3_prompt = render_prompt(l3_req, llama3_tok);
        check(llama3_tok.chat_format() == ChatFormat::llama && l3_prompt.tool_syntax == ToolSyntax::llama_json &&
              l3_prompt.text.find("Environment: ipython\nCutting Knowledge Date: December 2023") != std::string::npos &&
              l3_prompt.text.find("<|start_header_id|>user<|end_header_id|>\n\nGiven the following functions") != std::string::npos &&
              l3_prompt.text.find("<|start_header_id|>ipython<|end_header_id|>\n\n\"line1\\n\\\"ok\\\"\"<|eot_id|>") != std::string::npos,
              "Llama3 injects Environment: ipython, places tools in user turn, and JSON-escapes ipython tool results");
        std::vector<ToolCall> l3_calls;
        ToolParser l3_parser(l3_req, l3_prompt, [](std::string_view) {}, [&](ToolCall c) { l3_calls.push_back(std::move(c)); });
        l3_parser.push("<|python_tag|>{\"name\":\"search\",\"parameters\":{\"q\":\"rope\"}}");
        l3_parser.finish();
        check(l3_calls.size() == 1 && l3_calls[0].name == "search" && l3_calls[0].arguments.at("q").as_string() == "rope",
              "Llama3 <|python_tag|> function call parses parameters cleanly");

        // Mistral: Devstral name[ARGS]{...} sequential calls + stringified JSON array arguments.
        const auto mis_tok = make_family_tok("mistral", "tekken", "[INST] [/INST] [TOOL_CALLS]",
            {"<pad>", "<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
             "[THINK]", "[/THINK]", "[TOOL_CALLS]"});
        {
            // Same function, non-lexical IDs, opposite completion order.
            auto parallel = parse(R"({"input":[
                {"role":"user","content":"Find both codes"},
                {"type":"function_call","name":"lookup","call_id":"z","arguments":"{\"city\":\"Paris\"}"},
                {"type":"function_call","name":"lookup","call_id":"a","arguments":"{\"city\":\"Tokyo\"}"},
                {"type":"function_call_output","call_id":"a","output":"JADE"},
                {"type":"function_call_output","call_id":"z","output":"COBALT"}
            ]})", Protocol::responses);
            // A reasoning item splits the assistant messages without resolving the first call.
            const auto split = parse(R"({"input":[
                {"role":"user","content":"Find both codes"},
                {"type":"function_call","name":"lookup","call_id":"z","arguments":"{\"city\":\"Paris\"}"},
                {"type":"reasoning","summary":[{"type":"summary_text","text":"Check Tokyo too"}]},
                {"type":"function_call","name":"lookup","call_id":"a","arguments":"{\"city\":\"Tokyo\"}"},
                {"type":"function_call_output","call_id":"a","output":"JADE"},
                {"type":"function_call_output","call_id":"z","output":"COBALT"}
            ]})", Protocol::responses);
            auto ordered = split;
            std::swap(ordered.messages.at(3), ordered.messages.at(4));
            auto serial = parallel;
            std::swap(serial.messages[2], serial.messages[3]);
            for (const auto* tok : {&gemma_tok, &dsv4_tok, &llama3_tok, &mis_tok}) {
                const auto replay = render_prompt(split, *tok).text;
                check(replay == render_prompt(ordered, *tok).text && replay.find("COBALT") < replay.find("JADE") &&
                      replay.find("JADE") != std::string::npos,
                      "Reasoning between calls lost the order of outstanding tool results");
                const auto text = render_prompt(parallel, *tok).text;
                check(text == render_prompt(serial, *tok).text && text.find("COBALT") < text.find("JADE") &&
                      text.find("JADE") != std::string::npos,
                      "Native tool results must follow call order regardless of completion order");
            }
            BpeTokenizer tok;
            tok.init_byte_fallback();
            auto& second = std::get<ToolResult>(parallel.messages[2].content.front());
            auto& first = std::get<ToolResult>(parallel.messages[3].content.front());
            second.images.push_back({0, {}});
            first.images.push_back({0, {}});
            const auto rendered = render_prompt(parallel, tok);
            check(rendered.images == std::vector<const Image*>{&first.images[0].image, &second.images[0].image},
                  "Parallel result images must move with their corresponding tool text");
            parallel.messages.insert(parallel.messages.begin() + 3, Message{Role::user, {std::string("intervening")}});
            const auto separated = render_prompt(parallel, tok);
            check(separated.text.find("JADE") < separated.text.find("intervening") &&
                  separated.text.find("intervening") < separated.text.find("COBALT"),
                  "Tool results must not be reordered across user text");
        }
        const auto mis_req = parse(R"({
            "messages":[{"role":"user","content":"Do two calls"}],
            "tools":[
                {"type":"function","function":{"name":"alpha","parameters":{"type":"object"}}},
                {"type":"function","function":{"name":"beta","parameters":{"type":"object"}}}
            ]
        })");
        const auto mis_prompt = render_prompt(mis_req, mis_tok);
        std::vector<ToolCall> mis_calls;
        ToolParser mis_parser(mis_req, mis_prompt, [](std::string_view) {}, [&](ToolCall c) { mis_calls.push_back(std::move(c)); });
        mis_parser.push("[TOOL_CALLS]alpha[ARGS]{\"x\":1}[TOOL_CALLS]beta[ARGS]{\"y\":\"two\"}");
        mis_parser.finish();
        check(mis_calls.size() == 2 && mis_calls[0].name == "alpha" && mis_calls[0].arguments.at("x").as_int() == 1 &&
              mis_calls[1].name == "beta" && mis_calls[1].arguments.at("y").as_string() == "two",
              "Mistral/Devstral sequential name[ARGS]{...} tool calls parse cleanly");

        auto single = mis_req;
        single.parallel_tool_calls = false;
        mis_calls.clear();
        ToolParser limited(single, mis_prompt, [](std::string_view) {}, [&](ToolCall c) { mis_calls.push_back(std::move(c)); });
        limited.push(R"([TOOL_CALLS][{"name":"unknown"},{"name":"alpha","arguments":{}},{"name":"beta","arguments":{}}])");
        limited.finish();
        check(limited.single_call_complete() && mis_calls.size() == 1 && mis_calls.front().name == "alpha",
              "Single-call mode selects only the first valid tool inside a batch");

        // A coding agent can include the protocol itself in a file or command argument.
        const std::string devstral = R"json([TOOL_CALLS]alpha[ARGS] {"x":{"code":"print(\"}[TOOL_CALLS]beta[ARGS]{}\")"}})json";
        for (size_t split = 0; split <= devstral.size(); ++split) {
            mis_calls.clear();
            std::string text;
            ToolParser streamed(single, mis_prompt, [&](std::string_view t) { text += t; },
                                [&](ToolCall c) { mis_calls.push_back(std::move(c)); });
            streamed.push(std::string_view(devstral).substr(0, split));
            if (split < devstral.size()) check(mis_calls.empty(), "Premature Devstral tool call");
            streamed.push(std::string_view(devstral).substr(split));
            check(streamed.single_call_complete() && mis_calls.size() == 1 && mis_calls[0].name == "alpha" &&
                  mis_calls[0].arguments.at("x").as_object().at("code").as_string() ==
                      R"code(print("}[TOOL_CALLS]beta[ARGS]{}"))code",
                  "Devstral call must complete at the closing brace without splitting quoted markers");
            streamed.finish();
            check(text.empty() && !streamed.truncated_call(), "Devstral argument leaked into assistant text");
        }
        mis_calls.clear();
        ToolParser partial(mis_req, mis_prompt, [](std::string_view) {},
                           [&](ToolCall c) { mis_calls.push_back(std::move(c)); });
        partial.push(R"([TOOL_CALLS]alpha[ARGS]{"x":1}[TOOL_CALLS]beta[ARGS]{"y":)");
        partial.finish();
        check(partial.truncated_call() && mis_calls.size() == 1 && mis_calls.front().name == "alpha",
              "A truncated Devstral argument must not be published or hidden by an earlier valid call");

        mis_calls.clear();
        std::string trailing;
        ToolParser mixed(mis_req, mis_prompt, [&](std::string_view t) { trailing += t; },
                         [&](ToolCall c) { mis_calls.push_back(std::move(c)); });
        const std::string formats =
            R"([TOOL_CALLS] {"name":"alpha","arguments":{"x":"[ARGS]"}}[TOOL_CALLS] [{"name":"beta","arguments":{"y":["]"]}}]done)";
        for (const char c : formats) mixed.push(std::string_view(&c, 1));
        mixed.finish();
        check(mis_calls.size() == 2 && mis_calls[0].arguments.at("x").as_string() == "[ARGS]" &&
              mis_calls[1].arguments.at("y").as_array().front().as_string() == "]" && trailing == "done",
              "Chunked Mistral object and array payloads must preserve quoted delimiters and trailing text");

        // Phi & GLM native summaries + GLM clear_thinking / observation role.
        const auto phi_tok = make_family_tok("phi3", "", "",
            {"<pad>", "<|endoftext|>", "<|end|>", "<|system|>", "<|user|>", "<|assistant|>"});
        const auto phi_summary = model_behavior_summary(phi_tok);
        check(phi_summary.at("chat_format").as_string() == "phi" &&
              phi_summary.at("template_kind").as_string() == "phi" &&
              std::abs(phi_summary.at("sampling_defaults").as_object().at("temperature").as_double() - 0.7) < 1e-4,
              "Phi model behavior summary reports phi format/kind and 0.7 temperature");

        const auto glm_tok = make_family_tok("glm4", "", "[gMASK]<sop><|user|><think></think>",
            {"<pad>", "[gMASK]", "<|endoftext|>", "<sop>", "<|user|>", "<|assistant|>", "<|observation|>", "<think>", "</think>"});
        const auto glm_req = parse(R"({
            "messages":[
                {"role":"user","content":"U1"},
                {"role":"assistant","reasoning_content":"OLD_GLM","content":"A1"},
                {"role":"user","content":"U2"}
            ],
            "chat_template_kwargs":{"clear_thinking":true},
            "enable_thinking":false
        })");
        const auto glm_prompt = render_prompt(glm_req, glm_tok);
        check(glm_tok.chat_format() == ChatFormat::glm &&
              glm_prompt.text.find("OLD_GLM") == std::string::npos &&
              glm_prompt.text.ends_with("<|assistant|>\n<think>\n\n</think>\n"),
              "GLM4 honors clear_thinking=true and closes thought when thinking is disabled");
    }

    // 3. Complex Jinja2 template edge cases across Gemma4, DeepSeek-V4, Llama3, Mistral, Phi, GLM.
    {
        // 3a. bos_token & eos_token in Jinja context resolve to literal special token strings (not empty).
        struct BosEosCase {
            const char *arch, *bos, *eos;
        };
        for (const auto& [arch, bos, eos] : std::array<BosEosCase, 4>{{
                 {"llama", "<|begin_of_text|>", "<|eot_id|>"},
                 {"mistral", "<s>", "</s>"},
                 {"deepseek_v4", "<\xef\xbd\x9c" "begin\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>",
                                 "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>"},
                 {"gemma4", "<bos>", "<turn|>"},
             }}) {
            auto tok = make_family_tok(arch, "", "", {"<pad>", bos, eos});
            TestTempDirectory jdir{"jinja_bos_eos"};
            const auto jpath = jdir.dir / "bos_eos.jinja";
            {
                std::ofstream jf(jpath, std::ios::binary);
                jf << "{{ bos_token }}{%- for m in messages -%}[{{ m.role }}:{{ m.content }}]{{ eos_token }}{%- endfor -%}";
            }
            std::string err;
            check(tok.set_chat_template_override(jpath.string(), true, &err), "Set bos/eos Jinja override");
            const auto req = parse(R"({"messages":[{"role":"user","content":"ping"}]})");
            const auto rendered = render_prompt(req, tok);
            check(rendered.text == std::string(bos) + "[user:ping]" + eos,
                  "Jinja context exposes literal bos_token and eos_token strings");
        }

        {
            auto tok = make_family_tok("custom", "", "", {"<pad>", "<bos>", "<eos>"});
            TestTempDirectory jdir{"jinja_images"};
            const auto path = jdir.dir / "images.jinja";
            auto use_template = [&](const char* tmpl) {
                std::ofstream(path, std::ios::binary) << tmpl;
                std::string err;
                check(tok.set_chat_template_override(path.string(), true, &err), "Set image Jinja override");
            };
            use_template("{% for m in messages %}{{ m.content }}|{% endfor %}");
            const Image preset[] = {{1, 1, {255, 0, 0}}};
            AgentRequest req;
            req.messages.push_back({Role::system, {std::string("<image>[image:0]")}});
            req.messages.push_back({Role::user, {std::string("x"), Image{}, std::string("y")}});
            ToolResult result{"id", "snapshot", "ab", true};
            result.images.push_back({1, {}});
            req.messages.push_back({Role::tool, {result}});
            const auto rendered = render_prompt(req, tok, preset);
            check(rendered.text == "<image>[image:0]|<image>x<image>y|Tool error: a<image>b|" &&
                  rendered.image_offsets == std::vector<size_t>{17, 25, 47} &&
                  rendered.images == std::vector<const Image*>{preset, &std::get<Image>(req.messages[1].content[1]),
                      &std::get<ToolResult>(req.messages[2].content[0]).images[0].image},
                  "Jinja keeps preset, user and tool images distinct from literal markers");
            auto reject = [&] {
                try { (void)render_prompt(req, tok, preset); }
                catch (const std::invalid_argument&) { return; }
                throw std::runtime_error("Lost, duplicated or reordered Jinja image");
            };
            for (const auto* tmpl : {"{{ messages[0].content }}",
                     "{% for m in messages %}{{ m.content }}{{ m.content }}{% endfor %}",
                     "{{ messages[2].content }}{{ messages[1].content }}"}) {
                use_template(tmpl);
                reject();
            }
            req.messages.resize(1);
            reject();
        }

        // 3b. Custom Jinja templates opening Gemma4/Mistral/Harmony/DeepSeek thoughts set reasoning_template & think_close_id.
        struct JinjaThoughtCase {
            const char* close_tok;
            const char* open_tag;
            const char* model_out;
            ReasoningTemplate expected_tmpl;
        };
        for (const auto& tc : std::array<JinjaThoughtCase, 4>{{
                 {"<channel|>", "<|channel>thought\n", "pondering<channel|>final4", ReasoningTemplate::gemma4},
                 {"[/THINK]", "[THINK]", "steps[/THINK]doneM", ReasoningTemplate::mistral},
                 {"<|end|>", "<|channel|>analysis<|message|>", "analyze<|end|>ansH", ReasoningTemplate::harmony},
                 {"</think>", "<think>\n", "reason</think>ansD", ReasoningTemplate::generic},
             }}) {
            auto tok = make_family_tok("custom", "", "", {"<pad>", "<bos>", "<eos>", tc.close_tok});
            TestTempDirectory jdir{"jinja_thought"};
            const auto jpath = jdir.dir / "thought.jinja";
            {
                std::ofstream jf(jpath, std::ios::binary);
                jf << "{%- for m in messages -%}{{ m.content }}{%- endfor -%}" << tc.open_tag;
            }
            std::string err;
            check(tok.set_chat_template_override(jpath.string(), true, &err), "Set thought Jinja override");
            const auto req = parse(R"({"messages":[{"role":"user","content":"Q"}]})");
            const auto prompt = render_prompt(req, tok);
            check(prompt.open_thought && prompt.thinking_enabled &&
                  prompt.reasoning_template == tc.expected_tmpl &&
                  prompt.think_close_id == tok.token_id(tc.close_tok),
                  "Jinja thought opening tag sets matching reasoning_template and think_close_id");
            std::string thought, answer;
            ToolParser parser(req, prompt, [&](std::string_view s) { answer += s; }, [](ToolCall) {},
                              [&](std::string_view s) { thought += s; });
            for (char c : std::string_view(tc.model_out)) parser.push(std::string_view(&c, 1));
            parser.finish();
            check(!thought.empty() && !answer.empty() && !parser.in_thought(),
                  "ToolParser cleanly closes Jinja-opened thought on family-specific delimiter");
        }

        // 3c. Anthropic multi-tool_result in a single user message expands into distinct tool messages for Jinja.
        {
            auto tok = make_family_tok("custom", "", "", {"<pad>", "<bos>", "<eos>"});
            TestTempDirectory jdir{"jinja_multi_tool"};
            const auto jpath = jdir.dir / "multi_tool.jinja";
            {
                std::ofstream jf(jpath, std::ios::binary);
                jf << "{%- for m in messages -%}"
                      "[{{ m.role }}"
                      "{%- if m.tool_call_id is defined %}:{{ m.tool_call_id }}:{{ m.name|default('') }}{% endif -%}"
                      "={{ m.content }}]"
                      "{%- endfor -%}";
            }
            std::string err;
            check(tok.set_chat_template_override(jpath.string(), true, &err), "Set multi-tool Jinja override");
            const auto req = parse(R"({
                "messages":[
                    {"role":"user","content":"run two"},
                    {"role":"assistant","content":[
                        {"type":"tool_use","id":"id1","name":"f1","input":{}},
                        {"type":"tool_use","id":"id2","name":"f2","input":{}}
                    ]},
                    {"role":"user","content":[
                        {"type":"tool_result","tool_use_id":"id1","content":"r1"},
                        {"type":"tool_result","tool_use_id":"id2","content":"r2","is_error":true},
                        {"type":"text","text":"follow-up"}
                    ]}
                ]
            })", Protocol::messages);
            const auto rendered = render_prompt(req, tok);
            check(rendered.text.find("[tool:id1:f1=r1][tool:id2:f2=Tool error: r2][user=follow-up]") != std::string::npos,
                  "Anthropic multi-tool_result user message expands into separate tool entries in Jinja context");
        }

        // 3d. Gemma4-style recursive macro + items + sort + extra_template_kwargs.
        {
            const std::string gemma_macro_tmpl = R"jinja(
{%- macro fmt_val(v) -%}
{%- if v is string -%}<|"|>{{ v }}<|"|>
{%- elif v is mapping -%}{
{%- for k, val in v | items -%}
{%- if not loop.first %},{% endif -%}{{ k }}:{{ fmt_val(val) }}
{%- endfor -%}}
{%- elif v is sequence -%}[
{%- for item in v -%}
{%- if not loop.first %},{% endif -%}{{ fmt_val(item) }}
{%- endfor -%}]
{%- else -%}{{ v | tojson }}
{%- endif -%}
{%- endmacro -%}
{{- tag_prefix|default('') -}}
{%- for t in tools -%}
declaration:{{ t.function.name }}{{ fmt_val(t.function.parameters) }}
{%- endfor -%}
)jinja";
            auto tok = make_family_tok("gemma4", "gemma4", "", {"<pad>", "<bos>", "<turn|>"});
            TestTempDirectory jdir{"jinja_gemma_macro"};
            const auto jpath = jdir.dir / "gemma_macro.jinja";
            {
                std::ofstream jf(jpath, std::ios::binary);
                jf << gemma_macro_tmpl;
            }
            std::string err;
            check(tok.set_chat_template_override(jpath.string(), true, &err), "Set Gemma macro Jinja override");
            const auto req = parse(R"({
                "messages":[{"role":"user","content":"go"}],
                "tools":[{"type":"function","function":{"name":"calc","parameters":{"type":"object","required":["a","b"]}}}],
                "chat_template_kwargs":{"tag_prefix":"<|tool>"}
            })");
            const auto rendered = render_prompt(req, tok);
            check(rendered.text == "<|tool>declaration:calc{required:[<|\"|>a<|\"|>,<|\"|>b<|\"|>],type:<|\"|>object<|\"|>}",
                  "Recursive Jinja macro formats nested schema objects, arrays, and extra_template_kwargs");
        }

        // 3e. DeepSeek-V4 / GLM-style last_user_idx namespace + clear_thinking + generation block + tojson.
        {
            const std::string ds_glm_tmpl = R"jinja(
{%- set ns = namespace(last_user=-1) -%}
{%- for m in messages -%}
{%- if m.role == 'user' -%}{%- set ns.last_user = loop.index0 -%}{%- endif -%}
{%- endfor -%}
{%- for m in messages -%}
{%- if m.role == 'assistant' -%}
{%- generation -%}
{%- if m.reasoning_content is defined and (not clear_thinking|default(false) or loop.index0 > ns.last_user) -%}
<think>{{ m.reasoning_content }}</think>
{%- endif -%}
{{ m.content }}
{%- if m.tool_calls is defined -%}
{%- for tc in m.tool_calls -%}[CALL:{{ tc.function.name }}={{ tc.function.arguments | tojson }}]{%- endfor -%}
{%- endif -%}
{%- endgeneration -%}
{%- else -%}[{{ m.role }}:{{ m.content }}]{%- endif -%}
{%- endfor -%}
)jinja";
            const JsonObject ctx{
                {"messages", JsonArray{
                    JsonObject{{"role", "user"}, {"content", "u1"}},
                    JsonObject{{"role", "assistant"}, {"reasoning_content", "old"}, {"content", "a1"}},
                    JsonObject{{"role", "user"}, {"content", "u2"}},
                    JsonObject{{"role", "assistant"}, {"reasoning_content", "new"}, {"content", "a2"},
                               {"tool_calls", JsonArray{JsonObject{{"function", JsonObject{{"name", "fn"}, {"arguments", JsonObject{{"k", 1}}}}}}}}}
                }},
                {"clear_thinking", true},
            };
            const auto out = render_jinja_template(ds_glm_tmpl, ctx);
            check(out == "[user:u1]a1[user:u2]<think>new</think>a2[CALL:fn={\"k\": 1}]",
                  "DeepSeek/GLM Jinja template strips old reasoning, keeps post-last-user reasoning, and handles generation+tojson");
        }

        {
            const JsonObject ctx{{"args", JsonObject{{"cities", JsonArray{"深圳", "a,b:c"}}, {"ok", true}}}};
            const auto compact = R"({"cities":["深圳","a,b:c"],"ok":true})";
            check(render_jinja_template("{{ args | tojson }}", ctx) == R"({"cities": ["深圳", "a,b:c"], "ok": true})",
                  "HF default JSON separators must preserve Unicode and punctuation inside values");
            check(render_jinja_template("{{ args | tojson(separators=(',', ':')) }}", ctx) == compact &&
                  ctx.at("args").dump(0) == compact, "Explicit compact template and HTTP JSON");
            check(render_jinja_template("{{ args | tojson(false, 2) }}", ctx) == ctx.at("args").dump(2) &&
                  render_jinja_template("{{ [1, 2] | tojson(indent=0) }}", ctx) == "[\n1,\n2\n]",
                  "Jinja JSON indentation must distinguish zero from unspecified");
            bool rejected = false;
            try { (void)render_jinja_template("{{ args | tojson(indent=2147483647) }}", ctx); }
            catch (const JinjaError&) { rejected = true; }
            check(rejected, "Template JSON indentation must respect the output budget");
        }

        {
            const auto guarded = render_jinja_template(
                "{% set today = current_date | default(strftime_now('today') if strftime_now is defined else none) %}"
                "{{ today }}|{{ 'ok' if raise_exception is defined and missing is undefined else 'bad' }}", {});
            check(guarded == "today|ok", "Jinja detects optional helpers without invoking them");
            check(render_jinja_template(
                "{% macro greet() %}hello{% endmacro %}"
                "{% set clock = strftime_now %}"
                "{{ greet() if greet is callable and clock is not none else 'bad' }} {{ clock('today') }}", {})
                == "hello today", "Jinja macros and helper aliases are callable");
            check(render_jinja_template(
                "{% set clock = strftime_now %}{% macro strftime_now() %}local{% endmacro %}"
                "{{ strftime_now() }} {{ clock('builtin') }}", {}) == "local builtin",
                "Macro bindings preserve earlier helper aliases");
            bool rejected_string = false;
            try { (void)render_jinja_template("{{ clock('today') }}", {{"clock", "strftime_now"}}); }
            catch (const JinjaError&) { rejected_string = true; }
            check(rejected_string, "Jinja input strings cannot become helper references");
            check(render_jinja_template(
                "{% set strftime_now = none %}{{ 'ok' if strftime_now is none and strftime_now is not callable else 'bad' }}",
                {}) == "ok", "Jinja local bindings shadow builtins");
        }

        // 3f. Llama3/Mistral/Phi Jinja features: strftime_now, slice messages[1:], selectattr/rejectattr/map/join,
        //     block {% set %}, default(boolean=true), break/continue, and raise_exception error propagation.
        {
            const std::string complex_tmpl = R"jinja(
{%- set year = strftime_now('%Y') -%}
{%- set header -%}SYS:{{ messages[0].content if messages[0].role == 'system' else 'none' }}{%- endset -%}
{%- set rest = messages[1:] if messages[0].role == 'system' else messages -%}
{%- set users = rest | selectattr('role', 'equalto', 'user') | map(attribute='content') | join('+') -%}
{%- set non_sys = messages | rejectattr('role', 'equalto', 'system') | length -%}
{%- set ns = namespace(seen='') -%}
{%- for m in rest -%}
{%- if m.role == 'assistant' -%}{%- continue -%}{%- endif -%}
{%- set ns.seen = ns.seen ~ (m.content | default('empty', boolean=true)) ~ ',' -%}
{%- if m.content == 'stop' -%}{%- break -%}{%- endif -%}
{%- endfor -%}
{{ year|length }}|{{ header }}|{{ users }}|{{ non_sys }}|{{ ns.seen -}}
)jinja";
            const JsonObject ctx{
                {"messages", JsonArray{
                    JsonObject{{"role", "system"}, {"content", "S"}},
                    JsonObject{{"role", "user"}, {"content", ""}},
                    JsonObject{{"role", "assistant"}, {"content", "skip"}},
                    JsonObject{{"role", "user"}, {"content", "stop"}},
                    JsonObject{{"role", "user"}, {"content", "after"}},
                }}
            };
            const auto out = render_jinja_template(complex_tmpl, ctx);
            check(out == "4|SYS:S|+stop+after|4|empty,stop,",
                  "Complex Jinja covers strftime_now, block set, slice, selectattr/rejectattr/map/join, default(boolean), break/continue");

            auto err_tok = make_family_tok("custom", "", "", {"<pad>", "<bos>", "<eos>"});
            TestTempDirectory jdir{"jinja_raise"};
            const auto jpath = jdir.dir / "raise.jinja";
            {
                std::ofstream jf(jpath, std::ios::binary);
                jf << "{%- if messages[0].role != 'system' -%}{{ raise_exception('system required') }}{%- endif -%}";
            }
            std::string err;
            check(err_tok.set_chat_template_override(jpath.string(), true, &err), "Set raise_exception Jinja override");
            bool threw = false;
            try {
                (void)render_prompt(parse(R"({"messages":[{"role":"user","content":"hi"}]})"), err_tok);
            } catch (const std::invalid_argument& e) {
                threw = std::string_view(e.what()).find("system required") != std::string_view::npos;
            }
            check(threw, "Jinja raise_exception propagates cleanly as std::invalid_argument");
        }
    }

    std::cout << "  [PASS] Model behavior, partial sampling metadata, and 6-family Jinja edge cases\n";
}

void test_agent_reasoning() {
    using namespace agent;
    test_native_reasoning();
    auto check = [](bool ok, const char* label) {
        if (!ok) throw std::runtime_error(std::string("Agent reasoning: ") + label);
    };
    AgentRequest request;
    request.tools.push_back({"calc", "", {}});
    constexpr std::string_view thought = R"(plan <tool_call>{"name":"calc","arguments":{"hidden":true}}</tool_call>)";
    constexpr std::string_view call = R"(<tool_call>{"name":"calc","arguments":{"visible":true}}</tool_call>)";
    for (const auto partial : {"<thi", "<tool_cal"}) {
        std::string text;
        const AgentPrompt prompt;
        ToolParser parser(request, prompt, [&](std::string_view chunk) { text += chunk; },
            [&](ToolCall) { throw std::runtime_error("An incomplete delimiter is plain text"); });
        parser.push("answer ");
        parser.push(partial);
        check(text == "answer ", "partial plain-text delimiter held before EOF");
        parser.finish();
        check(text == std::string("answer ") + partial, "plain-text delimiter suffix flushed verbatim");
    }
    enum class Input { explicit_tags, open_thought, plain, empty_thought };
    for (const auto protocol : {Protocol::chat, Protocol::messages, Protocol::responses}) {
        for (const bool stream : {false, true}) {
            for (const auto input : {Input::explicit_tags, Input::open_thought, Input::plain, Input::empty_thought}) {
                const bool thinking = input == Input::explicit_tags || input == Input::open_thought;
                std::vector<std::pair<std::string, JsonValue>> frames;
                EventSink events;
                if (stream) events = [&](std::string_view event, std::string_view data) {
                    if (data != "[DONE]") frames.emplace_back(event, JsonValue::parse(std::string(data)));
                    return true;
                };
                AgentResponse response(protocol, "sample", "model", 0, false, std::move(events));
                response.start(10);
                const size_t initial_frames = frames.size();
                AgentPrompt prompt;
                prompt.open_thought = input == Input::open_thought;
                std::string parsed_thought;
                ToolParser parser(request, prompt, [&](std::string_view text) { response.text(text); },
                    [&](ToolCall tool) { response.call(std::move(tool)); },
                    [&](std::string_view text) { parsed_thought += text; response.thought(text); });
                if (input == Input::explicit_tags) {
                    parser.push("<th");
                    parser.push("ink>");
                }
                if (thinking) {
                    parser.push(thought.substr(0, 5));
                    check(parsed_thought == thought.substr(0, 5) && (!stream || frames.size() > initial_frames),
                          "safe bytes streamed before the closing tag");
                    parser.push(thought.substr(5));
                    parser.push("</thi");
                    check(parsed_thought == thought && !response.result().has_calls(),
                          "partial delimiter held and inner tool ignored");
                    parser.push("nk>");
                } else if (input == Input::empty_thought) parser.push("<think></think>");
                parser.push("answer");
                parser.push(call);
                parser.finish();
                response.finish(Finish::stop, 5);
                check(parsed_thought == (thinking ? thought : ""), "isolated thought text");
                const auto& blocks = response.result().output;
                const size_t first_text = thinking ? 1 : 0;
                check(blocks.size() == first_text + 2 && std::get<std::string>(blocks[first_text]) == "answer" &&
                      std::get<ToolCall>(blocks.back()).arguments.contains("visible"), "clean text and one real tool");

                const auto body = response.body();
                const auto& obj = body.as_object();
                std::string item_id;
                if (protocol == Protocol::chat) {
                    const auto& message = obj.at("choices").as_array()[0].as_object().at("message").as_object();
                    check(message.at("content").as_string() == "answer" && message.at("tool_calls").as_array().size() == 1 &&
                          message.contains("reasoning_content") == thinking &&
                          (!thinking || message.at("reasoning_content").as_string() == thought), "Chat message");
                } else {
                    const auto& items = obj.at(protocol == Protocol::messages ? "content" : "output").as_array();
                    const bool anthropic = protocol == Protocol::messages;
                    check(items.size() == first_text + 2 && items[first_text].as_object().at("type").as_string() ==
                          (anthropic ? "text" : "message") && items.back().as_object().at("type").as_string() ==
                          (anthropic ? "tool_use" : "function_call"), "answer and tool order");
                    if (thinking) {
                        const auto& reason = items[0].as_object();
                        if (anthropic) {
                            check(reason.at("type").as_string() == "thinking" &&
                                  reason.at("thinking").as_string() == thought, "Messages thinking block");
                        } else {
                            const auto& part = reason.at("content").as_array()[0].as_object();
                            item_id = reason.at("id").as_string();
                            check(reason.at("type").as_string() == "reasoning" && part.at("type").as_string() ==
                                  "reasoning_text" && part.at("text").as_string() == thought, "Responses reasoning item");
                        }
                    }
                }
                if (!stream) continue;
                std::string streamed_thought, streamed_text;
                std::vector<std::string> starts, stops;
                int reasoning_done = 0, tool_deltas = 0;
                for (const auto& [event, data] : frames) {
                    const auto& frame = data.as_object();
                    if (protocol == Protocol::chat) {
                        const auto& delta = frame.at("choices").as_array()[0].as_object().at("delta").as_object();
                        if (delta.contains("reasoning_content")) {
                            check(!delta.contains("content") && streamed_text.empty(), "Chat thought-only delta");
                            streamed_thought += delta.at("reasoning_content").as_string();
                        }
                        if (delta.contains("content")) streamed_text += delta.at("content").as_string();
                        tool_deltas += delta.contains("tool_calls");
                    } else if (protocol == Protocol::messages) {
                        if (event == "content_block_start") {
                            const auto& block = frame.at("content_block").as_object();
                            starts.push_back(block.at("type").as_string());
                            if (starts.back() == "thinking")
                                check(block.at("thinking").as_string().empty(), "Messages thinking starts empty");
                        } else if (event == "content_block_delta") {
                            const auto& delta = frame.at("delta").as_object();
                            if (delta.at("type").as_string() == "thinking_delta") {
                                check(frame.at("index").as_int() == 0 && stops.empty(), "Messages thinking delta index");
                                streamed_thought += delta.at("thinking").as_string();
                            }
                            if (delta.contains("text")) streamed_text += delta.at("text").as_string();
                            tool_deltas += delta.at("type").as_string() == "input_json_delta";
                        } else if (event == "content_block_stop") {
                            stops.push_back(starts.at(static_cast<size_t>(frame.at("index").as_int())));
                        }
                    } else {
                        if (event == "response.output_item.added" || event == "response.output_item.done") {
                            auto& order = event == "response.output_item.added" ? starts : stops;
                            order.push_back(frame.at("item").as_object().at("type").as_string());
                        } else if (event == "response.reasoning_text.delta" || event == "response.reasoning_text.done") {
                            check(frame.at("item_id").as_string() == item_id && frame.at("output_index").as_int() == 0 &&
                                  frame.at("content_index").as_int() == 0 && streamed_text.empty(), "Responses reasoning event indices");
                            if (event.ends_with(".delta")) streamed_thought += frame.at("delta").as_string();
                            else {
                                ++reasoning_done;
                                check(frame.at("text").as_string() == thought, "Responses final reasoning text");
                            }
                        } else if (event == "response.output_text.delta") streamed_text += frame.at("delta").as_string();
                        else if (event == "response.function_call_arguments.delta") ++tool_deltas;
                    }
                }
                check(streamed_thought == (thinking ? thought : "") && streamed_text == "answer" && tool_deltas == 1,
                      "stream keeps reasoning separate from answer and tools");
                if (protocol != Protocol::chat) {
                    const bool anthropic = protocol == Protocol::messages;
                    std::vector<std::string> expected;
                    if (thinking) expected.push_back(anthropic ? "thinking" : "reasoning");
                    expected.push_back(anthropic ? "text" : "message");
                    expected.push_back(anthropic ? "tool_use" : "function_call");
                    check(starts == expected && stops == expected && reasoning_done == (!anthropic && thinking ? 1 : 0),
                          "reasoning closes before subsequent output blocks");
                }
            }
        }
    }
    struct TokenizerFixture {
        std::string path = "test-agent-reasoning-qwen35.gguf";
        ~TokenizerFixture() { std::error_code ec; std::filesystem::remove(path, ec); }
    } tok_fixture;
    std::vector<std::string> vocab{"<pad>", "<bos>", "<|im_end|>", "<|im_start|>", "<think>", "</think>"};
    for (int b = 33; b <= 126; ++b) vocab.emplace_back(1, static_cast<char>(b));
    vocab.push_back("\xC4\xA0");
    vocab.push_back("\xC4\x8A");
    vocab.push_back("\xC4\x8A\xC4\x8A");
    struct ReplayCase {
        const char *pre, *tmpl, *suffix, *output;
        bool open;
    };
    for (const auto& sample : std::array<ReplayCase, 5>{{
        {"qwen35", "{% if enable_thinking is true %}{{- '<think>\\n' }}{% endif %}",
         "<|im_start|>assistant\n<think>\n", "Let me add.\n</think>\n\n4", true},
        {"qwen35", "{% if enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{% else %}{{- '<think>\\n' }}{% endif %}",
         "<|im_start|>assistant\n<think>\n", "Let me add.\n</think>\n\n4", true},
        {"qwen2", "{% if enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{% endif %}",
         "<|im_start|>assistant\n", "<think>\nLet me add.\n</think>\n\n4", false},
        {"qwen4", "<|im_start|>assistant\n<think>", "<|im_start|>assistant\n<think>", "Let me add.</think>4", true},
        {"gemma4", "<|turn>model\n", "<|turn>model\n", "<|channel>thought\nLet me add.\n<channel|>4", false}
    }}) {
        const auto tokenizer = reasoning_tokenizer(sample.pre, sample.tmpl);
        const auto turn1_req = parse_request(JsonValue::parse(
            R"({"messages":[{"role":"user","content":"2+2?"}],"enable_thinking":true})").as_object(), Protocol::chat);
        const auto turn1_prompt = render_prompt(turn1_req, tokenizer);
        check(turn1_prompt.open_thought == sample.open && turn1_prompt.text.ends_with(sample.suffix),
              "Template-specific thought prefill");
        const std::string generated_raw = sample.output;
        auto turn1_tokens = tokenizer.encode(turn1_prompt.text, false);
        const auto output_tokens = tokenizer.encode(generated_raw, false);
        turn1_tokens.insert(turn1_tokens.end(), output_tokens.begin(), output_tokens.end());

        for (const auto protocol : {Protocol::chat, Protocol::responses, Protocol::messages}) {
            AgentResponse resp(protocol, "r1", "model", 0, false);
            resp.start(static_cast<int>(turn1_tokens.size()));
            ToolParser parser(turn1_req, turn1_prompt,
                [&](std::string_view t) { resp.text(t); },
                [&](ToolCall c) { resp.call(std::move(c)); },
                [&](std::string_view t) { resp.thought(t); });
            for (const auto c : generated_raw) parser.push(std::string_view(&c, 1));
            parser.finish();
            resp.finish(Finish::stop, 8);
            const auto body = resp.body().as_object();

            JsonObject turn2_obj;
            if (protocol == Protocol::chat) {
                const auto& msg = body.at("choices").as_array()[0].as_object().at("message").as_object();
                turn2_obj = JsonObject{{"messages", JsonArray{
                    JsonObject{{"role", "user"}, {"content", "2+2?"}},
                    msg,
                    JsonObject{{"role", "user"}, {"content", "+3?"}}
                }}};
            } else if (protocol == Protocol::responses) {
                JsonArray input{JsonObject{{"role", "user"}, {"content", "2+2?"}}};
                for (const auto& item : body.at("output").as_array()) input.push_back(item);
                input.push_back(JsonObject{{"role", "user"}, {"content", "+3?"}});
                turn2_obj = JsonObject{{"input", std::move(input)}};
            } else {
                turn2_obj = JsonObject{{"messages", JsonArray{
                    JsonObject{{"role", "user"}, {"content", "2+2?"}},
                    JsonObject{{"role", "assistant"}, {"content", body.at("content")}},
                    JsonObject{{"role", "user"}, {"content", "+3?"}}
                }}};
            }
            turn2_obj["enable_thinking"] = true;
            const auto turn2_req = parse_request(turn2_obj, protocol);
            const auto turn2_prompt = render_prompt(turn2_req, tokenizer);
            const auto turn2_tokens = tokenizer.encode(turn2_prompt.text, false);
            check(turn2_prompt.text.starts_with(turn1_prompt.text + generated_raw) &&
                  turn2_tokens.size() > turn1_tokens.size() &&
                  std::equal(turn1_tokens.begin(), turn1_tokens.end(), turn2_tokens.begin()),
                  "Turn 2 replayed prompt must match Turn 1 token sequence prefix identically");
        }
    }

    // Protocol parsing for thinking toggle & budget across all 3 protocols.
    {
        auto parse = [](const char* json, Protocol protocol) {
            return parse_request(JsonValue::parse(json).as_object(), protocol);
        };
        auto check_mode = [&](const char* json, Protocol protocol, ThinkingMode mode, int budget, const char* label) {
            const auto req = parse(json, protocol);
            if (req.generation.thinking_mode != mode || req.generation.thinking_budget != budget) {
                throw std::runtime_error(std::string("Thinking parsing mismatch: ") + label);
            }
        };
        auto check_rejected = [&](const char* json, Protocol protocol, const char* label) {
            bool bad = false;
            try { (void)parse(json, protocol); }
            catch (const std::invalid_argument&) { bad = true; }
            if (!bad) throw std::runtime_error(std::string("Expected invalid_argument: ") + label);
        };

        const char* chat_base = R"("messages":[{"role":"user","content":"hi"}])";
        auto chat_json = [&](const std::string& extra) {
            return std::string("{") + chat_base + (extra.empty() ? "" : "," + extra) + "}";
        };
        check_mode(chat_json("").c_str(), Protocol::chat, ThinkingMode::auto_default, 0, "chat default");
        check_mode(chat_json(R"("reasoning_effort":null,"thinking_budget":null,"enable_thinking":null,"chat_template_kwargs":null,"reasoning":null)").c_str(),
                   Protocol::chat, ThinkingMode::auto_default, 0, "chat null fields ignored");
        check_mode(chat_json(R"("reasoning_effort":"none")").c_str(), Protocol::chat, ThinkingMode::disabled, 0, "chat effort none");
        check_mode(chat_json(R"("reasoning_effort":"off")").c_str(), Protocol::chat, ThinkingMode::disabled, 0, "chat effort off");
        check_mode(chat_json(R"("reasoning_effort":"minimal")").c_str(), Protocol::chat, ThinkingMode::enabled, 0, "chat effort minimal");
        check_mode(chat_json(R"("reasoning_effort":"low")").c_str(), Protocol::chat, ThinkingMode::enabled, 0, "chat effort low");
        check_mode(chat_json(R"("reasoning_effort":"medium")").c_str(), Protocol::chat, ThinkingMode::enabled, 0, "chat effort medium");
        check_mode(chat_json(R"("reasoning_effort":"high")").c_str(), Protocol::chat, ThinkingMode::enabled, 0, "chat effort high");
        check_mode(chat_json(R"("reasoning_effort":"xhigh")").c_str(), Protocol::chat, ThinkingMode::enabled, 0, "chat effort xhigh");
        check_mode(chat_json(R"("reasoning_effort":"max")").c_str(), Protocol::chat, ThinkingMode::enabled, 0, "chat effort max");
        check_mode(chat_json(R"("enable_thinking":false)").c_str(), Protocol::chat, ThinkingMode::disabled, 0, "chat enable_thinking false");
        check_mode(chat_json(R"("enable_thinking":true)").c_str(), Protocol::chat, ThinkingMode::enabled, 0, "chat enable_thinking true");
        check_mode(chat_json(R"("chat_template_kwargs":{"enable_thinking":false})").c_str(), Protocol::chat, ThinkingMode::disabled, 0, "chat kwargs false");
        check_mode(chat_json(R"("chat_template_kwargs":{"enable_thinking":true})").c_str(), Protocol::chat, ThinkingMode::enabled, 0, "chat kwargs true");
        check_mode(chat_json(R"("reasoning":{"effort":"low"})").c_str(), Protocol::chat, ThinkingMode::enabled, 0, "chat reasoning.effort low");
        check_mode(chat_json(R"("reasoning":{"enabled":false})").c_str(), Protocol::chat, ThinkingMode::disabled, 0, "chat reasoning.enabled false");
        check_mode(chat_json(R"("reasoning":{"effort":"high","enabled":false})").c_str(), Protocol::chat, ThinkingMode::disabled, 0, "chat reasoning disable overrides effort");
        check_mode(chat_json(R"("thinking_budget":512)").c_str(), Protocol::chat, ThinkingMode::enabled, 512, "chat thinking_budget");
        check_mode(chat_json(R"("thinking_token_budget":768)").c_str(), Protocol::chat, ThinkingMode::enabled, 768, "chat thinking_token_budget");
        check_mode(chat_json(R"("thinking_budget_tokens":1536)").c_str(), Protocol::chat, ThinkingMode::enabled, 1536, "chat thinking_budget_tokens");
        check_mode(chat_json(R"("thinking_budget":0)").c_str(), Protocol::chat, ThinkingMode::disabled, 0, "chat thinking_budget 0");
        check_mode(chat_json(R"("enable_thinking":true,"thinking_budget":640)").c_str(), Protocol::chat, ThinkingMode::enabled, 640, "chat enable_thinking + budget");
        check_mode(chat_json(R"("reasoning_effort":"low","thinking_budget":2048)").c_str(), Protocol::chat, ThinkingMode::enabled, 2048, "chat explicit budget overrides effort");
        check_rejected(chat_json(R"("reasoning_effort":"bogus")").c_str(), Protocol::chat, "chat invalid reasoning_effort");
        check_rejected(chat_json(R"("thinking_budget":-1)").c_str(), Protocol::chat, "chat negative budget");

        check_mode(R"({"input":"hi","reasoning":{"effort":"medium","summary":"auto"}})",
                   Protocol::responses, ThinkingMode::enabled, 0, "responses reasoning effort medium");
        check_mode(R"({"input":"hi","reasoning":{"effort":"none"}})",
                   Protocol::responses, ThinkingMode::disabled, 0, "responses reasoning effort none");
        check_mode(R"({"input":"hi","reasoning":{"budget_tokens":900}})",
                   Protocol::responses, ThinkingMode::enabled, 900, "responses reasoning budget_tokens");
        check_mode(R"({"input":"hi","reasoning":{"effort":"high","budget_tokens":320}})",
                   Protocol::responses, ThinkingMode::enabled, 320, "responses reasoning budget overrides effort");
        check_mode(R"({"input":"hi","reasoning":{"budget_tokens":0}})",
                   Protocol::responses, ThinkingMode::disabled, 0, "responses reasoning budget 0");
        check_rejected(R"({"input":"hi","reasoning":"low"})", Protocol::responses, "responses non-object reasoning");

        check_mode(R"({"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"disabled"}})",
                   Protocol::messages, ThinkingMode::disabled, 0, "messages disabled");
        check_mode(R"({"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"enabled"}})",
                   Protocol::messages, ThinkingMode::enabled, 0, "messages enabled unlimited");
        check_mode(R"({"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"enabled","budget_tokens":1800}})",
                   Protocol::messages, ThinkingMode::enabled, 1800, "messages enabled budget");
        check_mode(R"({"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"adaptive"}})",
                   Protocol::messages, ThinkingMode::enabled, 0, "messages adaptive");
        check_mode(R"({"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"adaptive","budget_tokens":2400}})",
                   Protocol::messages, ThinkingMode::enabled, 2400, "messages adaptive budget");
        check_rejected(R"({"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"invalid"}})",
                       Protocol::messages, "messages invalid thinking type");

        // Disabled thinking closes Qwen3.5/Bonsai <think>\n cleanly and leaves non-thinking templates untouched.
        const std::map<std::string, GgufMetaValue> qwen_meta{
            {"general.architecture", std::string("qwen35")},
            {"tokenizer.ggml.model", std::string("gpt2")},
            {"tokenizer.ggml.pre", std::string("qwen35")},
            {"tokenizer.ggml.tokens", vocab},
            {"tokenizer.ggml.bos_token_id", uint32_t{1}},
            {"tokenizer.ggml.eos_token_id", uint32_t{2}},
            {"tokenizer.chat_template", std::string("{{ '<|im_start|><|im_end|>' }}{% if enable_thinking is true %}{{- '<think>\\n' }}{% endif %}")}
        };
        const std::map<std::string, GgufMetaValue> plain_chatml_meta{
            {"general.architecture", std::string("qwen2")},
            {"tokenizer.ggml.model", std::string("gpt2")},
            {"tokenizer.ggml.pre", std::string("qwen2")},
            {"tokenizer.ggml.tokens", vocab},
            {"tokenizer.ggml.bos_token_id", uint32_t{1}},
            {"tokenizer.ggml.eos_token_id", uint32_t{2}},
            {"tokenizer.chat_template", std::string("{{ '<|im_start|><|im_end|>' }}")}
        };
        std::string err;
        BpeTokenizer qwen_tok, plain_tok;
        {
            GgufFile gguf_q;
            if (!GgufFile::write_v3(tok_fixture.path, qwen_meta, {}, &err) ||
                !gguf_q.load(tok_fixture.path, &err) || !qwen_tok.load_from_gguf(gguf_q))
                throw std::runtime_error("Qwen3.5 thinking disable fixture failed: " + err);
        }
        {
            GgufFile gguf_p;
            if (!GgufFile::write_v3(tok_fixture.path, plain_chatml_meta, {}, &err) ||
                !gguf_p.load(tok_fixture.path, &err) || !plain_tok.load_from_gguf(gguf_p))
                throw std::runtime_error("Plain ChatML fixture failed: " + err);
        }

        const auto disabled_req = parse(
            R"({"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"2+2?"}],
                "tools":[{"type":"function","function":{"name":"calc","parameters":{"type":"object"}}}],
                "reasoning_effort":"none"})",
            Protocol::chat);
        const auto qwen_disabled = render_prompt(disabled_req, qwen_tok);
        check(!qwen_disabled.open_thought && qwen_disabled.text.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
              "Disabled thinking must match the template's empty thought and two newlines");
        AgentResponse disabled_resp(Protocol::chat, "d1", "model", 0, false);
        disabled_resp.start(10);
        ToolParser disabled_parser(disabled_req, qwen_disabled,
            [&](std::string_view t) { disabled_resp.text(t); },
            [&](ToolCall c) { disabled_resp.call(std::move(c)); },
            [&](std::string_view t) { disabled_resp.thought(t); });
        disabled_parser.push("4");
        disabled_parser.finish();
        disabled_resp.finish(Finish::stop, 1);
        const auto dbody = disabled_resp.body().as_object();
        const auto& dmsg = dbody.at("choices").as_array()[0].as_object().at("message").as_object();
        check(!dmsg.contains("reasoning_content") && dmsg.at("content").as_string() == "4",
              "Disabled thinking puts direct answer in content with empty reasoning_content");

        const auto plain_default = render_prompt(parse(
            R"({"messages":[{"role":"user","content":"2+2?"}]})", Protocol::chat), plain_tok);
        const auto plain_disabled = render_prompt(disabled_req, plain_tok);
        check(!plain_disabled.open_thought && plain_disabled.text.find("</think>") == std::string::npos &&
              plain_default.text.ends_with("<|im_start|>assistant\n"),
              "Non-thinking templates must remain untouched when thinking is disabled");

        // system_prefix_chars aligns cleanly across Turn 1 and simulated /compact Turn 2.
        const auto compact_t1_req = parse(R"({
            "messages":[{"role":"system","content":"System instructions."},
                        {"role":"user","content":"Turn 1"},
                        {"role":"assistant","content":"Reply 1"},
                        {"role":"user","content":"Turn 2"}],
            "tools":[{"type":"function","function":{"name":"calc","parameters":{"type":"object"}}}]
        })", Protocol::chat);
        const auto compact_t2_req = parse(R"({
            "messages":[{"role":"system","content":"System instructions."},
                        {"role":"user","content":"Summary of turns.\nNew query"}],
            "tools":[{"type":"function","function":{"name":"calc","parameters":{"type":"object"}}}]
        })", Protocol::chat);
        const auto t1_prompt = render_prompt(compact_t1_req, qwen_tok);
        const auto t2_prompt = render_prompt(compact_t2_req, qwen_tok);
        check(t1_prompt.system_prefix_chars > 0 &&
              t1_prompt.system_prefix_chars == t2_prompt.system_prefix_chars &&
              t1_prompt.text.substr(0, t1_prompt.system_prefix_chars) ==
                  t2_prompt.text.substr(0, t2_prompt.system_prefix_chars) &&
              t1_prompt.text.substr(t1_prompt.system_prefix_chars).starts_with("<|im_start|>user\n"),
              "system_prefix_chars must anchor right after system+tools block before user turn");
        const auto t1_prefix_ids = qwen_tok.encode(t1_prompt.text.substr(0, t1_prompt.system_prefix_chars));
        const auto t1_all_ids = qwen_tok.encode(t1_prompt.text);
        const auto t2_all_ids = qwen_tok.encode(t2_prompt.text);
        check(!t1_prefix_ids.empty() && t1_prefix_ids.size() < t1_all_ids.size() &&
              t1_prefix_ids.size() < t2_all_ids.size() &&
              std::equal(t1_prefix_ids.begin(), t1_prefix_ids.end(), t1_all_ids.begin()) &&
              std::equal(t1_prefix_ids.begin(), t1_prefix_ids.end(), t2_all_ids.begin()),
              "Tokenized system+tools prefix must match identically across /compact");

        const auto no_sys = render_prompt(parse(R"({"messages":[{"role":"user","content":"hi"}]})", Protocol::chat),
                                          qwen_tok);
        check(no_sys.system_prefix_chars == 0, "Requests without system/tools must have system_prefix_chars == 0");
    }
    // Check fallback aliases (chat `reasoning`, responses `summary_text`), tool-only with null content, and no double-wrapping.
    for (const auto& [protocol, json] : std::vector<std::pair<Protocol, std::string>>{
        {Protocol::chat, R"({"messages":[{"role":"user","content":"q"},{"role":"assistant","reasoning":"r1","content":null,"tool_calls":[{"type":"function","id":"1","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"1","content":"ok"}]})"},
        {Protocol::responses, R"({"input":[{"role":"user","content":"q"},{"type":"reasoning","summary":[{"type":"summary_text","text":"r1"}]},{"type":"function_call","call_id":"1","name":"f","arguments":"{}"},{"type":"function_call_output","call_id":"1","output":"ok"}]})"},
        {Protocol::chat, R"({"messages":[{"role":"user","content":"q"},{"role":"assistant","reasoning_content":"r1","content":"<think>\nr1\n</think>\n\nok"}]})"},
        {Protocol::messages, R"({"messages":[{"role":"user","content":"q"},{"role":"assistant","content":[{"type":"thinking","thinking":"<think>\nr1\n</think>"},{"type":"text","text":"\n\nok"}]}]})"}
    }) {
        const auto req = parse_request(JsonValue::parse(json).as_object(), protocol);
        BpeTokenizer bt;
        bt.init_byte_fallback();
        const auto rendered = render_prompt(req, bt);
        const size_t first_open = rendered.text.find("<think>");
        const size_t second_open = first_open == std::string::npos ? std::string::npos : rendered.text.find("<think>", first_open + 7);
        check(first_open != std::string::npos && second_open == std::string::npos,
              "Replay must emit exactly one <think>...</think> block without double-wrapping");
    }

    // Parallel tool calls, tool_choice modes across all 3 protocols, and minor malformed JSON recovery.
    {
        for (const auto protocol : {Protocol::chat, Protocol::responses, Protocol::messages}) {
            const char* req_json =
                protocol == Protocol::chat ? R"({
                    "messages":[{"role":"user","content":"Read both"}],
                    "tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}},
                             {"type":"function","function":{"name":"list_dir","parameters":{"type":"object"}}}],
                    "tool_choice":"auto",
                    "stream_options":{"include_usage":true}
                })" :
                protocol == Protocol::responses ? R"({
                    "input":"Read both",
                    "tools":[{"type":"function","name":"read_file","parameters":{"type":"object"}},
                             {"type":"function","name":"list_dir","parameters":{"type":"object"}}],
                    "tool_choice":"required"
                })" : R"({
                    "messages":[{"role":"user","content":"Read both"}],
                    "tools":[{"name":"read_file","input_schema":{"type":"object"}},
                             {"name":"list_dir","input_schema":{"type":"object"}}],
                    "tool_choice":{"type":"any"}
                })";
            const auto req = parse_request(JsonValue::parse(req_json).as_object(), protocol);
            check(req.choice == (protocol == Protocol::chat ? Choice::automatic : Choice::required),
                  "tool_choice auto/required/any must map cleanly across protocols");
            std::vector<std::string> frames;
            AgentResponse resp(protocol, "parallel", "model", 0, true, [&](std::string_view, std::string_view data) {
                frames.emplace_back(data);
                return true;
            });
            resp.start(20, 15);
            if (protocol != Protocol::messages) resp.set_input_usage(20, 15);
            AgentPrompt prompt;
            ToolParser parser(req, prompt, [&](std::string_view t) { resp.text(t); },
                              [&](ToolCall c) { resp.call(std::move(c)); },
                              [&](std::string_view t) { resp.thought(t); });
            const std::string multi =
                "<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.cpp\",\"tags\":[1,2,],}}\n</tool_call>\n"
                "<tool_call>\n{\"name\":\"list_dir\",\"arguments\":{\"note\":\"line1\nline2,\n}\",}}\n</tool_call>";
            for (const char c : multi) parser.push(std::string_view(&c, 1));
            parser.finish();
            resp.finish(Finish::stop, 12, {}, {}, 4);
            const auto& out = resp.result().output;
            int call_count = 0;
            for (const auto& b : out) call_count += std::holds_alternative<ToolCall>(b);
            check(call_count == 2 && !parser.truncated_call(), "Parallel tool calls with trailing commas & unescaped newlines must both parse");
            const auto body = resp.body().as_object();
            if (protocol == Protocol::chat) {
                const auto& ch = body.at("choices").as_array()[0].as_object();
                const auto& tcs = ch.at("message").as_object().at("tool_calls").as_array();
                const auto& u = body.at("usage").as_object();
                check(ch.at("finish_reason").as_string() == "tool_calls" && tcs.size() == 2 &&
                      tcs[0].as_object().at("function").as_object().at("name").as_string() == "read_file" &&
                      tcs[1].as_object().at("function").as_object().at("name").as_string() == "list_dir" &&
                      u.at("completion_tokens_details").as_object().at("reasoning_tokens").as_int() == 4,
                      "Chat parallel tool_calls and reasoning_tokens usage");
                std::vector<int64_t> streamed_indices;
                for (const auto& f : frames) {
                    if (f == "[DONE]") continue;
                    const auto fo = JsonValue::parse(f).as_object();
                    if (!fo.at("choices").as_array().empty()) {
                        const auto& d = fo.at("choices").as_array()[0].as_object().at("delta").as_object();
                        if (d.contains("tool_calls")) {
                            streamed_indices.push_back(d.at("tool_calls").as_array()[0].as_object().at("index").as_int());
                        }
                    }
                }
                check(streamed_indices == std::vector<int64_t>{0, 1}, "Chat SSE parallel tool_calls indices 0, 1");
            } else if (protocol == Protocol::responses) {
                const auto& u = body.at("usage").as_object();
                check(body.at("status").as_string() == "completed" &&
                      u.at("output_tokens_details").as_object().at("reasoning_tokens").as_int() == 4,
                      "Responses parallel calls completed with real reasoning_tokens");
                int fc_done = 0;
                for (const auto& f : frames) {
                    const auto fo = JsonValue::parse(f).as_object();
                    if (fo.at("type").as_string() == "response.function_call_arguments.done") ++fc_done;
                }
                check(fc_done == 2, "Responses SSE parallel function_call_arguments.done events");
            } else {
                const auto& content = body.at("content").as_array();
                int tool_uses = 0;
                for (const auto& it : content) tool_uses += it.as_object().at("type").as_string() == "tool_use";
                check(tool_uses == 2 && body.at("stop_reason").as_string() == "tool_use",
                      "Messages parallel tool_use blocks and stop_reason");
                int tu_starts = 0;
                for (const auto& f : frames) {
                    const auto fo = JsonValue::parse(f).as_object();
                    if (fo.at("type").as_string() == "content_block_start" &&
                        fo.at("content_block").as_object().at("type").as_string() == "tool_use") ++tu_starts;
                }
                check(tu_starts == 2, "Messages SSE parallel tool_use starts");
            }
        }

        // tool_choice == none ignores <tool_call> tags cleanly without buffering or truncation.
        const auto none_req = parse_request(JsonValue::parse(R"({
            "messages":[{"role":"user","content":"explain"}],
            "tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}],
            "tool_choice":"none"
        })").as_object(), Protocol::chat);
        check(none_req.choice == Choice::none, "tool_choice none parsed");
        std::string plain_none;
        int none_calls = 0;
        ToolParser none_parser(none_req, {}, [&](std::string_view t) { plain_none += t; },
                               [&](ToolCall) { ++none_calls; });
        none_parser.push("<tool_call>{\"name\":\"read_file\"}");
        check(none_parser.truncated_call() == false && none_calls == 0 && plain_none.starts_with("<tool_call>"),
              "tool_choice=none must stream <tool_call> literally without holding or truncating");
        none_parser.finish();
        check(!none_parser.truncated_call() && none_calls == 0, "tool_choice=none finish clean");

        // Strict broken JSON inside <tool_call> fails cleanly as raw text (not a crash).
        const auto auto_req = parse_request(JsonValue::parse(R"({
            "messages":[{"role":"user","content":"call"}],
            "tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}]
        })").as_object(), Protocol::chat);
        std::string broken_text;
        int broken_calls = 0;
        ToolParser broken_parser(auto_req, {}, [&](std::string_view t) { broken_text += t; },
                                 [&](ToolCall) { ++broken_calls; });
        broken_parser.push("<tool_call>{\"name\":\"read_file\",\"arguments\":{unquoted}}</tool_call>");
        broken_parser.finish();
        check(broken_calls == 0 && !broken_parser.truncated_call() && broken_text.find("unquoted") != std::string::npos,
              "Irrecoverable malformed JSON inside closed <tool_call> must emit raw text cleanly");
    }
    test_model_behavior_and_jinja_edge_cases();
    std::cout << "[agent] Thinking tags, reasoning streaming and non-streaming for all three protocols passed\n";
}

}  // namespace fusionrt::test
