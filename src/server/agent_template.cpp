#include "agent.h"
#include "agent_reasoning.h"
#include "jinja_template.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <iostream>
#include <stdexcept>

namespace fusionrt::agent {
namespace {

constexpr std::string_view tool_open = "<tool_call>", tool_close = "</tool_call>";
constexpr std::string_view think_open = "<think>", think_close = "</think>";
constexpr std::string_view channel_open = "<|channel>thought\n", channel_close = "<channel|>";
constexpr std::string_view mistral_think_open = "[THINK]", mistral_think_close = "[/THINK]";
constexpr std::string_view harmony_think_open = "<|channel|>analysis<|message|>", harmony_think_close = "<|end|>";
constexpr std::string_view gemma_call_open = "<|tool_call>", gemma_call_close = "<tool_call|>";
constexpr std::string_view gemma_quote = "<|\"|>";
constexpr std::string_view ds_calls_open = "<\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "begin\xef\xbd\x9c>";
constexpr std::string_view ds_calls_close = "<\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "end\xef\xbd\x9c>";
constexpr std::string_view ds_call_open = "<\xef\xbd\x9c" "tool\xe2\x96\x81" "call\xe2\x96\x81" "begin\xef\xbd\x9c>";
constexpr std::string_view ds_call_close = "<\xef\xbd\x9c" "tool\xe2\x96\x81" "call\xe2\x96\x81" "end\xef\xbd\x9c>";
constexpr std::string_view ds_sep = "<\xef\xbd\x9c" "tool\xe2\x96\x81" "sep\xef\xbd\x9c>";
constexpr std::string_view ds_outs_open = "<\xef\xbd\x9c" "tool\xe2\x96\x81" "outputs\xe2\x96\x81" "begin\xef\xbd\x9c>";
constexpr std::string_view ds_outs_close = "<\xef\xbd\x9c" "tool\xe2\x96\x81" "outputs\xe2\x96\x81" "end\xef\xbd\x9c>";
constexpr std::string_view ds_out_open = "<\xef\xbd\x9c" "tool\xe2\x96\x81" "output\xe2\x96\x81" "begin\xef\xbd\x9c>";
constexpr std::string_view ds_out_close = "<\xef\xbd\x9c" "tool\xe2\x96\x81" "output\xe2\x96\x81" "end\xef\xbd\x9c>";
constexpr std::string_view mistral_calls_open = "[TOOL_CALLS]", mistral_args = "[ARGS]";
constexpr std::string_view python_tag = "<|python_tag|>";
constexpr std::string_view function_open = "<function=", function_close = "</function>";
constexpr std::string_view parameter_open = "<parameter=", parameter_close = "</parameter>";
constexpr std::string_view arguments_open = "<arguments>", arguments_close = "</arguments>";
constexpr std::string_view whitespace = " \t\r\n";
constexpr std::array entities{std::pair{'&', std::string_view("&amp;")},
    std::pair{'<', std::string_view("&lt;")}, std::pair{'>', std::string_view("&gt;")},
    std::pair{'\'', std::string_view("&apos;")}, std::pair{'"', std::string_view("&quot;")},
    std::pair{'\r', std::string_view("&#13;")}};

bool valid_tag_name(std::string_view name) {
    return !name.empty() && name.find_first_of("<>\r\n") == name.npos;
}

std::string xml_escape(std::string_view value) {
    std::string result;
    for (char c : value) {
        if (c == '&') result += "&amp;";
        else if (c == '<') result += "&lt;";
        else if (c == '\r') result += "&#13;";
        else result += c;
    }
    return result;
}

std::string xml_value(std::string_view value, bool literal) {
    if (value.starts_with("\r\n")) value.remove_prefix(2);
    else if (value.starts_with('\n')) value.remove_prefix(1);
    if (value.ends_with("\r\n")) value.remove_suffix(2);
    else if (value.ends_with('\n')) value.remove_suffix(1);
    if (literal) return std::string(value);
    std::string result;
    while (!value.empty()) {
        if (value.front() == '&') {
            const auto entity = std::find_if(entities.begin(), entities.end(),
                [&](const auto& e) { return value.starts_with(e.second); });
            if (entity != entities.end()) {
                result += entity->first;
                value.remove_prefix(entity->second.size());
                continue;
            }
        }
        result += value.front();
        value.remove_prefix(1);
    }
    return result;
}

std::string repair_tool_json(std::string_view raw) {
    std::string out;
    out.reserve(raw.size() + 8);
    bool in_string = false, escape = false;
    for (size_t i = 0; i < raw.size(); ++i) {
        const char c = raw[i];
        if (in_string) {
            if (escape) {
                out.push_back(c);
                escape = false;
            } else if (c == '\\') {
                out.push_back(c);
                escape = true;
            } else if (c == '"') {
                out.push_back(c);
                in_string = false;
            } else if (c == '\n') {
                out += "\\n";
            } else if (c == '\r') {
                out += "\\r";
            } else if (c == '\t') {
                out += "\\t";
            } else if (static_cast<unsigned char>(c) < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                out += buf;
            } else {
                out.push_back(c);
            }
            continue;
        }
        if (c == '"') {
            out.push_back(c);
            in_string = true;
            continue;
        }
        if (c == ',') {
            size_t j = i + 1;
            while (j < raw.size() && whitespace.find(raw[j]) != whitespace.npos) ++j;
            if (j < raw.size() && (raw[j] == '}' || raw[j] == ']')) continue;
        }
        out.push_back(c);
    }
    return out;
}

std::optional<JsonValue> parse_json(std::string_view raw) {
    auto try_parse = [](const std::string& text) -> std::optional<JsonValue> {
        try { return JsonValue::parse(text); }
        catch (const std::runtime_error&) { return {}; }
        catch (const std::invalid_argument&) { return {}; }
        catch (const std::out_of_range&) { return {}; }
    };
    if (auto strict = try_parse(std::string(raw))) return strict;
    return try_parse(repair_tool_json(raw));
}

constexpr int kMaxParseDepth = 128;

void collect_schema_types(const JsonValue& schema, JsonArray& out, int depth = 0) {
    if (depth >= kMaxParseDepth || !schema.is_object()) return;
    const auto& obj = schema.as_object();
    const auto& type = field(obj, "type");
    if (type.is_string()) out.push_back(type);
    else if (type.is_array()) {
        for (const auto& t : type.as_array()) out.push_back(t);
    }
    for (const char* key : {"anyOf", "oneOf"}) {
        const auto& u = field(obj, key);
        if (!u.is_array()) continue;
        for (const auto& branch : u.as_array()) collect_schema_types(branch, out, depth + 1);
    }
}

std::optional<JsonValue> coerce(std::string raw, const JsonValue& schema) {
    if (!schema.is_object()) return JsonValue(std::move(raw));
    JsonArray types;
    collect_schema_types(schema, types);
    bool string_allowed = false, typed = false;
    std::optional<JsonValue> parsed;
    for (const auto& t : types) {
        if (!t.is_string()) continue;
        const auto& name = t.as_string();
        if (name == "string") { string_allowed = true; continue; }
        if (name != "integer" && name != "number" && name != "boolean" && name != "null" &&
            name != "object" && name != "array") continue;
        if (!typed) {
            parsed = parse_json(raw);
            if (!parsed) {
                std::string_view sv(raw);
                while (!sv.empty() && whitespace.find(sv.front()) != whitespace.npos) sv.remove_prefix(1);
                while (!sv.empty() && whitespace.find(sv.back()) != whitespace.npos) sv.remove_suffix(1);
                if (sv == "True") parsed = JsonValue(true);
                else if (sv == "False") parsed = JsonValue(false);
                else if (sv == "None") parsed = JsonValue(nullptr);
            }
        }
        typed = true;
        if (parsed && ((name == "integer" && parsed->is_int()) ||
                       (name == "number" && parsed->is_number() && std::isfinite(parsed->as_double())) ||
                       (name == "boolean" && parsed->is_bool()) || (name == "null" && parsed->is_null()) ||
                       (name == "object" && parsed->is_object()) || (name == "array" && parsed->is_array()))) return parsed;
    }
    if (!typed || string_allowed) return JsonValue(std::move(raw));
    return {};
}

const JsonValue& parameter_schema(const ToolDef& tool, const std::string& name) {
    const auto& properties = field(tool.parameters, "properties");
    if (properties.is_object()) {
        const auto it = properties.as_object().find(name);
        if (it != properties.as_object().end()) return it->second;
    }
    return field(tool.parameters, "additionalProperties");
}

std::string pin_billing_header(std::string text) {
    const auto hdr = text.find("x-anthropic-billing-header:");
    if (hdr == std::string::npos) return text;
    const auto eol = text.find('\n', hdr);
    const auto cch = text.find("cch=", hdr);
    if (cch == std::string::npos || (eol != std::string::npos && cch > eol)) return text;
    size_t pos = cch + 4;
    size_t end = pos;
    while (end < text.size() && std::isxdigit(static_cast<unsigned char>(text[end]))) ++end;
    if (end > pos && (end == text.size() || text[end] == ';' || text[end] == ' ' || text[end] == '\r' || text[end] == '\n')) {
        text.replace(pos, end - pos, end - pos, 'f');
    }
    return text;
}

bool is_parameter_close_boundary(std::string_view after) {
    while (!after.empty() && whitespace.find(after.front()) != whitespace.npos) after.remove_prefix(1);
    return after.empty() || after.starts_with(parameter_open) ||
        after.starts_with(function_close) || after.starts_with(tool_close);
}

size_t find_parameter_close(std::string_view raw) {
    size_t pos = 0, last = raw.npos;
    while (pos < raw.size()) {
        const size_t hit = raw.find(parameter_close, pos);
        if (hit == raw.npos) break;
        last = hit;
        if (is_parameter_close_boundary(raw.substr(hit + parameter_close.size()))) return hit;
        pos = hit + parameter_close.size();
    }
    return last;
}

std::string normalize_tool_alias(std::string_view name) {
    for (const std::string_view pfx : {"functions.", "tools.", "default_api."}) {
        if (name.starts_with(pfx) && name.size() > pfx.size()) {
            name.remove_prefix(pfx.size());
            break;
        }
    }
    std::string out;
    out.reserve(name.size());
    bool prev_sep = false;
    for (char c : name) {
        if (c == '.' || c == '_' || c == ':') {
            if (!prev_sep) out.push_back('_');
            prev_sep = true;
        } else {
            out.push_back(c);
            prev_sep = false;
        }
    }
    return out;
}

void skip_space(std::string_view& raw) {
    raw.remove_prefix(std::min(raw.size(), raw.find_first_not_of(whitespace)));
}

std::string_view trim(std::string_view text) {
    skip_space(text);
    while (!text.empty() && whitespace.find(text.back()) != whitespace.npos) text.remove_suffix(1);
    return text;
}

bool has_inline_think(const Message& msg, bool gemma) {
    std::string combined;
    for (const auto& block : msg.content) {
        if (const auto* text = std::get_if<std::string>(&block)) combined += *text;
    }
    std::string_view sv(combined);
    skip_space(sv);
    return (sv.starts_with(think_open) && sv.find(think_close, think_open.size()) != sv.npos) ||
           (gemma && sv.starts_with(channel_open) && sv.find(channel_close, channel_open.size()) != sv.npos);
}

bool is_wrapped_think(std::string_view text) {
    text = trim(text);
    return text.starts_with(think_open) && text.ends_with(think_close) &&
           text.find(think_close, think_open.size()) == text.size() - think_close.size();
}

std::optional<std::string_view> read_tag(std::string_view& raw, std::string_view opener) {
    if (!raw.starts_with(opener)) return {};
    const auto end = raw.find('>', opener.size());
    if (end == raw.npos) return {};
    const auto name = raw.substr(opener.size(), end - opener.size());
    if (!valid_tag_name(name)) return {};
    raw.remove_prefix(end + 1);
    return name;
}

std::optional<std::string_view> read_xml_function_name(std::string_view& raw) {
    for (const std::string_view pfx : {function_open, std::string_view("<function:"), std::string_view("<=")}) {
        if (raw.starts_with(pfx)) return read_tag(raw, pfx);
    }
    return {};
}

size_t partial_suffix(std::string_view s, std::string_view marker) {
    for (size_t n = std::min(s.size(), marker.size() - 1); n; --n) {
        if (s.ends_with(marker.substr(0, n))) return n;
    }
    return 0;
}

std::string format_gemma4_value(const JsonValue& val, bool escape_keys, int depth = 0) {
    if (depth >= kMaxParseDepth) throw std::invalid_argument("Gemma 4 tool value exceeds maximum nesting depth");
    if (val.is_string()) return std::string(gemma_quote) + val.as_string() + std::string(gemma_quote);
    if (val.is_bool()) return std::get<bool>(val.val) ? "true" : "false";
    if (val.is_null()) return "null";
    if (val.is_int() || val.is_number()) return val.dump(0);
    if (val.is_array()) {
        std::string out = "[";
        const auto& arr = val.as_array();
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i) out += ',';
            out += format_gemma4_value(arr[i], escape_keys, depth + 1);
        }
        return out + ']';
    }
    if (val.is_object()) {
        std::string out = "{";
        bool first = true;
        for (const auto& [k, v] : val.as_object()) {
            if (!first) out += ',';
            first = false;
            if (escape_keys) out += std::string(gemma_quote) + k + std::string(gemma_quote);
            else out += k;
            out += ':';
            out += format_gemma4_value(v, escape_keys, depth + 1);
        }
        return out + '}';
    }
    return "null";
}

std::string format_gemma4_schema(const JsonObject& obj, int depth = 0) {
    if (depth >= kMaxParseDepth) throw std::invalid_argument("Gemma 4 tool schema exceeds maximum nesting depth");
    // Match Gemma 4's format_parameters (uppercase type names, unquoted schema keys, <|"|> string values).
    std::string out = "{";
    bool first = true;
    for (const auto& [k, v] : obj) {
        if (!first) out += ',';
        first = false;
        out += k + ':';
        if (k == "type" && v.is_string()) {
            std::string up = v.as_string();
            for (char& c : up) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
            out += std::string(gemma_quote) + up + std::string(gemma_quote);
        } else if (k == "properties" && v.is_object()) {
            out += '{';
            bool pfirst = true;
            for (const auto& [pk, pv] : v.as_object()) {
                if (!pfirst) out += ',';
                pfirst = false;
                out += pk + ':';
                if (pv.is_object()) out += format_gemma4_schema(pv.as_object(), depth + 1);
                else out += format_gemma4_value(pv, false, depth + 1);
            }
            out += '}';
        } else if (v.is_object()) {
            out += format_gemma4_schema(v.as_object(), depth + 1);
        } else {
            out += format_gemma4_value(v, false, depth + 1);
        }
    }
    return out + '}';
}

std::optional<JsonValue> parse_gemma4_value(std::string_view& s, int depth = 0) {
    if (depth >= kMaxParseDepth) return {};
    skip_space(s);
    if (s.empty()) return {};
    if (s.starts_with(gemma_quote)) {
        s.remove_prefix(gemma_quote.size());
        const auto end = s.find(gemma_quote);
        if (end == s.npos) return {};
        std::string val(s.substr(0, end));
        s.remove_prefix(end + gemma_quote.size());
        return JsonValue(std::move(val));
    }
    if (s.front() == '"') {
        size_t i = 1;
        bool esc = false;
        while (i < s.size()) {
            if (esc) { esc = false; ++i; continue; }
            if (s[i] == '\\') { esc = true; ++i; continue; }
            if (s[i] == '"') break;
            ++i;
        }
        if (i >= s.size()) return {};
        auto parsed = parse_json(s.substr(0, i + 1));
        if (!parsed) return {};
        s.remove_prefix(i + 1);
        return parsed;
    }
    if (s.front() == '{') {
        s.remove_prefix(1);
        JsonObject obj;
        skip_space(s);
        if (!s.empty() && s.front() == '}') { s.remove_prefix(1); return JsonValue(std::move(obj)); }
        while (!s.empty()) {
            skip_space(s);
            if (s.empty()) return {};
            std::string key;
            if (s.starts_with(gemma_quote) || s.front() == '"') {
                auto kv = parse_gemma4_value(s, depth + 1);
                if (!kv || !kv->is_string()) return {};
                key = kv->as_string();
            } else {
                const auto colon = s.find(':');
                if (colon == s.npos) return {};
                key = std::string(trim(s.substr(0, colon)));
                s.remove_prefix(colon);
            }
            skip_space(s);
            if (s.empty() || s.front() != ':') return {};
            s.remove_prefix(1);
            auto val = parse_gemma4_value(s, depth + 1);
            if (!val || !obj.emplace(std::move(key), std::move(*val)).second) return {};
            skip_space(s);
            if (!s.empty() && s.front() == ',') { s.remove_prefix(1); continue; }
            if (!s.empty() && s.front() == '}') { s.remove_prefix(1); return JsonValue(std::move(obj)); }
            return {};
        }
        return {};
    }
    if (s.front() == '[') {
        s.remove_prefix(1);
        JsonArray arr;
        skip_space(s);
        if (!s.empty() && s.front() == ']') { s.remove_prefix(1); return JsonValue(std::move(arr)); }
        while (!s.empty()) {
            auto item = parse_gemma4_value(s, depth + 1);
            if (!item) return {};
            arr.push_back(std::move(*item));
            skip_space(s);
            if (!s.empty() && s.front() == ',') { s.remove_prefix(1); continue; }
            if (!s.empty() && s.front() == ']') { s.remove_prefix(1); return JsonValue(std::move(arr)); }
            return {};
        }
        return {};
    }
    size_t end = 0;
    while (end < s.size() && s[end] != ',' && s[end] != '}' && s[end] != ']' &&
           whitespace.find(s[end]) == whitespace.npos) ++end;
    const auto tok = s.substr(0, end);
    s.remove_prefix(end);
    if (tok == "true") return JsonValue(true);
    if (tok == "false") return JsonValue(false);
    if (tok == "null") return JsonValue(nullptr);
    return parse_json(tok);
}

std::string dump_call(const ToolCall& call, ToolSyntax syntax, bool literal = false) {
    const bool llama = syntax == ToolSyntax::llama_json;
    if (syntax == ToolSyntax::gemma4) {
        return std::string(gemma_call_open) + "call:" + call.name +
               format_gemma4_value(JsonValue(call.arguments), false) + std::string(gemma_call_close);
    }
    if (syntax == ToolSyntax::deepseek) {
        return std::string(ds_call_open) + "function" + std::string(ds_sep) + call.name + "\n```json\n" +
               JsonValue(call.arguments).dump(0) + "\n```" + std::string(ds_call_close);
    }
    if (syntax == ToolSyntax::mistral) {
        return std::string(mistral_calls_open) +
               JsonValue(JsonArray{JsonObject{{"name", call.name}, {"arguments", call.arguments}}}).dump(0);
    }
    if (syntax == ToolSyntax::tagged_xml) {
        if (!valid_tag_name(call.name)) throw std::invalid_argument("Invalid XML tool name");
        std::string out = "<tool_call>\n<function=" + call.name + ">\n";
        for (const auto& [key, value] : call.arguments) {
            if (!valid_tag_name(key)) throw std::invalid_argument("Invalid XML tool parameter name");
            const auto raw = value.is_string() ? value.as_string() : value.dump(0);
            out += "<parameter=" + key + ">\n" + (literal ? raw : xml_escape(raw)) + "\n</parameter>\n";
        }
        return out + "</function>\n</tool_call>";
    }
    auto json = JsonValue(JsonObject{{"name", call.name},
                                     {llama ? "parameters" : "arguments", call.arguments}}).dump(0);
    return llama ? json : "<tool_call>\n" + json + "\n</tool_call>";
}

std::string tool_instructions(const AgentRequest& req, ToolSyntax syntax, bool qwen4) {
    const bool llama = syntax == ToolSyntax::llama_json;
    if (req.tools.empty() || req.choice == Choice::none) return {};
    if (syntax == ToolSyntax::gemma4) {
        std::string out;
        for (const auto& tool : req.tools) {
            out += "<|tool>declaration:" + tool.name + "{description:" + std::string(gemma_quote) +
                   tool.description + std::string(gemma_quote);
            if (!tool.parameters.empty()) out += ",parameters:" + format_gemma4_schema(tool.parameters);
            out += "}<tool|>";
        }
        return out;
    }
    if (syntax == ToolSyntax::mistral) {
        JsonArray arr;
        for (const auto& tool : req.tools) {
            arr.emplace_back(JsonObject{{"type", "function"},
                                        {"function", JsonObject{{"name", tool.name},
                                                                {"description", tool.description},
                                                                {"parameters", tool.parameters}}}});
        }
        return "[AVAILABLE_TOOLS]" + JsonValue(std::move(arr)).dump(0) + "[/AVAILABLE_TOOLS]";
    }
    std::string tools;
    for (const auto& tool : req.tools) {
        JsonObject def{{"name", tool.name}, {"description", tool.description}, {"parameters", tool.parameters}};
        tools += JsonValue(JsonObject{{"type", "function"}, {"function", std::move(def)}}).dump(llama ? 4 : 0);
        tools += llama ? "\n\n" : "\n";
    }
    if (llama) {
        return "Given the following functions, please respond with a JSON for a function call with its proper "
               "arguments that best answers the given prompt.\n\n"
               "Respond in the format {\"name\": function name, \"parameters\": dictionary of argument name "
               "and its value}.Do not use variables.\n\n" + tools;
    }
    if (syntax == ToolSyntax::deepseek) {
        return "## Tools\n\nYou have access to the following tools:\n" + tools +
               "\nTo call a tool, respond with:\n" + std::string(ds_calls_open) + std::string(ds_call_open) +
               "function" + std::string(ds_sep) + "<tool_name>\n```json\n<arguments_json>\n```" +
               std::string(ds_call_close) + std::string(ds_calls_close);
    }
    const auto header = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n" +
                        tools + "</tools>\n\n";
    if (qwen4) {
        return header + "If you choose to call a function, use exactly this format:\n"
                        "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
                        "{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    }
    if (syntax == ToolSyntax::tagged_xml) {
        return header + "For each function call, use the following format. Use one parameter tag per argument. "
                        "Write objects and arrays as JSON, and escape literal closing tags in values with &lt;.\n"
                        "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_name>\n"
                        "value\n</parameter>\n</function>\n</tool_call>";
    }
    return header + "For each function call, return a json object with function name and arguments "
                    "within <tool_call></tool_call> XML tags:\n<tool_call>\n"
                    "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
}

std::string special_token_text(const BpeTokenizer& tokenizer, int32_t id) {
    if (id < 0) return {};
    static constexpr std::array<std::string_view, 17> kKnownSpecials{
        "<|begin_of_text|>", "<s>", "<bos>", "<|startoftext|>",
        "<\xef\xbd\x9c" "begin\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>",
        "[gMASK]", "</s>", "<eos>", "<|im_end|>", "<|eot_id|>", "<|eom_id|>",
        "<|endoftext|>", "<|end|>", "<end_of_turn>", "<turn|>",
        "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>",
        "<|return|>"
    };
    for (const auto cand : kKnownSpecials) {
        if (tokenizer.token_id(cand) == id) return std::string(cand);
    }
    return tokenizer.decode_token(id);
}

void append_tool_result(const ToolResult& result, auto append_text, auto append_image) {
    if (result.is_error) append_text("Tool error: ");
    size_t pos = 0;
    const std::string_view value = result.content;
    for (const auto& attachment : result.images) {
        append_text(value.substr(pos, attachment.offset - pos));
        append_image(attachment.image);
        pos = attachment.offset;
    }
    append_text(value.substr(pos));
}

std::string image_probe(size_t index) {
    return "[image:" + std::to_string(index) + "]";
}

// A string template may omit, repeat or reorder messages. Compare two renders
// that differ only at real attachments, so literal "<image>" text is harmless.
void locate_jinja_images(AgentPrompt& prompt, std::string_view probe) {
    std::string_view original = prompt.text;
    for (size_t i = 0; i < prompt.images.size(); ++i) {
        const auto [a, b] = std::mismatch(original.begin(), original.end(), probe.begin(), probe.end());
        original.remove_prefix(a - original.begin());
        probe.remove_prefix(b - probe.begin());
        const auto marker = image_probe(i);
        if (!original.starts_with(image_placeholder) || !probe.starts_with(marker))
            throw std::invalid_argument("Jinja template must preserve each image once in input order");
        prompt.image_offsets.push_back(prompt.text.size() - original.size());
        original.remove_prefix(image_placeholder.size());
        probe.remove_prefix(marker.size());
    }
    if (original != probe) throw std::invalid_argument("Jinja template changed or duplicated image content");
}

JsonObject build_jinja_context(const AgentRequest& req, const BpeTokenizer& tokenizer, AgentPrompt& prompt,
                               const ServeBehaviorDefaults* server_defaults, std::span<const Image> preset_images,
                               bool probe) {
    JsonArray jmsgs;
    size_t index = 0;
    auto append_image = [&](std::string& text, const Image& image) {
        if (probe) text += image_probe(index++);
        else {
            text += image_placeholder;
            prompt.images.push_back(&image);
        }
    };
    for (const auto& msg : req.messages) {
        const char* role_name = msg.role == Role::system ? "system"
                              : msg.role == Role::user ? "user"
                              : msg.role == Role::assistant ? "assistant" : "tool";
        std::string text, thought;
        if (msg.role == Role::user) {
            for (const auto& image : preset_images) append_image(text, image);
            preset_images = {};
        }
        JsonArray calls;
        bool emitted_any = false;
        auto flush_msg = [&](bool force) {
            if (!force && text.empty() && thought.empty() && calls.empty()) return;
            JsonObject jm;
            jm["role"] = role_name;
            jm["content"] = std::move(text);
            if (!thought.empty()) jm["reasoning_content"] = std::move(thought);
            if (!calls.empty()) jm["tool_calls"] = std::move(calls);
            jmsgs.emplace_back(std::move(jm));
            text.clear();
            thought.clear();
            calls.clear();
            emitted_any = true;
        };
        for (const auto& blk : msg.content) {
            if (const auto* t = std::get_if<Thought>(&blk)) thought += t->text;
            else if (const auto* s = std::get_if<std::string>(&blk)) text += *s;
            else if (const auto* image = std::get_if<Image>(&blk)) append_image(text, *image);
            else if (const auto* c = std::get_if<ToolCall>(&blk)) {
                calls.emplace_back(JsonObject{
                    {"id", c->id}, {"type", "function"},
                    {"function", JsonObject{{"name", c->name}, {"arguments", c->arguments}}}});
            } else if (const auto* r = std::get_if<ToolResult>(&blk)) {
                flush_msg(false);
                JsonObject tm;
                tm["role"] = "tool";
                tm["tool_call_id"] = r->call_id;
                if (!r->name.empty()) tm["name"] = r->name;
                std::string body;
                append_tool_result(*r, [&](std::string_view chunk) { body += chunk; },
                                   [&](const Image& image) { append_image(body, image); });
                tm["content"] = std::move(body);
                jmsgs.emplace_back(std::move(tm));
                emitted_any = true;
            }
        }
        flush_msg(!emitted_any);
    }
    JsonArray jtools;
    if (req.choice != Choice::none) {
        for (const auto& t : req.tools) {
            jtools.emplace_back(JsonObject{
                {"type", "function"},
                {"function", JsonObject{{"name", t.name}, {"description", t.description}, {"parameters", t.parameters}}}});
        }
    }
    JsonObject ctx;
    ctx["messages"] = std::move(jmsgs);
    if (!jtools.empty()) ctx["tools"] = std::move(jtools);
    ctx["add_generation_prompt"] = true;
    ctx["bos_token"] = special_token_text(tokenizer, tokenizer.bos_id());
    ctx["eos_token"] = special_token_text(tokenizer, tokenizer.eos_id());
    if (prompt.reasoning_template == ReasoningTemplate::qwen4) ctx["enable_thinking"] = prompt.thinking_enabled;
    else if (req.generation.thinking_mode == ThinkingMode::disabled) ctx["enable_thinking"] = false;
    else if (req.generation.thinking_mode == ThinkingMode::enabled) ctx["enable_thinking"] = true;
    else if (server_defaults && server_defaults->enable_thinking.has_value())
        ctx["enable_thinking"] = *server_defaults->enable_thinking;
    else if (prompt.thinking_enabled) ctx["enable_thinking"] = true;
    if (prompt.reasoning_template == ReasoningTemplate::recipient ||
        prompt.reasoning_template == ReasoningTemplate::qwen4)
        ctx["reasoning_effort"] = prompt.reasoning.at("effective_effort");
    else if (!req.generation.reasoning_effort.empty()) ctx["reasoning_effort"] = req.generation.reasoning_effort;
    else if (server_defaults && !server_defaults->reasoning_effort.empty())
        ctx["reasoning_effort"] = server_defaults->reasoning_effort;
    if (req.generation.preserve_thinking.has_value()) {
        ctx["preserve_thinking"] = *req.generation.preserve_thinking;
        ctx["preserve_reasoning"] = *req.generation.preserve_thinking;
        ctx["clear_thinking"] = !*req.generation.preserve_thinking;
    }
    for (const auto& [k, v] : req.generation.extra_template_kwargs) {
        if (!ctx.contains(k)) ctx[k] = v;
    }
    return ctx;
}

std::string qwen4_assistant(const Message& msg, bool strip_thought) {
    std::string thought, content, calls;
    for (const auto& block : msg.content) {
        if (const auto* t = std::get_if<Thought>(&block)) {
            if (!strip_thought) thought += t->text;
        }
        else if (const auto* text = std::get_if<std::string>(&block)) content += *text;
        else if (const auto* call = std::get_if<ToolCall>(&block))
            calls += dump_call(*call, ToolSyntax::tagged_xml, true);
        else throw std::invalid_argument("Invalid Qwen4 assistant block");
    }
    const auto answer = trim(content);
    if (!strip_thought && answer.starts_with(think_open) && answer.find(think_close) != answer.npos)
        return std::string(answer) + calls;
    std::string body(trim(thought));
    if (!is_wrapped_think(body)) body = "<think>" + body + "</think>";
    body += answer;
    return body + calls;
}

// Native calls omit their IDs, so adjacent parallel results must follow
// call order. Move references to keep attachments and errors with the text.
// Jinja templates receive the original messages with explicit IDs.
std::vector<const ToolResult*> native_tool_results(const AgentRequest& req) {
    std::vector<const ToolResult*> results;
    // Pending calls can span assistant messages, e.g. reasoning between calls.
    size_t first = 0;
    auto flush = [&] {
        if (first == results.size()) return;
        std::ranges::stable_sort(results.begin() + first, results.end(), {}, &ToolResult::call_order);
        first = results.size();
    };
    for (const auto& msg : req.messages) {
        if (msg.role == Role::assistant) flush();
        for (const auto& block : msg.content) {
            if (const auto* result = std::get_if<ToolResult>(&block)) results.push_back(result);
            else flush();
        }
    }
    flush();
    return results;
}

}  // namespace

AgentPrompt render_prompt(const AgentRequest& req, const BpeTokenizer& tokenizer,
                           std::span<const Image> preset_images,
                           const ServeBehaviorDefaults* server_defaults) {
    const auto format = tokenizer.chat_format();
    if (!preset_images.empty() && std::none_of(req.messages.begin(), req.messages.end(),
            [](const auto& msg) { return msg.role == Role::user; }))
        throw std::invalid_argument("Preset images require a user message");
    const bool llama = format == ChatFormat::llama;
    std::vector<ChatMessage> messages;
    AgentPrompt prompt;
    const auto reasoning = prepare_reasoning(req, tokenizer, prompt, server_defaults);
    const bool qwen4 = prompt.reasoning_template == ReasoningTemplate::qwen4;
    const bool qwen38 = prompt.reasoning_template == ReasoningTemplate::qwen38;
    const bool gemma = prompt.reasoning_template == ReasoningTemplate::gemma4 ||
                       tokenizer.chat_template_kind() == ChatTemplateKind::gemma4;
    const bool deepseek = format == ChatFormat::deepseek;
    const bool mistral = format == ChatFormat::mistral;
    const auto tmpl = tokenizer.chat_template();
    const bool forced_tool = req.choice == Choice::required || req.choice == Choice::named;
    if (format == ChatFormat::jinja && tokenizer.recipient_template() && tmpl.find("<atem:function_calls>") != tmpl.npos) {
        prompt.tool_syntax = ToolSyntax::atem;
    } else if (gemma && tokenizer.token_id("<|tool_call>") >= 0 && tokenizer.token_id("<tool_call|>") >= 0) {
        prompt.tool_syntax = ToolSyntax::gemma4;
    } else if (deepseek && (tmpl.find(ds_calls_open) != tmpl.npos || tokenizer.token_id(ds_calls_open) >= 0)) {
        prompt.tool_syntax = ToolSyntax::deepseek;
    } else if (mistral && (tmpl.find(mistral_calls_open) != tmpl.npos || tokenizer.token_id(mistral_calls_open) >= 0)) {
        prompt.tool_syntax = ToolSyntax::mistral;
    } else if (qwen4 || (tmpl.find(function_open) != tmpl.npos && tmpl.find(parameter_close) != tmpl.npos)) {
        prompt.tool_syntax = ToolSyntax::tagged_xml;
    } else if (llama) {
        prompt.tool_syntax = ToolSyntax::llama_json;
    } else {
        prompt.tool_syntax = ToolSyntax::tagged_json;
    }
    auto append_forced_tool_prefix = [&]() {
        if (!forced_tool || prompt.tool_syntax == ToolSyntax::atem) return;
        if (prompt.tool_syntax == ToolSyntax::gemma4) {
            prompt.call_prefix = std::string(gemma_call_open) + "call:";
            if (req.choice == Choice::named) prompt.call_prefix += req.tool_name + "{";
        } else if (prompt.tool_syntax == ToolSyntax::deepseek) {
            prompt.call_prefix = std::string(ds_calls_open) + std::string(ds_call_open) + "function" + std::string(ds_sep);
            if (req.choice == Choice::named) prompt.call_prefix += req.tool_name + "\n```json\n";
        } else if (prompt.tool_syntax == ToolSyntax::mistral) {
            prompt.call_prefix = std::string(mistral_calls_open) + "[";
            if (req.choice == Choice::named)
                prompt.call_prefix += "{\"name\":" + JsonValue(req.tool_name).dump(0) + ",\"arguments\":";
        } else {
            const bool bare_json = prompt.tool_syntax == ToolSyntax::llama_json;
            if (!bare_json) prompt.call_prefix = "<tool_call>\n";
            if (prompt.tool_syntax == ToolSyntax::tagged_xml) {
                // '=' can merge with the first letters of the name. With an
                // unknown tool, stop at the same boundary used by history replay.
                if (req.choice == Choice::named) {
                    if (!valid_tag_name(req.tool_name)) throw std::invalid_argument("Invalid XML tool name");
                    prompt.call_prefix += function_open;
                    prompt.call_prefix += req.tool_name + ">\n";
                }
            } else if (req.choice == Choice::named) {
                prompt.call_prefix += "{\"name\":" + JsonValue(req.tool_name).dump(0) +
                                      (bare_json ? ",\"parameters\":" : ",\"arguments\":");
            } else if (bare_json) prompt.call_prefix = "{";
        }
        prompt.text += prompt.call_prefix;
    };
    if (format == ChatFormat::jinja && !tmpl.empty()) {
        try {
            auto render = [&](bool probe) {
                return render_jinja_template(tmpl, build_jinja_context(req, tokenizer, prompt, server_defaults,
                                                                       preset_images, probe));
            };
            prompt.text = render(false);
            if (!prompt.images.empty()) locate_jinja_images(prompt, render(true));
            const bool opens_think = prompt.text.ends_with("<think>\n") || prompt.text.ends_with("<think>");
            const bool opens_gemma = prompt.text.ends_with("<|channel>thought\n") || prompt.text.ends_with("<|channel>thought");
            const bool opens_mistral = prompt.text.ends_with("[THINK]\n") || prompt.text.ends_with("[THINK]");
            const bool opens_harmony = prompt.text.ends_with("<|channel|>analysis<|message|>");
            if (opens_think || opens_gemma || opens_mistral || opens_harmony) {
                prompt.open_thought = true;
                prompt.thinking_enabled = true;
                if (opens_gemma) {
                    prompt.reasoning_template = ReasoningTemplate::gemma4;
                    if (prompt.think_close_id < 0) prompt.think_close_id = tokenizer.token_id("<channel|>");
                } else if (opens_mistral) {
                    prompt.reasoning_template = ReasoningTemplate::mistral;
                    if (prompt.think_close_id < 0) prompt.think_close_id = tokenizer.token_id("[/THINK]");
                } else if (opens_harmony) {
                    prompt.reasoning_template = ReasoningTemplate::harmony;
                    if (prompt.think_close_id < 0) prompt.think_close_id = tokenizer.token_id("<|end|>");
                } else if (prompt.think_close_id < 0) {
                    prompt.think_close_id = tokenizer.token_id("</think>");
                }
            }
            if (!prompt.open_thought) append_forced_tool_prefix();
            return prompt;
        } catch (const JinjaError& e) {
            throw std::invalid_argument(std::string("Failed rendering chat template: ") + e.what());
        }
    }
    const auto instructions = tool_instructions(req, prompt.tool_syntax, qwen4);
    const bool llama_tools_in_user = llama && tmpl.find("tools_in_user_message") != std::string_view::npos;
    bool has_system = !reasoning.system_instruction.empty();
    std::string system = gemma ? "" : reasoning.system_instruction;
    auto append_system = [&](const std::string& text) {
        if (!system.empty()) system += "\n\n";
        system += text;
        has_system = true;
    };
    if ((qwen4 || qwen38) && !instructions.empty()) append_system(instructions);
    size_t leading_systems = 0;
    if (!qwen4) {
        for (const auto& msg : req.messages) {
            if (msg.role != Role::system) break;
            ++leading_systems;
            for (const auto& block : msg.content) append_system(pin_billing_header(std::get<std::string>(block)));
        }
    }
    if (!qwen4 && !qwen38 && !instructions.empty() && !llama_tools_in_user) append_system(instructions);
    if (has_system) messages.push_back({"system", std::move(system)});
    const auto ordered_results = native_tool_results(req);
    size_t result_index = 0;
    bool last_was_result = false;
    const bool strip_old_thoughts = req.generation.preserve_thinking.has_value() && !*req.generation.preserve_thinking;
    size_t last_user_idx = 0;
    if (strip_old_thoughts) {
        for (size_t i = req.messages.size(); i > 0; --i) {
            if (req.messages[i - 1].role == Role::user) { last_user_idx = i - 1; break; }
        }
    }
    for (size_t msg_idx = 0; msg_idx < req.messages.size(); ++msg_idx) {
        const auto& msg = req.messages[msg_idx];
        const bool strip_this_thought = strip_old_thoughts && msg.role == Role::assistant && msg_idx < last_user_idx;
        if (msg.role == Role::system) {
            // Qwen4's native effort/tools turn precedes the caller's system turns.
            // For other templates, leading system turns were merged above while
            // mid-conversation system turns stay in place as user turns so they do
            // not invalidate the cached conversation prefix.
            if (qwen4 || msg_idx >= leading_systems) {
                std::string text;
                for (const auto& block : msg.content) text += pin_billing_header(std::get<std::string>(block));
                messages.push_back({qwen4 ? "system" : "user", std::move(text)});
            }
            continue;
        }
        if (qwen4 && msg.role == Role::assistant) {
            messages.push_back({"assistant", qwen4_assistant(msg, strip_this_thought)});
            continue;
        }
        std::string content;
        std::vector<size_t> image_offsets;
        bool pending = false;
        const bool skip_thought = strip_this_thought || (msg.role == Role::assistant && has_inline_think(msg, gemma));
        bool rendered_thought = skip_thought;
        auto add_image = [&](const Image& image) {
            image_offsets.push_back(content.size());
            content += image_placeholder;
            prompt.images.push_back(&image);
            pending = true;
        };
        if (msg.role == Role::user) {
            for (const auto& image : preset_images) add_image(image);
            preset_images = {};
        }
        auto flush = [&] {
            if (!pending) return;
            if (!reasoning.history_prefix.empty() && msg.role == Role::assistant && !rendered_thought) {
                content.insert(0, reasoning.history_prefix);
                for (auto& offset : image_offsets) offset += reasoning.history_prefix.size();
            }
            messages.push_back({msg.role == Role::assistant ? "assistant" : "user", std::move(content),
                                std::move(image_offsets)});
            content.clear();
            image_offsets.clear();
            pending = false;
            last_was_result = false;
        };
        for (size_t i = 0; i < msg.content.size(); ++i) {
            const auto& block = msg.content[i];
            if (const auto* thought = std::get_if<Thought>(&block)) {
                std::string combined_thought = thought->text;
                while (i + 1 < msg.content.size() && std::holds_alternative<Thought>(msg.content[i + 1])) {
                    combined_thought += std::get<Thought>(msg.content[++i]).text;
                }
                if (skip_thought || combined_thought.empty()) continue;
                bool next_starts_with_newline = false;
                for (size_t j = i + 1; j < msg.content.size(); ++j) {
                    if (const auto* next_text = std::get_if<std::string>(&msg.content[j])) {
                        if (next_text->empty()) continue;
                        next_starts_with_newline = next_text->front() == '\n' || next_text->front() == '\r';
                        break;
                    }
                    break;
                }
                if (gemma) {
                    std::string_view value = combined_thought;
                    if (is_wrapped_think(value)) {
                        value = trim(value);
                        value.remove_prefix(think_open.size());
                        value.remove_suffix(think_close.size());
                    }
                    if (value.starts_with(channel_open) && value.ends_with(channel_close)) content += value;
                    else {
                        content += channel_open;
                        content += value;
                        if (!value.ends_with('\n')) content += '\n';
                        content += channel_close;
                    }
                    next_starts_with_newline = true;
                } else if (is_wrapped_think(combined_thought)) {
                    content += combined_thought;
                } else {
                    content += think_open;
                    if (!combined_thought.starts_with('\n') && !combined_thought.starts_with("\r\n")) content += '\n';
                    content += combined_thought;
                    if (!combined_thought.ends_with('\n')) content += '\n';
                    content += think_close;
                }
                if (!next_starts_with_newline) content += '\n';
                pending = true;
                rendered_thought = true;
            } else if (const auto* t = std::get_if<std::string>(&block)) {
                content += *t;
                pending = true;
            } else if (const auto* image = std::get_if<Image>(&block)) {
                add_image(*image);
            } else if (const auto* call = std::get_if<ToolCall>(&block)) {
                if (prompt.tool_syntax == ToolSyntax::deepseek) {
                    if (content.find(ds_calls_open) == std::string::npos) content += ds_calls_open;
                    content += dump_call(*call, prompt.tool_syntax);
                } else {
                    if (!content.empty() && content.back() != '\n' && prompt.tool_syntax != ToolSyntax::gemma4)
                        content += '\n';
                    content += dump_call(*call, prompt.tool_syntax);
                }
                pending = true;
            } else if (std::holds_alternative<ToolResult>(block)) {
                if (prompt.tool_syntax == ToolSyntax::deepseek && content.find(ds_calls_open) != std::string::npos &&
                    !content.ends_with(ds_calls_close)) {
                    content += ds_calls_close;
                }
                flush();
                const auto* result = ordered_results.at(result_index++);
                if (!result->images.empty() && (prompt.tool_syntax == ToolSyntax::gemma4 ||
                    prompt.tool_syntax == ToolSyntax::deepseek || prompt.tool_syntax == ToolSyntax::mistral))
                    throw std::invalid_argument("This tool response format does not support images");
                if (prompt.tool_syntax == ToolSyntax::gemma4) {
                    std::string body_str = (result->is_error ? "Tool error: " : "") + result->content;
                    std::string resp = "<|tool_response>response:" + (result->name.empty() ? std::string("unknown") : result->name);
                    if (auto parsed_obj = parse_json(body_str); parsed_obj && parsed_obj->is_object()) {
                        resp += format_gemma4_value(*parsed_obj, false);
                    } else {
                        resp += "{value:" + format_gemma4_value(JsonValue(body_str), false) + "}";
                    }
                    resp += "<tool_response|>";
                    if (last_was_result && !messages.empty()) messages.back().content += resp;
                    else messages.push_back({"user", std::move(resp)});
                    last_was_result = true;
                    continue;
                }
                if (prompt.tool_syntax == ToolSyntax::deepseek) {
                    std::string item = std::string(ds_out_open) + (result->is_error ? "Tool error: " : "") +
                                       result->content + std::string(ds_out_close);
                    if (last_was_result && !messages.empty() && messages.back().content.ends_with(ds_outs_close)) {
                        auto& prev = messages.back().content;
                        prev.insert(prev.size() - ds_outs_close.size(), item);
                    } else {
                        messages.push_back({"user", std::string(ds_outs_open) + item + std::string(ds_outs_close)});
                    }
                    last_was_result = true;
                    continue;
                }
                if (prompt.tool_syntax == ToolSyntax::mistral) {
                    JsonObject entry{{"call_id", result->call_id},
                                     {"content", (result->is_error ? "Tool error: " : "") + result->content}};
                    messages.push_back({"tool", "[TOOL_RESULTS]" + JsonValue(JsonArray{std::move(entry)}).dump(0) + "[/TOOL_RESULTS]"});
                    last_was_result = true;
                    continue;
                }
                ChatMessage reply{qwen4 ? "tool" : llama ? "ipython" : "user",
                                  qwen4 ? "" : llama ? "\"" : "<tool_response>\n"};
                auto append_text = [&](std::string_view text) {
                    if (llama) {
                        const auto quoted = JsonValue(std::string(text)).dump(0);
                        reply.content.append(quoted, 1, quoted.size() - 2);
                    } else reply.content += text;
                };
                append_tool_result(*result, append_text, [&](const Image& image) {
                    reply.image_offsets.push_back(reply.content.size());
                    reply.content += image_placeholder;
                    prompt.images.push_back(&image);
                });
                reply.content += qwen4 ? "\n" : llama ? "\"" : "\n</tool_response>";
                if (!llama && !qwen4 && last_was_result) {
                    auto& previous = messages.back();
                    previous.content += '\n';
                    for (const auto offset : reply.image_offsets) previous.image_offsets.push_back(previous.content.size() + offset);
                    previous.content += reply.content;
                } else messages.push_back(std::move(reply));
                last_was_result = true;
            }
        }
        if (prompt.tool_syntax == ToolSyntax::deepseek && content.find(ds_calls_open) != std::string::npos &&
            !content.ends_with(ds_calls_close)) {
            content += ds_calls_close;
        }
        flush();
    }
    if (llama_tools_in_user && !instructions.empty()) {
        const auto user = std::find_if(messages.begin(), messages.end(), [](const ChatMessage& msg) {
            return msg.role == "user";
        });
        if (user != messages.end()) {
            user->content.insert(0, instructions);
            for (auto& offset : user->image_offsets) offset += instructions.size();
        }
    }
    auto format_messages = [&](const std::vector<ChatMessage>& turns, bool generate,
                               std::vector<size_t>* offsets = nullptr) {
        auto text = tokenizer.format_chat_messages(turns, generate, offsets);
        auto insert = [&](size_t pos, std::string_view value) {
            if (pos == std::string::npos) return;
            text.insert(pos, value);
            if (offsets) for (auto& offset : *offsets) if (offset >= pos) offset += value.size();
        };
        if (gemma && !reasoning.system_instruction.empty()) {
            // Insert after Gemma's trim so a synthetic system turn retains the final newline.
            insert(std::string_view("<|turn>system\n").size(), reasoning.system_instruction);
        }
        if (llama_tools_in_user && !instructions.empty()) {
            insert(text.find("Cutting Knowledge Date: December 2023"), "Environment: ipython\n");
        }
        return text;
    };
    prompt.text = format_messages(messages, true, &prompt.image_offsets);
    if (has_system && (!messages.front().content.empty() || !reasoning.system_instruction.empty())) {
        const auto end = std::find_if(messages.begin(), messages.end(), [](const auto& msg) {
            return msg.role != "system";
        });
        const auto sys_prefix = format_messages({messages.begin(), end}, false);
        if (!sys_prefix.empty() && prompt.text.starts_with(sys_prefix)) {
            prompt.system_prefix_chars = sys_prefix.size();
        } else if (format == ChatFormat::turn) {
            const std::string tag = "<start_of_turn>user\n" + messages.front().content + "\n\n";
            if (prompt.text.starts_with(tag)) prompt.system_prefix_chars = tag.size();
        }
    }
    // The generic tokenizer appends Qwen3.5's opening tag for CLI generation.
    // Replace it with the actual request-specific prefill, including opt-out.
    constexpr std::string_view opening = "<think>\n";
    if (format == ChatFormat::chatml && prompt.text.ends_with(opening))
        prompt.text.resize(prompt.text.size() - opening.size());
    prompt.text += reasoning.generation_prefix;
    if (!prompt.open_thought) append_forced_tool_prefix();
    return prompt;
}

RecipientFilter::RecipientFilter(bool enabled, ToolParser* parser)
    : state_(enabled ? State::header : State::plain) {
    if (!enabled || !parser || parser->syntax_ != ToolSyntax::atem || parser->request_.choice == Choice::none) return;
    parser_ = parser;
    for (const auto& tool : parser->request_.tools)
        header_limit_ = std::max(header_limit_, std::string_view("assistant to=").size() + tool.name.size());
}

void RecipientFilter::end_message() {
    if (state_ == State::plain) return;
    if (state_ == State::tool) parser_->emit_atem(*tool_, body_);
    body_.clear();
    state_ = State::hidden;
}

bool RecipientFilter::visible(std::string_view piece) {
    if (state_ == State::plain) return true;
    if (piece == "<|eom|>" || piece == "<|eot|>") {
        end_message();
    } else if (piece == "<|start|>" && state_ != State::self) {
        body_.clear();
        header_.clear();
        state_ = State::header;
    } else if (state_ == State::header) {
        if (piece == "<|message|>") {
            std::string_view recipient = header_;
            if (recipient.starts_with("assistant")) recipient.remove_prefix(sizeof("assistant") - 1);
            if (recipient == " to=user" || recipient == " to=commentary") state_ = State::visible;
            else if (recipient == " to=self") state_ = State::self;
            else {
                state_ = State::hidden;
                if (parser_ && recipient.starts_with(" to=")) {
                    recipient.remove_prefix(std::string_view(" to=").size());
                    const auto& req = parser_->request_;
                    const auto it = std::ranges::find(req.tools, recipient, &ToolDef::name);
                    if (it != req.tools.end() && (req.choice != Choice::named || req.tool_name == recipient)) {
                        tool_ = &*it;
                        state_ = State::tool;
                    }
                }
            }
        } else if (header_.size() + piece.size() <= header_limit_) {
            header_ += piece;
        } else state_ = State::hidden;
    } else if (state_ == State::tool) {
        body_ += piece;
    } else return state_ == State::visible;
    return false;
}

ToolParser::ToolParser(const AgentRequest& request, const AgentPrompt& prompt, TextSink text, CallSink call, TextSink thought)
    : request_(request), text_(std::move(text)), call_(std::move(call)), thought_(std::move(thought)),
      mode_(prompt.open_thought ? Mode::thought : Mode::text), injected_(prompt.call_prefix.size()), syntax_(prompt.tool_syntax),
      reasoning_template_(prompt.reasoning_template) {
    push(prompt.call_prefix);
}

// The template emits one invocation per addressed message. Validate the whole
// envelope before publishing anything, including the match to the recipient.
void ToolParser::emit_atem(const ToolDef& tool, std::string_view raw) {
    if (single_call_complete_) return;
    for (const auto& stop : request_.generation.stops)
        if (!stop.empty() && raw.find(stop) != raw.npos) return;
    const auto take = [&](std::string_view tag) {
        skip_space(raw);
        if (!raw.starts_with(tag)) return false;
        raw.remove_prefix(tag.size());
        return true;
    };
    const auto attribute = [&]() -> std::string {
        const auto end = raw.find("\">");
        if (!end || end == raw.npos || raw.substr(0, end).find_first_of("\"<>\r\n") != raw.npos) return {};
        auto value = xml_value(raw.substr(0, end), false);
        raw.remove_prefix(end + 2);
        return value;
    };
    if (!take("<atem:function_calls>") || !take("<atem:invoke name=\"") || attribute() != tool.name) return;
    ToolCall call;
    call.name = tool.name;
    constexpr std::string_view close = "</atem:parameter>";
    while (take("<atem:parameter name=\"")) {
        auto key = attribute();
        const auto end = raw.find(close);
        if (key.empty() || end == raw.npos) return;
        const auto body = raw.substr(0, end);
        if (body.find("<atem:") != body.npos || body.find("</atem:") != body.npos) return;
        auto value = coerce(std::string(body), parameter_schema(tool, key));
        if (!value || !call.arguments.emplace(std::move(key), std::move(*value)).second) return;
        raw.remove_prefix(end + close.size());
    }
    if (!take("</atem:invoke>") || !take("</atem:function_calls>") || !trim(raw).empty()) return;
    call_(std::move(call));
    single_call_complete_ = !request_.parallel_tool_calls;
}

void ToolParser::push(std::string_view chunk) {
    if (syntax_ == ToolSyntax::atem) return emit_text(chunk);
    pending_ += chunk;
    drain(false);
}

void ToolParser::finish() {
    drain(true);
}

void ToolParser::consume(size_t bytes) {
    injected_ -= std::min(bytes, injected_);
    pending_.erase(0, bytes);
}

void ToolParser::emit_text(std::string_view text) {
    if (text.empty()) return;
    saw_text_ |= text.find_first_not_of(" \t\r\n") != std::string_view::npos;
    for (char c : text) {
        if (c == '\n') {
            if (fence_ticks_ >= 3) in_code_fence_ = !in_code_fence_;
            at_line_start_ = true;
            fence_ticks_ = 0;
            line_indent_ = 0;
        } else if (at_line_start_) {
            if (fence_ticks_ == 0 && (c == ' ' || c == '\t') && line_indent_ < 3) {
                ++line_indent_;
            } else if (c == '`') {
                ++fence_ticks_;
            } else {
                if (fence_ticks_ >= 3) in_code_fence_ = !in_code_fence_;
                at_line_start_ = false;
                fence_ticks_ = 0;
            }
        }
    }
    text_(text);
}

bool ToolParser::emit_call(std::string_view raw) {
    if (request_.choice == Choice::none || request_.tools.empty()) return false;
    // One parsed payload can contain several calls (e.g. a Mistral array).
    const auto publish = [&](ToolCall call) {
        if (single_call_complete_) return;
        call_(std::move(call));
        single_call_complete_ = !request_.parallel_tool_calls;
    };
    ToolCall call;
    const auto find_tool = [&](std::string_view name) -> const ToolDef* {
        // Resolve against all declarations before applying tool_choice. Filtering
        // first can redirect another tool's arguments to the selected tool.
        const auto exact = std::ranges::find(request_.tools, name, &ToolDef::name);
        const ToolDef* match = nullptr;
        if (exact != request_.tools.end()) {
            match = &*exact;
        } else if (!request_.exact_tool_names) {
            const auto alias = normalize_tool_alias(name);
            for (const auto& tool : request_.tools) {
                if (normalize_tool_alias(tool.name) != alias) continue;
                if (match) return nullptr;
                match = &tool;
            }
        }
        if (match && request_.choice == Choice::named && match->name != request_.tool_name) return nullptr;
        return match;
    };
    skip_space(raw);
    if (syntax_ == ToolSyntax::gemma4 && raw.starts_with("call:")) {
        raw.remove_prefix(5);
        const auto brace = raw.find('{');
        if (brace == raw.npos) return false;
        const auto name = trim(raw.substr(0, brace));
        const auto* tool = find_tool(name);
        if (!tool) return false;
        std::string_view args_sv = raw.substr(brace);
        auto parsed = parse_gemma4_value(args_sv);
        skip_space(args_sv);
        if (!parsed || !parsed->is_object() || !args_sv.empty()) return false;
        call.name = tool->name;
        call.arguments = std::move(std::get<JsonObject>(parsed->val));
        publish(std::move(call));
        return true;
    }
    if (syntax_ == ToolSyntax::deepseek && raw.find(ds_call_open) != raw.npos) {
        size_t pos = 0;
        bool any = false;
        while (true) {
            const auto open_p = raw.find(ds_call_open, pos);
            if (open_p == raw.npos) break;
            const auto close_p = raw.find(ds_call_close, open_p + ds_call_open.size());
            if (close_p == raw.npos) break;
            auto body = raw.substr(open_p + ds_call_open.size(), close_p - (open_p + ds_call_open.size()));
            pos = close_p + ds_call_close.size();
            const auto sep = body.find(ds_sep);
            if (sep == body.npos) continue;
            auto rest = body.substr(sep + ds_sep.size());
            const auto nl = rest.find('\n');
            if (nl == rest.npos) continue;
            const auto name = trim(rest.substr(0, nl));
            const auto* tool = find_tool(name);
            if (!tool) continue;
            auto payload = trim(rest.substr(nl + 1));
            if (payload.starts_with("```json")) payload.remove_prefix(7);
            else if (payload.starts_with("```")) payload.remove_prefix(3);
            if (payload.ends_with("```")) payload.remove_suffix(3);
            payload = trim(payload);
            auto parsed = parse_json(payload);
            if (!parsed || !parsed->is_object()) continue;
            ToolCall c;
            c.name = tool->name;
            c.arguments = std::move(std::get<JsonObject>(parsed->val));
            publish(std::move(c));
            any = true;
        }
        return any;
    }
    if (syntax_ == ToolSyntax::mistral) {
        // Support both Mistral JSON array [{"name":...,"arguments":...}] and Devstral name[ARGS]{...}
        if (raw.starts_with('[')) {
            auto parsed = parse_json(raw);
            if (!parsed || !parsed->is_array()) return false;
            bool any = false;
            for (const auto& entry : parsed->as_array()) {
                if (!entry.is_object()) continue;
                const auto& obj = entry.as_object();
                const auto& name = field(obj, "name");
                const auto* tool = name.is_string() ? find_tool(name.as_string()) : nullptr;
                if (!tool) continue;
                auto args = field(obj, "arguments");
                if (args.is_string()) {
                    if (auto p = parse_json(args.as_string())) args = std::move(*p);
                }
                if (!args.is_object()) continue;
                ToolCall c;
                c.name = tool->name;
                c.arguments = std::move(std::get<JsonObject>(args.val));
                publish(std::move(c));
                any = true;
            }
            return any;
        }
        const auto args_tag = raw.find(mistral_args);
        if (!raw.starts_with('{') && args_tag != raw.npos) {
            const auto name = trim(raw.substr(0, args_tag));
            const auto* tool = find_tool(name);
            if (!tool) return false;
            auto parsed = parse_json(trim(raw.substr(args_tag + mistral_args.size())));
            if (!parsed || !parsed->is_object()) return false;
            call.name = tool->name;
            call.arguments = std::move(std::get<JsonObject>(parsed->val));
            publish(std::move(call));
            return true;
        }
    }
    if (syntax_ == ToolSyntax::tagged_xml &&
        (raw.starts_with(function_open) || raw.starts_with("<function:") || raw.starts_with("<="))) {
        const auto name = read_xml_function_name(raw);
        const auto* tool = name ? find_tool(*name) : nullptr;
        if (!tool) return false;
        call.name = tool->name;
        skip_space(raw);
        const auto& properties = field(tool->parameters, "properties");
        if (raw.starts_with(arguments_open)) {
            raw.remove_prefix(arguments_open.size());
            const auto arg_end = raw.find(arguments_close);
            if (arg_end == raw.npos) return false;
            auto parsed = parse_json(raw.substr(0, arg_end));
            if (!parsed || !parsed->is_object()) return false;
            call.arguments = std::move(std::get<JsonObject>(parsed->val));
            raw.remove_prefix(arg_end + arguments_close.size());
            skip_space(raw);
        } else {
            while (raw.starts_with(parameter_open)) {
                const auto key = read_tag(raw, parameter_open);
                const auto end = find_parameter_close(raw);
                if (!key || end == raw.npos) return false;
                auto value = coerce(xml_value(raw.substr(0, end), reasoning_template_ == ReasoningTemplate::qwen4),
                                    parameter_schema(*tool, std::string(*key)));
                if (!value || !call.arguments.emplace(*key, std::move(*value)).second) return false;
                raw.remove_prefix(end + parameter_close.size());
                skip_space(raw);
            }
            if (call.arguments.size() == 1 && call.arguments.contains("arguments") &&
                (!properties.is_object() || !properties.as_object().contains("arguments"))) {
                const auto& wrapped = call.arguments.at("arguments");
                if (wrapped.is_object()) {
                    call.arguments = wrapped.as_object();
                } else if (wrapped.is_string()) {
                    if (auto parsed = parse_json(wrapped.as_string()); parsed && parsed->is_object()) {
                        call.arguments = std::move(std::get<JsonObject>(parsed->val));
                    }
                }
            }
        }
        if (raw.starts_with(function_close)) {
            raw.remove_prefix(function_close.size());
            skip_space(raw);
        }
        if (!raw.empty()) return false;
    } else {
        const auto value = parse_json(raw);
        if (!value || !value->is_object()) return false;
        const auto& obj = value->as_object();
        const auto& name = field(obj, "name");
        const auto* tool = name.is_string() ? find_tool(name.as_string()) : nullptr;
        if (!tool) return false;
        call.name = tool->name;
        auto arguments = field(obj, "arguments");
        if (arguments.is_null()) arguments = field(obj, "parameters");
        if (arguments.is_string()) {
            auto parsed = parse_json(arguments.as_string());
            if (!parsed) return false;
            arguments = std::move(*parsed);
        }
        if (!arguments.is_object()) return false;
        call.arguments = std::move(std::get<JsonObject>(arguments.val));
    }
    publish(std::move(call));
    return true;
}

void ToolParser::drain(bool final) {
    const auto open = reasoning_template_ == ReasoningTemplate::gemma4 ? channel_open
                    : reasoning_template_ == ReasoningTemplate::mistral ? mistral_think_open
                    : reasoning_template_ == ReasoningTemplate::harmony ? harmony_think_open : think_open;
    const auto close = reasoning_template_ == ReasoningTemplate::gemma4 ? channel_close
                     : reasoning_template_ == ReasoningTemplate::mistral ? mistral_think_close
                     : reasoning_template_ == ReasoningTemplate::harmony ? harmony_think_close : think_close;
    const std::array markers{open, close, tool_open, tool_close, python_tag,
                             gemma_call_open, ds_calls_open, mistral_calls_open};
    while (!pending_.empty() && !single_call_complete_) {
        const std::string_view view(pending_);
        if (mode_ == Mode::thought) {
            const auto end = view.find(close);
            const auto length = end != view.npos ? end : view.size() - (final ? 0 : partial_suffix(view, close));
            if (thought_ && length != 0) thought_(view.substr(0, length));
            if (end == view.npos) {
                pending_.erase(0, length);
                return;
            }
            pending_.erase(0, end + close.size());
            mode_ = Mode::text;
            continue;
        }
        if (mode_ == Mode::gemma4_call || mode_ == Mode::deepseek_call) {
            const auto close_tag = mode_ == Mode::gemma4_call ? gemma_call_close : ds_calls_close;
            const auto found = view.find(close_tag, payload_start_);
            if (found == view.npos && !final) return;
            // DeepSeek can contain individually closed calls before a truncated
            // group end. Gemma's end marker closes the invocation itself.
            const size_t payload_end = found != view.npos ? found :
                (mode_ == Mode::deepseek_call ? view.size() : 0);
            const size_t end = found != view.npos ? found + close_tag.size() : view.size();
            if (found == view.npos) truncated_call_ = true;
            const bool call = payload_end > payload_start_ &&
                emit_call(view.substr(payload_start_, payload_end - payload_start_));
            if (!call && end > injected_) emit_text(view.substr(injected_, end - injected_));
            consume(end);
            mode_ = Mode::text;
            scanned_ = payload_start_ = 0;
            continue;
        }
        if (mode_ == Mode::mistral_call) {
            auto tail = view.substr(payload_start_);
            skip_space(tail);
            if (!final && tail.empty()) return;
            if (tail.starts_with('[') || tail.starts_with('{')) {
                mode_ = tail.front() == '[' ? Mode::json_array : Mode::json;
            } else {
                // Devstral keeps the name in the payload. Only scan the JSON
                // after [ARGS]: a marker inside a string is argument data.
                const auto args = view.find(mistral_args, payload_start_);
                const auto next = view.find(mistral_calls_open, payload_start_);
                if (args < next) {
                    scanned_ = args + mistral_args.size();
                    mode_ = Mode::json;
                } else {
                    if (next == view.npos && !final) return;
                    const auto end = next == view.npos ? view.size() : next;
                    if (end > injected_) emit_text(view.substr(injected_, end - injected_));
                    consume(end);
                    mode_ = Mode::text;
                    scanned_ = payload_start_ = 0;
                    continue;
                }
            }
        }
        if (mode_ == Mode::tagged || mode_ == Mode::json || mode_ == Mode::json_array) {
            size_t end = 0, payload_end = 0;
            if (mode_ == Mode::tagged && tagged_ == Tagged::undecided) {
                auto tail = view.substr(scanned_);
                skip_space(tail);
                scanned_ = view.size() - tail.size();
                if (!final && (tail.empty() || (syntax_ == ToolSyntax::tagged_xml &&
                    (function_open.starts_with(tail) || std::string_view("<function:").starts_with(tail) ||
                     std::string_view("<=").starts_with(tail))))) return;
                tagged_ = syntax_ == ToolSyntax::tagged_xml &&
                    (tail.starts_with(function_open) || tail.starts_with("<function:") || tail.starts_with("<="))
                    ? Tagged::xml : Tagged::json;
            }
            for (; scanned_ < view.size(); ++scanned_) {
                const auto tail = view.substr(scanned_);
                if (mode_ == Mode::tagged && tagged_ == Tagged::parameter) {
                    if (tail.starts_with(parameter_close)) {
                        auto after = tail.substr(parameter_close.size());
                        skip_space(after);
                        if (!final && (after.empty() ||
                            (after.size() < parameter_open.size() && parameter_open.starts_with(after)) ||
                            (after.size() < function_close.size() && function_close.starts_with(after)) ||
                            (after.size() < tool_close.size() && tool_close.starts_with(after)))) {
                            return;
                        }
                        if (is_parameter_close_boundary(after)) {
                            scanned_ += parameter_close.size() - 1;
                            tagged_ = Tagged::xml;
                        }
                    } else if (!final && parameter_close.starts_with(tail)) return;
                    continue;
                }
                if (mode_ == Mode::tagged && tagged_ == Tagged::xml && tail.front() == '<') {
                    if (tail.starts_with(parameter_open)) {
                        const auto tag_end = tail.find_first_of("<>\r\n", parameter_open.size());
                        if (!final && tag_end == tail.npos) return;
                        if (tag_end != tail.npos && tail[tag_end] == '>' && tag_end > parameter_open.size()) {
                            scanned_ += tag_end;
                            tagged_ = Tagged::parameter;
                            continue;
                        }
                    } else if (!final && parameter_open.starts_with(tail)) return;
                }
                const char c = view[scanned_];
                if (quoted_) {
                    if (escape_) escape_ = false;
                    else if (c == '\\') escape_ = true;
                    else if (c == '"') quoted_ = false;
                    continue;
                }
                if (c == '"' && tagged_ != Tagged::xml) quoted_ = true;
                if (mode_ == Mode::tagged && c == '<') {
                    if (tail.starts_with(tool_close)) {
                        payload_end = scanned_;
                        end = scanned_ + tool_close.size();
                        break;
                    }
                    if (!final && tool_close.starts_with(tail)) return;
                } else if (mode_ != Mode::tagged) {
                    const bool array = mode_ == Mode::json_array;
                    if (c == (array ? '[' : '{')) ++depth_;
                    else if (c == (array ? ']' : '}') && --depth_ == 0) {
                        end = payload_end = scanned_ + 1;
                        break;
                    } else if (!depth_ && !std::isspace(static_cast<unsigned char>(c))) {
                        end = scanned_ + 1;
                        break;
                    }
                }
            }
            if (!end && !final) return;
            if (!end) {
                end = view.size();
                truncated_call_ = true;
            }
            const bool call = payload_end > payload_start_ && emit_call(view.substr(payload_start_, payload_end - payload_start_));
            if (!call && end > injected_) emit_text(view.substr(injected_, end - injected_));
            consume(end);
            mode_ = Mode::text;
            scanned_ = payload_start_ = 0;
            depth_ = 0;
            tagged_ = Tagged::undecided;
            quoted_ = escape_ = false;
            continue;
        }

        size_t offset = view.size(), hold = 0;
        std::string_view marker;
        for (const auto candidate : markers) {
            const size_t found = view.find(candidate);
            if (found < offset) {
                offset = found;
                marker = candidate;
            }
            hold = std::max(hold, partial_suffix(view, candidate));
        }
        const auto first = view.find_first_not_of(" \t\r\n");
        if (syntax_ == ToolSyntax::llama_json && request_.choice != Choice::none && !request_.tools.empty() &&
            !saw_text_ && first < offset && view[first] == '{') {
            mode_ = Mode::json;
            continue;
        }
        if (marker.empty()) {
            const size_t ready = final ? view.size() : view.size() - hold;
            emit_text(view.substr(0, ready));
            pending_.erase(0, ready);
            return;
        }
        emit_text(view.substr(0, offset));
        const bool tools_enabled = !in_code_fence_ && request_.choice != Choice::none && !request_.tools.empty();
        if (tools_enabled && (marker == tool_open || marker == python_tag)) {
            consume(offset);
            mode_ = marker == tool_open ? Mode::tagged : Mode::json;
            scanned_ = payload_start_ = marker.size();
        } else if (tools_enabled && syntax_ == ToolSyntax::gemma4 && marker == gemma_call_open) {
            consume(offset);
            mode_ = Mode::gemma4_call;
            scanned_ = payload_start_ = marker.size();
        } else if (tools_enabled && syntax_ == ToolSyntax::deepseek && marker == ds_calls_open) {
            consume(offset);
            mode_ = Mode::deepseek_call;
            scanned_ = payload_start_ = marker.size();
        } else if (tools_enabled && syntax_ == ToolSyntax::mistral && marker == mistral_calls_open) {
            consume(offset);
            mode_ = Mode::mistral_call;
            scanned_ = payload_start_ = marker.size();
        } else {
            if (marker != open && marker != close) emit_text(marker);
            consume(offset + marker.size());
            if (marker == open) mode_ = Mode::thought;
        }
    }
}

}  // namespace fusionrt::agent
