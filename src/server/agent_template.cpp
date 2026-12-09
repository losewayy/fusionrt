#include "agent.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <stdexcept>

namespace fusionrt::agent {
namespace {

constexpr std::string_view tool_open = "<tool_call>", tool_close = "</tool_call>";
constexpr std::string_view think_open = "<think>", think_close = "</think>";
constexpr std::string_view empty_thought = "<think></think>";
constexpr std::string_view python_tag = "<|python_tag|>";
constexpr std::string_view function_open = "<function=", function_close = "</function>";
constexpr std::string_view parameter_open = "<parameter=", parameter_close = "</parameter>";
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

std::string xml_value(std::string_view value) {
    if (value.starts_with("\r\n")) value.remove_prefix(2);
    else if (value.starts_with('\n')) value.remove_prefix(1);
    if (value.ends_with("\r\n")) value.remove_suffix(2);
    else if (value.ends_with('\n')) value.remove_suffix(1);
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

std::optional<JsonValue> coerce(std::string raw, const JsonValue& schema) {
    if (!schema.is_object()) return JsonValue(std::move(raw));
    const auto& type = field(schema.as_object(), "type");
    const JsonArray types = type.is_array() ? type.as_array() : JsonArray{type};
    bool string_allowed = false, typed = false;
    std::optional<JsonValue> parsed;
    for (const auto& t : types) {
        if (!t.is_string()) continue;
        const auto& name = t.as_string();
        if (name == "string") { string_allowed = true; continue; }
        if (name != "integer" && name != "number" && name != "boolean" && name != "null" &&
            name != "object" && name != "array") continue;
        if (!typed) parsed = parse_json(raw);
        typed = true;
        if (parsed && ((name == "integer" && parsed->is_int()) ||
                       (name == "number" && parsed->is_number() && std::isfinite(parsed->as_double())) ||
                       (name == "boolean" && parsed->is_bool()) || (name == "null" && parsed->is_null()) ||
                       (name == "object" && parsed->is_object()) || (name == "array" && parsed->is_array()))) return parsed;
    }
    if (!typed || string_allowed) return JsonValue(std::move(raw));
    return {};
}

void skip_space(std::string_view& raw) {
    raw.remove_prefix(std::min(raw.size(), raw.find_first_not_of(whitespace)));
}

bool has_inline_think(const Message& msg) {
    std::string combined;
    for (const auto& block : msg.content) {
        if (const auto* text = std::get_if<std::string>(&block)) combined += *text;
    }
    std::string_view sv(combined);
    skip_space(sv);
    return sv.starts_with(think_open) && sv.find(think_close, think_open.size()) != sv.npos;
}

bool is_wrapped_think(std::string_view text) {
    skip_space(text);
    while (!text.empty() && whitespace.find(text.back()) != whitespace.npos) text.remove_suffix(1);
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

size_t partial_suffix(std::string_view s, std::string_view marker) {
    for (size_t n = std::min(s.size(), marker.size() - 1); n; --n) {
        if (s.ends_with(marker.substr(0, n))) return n;
    }
    return 0;
}

std::string dump_call(const ToolCall& call, ToolSyntax syntax) {
    const bool llama = syntax == ToolSyntax::llama_json;
    if (syntax == ToolSyntax::tagged_xml) {
        if (!valid_tag_name(call.name)) throw std::invalid_argument("Invalid XML tool name");
        std::string out = "<tool_call>\n<function=" + call.name + ">\n";
        for (const auto& [key, value] : call.arguments) {
            if (!valid_tag_name(key)) throw std::invalid_argument("Invalid XML tool parameter name");
            out += "<parameter=" + key + ">\n" + xml_escape(value.is_string() ? value.as_string() : value.dump(0)) +
                   "\n</parameter>\n";
        }
        return out + "</function>\n</tool_call>";
    }
    auto json = JsonValue(JsonObject{{"name", call.name},
                                     {llama ? "parameters" : "arguments", call.arguments}}).dump(0);
    return llama ? json : "<tool_call>\n" + json + "\n</tool_call>";
}

std::string tool_instructions(const AgentRequest& req, ToolSyntax syntax) {
    const bool llama = syntax == ToolSyntax::llama_json;
    if (req.tools.empty() || req.choice == Choice::none) return {};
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
    const auto header = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n" +
                        tools + "</tools>\n\n";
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

}  // namespace

AgentPrompt render_prompt(const AgentRequest& req, const BpeTokenizer& tokenizer,
                           std::span<const Image> preset_images) {
    const auto format = tokenizer.chat_format();
    const bool llama = format == ChatFormat::llama;
    std::vector<ChatMessage> messages;
    AgentPrompt prompt;
    std::string system;
    bool has_system = false;
    for (const auto& msg : req.messages) {
        if (msg.role != Role::system) continue;
        for (const auto& block : msg.content) {
            if (has_system) system += "\n\n";
            system += std::get<std::string>(block);
            has_system = true;
        }
    }
    const auto tmpl = tokenizer.chat_template();
    const auto template_kind = tokenizer.chat_template_kind();
    const bool qwen4_think_template = format == ChatFormat::chatml && template_kind == ChatTemplateKind::qwen4 &&
        tokenizer.token_id(think_open) >= 0 && tokenizer.token_id(think_close) >= 0;
    const bool forced_tool = req.choice == Choice::required || req.choice == Choice::named;
    const bool thinking_disabled = req.generation.thinking_mode == ThinkingMode::disabled;
    const bool close_thought = thinking_disabled || req.generation.json || forced_tool;
    const bool qwen35_think_template = format == ChatFormat::chatml && template_kind == ChatTemplateKind::qwen35 &&
        (tmpl.find("enable_thinking is true") != tmpl.npos || tmpl.find("'<think>\\n'") != tmpl.npos ||
         tmpl.find("\"<think>\\n\"") != tmpl.npos);
    const std::string_view closed_qwen35 = thinking_disabled ? "<think>\n\n</think>\n" : "<think>\n\n</think>\n\n";
    const auto history_prefill = qwen4_think_template ? empty_thought :
        qwen35_think_template && close_thought ? closed_qwen35 : std::string_view{};
    prompt.tool_syntax = tmpl.find(function_open) != tmpl.npos && tmpl.find(parameter_close) != tmpl.npos
        ? ToolSyntax::tagged_xml : llama ? ToolSyntax::llama_json : ToolSyntax::tagged_json;
    const auto instructions = tool_instructions(req, prompt.tool_syntax);
    const bool llama_tools_in_user = llama && tmpl.find("tools_in_user_message") != std::string_view::npos;
    if (!instructions.empty() && !llama_tools_in_user) {
        if (!system.empty()) system += "\n\n";
        system += instructions;
        has_system = true;
    }
    if (has_system) messages.push_back({"system", std::move(system)});
    bool last_was_result = false;
    for (const auto& msg : req.messages) {
        if (msg.role == Role::system) continue;
        std::string content;
        std::vector<size_t> image_offsets;
        bool pending = false;
        const bool skip_thought = msg.role == Role::assistant && has_inline_think(msg);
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
            if (!history_prefill.empty() && msg.role == Role::assistant && !rendered_thought) {
                content.insert(0, history_prefill);
                for (auto& offset : image_offsets) offset += history_prefill.size();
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
                if (is_wrapped_think(combined_thought)) {
                    content += combined_thought;
                    if (qwen4_think_template) next_starts_with_newline = true;
                } else if (qwen4_think_template) {
                    content += think_open;
                    content += combined_thought;
                    content += think_close;
                    next_starts_with_newline = true;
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
                if (!content.empty() && content.back() != '\n') content += '\n';
                content += dump_call(*call, prompt.tool_syntax);
                pending = true;
            } else if (const auto* result = std::get_if<ToolResult>(&block)) {
                flush();
                ChatMessage reply{llama ? "ipython" : "user", llama ? "\"" : "<tool_response>\n"};
                auto append_text = [&](std::string_view text) {
                    if (llama) {
                        const auto quoted = JsonValue(std::string(text)).dump(0);
                        reply.content.append(quoted, 1, quoted.size() - 2);
                    } else reply.content += text;
                };
                if (result->is_error) append_text("Tool error: ");
                size_t pos = 0;
                const std::string_view value = result->content;
                for (const auto& attachment : result->images) {
                    append_text(value.substr(pos, attachment.offset - pos));
                    reply.image_offsets.push_back(reply.content.size());
                    reply.content += image_placeholder;
                    prompt.images.push_back(&attachment.image);
                    pos = attachment.offset;
                }
                append_text(value.substr(pos));
                reply.content += llama ? "\"" : "\n</tool_response>";
                if (!llama && last_was_result) {
                    auto& previous = messages.back();
                    previous.content += '\n';
                    for (const auto offset : reply.image_offsets) previous.image_offsets.push_back(previous.content.size() + offset);
                    previous.content += reply.content;
                } else messages.push_back(std::move(reply));
                last_was_result = true;
            }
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
    prompt.text = tokenizer.format_chat_messages(messages, true, &prompt.image_offsets);
    if (llama_tools_in_user && !instructions.empty()) {
        const auto date = prompt.text.find("Cutting Knowledge Date: December 2023");
        if (date != std::string::npos) {
            constexpr std::string_view environment = "Environment: ipython\n";
            prompt.text.insert(date, environment);
            for (auto& offset : prompt.image_offsets) if (offset >= date) offset += environment.size();
        }
    }
    if (has_system && !messages.front().content.empty()) {
        std::string sys_prefix = tokenizer.format_chat_messages({messages.front()}, false);
        if (llama_tools_in_user && !instructions.empty()) {
            const auto date = sys_prefix.find("Cutting Knowledge Date: December 2023");
            if (date != std::string::npos) sys_prefix.insert(date, "Environment: ipython\n");
        }
        if (!sys_prefix.empty() && prompt.text.starts_with(sys_prefix)) {
            prompt.system_prefix_chars = sys_prefix.size();
        } else if (format == ChatFormat::turn) {
            const std::string tag = "<start_of_turn>user\n" + messages.front().content + "\n\n";
            if (prompt.text.starts_with(tag)) prompt.system_prefix_chars = tag.size();
        }
    }
    if (qwen4_think_template) {
        if (close_thought) {
            prompt.text += empty_thought;
            prompt.open_thought = false;
        } else {
            prompt.text += "<think>";
            prompt.open_thought = true;
        }
    } else if (qwen35_think_template && close_thought) {
        prompt.text += closed_qwen35.substr(std::string_view("<think>\n").size());
    } else {
        prompt.open_thought = prompt.text.ends_with("<think>\n");
        if (prompt.open_thought && req.generation.thinking_mode == ThinkingMode::disabled) {
            prompt.text += "\n</think>\n";
            prompt.open_thought = false;
        }
        if (prompt.open_thought && req.generation.json) {
            prompt.text += "\n</think>\n\n";
            prompt.open_thought = false;
        }
    }
    if (forced_tool) {
        if (prompt.open_thought) {
            prompt.text += "\n</think>\n\n";
            prompt.open_thought = false;
        }
        const bool bare_json = prompt.tool_syntax == ToolSyntax::llama_json;
        if (!bare_json) prompt.call_prefix = "<tool_call>\n";
        if (prompt.tool_syntax == ToolSyntax::tagged_xml) {
            prompt.call_prefix += function_open;
            if (req.choice == Choice::named) {
                if (!valid_tag_name(req.tool_name)) throw std::invalid_argument("Invalid XML tool name");
                prompt.call_prefix += req.tool_name + ">\n";
            }
        } else if (req.choice == Choice::named) {
            prompt.call_prefix += "{\"name\":" + JsonValue(req.tool_name).dump(0) +
                                  (bare_json ? ",\"parameters\":" : ",\"arguments\":");
        } else if (bare_json) prompt.call_prefix = "{";
        prompt.text += prompt.call_prefix;
    }
    return prompt;
}

ToolParser::ToolParser(const AgentRequest& request, const AgentPrompt& prompt, TextSink text, CallSink call, TextSink thought)
    : request_(request), text_(std::move(text)), call_(std::move(call)), thought_(std::move(thought)),
      mode_(prompt.open_thought ? Mode::thought : Mode::text), injected_(prompt.call_prefix.size()), syntax_(prompt.tool_syntax) {
    push(prompt.call_prefix);
}

void ToolParser::push(std::string_view chunk) {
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
    text_(text);
}

bool ToolParser::emit_call(std::string_view raw) {
    if (request_.choice == Choice::none || request_.tools.empty()) return false;
    ToolCall call;
    const auto find_tool = [&](std::string_view name) -> const ToolDef* {
        if (request_.choice == Choice::named && name != request_.tool_name) return nullptr;
        const auto it = std::find_if(request_.tools.begin(), request_.tools.end(),
                                     [&](const ToolDef& tool) { return tool.name == name; });
        return it == request_.tools.end() ? nullptr : &*it;
    };
    skip_space(raw);
    if (syntax_ == ToolSyntax::tagged_xml && raw.starts_with(function_open)) {
        const auto name = read_tag(raw, function_open);
        const auto* tool = name ? find_tool(*name) : nullptr;
        if (!tool) return false;
        call.name = *name;
        skip_space(raw);
        const auto& properties = field(tool->parameters, "properties");
        const auto& additional = field(tool->parameters, "additionalProperties");
        while (raw.starts_with(parameter_open)) {
            const auto key = read_tag(raw, parameter_open);
            const auto end = raw.find(parameter_close);
            if (!key || end == raw.npos) return false;
            const JsonValue* schema = &additional;
            if (properties.is_object()) {
                const auto it = properties.as_object().find(std::string(*key));
                if (it != properties.as_object().end()) schema = &it->second;
            }
            auto value = coerce(xml_value(raw.substr(0, end)), *schema);
            if (!value || !call.arguments.emplace(*key, std::move(*value)).second) return false;
            raw.remove_prefix(end + parameter_close.size());
            skip_space(raw);
        }
        if (!raw.starts_with(function_close)) return false;
        raw.remove_prefix(function_close.size());
        skip_space(raw);
        if (!raw.empty()) return false;
    } else {
        const auto value = parse_json(raw);
        if (!value || !value->is_object()) return false;
        const auto& obj = value->as_object();
        const auto& name = field(obj, "name");
        if (!name.is_string() || !find_tool(name.as_string())) return false;
        call.name = name.as_string();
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
    call_(std::move(call));
    return true;
}

void ToolParser::drain(bool final) {
    const std::array markers{think_open, think_close, tool_open, tool_close, python_tag};
    while (!pending_.empty()) {
        const std::string_view view(pending_);
        if (mode_ == Mode::thought) {
            const auto end = view.find(think_close);
            const auto length = end != view.npos ? end : view.size() - (final ? 0 : partial_suffix(view, think_close));
            if (thought_ && length != 0) thought_(view.substr(0, length));
            if (end == view.npos) {
                pending_.erase(0, length);
                return;
            }
            pending_.erase(0, end + think_close.size());
            mode_ = Mode::text;
            continue;
        }
        if (mode_ == Mode::tagged || mode_ == Mode::json) {
            size_t end = 0, payload_end = 0;
            if (mode_ == Mode::tagged && tagged_ == Tagged::undecided) {
                auto tail = view.substr(scanned_);
                skip_space(tail);
                scanned_ = view.size() - tail.size();
                if (!final && (tail.empty() || (syntax_ == ToolSyntax::tagged_xml && function_open.starts_with(tail)))) return;
                tagged_ = syntax_ == ToolSyntax::tagged_xml && tail.starts_with(function_open) ? Tagged::xml : Tagged::json;
            }
            for (; scanned_ < view.size(); ++scanned_) {
                const auto tail = view.substr(scanned_);
                if (mode_ == Mode::tagged && tagged_ == Tagged::parameter) {
                    if (tail.starts_with(parameter_close)) {
                        scanned_ += parameter_close.size() - 1;
                        tagged_ = Tagged::xml;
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
                } else if (mode_ == Mode::json) {
                    if (c == '{') ++depth_;
                    else if (c == '}' && --depth_ == 0) {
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
        if ((marker == tool_open || marker == python_tag) && request_.choice != Choice::none && !request_.tools.empty()) {
            consume(offset);
            mode_ = marker == tool_open ? Mode::tagged : Mode::json;
            scanned_ = payload_start_ = marker.size();
        } else {
            if (marker == tool_close || marker == tool_open || marker == python_tag) emit_text(marker);
            consume(offset + marker.size());
            if (marker == think_open) mode_ = Mode::thought;
        }
    }
}

}  // namespace fusionrt::agent
