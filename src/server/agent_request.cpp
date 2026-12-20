#include "agent.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>

namespace fusionrt::agent {

const JsonValue& field(const JsonObject& obj, const char* key) {
    static const JsonValue null;
    const auto it = obj.find(key);
    return it == obj.end() ? null : it->second;
}

namespace {

const JsonObject& object(const JsonValue& v, const char* label) {
    if (!v.is_object()) throw std::invalid_argument(std::string(label) + " must be an object");
    return v.as_object();
}

const JsonArray& array(const JsonValue& v, const char* label) {
    if (!v.is_array()) throw std::invalid_argument(std::string(label) + " must be an array");
    return v.as_array();
}

std::string string(const JsonValue& v, const char* label) {
    if (!v.is_string()) throw std::invalid_argument(std::string(label) + " must be a string");
    return v.as_string();
}

std::string optional_string(const JsonObject& v, const char* key) {
    return field(v, key).is_null() ? std::string{} : string(field(v, key), key);
}

std::string identifier(const JsonObject& v, const char* key) {
    std::string id = string(field(v, key), key);
    if (id.empty()) throw std::invalid_argument(std::string(key) + " must not be empty");
    return id;
}

bool boolean(const JsonObject& obj, const char* key) {
    const auto& v = field(obj, key);
    if (v.is_null()) return false;
    if (!v.is_bool()) throw std::invalid_argument(std::string(key) + " must be a boolean");
    return std::get<bool>(v.val);
}

int64_t integer(const JsonObject& obj, const char* key, int64_t fallback, int64_t max) {
    const auto& v = field(obj, key);
    if (v.is_null()) return fallback;
    if (!v.is_int() || v.as_int() < 0 || v.as_int() > max) {
        throw std::invalid_argument(std::string(key) + " must be a nonnegative integer in range");
    }
    return v.as_int();
}

Role role(std::string_view name) {
    if (name == "system" || name == "developer") return Role::system;
    if (name == "user") return Role::user;
    if (name == "assistant") return Role::assistant;
    if (name == "tool") return Role::tool;
    throw std::invalid_argument("Unsupported message role");
}

std::string text_content(const JsonValue& v) {
    if (v.is_string()) return v.as_string();
    std::string out;
    for (const auto& entry : array(v, "content")) {
        const auto& block = object(entry, "content block");
        const auto type = identifier(block, "type");
        if (type != "text" && type != "input_text" && type != "output_text") {
            throw std::invalid_argument("Only text content blocks are supported");
        }
        out += string(field(block, "text"), "text");
    }
    return out;
}

struct ImageBudget {
    static constexpr size_t max_rgb = 512 * 1024 * 1024;
    static constexpr int max_images = 128;
    // Match the image decoder's 32 MiB compressed-byte limit, including base64 padding.
    static constexpr size_t max_base64 = 4 * ((32 * 1024 * 1024 + 2) / 3);

    bool allowed;
    int count = 0;
    size_t bytes = 0;

    void check(Role role) const {
        if (!allowed) throw std::invalid_argument("Image input requires a configured vision encoder");
        if (role != Role::user) throw std::invalid_argument("Image input requires a user message");
        if (count >= max_images) throw std::invalid_argument("Too many images in request");
    }
    Image take(Image image) {
        if (image.rgb.size() > max_rgb - bytes)
            throw std::invalid_argument("Decoded images exceed request size limit");
        bytes += image.rgb.size();
        ++count;
        return image;
    }

    Image decode(const JsonObject& obj, const char* key, bool data_uri) {
        const auto& value = field(obj, key);
        if (!value.is_string() || value.as_string().empty())
            throw std::invalid_argument(std::string(key) + " must be a non-empty string");
        const std::string_view input = value.as_string();
        const auto comma = data_uri ? input.find(',') : input.npos;
        const auto payload = comma != input.npos ? input.substr(comma + 1) : input;
        if (payload.size() > max_base64) throw std::invalid_argument("Encoded image exceeds size limit");
        return take(data_uri ? decode_image_data_uri(input) : decode_image_base64(input));
    }
};

Image anthropic_image(const JsonObject& block, Role role, ImageBudget& budget) {
    budget.check(role);
    const auto& source = object(field(block, "source"), "image source");
    if (identifier(source, "type") != "base64" || !identifier(source, "media_type").starts_with("image/"))
        throw std::invalid_argument("Expected an Anthropic base64 image source");
    return budget.decode(source, "data", false);
}

void openai_content(Message& msg, const JsonValue& value, Protocol protocol, ImageBudget& budget) {
    if (!value.is_array()) {
        msg.content.emplace_back(text_content(value));
        return;
    }
    for (const auto& item : value.as_array()) {
        const auto& block = object(item, "content block");
        const auto type = identifier(block, "type");
        if (type == "text" || type == "input_text" || type == "output_text") {
            auto text = string(field(block, "text"), "text");
            auto* previous = msg.content.empty() ? nullptr : std::get_if<std::string>(&msg.content.back());
            if (previous) *previous += text;
            else msg.content.emplace_back(std::move(text));
        } else if (protocol == Protocol::chat && type == "image_url") {
            budget.check(msg.role);
            const auto& image = object(field(block, "image_url"), "image_url");
            msg.content.emplace_back(budget.decode(image, "url", true));
        } else if (protocol == Protocol::responses && type == "input_image") {
            budget.check(msg.role);
            msg.content.emplace_back(budget.decode(block, "image_url", true));
        } else throw std::invalid_argument("Unsupported OpenAI content block: " + type);
    }
}

void openai_tool_content(ToolResult& result, const JsonValue& value, Protocol protocol, ImageBudget& budget) {
    if (value.is_string()) {
        result.content = value.as_string();
        return;
    }
    // Tool outputs accept the same multimodal blocks as user input. Keep offsets
    // in the flattened text so literal image markers remain ordinary text.
    Message parts{Role::user, {}};
    openai_content(parts, value, protocol, budget);
    for (auto& part : parts.content) {
        if (auto* image = std::get_if<Image>(&part))
            result.images.push_back({result.content.size(), std::move(*image)});
        else
            result.content += std::get<std::string>(part);
    }
}

JsonObject arguments(const JsonObject& obj) {
    const auto& value = field(obj, "arguments");
    if (value.is_object()) return value.as_object();
    if (!value.is_string()) throw std::invalid_argument("arguments must be an object or a JSON-encoded object");
    try {
        return object(JsonValue::parse(value.as_string()), "arguments");
    } catch (const std::runtime_error&) {
        throw std::invalid_argument("arguments must encode a valid JSON object");
    }
}

void append_thought(Message& msg, std::string text) {
    if (text.empty()) return;
    if (!msg.content.empty() && std::holds_alternative<Thought>(msg.content.back())) {
        std::get<Thought>(msg.content.back()).text += text;
    } else {
        msg.content.emplace_back(Thought{std::move(text)});
    }
}

std::string reasoning_text(const JsonObject& item) {
    auto extract = [](const JsonValue& parts, const char* label) {
        if (parts.is_null()) return std::string{};
        if (parts.is_string()) return parts.as_string();
        std::string out;
        for (const auto& entry : array(parts, label)) {
            const auto& block = object(entry, "reasoning block");
            const auto type = identifier(block, "type");
            if (type != "reasoning_text" && type != "summary_text" && type != "text" &&
                type != "input_text" && type != "output_text") {
                throw std::invalid_argument("Unsupported reasoning content block: " + type);
            }
            out += string(field(block, "text"), "text");
        }
        return out;
    };
    std::string out = extract(field(item, "content"), "content");
    if (out.empty()) out = extract(field(item, "summary"), "summary");
    if (out.empty()) out = optional_string(item, "text");
    return out;
}

void chat_messages(AgentRequest& req, const JsonValue& input, ImageBudget& budget) {
    for (const auto& item : array(input, "messages")) {
        const auto& o = object(item, "message");
        Message msg{role(identifier(o, "role")), {}};
        if (msg.role == Role::assistant) {
            auto thought = optional_string(o, "reasoning_content");
            if (thought.empty()) thought = optional_string(o, "reasoning");
            append_thought(msg, std::move(thought));
        }
        const auto& content = field(o, "content");
        if (msg.role == Role::tool) {
            ToolResult result{identifier(o, "tool_call_id"), optional_string(o, "name"), {}};
            if (!content.is_null()) openai_tool_content(result, content, Protocol::chat, budget);
            msg.content.emplace_back(std::move(result));
        } else if (!content.is_null() || msg.role != Role::assistant) {
            openai_content(msg, content, Protocol::chat, budget);
        }
        const auto& calls = field(o, "tool_calls");
        if (!calls.is_null()) {
            if (msg.role != Role::assistant) throw std::invalid_argument("tool_calls require an assistant message");
            for (const auto& call : array(calls, "tool_calls")) {
                const auto& c = object(call, "tool call");
                if (identifier(c, "type") != "function") throw std::invalid_argument("Expected a function tool call");
                const auto& fn = object(field(c, "function"), "function");
                msg.content.emplace_back(ToolCall{identifier(c, "id"), identifier(fn, "name"), arguments(fn)});
            }
        }
        req.messages.push_back(std::move(msg));
    }
}

void responses_input(AgentRequest& req, const JsonValue& input, ImageBudget& budget) {
    if (input.is_string()) {
        req.messages.push_back({Role::user, {input.as_string()}});
        return;
    }
    bool pending_assistant_reasoning = false;
    for (const auto& item : array(input, "input")) {
        const auto& o = object(item, "input item");
        const auto type = optional_string(o, "type");
        if (type == "reasoning") {
            auto thought = reasoning_text(o);
            if (!thought.empty()) {
                if (!pending_assistant_reasoning || req.messages.empty() || req.messages.back().role != Role::assistant) {
                    req.messages.push_back({Role::assistant, {}});
                }
                append_thought(req.messages.back(), std::move(thought));
                pending_assistant_reasoning = true;
            }
            continue;
        }
        if (type.empty() || type == "message") {
            auto r = role(identifier(o, "role"));
            if (r == Role::tool) throw std::invalid_argument("Use function_call_output for tool results");
            if (r == Role::assistant && pending_assistant_reasoning &&
                !req.messages.empty() && req.messages.back().role == Role::assistant) {
                openai_content(req.messages.back(), field(o, "content"), Protocol::responses, budget);
            } else {
                Message msg{r, {}};
                openai_content(msg, field(o, "content"), Protocol::responses, budget);
                req.messages.push_back(std::move(msg));
            }
            pending_assistant_reasoning = false;
        } else if (type == "function_call") {
            ToolCall call{identifier(o, "call_id"), identifier(o, "name"), arguments(o)};
            if (req.messages.empty() || req.messages.back().role != Role::assistant) {
                req.messages.push_back({Role::assistant, {}});
            }
            req.messages.back().content.emplace_back(std::move(call));
            pending_assistant_reasoning = false;
        } else if (type == "function_call_output") {
            ToolResult result{identifier(o, "call_id"), {}, {}};
            openai_tool_content(result, field(o, "output"), Protocol::responses, budget);
            req.messages.push_back({Role::tool, {}});
            req.messages.back().content.emplace_back(std::move(result));
            pending_assistant_reasoning = false;
        } else {
            throw std::invalid_argument("Unsupported Responses input item: " + type);
        }
    }
}

void anthropic_messages(AgentRequest& req, const JsonValue& input, ImageBudget& budget) {
    for (const auto& item : array(input, "messages")) {
        const auto& o = object(item, "message");
        Message msg{role(identifier(o, "role")), {}};
        if (msg.role != Role::user && msg.role != Role::assistant) {
            throw std::invalid_argument("Messages expects user and assistant roles");
        }
        const auto& content = field(o, "content");
        if (content.is_string()) {
            msg.content.emplace_back(content.as_string());
        } else {
            for (const auto& entry : array(content, "content")) {
                const auto& b = object(entry, "content block");
                const auto type = identifier(b, "type");
                if (type == "thinking" && msg.role == Role::assistant) {
                    append_thought(msg, string(field(b, "thinking"), "thinking"));
                    continue;
                }
                if (type == "redacted_thinking" && msg.role == Role::assistant) {
                    continue;
                }
                if (type == "text") {
                    msg.content.emplace_back(string(field(b, "text"), "text"));
                } else if (type == "image") {
                    msg.content.emplace_back(anthropic_image(b, msg.role, budget));
                } else if (type == "tool_use" && msg.role == Role::assistant) {
                    msg.content.emplace_back(ToolCall{identifier(b, "id"), identifier(b, "name"),
                                                     object(field(b, "input"), "input")});
                } else if (type == "tool_result" && msg.role == Role::user) {
                    ToolResult result{identifier(b, "tool_use_id"), {}, {}, boolean(b, "is_error")};
                    const auto& payload = field(b, "content");
                    if (payload.is_string()) result.content = payload.as_string();
                    else if (!payload.is_null()) {
                        for (const auto& part : array(payload, "tool result content")) {
                            const auto& nested = object(part, "tool result content block");
                            const auto kind = identifier(nested, "type");
                            if (kind == "text") result.content += string(field(nested, "text"), "text");
                            else if (kind == "image") {
                                result.images.push_back({result.content.size(), anthropic_image(nested, msg.role, budget)});
                            } else throw std::invalid_argument("Unsupported tool result content block: " + kind);
                        }
                    }
                    msg.content.emplace_back(std::move(result));
                } else {
                    throw std::invalid_argument("Unsupported Messages content block: " + type);
                }
            }
        }
        req.messages.push_back(std::move(msg));
    }
}

void parse_tools(AgentRequest& req, const JsonObject& obj, Protocol protocol) {
    const auto& tools = field(obj, "tools");
    if (!tools.is_null()) {
        for (const auto& entry : array(tools, "tools")) {
            const auto& t = object(entry, "tool");
            if (protocol != Protocol::messages && identifier(t, "type") != "function") {
                throw std::invalid_argument("Only function tools are supported");
            }
            const auto& fn = protocol == Protocol::chat ? object(field(t, "function"), "function") : t;
            const auto& schema = field(fn, protocol == Protocol::messages ? "input_schema" : "parameters");
            ToolDef tool{identifier(fn, "name"), optional_string(fn, "description"),
                         schema.is_null() ? JsonObject{{"type", "object"}} : object(schema, "tool schema")};
            if (std::any_of(req.tools.begin(), req.tools.end(), [&](const ToolDef& other) {
                return other.name == tool.name;
            })) throw std::invalid_argument("Duplicate tool name: " + tool.name);
            req.tools.push_back(std::move(tool));
        }
    }
    const auto function_name = [&](const JsonObject& entry) {
        return identifier(protocol == Protocol::chat ? object(field(entry, "function"), "function") : entry, "name");
    };
    const auto& choice = field(obj, "tool_choice");
    if (protocol == Protocol::messages) {
        if (choice.is_object()) req.parallel_tool_calls = !boolean(choice.as_object(), "disable_parallel_tool_use");
    } else if (!field(obj, "parallel_tool_calls").is_null()) {
        req.parallel_tool_calls = boolean(obj, "parallel_tool_calls");
    }
    if (!choice.is_null()) {
        const auto type = choice.is_string() ? choice.as_string() : identifier(object(choice, "tool_choice"), "type");
        if (type == "auto") req.choice = Choice::automatic;
        else if (type == "none") req.choice = Choice::none;
        else if ((type == "any" && protocol == Protocol::messages) || type == "required") req.choice = Choice::required;
        else if (type == "allowed_tools" && protocol != Protocol::messages && choice.is_object()) {
            const auto& policy = protocol == Protocol::chat
                ? object(field(choice.as_object(), "allowed_tools"), "allowed_tools") : choice.as_object();
            const auto mode = identifier(policy, "mode");
            if (mode == "required") req.choice = Choice::required;
            else if (mode != "auto") throw std::invalid_argument("allowed_tools mode must be auto or required");
            std::set<std::string> allowed;
            for (const auto& item : array(field(policy, "tools"), "allowed_tools.tools")) {
                const auto& entry = object(item, "allowed tool");
                if (identifier(entry, "type") != "function")
                    throw std::invalid_argument("Only function tools are supported in allowed_tools");
                allowed.insert(function_name(entry));
            }
            // Preserve declaration order for rendering. After filtering, even a
            // unique alias could have named an excluded function.
            std::erase_if(req.tools, [&](const ToolDef& tool) { return !allowed.contains(tool.name); });
            if (req.tools.size() != allowed.size()) throw std::invalid_argument("allowed_tools names an unknown tool");
            req.exact_tool_names = true;
            if (allowed.empty() && req.choice == Choice::automatic) req.choice = Choice::none;
        } else if (type == (protocol == Protocol::messages ? "tool" : "function") && choice.is_object()) {
            req.tool_name = function_name(choice.as_object());
            req.choice = Choice::named;
        } else throw std::invalid_argument("Unsupported tool_choice");
    }
    if (req.choice == Choice::required && req.tools.empty()) throw std::invalid_argument("tool_choice requires tools");
    if (req.choice == Choice::named && std::none_of(req.tools.begin(), req.tools.end(), [&](const ToolDef& t) {
        return t.name == req.tool_name;
    })) throw std::invalid_argument("tool_choice names an unknown tool");
}

void parse_thinking_controls(const JsonObject& obj, Protocol protocol, GenerationParams& params) {
    std::optional<bool> enabled;
    bool has_budget = false;
    const auto effort = [&](const JsonObject& options, const char* key) {
        if (field(options, key).is_null()) return;
        auto value = string(field(options, key), key);
        std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if (value == "disabled" || value == "no_think") value = "off";
        const bool off = value == "none" || value == "off";
        if (!off && value != "on" && value != "minimal" && value != "low" && value != "medium" &&
            value != "high" && value != "xhigh" && value != "max")
            throw std::invalid_argument("Unsupported reasoning effort: " + value);
        params.reasoning_effort = std::move(value);
    };
    const auto budget = [&](const JsonObject& options, const char* key) {
        if (field(options, key).is_null()) return;
        params.thinking_budget = static_cast<int>(integer(options, key, 0, std::numeric_limits<int>::max()));
        has_budget = true;
    };
    const auto toggle = [&](const JsonObject& options, const char* key) {
        if (!field(options, key).is_null()) enabled = boolean(options, key);
    };
    const auto preserve = [&](const JsonObject& options) {
        if (!field(options, "preserve_thinking").is_null())
            params.preserve_thinking = boolean(options, "preserve_thinking");
        if (!field(options, "preserve_reasoning").is_null())
            params.preserve_thinking = boolean(options, "preserve_reasoning");
        if (!field(options, "preserved_thinking").is_null())
            params.preserve_thinking = boolean(options, "preserved_thinking");
        if (!field(options, "clear_thinking").is_null())
            params.preserve_thinking = !boolean(options, "clear_thinking");
        if (!field(options, "drop_thinking").is_null())
            params.preserve_thinking = !boolean(options, "drop_thinking");
    };
    const auto parse_thinking_object = [&](const JsonObject& t) {
        effort(t, "effort");
        const auto& type_v = field(t, "type");
        if (!type_v.is_null()) {
            const auto type = identifier(t, "type");
            if (type == "disabled") enabled = false;
            else if (type == "enabled" || type == "adaptive") {
                enabled = true;
                budget(t, "budget_tokens");
            } else throw std::invalid_argument("Unsupported thinking type: " + type);
        } else {
            budget(t, "budget_tokens");
            toggle(t, "enabled");
        }
    };

    // The protocol's own effort spelling takes precedence over compatibility fields.
    const auto& kwargs = field(obj, "chat_template_kwargs");
    if (!kwargs.is_null()) {
        const auto& kw = object(kwargs, "chat_template_kwargs");
        effort(kw, "thinking_effort");
        effort(kw, "reasoning_effort");
        toggle(kw, "enable_thinking");
        toggle(kw, "thinking");
        preserve(kw);
        for (const auto& [k, v] : kw) {
            if (k != "reasoning_effort" && k != "thinking_effort" && k != "enable_thinking" &&
                k != "thinking" && k != "preserve_thinking" && k != "preserve_reasoning" &&
                k != "preserved_thinking" && k != "clear_thinking" && k != "drop_thinking") {
                params.extra_template_kwargs[k] = v;
            }
        }
    }
    preserve(obj);
    effort(obj, "reasoning_effort");
    for (const char* key : {"thinking_budget", "thinking_token_budget", "thinking_budget_tokens"})
        budget(obj, key);
    if (protocol == Protocol::messages) {
        const auto& thinking = field(obj, "thinking");
        if (!thinking.is_null()) parse_thinking_object(object(thinking, "thinking"));
        const auto& output = field(obj, "output_config");
        if (!output.is_null()) effort(object(output, "output_config"), "effort");
    } else {
        if (!field(obj, "thinking").is_null()) parse_thinking_object(object(field(obj, "thinking"), "thinking"));
        if (!field(obj, "reasoning").is_null()) {
            const auto& reasoning = object(field(obj, "reasoning"), "reasoning");
            effort(reasoning, "effort");
            budget(reasoning, "budget_tokens");
            toggle(reasoning, "enabled");
        }
    }
    toggle(obj, "enable_thinking");
    // A positive cap alone enables the thought. It must never silently turn
    // thinking back on after the caller explicitly selected off.
    if (enabled == false || params.reasoning_effort == "off" || params.reasoning_effort == "none" ||
        (has_budget && params.thinking_budget == 0)) {
        params.thinking_mode = ThinkingMode::disabled;
    } else if (enabled == true || !params.reasoning_effort.empty() || has_budget) {
        params.thinking_mode = ThinkingMode::enabled;
    }
}

void match_results(AgentRequest& req) {
    struct Pending {
        std::string_view name;
        size_t order;
    };
    std::map<std::string_view, Pending> outstanding;
    size_t next = 0;
    for (auto& msg : req.messages) {
        for (auto& block : msg.content) {
            if (const auto* call = std::get_if<ToolCall>(&block)) {
                if (!outstanding.emplace(call->id, Pending{call->name, next++}).second) {
                    throw std::invalid_argument("Duplicate pending tool call ID");
                }
            } else if (auto* result = std::get_if<ToolResult>(&block)) {
                const auto match = outstanding.find(result->call_id);
                if (match == outstanding.end() || (!result->name.empty() && result->name != match->second.name)) {
                    throw std::invalid_argument("Tool result does not match a preceding tool call");
                }
                result->name = match->second.name;
                result->call_order = match->second.order;
                outstanding.erase(match);
            }
        }
    }
}

}  // namespace

int generation_limit(const GenerationParams& params, int context, size_t prompt_len) {
    const int remaining = prompt_len < static_cast<size_t>(context) ? context - static_cast<int>(prompt_len) : 0;
    const int limit = std::min(params.max_tokens, remaining);
    if (params.json && limit <= 0) throw std::invalid_argument("JSON generation needs room for output tokens");
    return limit;
}

GenerationParams parse_generation(const JsonObject& obj, const char* limit_key) {
    GenerationParams params;
    const auto& n = field(obj, "n");
    if (!n.is_null() && (!n.is_int() || n.as_int() != 1))
        throw std::invalid_argument("Only n=1 is supported");
    if (boolean(obj, "logprobs")) throw std::invalid_argument("logprobs is unsupported");
    if (!field(obj, "top_logprobs").is_null()) throw std::invalid_argument("top_logprobs is unsupported");
    const auto& frequency = field(obj, "frequency_penalty");
    if (!frequency.is_null() && (!frequency.is_number() || frequency.as_double() != 0.0))
        throw std::invalid_argument("frequency_penalty is unsupported");
    const auto& bias = field(obj, "logit_bias");
    if (!bias.is_null() && !object(bias, "logit_bias").empty())
        throw std::invalid_argument("logit_bias is unsupported");
    params.max_tokens = static_cast<int>(integer(obj, limit_key, params.max_tokens, std::numeric_limits<int>::max()));
    auto number = [&](const char* key, float& out) {
        const auto& v = field(obj, key);
        if (v.is_null()) return;
        if (!v.is_number()) throw std::invalid_argument(std::string(key) + " must be a number");
        out = static_cast<float>(v.as_double());
    };
    number("temperature", params.sampling.temperature);
    number("top_p", params.sampling.top_p);
    number("min_p", params.sampling.min_p);
    number("presence_penalty", params.sampling.presence_penalty);
    number(field(obj, "repeat_penalty").is_null() ? "repetition_penalty" : "repeat_penalty",
           params.sampling.repeat_penalty);
    params.sampling.top_k = static_cast<int>(integer(obj, "top_k", params.sampling.top_k, std::numeric_limits<int>::max()));
    if (field(obj, "seed").is_null()) {
        // Draw a fresh per-request seed when omitted so stochastic HTTP requests
        // do not repeat identical trajectories across retries or parallel calls.
        static std::atomic<uint64_t> seed_counter{1};
        static const uint64_t seed_base = [] {
            std::random_device rd;
            const uint64_t hi = static_cast<uint64_t>(rd());
            const uint64_t lo = static_cast<uint64_t>(rd());
            return (hi << 32) ^ lo ^ static_cast<uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count());
        }();
        uint64_t x = seed_base + seed_counter.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        params.sampling.seed = x ^ (x >> 31);
    } else {
        params.sampling.seed = static_cast<uint64_t>(integer(obj, "seed", params.sampling.seed, INT64_MAX));
    }
    params.sampling.validate();
    params.stream = boolean(obj, "stream");
    const auto& options = field(obj, "stream_options");
    if (!options.is_null()) params.stream_usage = boolean(object(options, "stream_options"), "include_usage");
    const auto& configured_stops = field(obj, "stop_sequences");
    const auto& stop = configured_stops.is_null() ? field(obj, "stop") : configured_stops;
    if (stop.is_string()) params.stops.push_back(stop.as_string());
    else if (!stop.is_null()) {
        for (const auto& v : array(stop, "stop sequences")) params.stops.push_back(string(v, "stop sequence"));
    }
    constexpr size_t kMaxStopSequences = 64;
    if (params.stops.size() > kMaxStopSequences || std::any_of(params.stops.begin(), params.stops.end(), [](const auto& s) {
        return s.empty();
    })) throw std::invalid_argument("Expected up to 64 nonempty stop strings");
    return params;
}

AgentRequest parse_request(const JsonObject& obj, Protocol protocol, bool allow_images) {
    AgentRequest req;
    ImageBudget budget{allow_images};
    const char* limit = protocol == Protocol::responses ? "max_output_tokens" : "max_tokens";
    if (protocol == Protocol::chat && !field(obj, "max_completion_tokens").is_null()) limit = "max_completion_tokens";
    req.generation = parse_generation(obj, limit);
    parse_thinking_controls(obj, protocol, req.generation);
    if (!field(obj, "model").is_null()) (void)identifier(obj, "model");
    if (protocol == Protocol::responses) {
        for (const auto* key : {"previous_response_id", "conversation"}) {
            if (!field(obj, key).is_null())
                throw std::invalid_argument(std::string(key) + " is unavailable; resend the full input history");
        }
        if (!field(obj, "prompt").is_null())
            throw std::invalid_argument("Hosted prompt templates are unavailable. Send expanded instructions and input.");
        const auto instructions = optional_string(obj, "instructions");
        if (!instructions.empty()) req.messages.push_back({Role::system, {instructions}});
        responses_input(req, field(obj, "input"), budget);
    } else if (protocol == Protocol::messages) {
        const auto& system = field(obj, "system");
        if (!system.is_null()) req.messages.push_back({Role::system, {text_content(system)}});
        anthropic_messages(req, field(obj, "messages"), budget);
    } else {
        chat_messages(req, field(obj, "messages"), budget);
    }
    if (std::none_of(req.messages.begin(), req.messages.end(), [](const Message& m) { return m.role != Role::system; })) {
        throw std::invalid_argument("Expected conversation input");
    }
    parse_tools(req, obj, protocol);
    if (protocol != Protocol::messages) {
        const auto* format = &field(obj, "response_format");
        bool nested_schema = true;
        if (protocol == Protocol::responses && format->is_null() && !field(obj, "text").is_null()) {
            format = &field(object(field(obj, "text"), "text"), "format");
            nested_schema = false;
        }
        if (!format->is_null()) {
            const auto& config = object(*format, "response format");
            const auto type = identifier(config, "type");
            if (type == "json_object" || type == "json_schema") {
                auto instruction = std::string("Respond with a single JSON object.");
                req.generation.json = JsonRoot::object;
                if (type == "json_schema") {
                    const auto& schema_format = nested_schema && !field(config, "json_schema").is_null()
                        ? object(field(config, "json_schema"), "json_schema") : config;
                    const auto& schema = field(schema_format, "schema");
                    const auto& schema_fields = object(schema, "schema");
                    if (std::any_of(schema_fields.begin(), schema_fields.end(), [](const auto& entry) {
                            return entry.first != "type" && entry.first != "title" && entry.first != "description";
                        })) {
                        throw std::invalid_argument("Schema field constraints are not enforced; use response_format.type=json_object for grammar-constrained JSON");
                    }
                    req.generation.json = JsonRoot::value;
                    if (schema_fields.contains("type")) {
                        static const std::map<std::string, JsonRoot> roots{
                            {"object", JsonRoot::object}, {"array", JsonRoot::array}, {"string", JsonRoot::string},
                            {"number", JsonRoot::number}, {"integer", JsonRoot::integer}, {"boolean", JsonRoot::boolean},
                            {"null", JsonRoot::null}};
                        const auto root = roots.find(string(field(schema_fields, "type"), "schema type"));
                        if (root == roots.end()) throw std::invalid_argument("Unsupported JSON schema root type");
                        req.generation.json = root->second;
                    }
                    instruction = "Respond with a single JSON value matching this schema: " + schema.dump(0);
                }
                if (!req.generation.stops.empty() || (!req.tools.empty() && req.choice != Choice::none)) {
                    throw std::invalid_argument("JSON response formats cannot be combined with stop sequences or enabled tools");
                }
                req.choice = Choice::none;
                req.messages.insert(req.messages.begin(), {Role::system, {std::move(instruction)}});
            } else if (type != "text") {
                throw std::invalid_argument("Unsupported response format: " + type);
            }
        }
    }
    match_results(req);
    return req;
}

}  // namespace fusionrt::agent
