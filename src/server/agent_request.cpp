#include "agent.h"

#include <algorithm>
#include <limits>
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
    static constexpr size_t max_rgb = 256 * 1024 * 1024;
    // Match the image decoder's 32 MiB compressed-byte limit, including base64 padding.
    static constexpr size_t max_base64 = 4 * ((32 * 1024 * 1024 + 2) / 3);

    bool allowed;
    int count = 0;
    size_t bytes = 0;

    void check(Role role) const {
        if (!allowed) throw std::invalid_argument("Image input requires a loaded --mmproj");
        if (role != Role::user) throw std::invalid_argument("Image input requires a user message");
        if (count >= 32) throw std::invalid_argument("Too many images in request");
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

JsonObject arguments(const JsonObject& obj) {
    const auto encoded = string(field(obj, "arguments"), "arguments");
    try {
        return object(JsonValue::parse(encoded), "arguments");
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
            msg.content.emplace_back(ToolResult{identifier(o, "tool_call_id"), optional_string(o, "name"),
                                                text_content(content)});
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
            req.messages.push_back({Role::tool, {ToolResult{identifier(o, "call_id"), {},
                                                           text_content(field(o, "output"))}}});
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
    const auto& choice = field(obj, "tool_choice");
    if (!choice.is_null()) {
        const auto type = choice.is_string() ? choice.as_string() : identifier(object(choice, "tool_choice"), "type");
        if (type == "auto") req.choice = Choice::automatic;
        else if (type == "none") req.choice = Choice::none;
        else if ((type == "any" && protocol == Protocol::messages) || type == "required") req.choice = Choice::required;
        else if (type == (protocol == Protocol::messages ? "tool" : "function") && choice.is_object()) {
            const auto& c = choice.as_object();
            req.tool_name = protocol == Protocol::chat ? identifier(object(field(c, "function"), "function"), "name")
                                                      : identifier(c, "name");
            req.choice = Choice::named;
        } else throw std::invalid_argument("Unsupported tool_choice");
    }
    if (req.choice == Choice::required && req.tools.empty()) throw std::invalid_argument("tool_choice requires tools");
    if (req.choice == Choice::named && std::none_of(req.tools.begin(), req.tools.end(), [&](const ToolDef& t) {
        return t.name == req.tool_name;
    })) throw std::invalid_argument("tool_choice names an unknown tool");
}

void apply_reasoning_effort(std::string_view effort, GenerationParams& params) {
    if (effort == "none" || effort == "off") {
        params.thinking_mode = ThinkingMode::disabled;
        params.thinking_budget = 0;
    } else if (effort == "minimal") {
        params.thinking_mode = ThinkingMode::enabled;
        params.thinking_budget = 256;
    } else if (effort == "low") {
        params.thinking_mode = ThinkingMode::enabled;
        params.thinking_budget = 1024;
    } else if (effort == "medium") {
        params.thinking_mode = ThinkingMode::enabled;
        params.thinking_budget = 4096;
    } else if (effort == "high") {
        params.thinking_mode = ThinkingMode::enabled;
        params.thinking_budget = 12288;
    } else if (effort == "xhigh" || effort == "max") {
        params.thinking_mode = ThinkingMode::enabled;
        params.thinking_budget = 0;
    } else {
        throw std::invalid_argument("Unsupported reasoning effort: " + std::string(effort));
    }
}

void apply_thinking_budget(int budget, GenerationParams& params) {
    if (budget == 0) {
        params.thinking_mode = ThinkingMode::disabled;
        params.thinking_budget = 0;
    } else {
        params.thinking_mode = ThinkingMode::enabled;
        params.thinking_budget = budget;
    }
}

void apply_thinking_toggle(bool enable, GenerationParams& params) {
    if (enable) {
        params.thinking_mode = ThinkingMode::enabled;
    } else {
        params.thinking_mode = ThinkingMode::disabled;
        params.thinking_budget = 0;
    }
}

void parse_reasoning_object(const JsonObject& reasoning, GenerationParams& params) {
    const auto& effort = field(reasoning, "effort");
    if (!effort.is_null()) apply_reasoning_effort(string(effort, "effort"), params);
    const auto& budget = field(reasoning, "budget_tokens");
    if (!budget.is_null()) {
        apply_thinking_budget(static_cast<int>(integer(reasoning, "budget_tokens", 0, std::numeric_limits<int>::max())),
                              params);
    }
    const auto& enabled = field(reasoning, "enabled");
    if (!enabled.is_null()) apply_thinking_toggle(boolean(reasoning, "enabled"), params);
}

void parse_thinking_controls(const JsonObject& obj, Protocol protocol, GenerationParams& params) {
    if (protocol == Protocol::chat) {
        const auto& effort = field(obj, "reasoning_effort");
        if (!effort.is_null()) apply_reasoning_effort(string(effort, "reasoning_effort"), params);
        const auto& reasoning = field(obj, "reasoning");
        if (!reasoning.is_null()) parse_reasoning_object(object(reasoning, "reasoning"), params);
        for (const char* key : {"thinking_budget", "thinking_token_budget", "thinking_budget_tokens"}) {
            const auto& v = field(obj, key);
            if (!v.is_null()) {
                apply_thinking_budget(static_cast<int>(integer(obj, key, 0, std::numeric_limits<int>::max())), params);
            }
        }
        const auto& kwargs = field(obj, "chat_template_kwargs");
        if (!kwargs.is_null()) {
            const auto& kw = object(kwargs, "chat_template_kwargs");
            if (!field(kw, "enable_thinking").is_null()) apply_thinking_toggle(boolean(kw, "enable_thinking"), params);
        }
        if (!field(obj, "enable_thinking").is_null()) apply_thinking_toggle(boolean(obj, "enable_thinking"), params);
    } else if (protocol == Protocol::responses) {
        const auto& reasoning = field(obj, "reasoning");
        if (!reasoning.is_null()) parse_reasoning_object(object(reasoning, "reasoning"), params);
    } else {
        const auto& thinking = field(obj, "thinking");
        if (!thinking.is_null()) {
            const auto& t = object(thinking, "thinking");
            const auto type = identifier(t, "type");
            if (type == "disabled") {
                params.thinking_mode = ThinkingMode::disabled;
                params.thinking_budget = 0;
            } else if (type == "enabled" || type == "adaptive") {
                params.thinking_mode = ThinkingMode::enabled;
                if (!field(t, "budget_tokens").is_null()) {
                    params.thinking_budget =
                        static_cast<int>(integer(t, "budget_tokens", 0, std::numeric_limits<int>::max()));
                }
            } else {
                throw std::invalid_argument("Unsupported thinking type: " + type);
            }
        }
    }
}

void match_results(AgentRequest& req) {
    std::map<std::string, std::string> outstanding;
    for (auto& msg : req.messages) {
        for (auto& block : msg.content) {
            if (const auto* call = std::get_if<ToolCall>(&block)) {
                if (!outstanding.emplace(call->id, call->name).second) {
                    throw std::invalid_argument("Duplicate pending tool call ID");
                }
            } else if (auto* result = std::get_if<ToolResult>(&block)) {
                const auto match = outstanding.find(result->call_id);
                if (match == outstanding.end() || (!result->name.empty() && result->name != match->second)) {
                    throw std::invalid_argument("Tool result does not match a preceding tool call");
                }
                result->name = match->second;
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
    for (const char* key : {"presence_penalty", "frequency_penalty"}) {
        const auto& value = field(obj, key);
        if (!value.is_null() && (!value.is_number() || value.as_double() != 0.0))
            throw std::invalid_argument(std::string(key) + " is unsupported");
    }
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
    number("repeat_penalty", params.sampling.repeat_penalty);
    if (params.sampling.repeat_penalty < 1.0f) throw std::invalid_argument("repeat_penalty must be at least 1");
    params.sampling.top_k = static_cast<int>(integer(obj, "top_k", params.sampling.top_k, std::numeric_limits<int>::max()));
    params.sampling.seed = static_cast<uint64_t>(integer(obj, "seed", params.sampling.seed, INT64_MAX));
    params.sampling.validate();
    params.stream = boolean(obj, "stream");
    const auto& configured_stops = field(obj, "stop_sequences");
    const auto& stop = configured_stops.is_null() ? field(obj, "stop") : configured_stops;
    if (stop.is_string()) params.stops.push_back(stop.as_string());
    else if (!stop.is_null()) {
        for (const auto& v : array(stop, "stop sequences")) params.stops.push_back(string(v, "stop sequence"));
    }
    if (params.stops.size() > 4 || std::any_of(params.stops.begin(), params.stops.end(), [](const auto& s) {
        return s.empty();
    })) throw std::invalid_argument("Expected up to four nonempty stop strings");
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
        if (!field(obj, "previous_response_id").is_null()) {
            throw std::invalid_argument("previous_response_id is unavailable; resend the full input history");
        }
        const auto instructions = optional_string(obj, "instructions");
        if (!instructions.empty()) req.messages.push_back({Role::system, {instructions}});
        responses_input(req, field(obj, "input"), budget);
    } else if (protocol == Protocol::messages) {
        const auto& system = field(obj, "system");
        if (!system.is_null()) req.messages.push_back({Role::system, {text_content(system)}});
        anthropic_messages(req, field(obj, "messages"), budget);
    } else {
        chat_messages(req, field(obj, "messages"), budget);
        const auto& options = field(obj, "stream_options");
        if (!options.is_null()) req.stream_usage = boolean(object(options, "stream_options"), "include_usage");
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
