#pragma once

#include "fusionrt/json.h"
#include "fusionrt/image.h"
#include "fusionrt/sampler.h"
#include "fusionrt/server.h"
#include "fusionrt/tokenizer.h"

#include <functional>
#include <limits>
#include <optional>
#include <string_view>

namespace fusionrt::agent {

enum class Protocol { chat, responses, messages };
enum class Role { system, user, assistant, tool };

struct ToolDef {
    std::string name, description;
    JsonObject parameters;
};

struct ToolCall {
    std::string id, name;
    JsonObject arguments;
};

struct ToolResult {
    struct Attachment {
        size_t offset;
        Image image;
    };
    std::string call_id, name, content;
    bool is_error = false;
    std::vector<Attachment> images{};
    size_t call_order = 0;  // Request-wide ordinal assigned when matching the call ID.
};

struct Thought {
    std::string text;
};

using Block = std::variant<std::string, ToolCall, ToolResult, Image, Thought>;

struct Message {
    Role role;
    std::vector<Block> content;
};

enum class Choice { automatic, none, required, named };
enum class ThinkingMode { auto_default, disabled, enabled };
enum class ReasoningTemplate { generic, qwen3, qwen35, qwen38, qwen4, gemma4, deepseek, mistral, glm, harmony, recipient };

struct GenerationParams {
    int max_tokens = std::numeric_limits<int>::max();
    SamplingParams sampling;
    std::vector<std::string> stops;
    bool stream = false;
    bool stream_usage = false;
    std::optional<JsonRoot> json;
    ThinkingMode thinking_mode = ThinkingMode::auto_default;
    int thinking_budget = 0;  // Explicit token cap only. An effort never implies a token count.
    std::string reasoning_effort;  // Original spelling; resolved after selecting the chat template.
    std::optional<bool> preserve_thinking;  // nullopt = keep history thoughts (KV-cache friendly); false = strip pre-last-user thoughts.
    JsonObject extra_template_kwargs;
};

struct AgentRequest {
    std::vector<Message> messages;
    std::vector<ToolDef> tools;
    Choice choice = Choice::automatic;
    std::string tool_name;
    GenerationParams generation;
    bool parallel_tool_calls = true;
    bool exact_tool_names = false;
};

enum class ToolSyntax { tagged_json, tagged_xml, llama_json, gemma4, deepseek, mistral, atem };

inline const char* tool_syntax_name(ToolSyntax s) {
    switch (s) {
        case ToolSyntax::tagged_json: return "tagged_json";
        case ToolSyntax::tagged_xml: return "tagged_xml";
        case ToolSyntax::llama_json: return "llama_json";
        case ToolSyntax::gemma4: return "gemma4";
        case ToolSyntax::deepseek: return "deepseek";
        case ToolSyntax::atem: return "atem";
        case ToolSyntax::mistral: return "mistral";
    }
    return "tagged_json";
}

// Inspect decoded tokens before UTF-8 buffering, stop matching or removal of special tokens.
// The template prefills the first assistant role. Only a complete public header opens output.
class ToolParser;
class RecipientFilter {
public:
    explicit RecipientFilter(bool enabled, ToolParser* parser = nullptr);
    void end_message();
    bool visible(std::string_view piece);
    bool in_self() const { return state_ == State::self; }

private:
    enum class State { plain, header, self, hidden, visible, tool };
    State state_;
    std::string header_, body_;
    size_t header_limit_ = std::string_view("assistant to=commentary").size();
    ToolParser* parser_ = nullptr;
    const ToolDef* tool_ = nullptr;
};

struct AgentPrompt {
    std::string text;
    std::string call_prefix;
    bool open_thought = false;
    size_t system_prefix_chars = 0;
    ToolSyntax tool_syntax = ToolSyntax::tagged_json;
    std::vector<const Image*> images;
    std::vector<size_t> image_offsets;
    ReasoningTemplate reasoning_template = ReasoningTemplate::generic;
    bool thinking_enabled = false;
    bool thinking_opt_in = false;
    int thinking_budget = 0;
    int32_t think_close_id = -1;
    JsonObject reasoning;
};

struct SamplingResolution {
    std::string source = "engine_default";
    JsonObject to_json(const SamplingParams& s) const;
};

const JsonValue& field(const JsonObject& obj, const char* key);
GenerationParams parse_generation(const JsonObject& obj, const char* limit_key);
SamplingResolution apply_sampling_defaults(SamplingParams& sampling, const JsonObject& body, const AgentPrompt& prompt,
                                           const ModelSamplingDefaults& model = {},
                                           const ServeBehaviorDefaults* server_overrides = nullptr);
int generation_limit(const GenerationParams& params, int context, size_t prompt_len);
AgentRequest parse_request(const JsonObject& obj, Protocol protocol, bool allow_images = false);
JsonObject reasoning_capabilities(const BpeTokenizer& tokenizer);
JsonObject model_behavior_summary(const BpeTokenizer& tokenizer,
                                  const ServeBehaviorDefaults* server_defaults = nullptr,
                                  bool block_diffusion = false);
std::string format_behavior_banner(const JsonObject& behavior);
AgentPrompt render_prompt(const AgentRequest& req, const BpeTokenizer& tokenizer,
                           std::span<const Image> preset_images = {},
                           const ServeBehaviorDefaults* server_defaults = nullptr);

class ToolParser {
public:
    using TextSink = std::function<void(std::string_view)>;
    using CallSink = std::function<void(ToolCall)>;

    ToolParser(const AgentRequest& request, const AgentPrompt& prompt, TextSink text, CallSink call, TextSink thought = {});
    void push(std::string_view chunk);
    void finish();
    bool single_call_complete() const { return single_call_complete_; }
    bool truncated_call() const { return truncated_call_; }
    bool in_thought() const { return mode_ == Mode::thought; }

private:
    enum class Mode { text, thought, tagged, json, json_array, gemma4_call, deepseek_call, mistral_call };
    void emit_text(std::string_view text);
    friend class RecipientFilter;
    void emit_atem(const ToolDef& tool, std::string_view body);
    bool emit_call(std::string_view payload);
    void consume(size_t bytes);
    void drain(bool final);

    const AgentRequest& request_;
    TextSink text_;
    CallSink call_;
    TextSink thought_;
    std::string pending_;
    Mode mode_ = Mode::text;
    size_t scanned_ = 0, payload_start_ = 0, injected_ = 0;
    int depth_ = 0;
    enum class Tagged { undecided, json, xml, parameter };
    Tagged tagged_ = Tagged::undecided;
    ToolSyntax syntax_;
    ReasoningTemplate reasoning_template_;
    bool quoted_ = false, escape_ = false;
    bool saw_text_ = false, truncated_call_ = false;
    bool single_call_complete_ = false;
    bool at_line_start_ = true, in_code_fence_ = false;
    int fence_ticks_ = 0, line_indent_ = 0;
};

enum class Finish { stop, length, truncated_tool_call, stop_sequence, cancelled };

using OutputBlock = std::variant<std::string, ToolCall, Thought>;

struct AgentResult {
    std::vector<OutputBlock> output;
    int input_tokens = 0, cached_input_tokens = 0, output_tokens = 0, reasoning_tokens = 0;
    Finish finish = Finish::stop;
    std::string stop_sequence;

    bool has_calls() const;
};

// An empty event name denotes a data-only SSE frame.
using EventSink = std::function<bool(std::string_view, std::string_view)>;
class AgentResponse {
public:
    AgentResponse(Protocol protocol, std::string id, std::string model, int64_t created,
                  bool stream_usage, EventSink event = {});
    void start(int input_tokens, int cached_input_tokens = 0);
    void set_input_usage(int input_tokens, int cached_input_tokens);
    void text(std::string_view text);
    void thought(std::string_view text);
    void call(ToolCall call);
    void finish(Finish reason, int output_tokens, std::string stop_sequence = {},
                JsonObject diagnostics = {}, int reasoning_tokens = 0);
    void error(std::string_view message);
    JsonValue body() const;
    bool connected() const { return connected_; }
    const AgentResult& result() const { return result_; }

private:
    enum class OpenBlock { none, text, thought };
    void send(std::string_view event, JsonObject payload);
    void send(std::string_view event, std::string_view data);
    void append_text(std::string_view text, OpenBlock kind);
    void close_block();
    JsonObject chat_chunk(JsonObject delta, JsonValue finish_reason) const;
    JsonObject responses_body(const char* status) const;
    JsonObject messages_body(bool starting) const;
    std::string item_id(size_t index) const;

    Protocol protocol_;
    std::string id_, model_;
    int64_t created_;
    EventSink event_;
    AgentResult result_;
    JsonObject diagnostics_;
    int sequence_ = 0, next_call_ = 0;
    OpenBlock open_block_ = OpenBlock::none;
    bool connected_ = true, stream_usage_ = false;
};

}  // namespace fusionrt::agent
