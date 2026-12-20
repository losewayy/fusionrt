#pragma once

#include "fusionrt/gguf.h"
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace fusionrt {

struct ChatMessage {
    std::string role;
    std::string content;
    std::vector<size_t> image_offsets{};
};

enum class ChatFormat { plain, chatml, llama, turn, deepseek, mistral, phi, glm, harmony, jinja };
enum class ChatTemplateKind { generic, qwen35, qwen4, gemma4, deepseek, mistral, phi, glm, harmony };
enum class ChatTemplateSource { none, gguf, jinja_file, tokenizer_config, cli_override, cli_file };

inline const char* chat_format_name(ChatFormat f) {
    switch (f) {
        case ChatFormat::plain: return "plain";
        case ChatFormat::chatml: return "chatml";
        case ChatFormat::llama: return "llama";
        case ChatFormat::turn: return "turn";
        case ChatFormat::deepseek: return "deepseek";
        case ChatFormat::mistral: return "mistral";
        case ChatFormat::phi: return "phi";
        case ChatFormat::glm: return "glm";
        case ChatFormat::harmony: return "harmony";
        case ChatFormat::jinja: return "jinja";
    }
    return "plain";
}

inline const char* chat_template_kind_name(ChatTemplateKind k) {
    switch (k) {
        case ChatTemplateKind::generic: return "generic";
        case ChatTemplateKind::qwen35: return "qwen35";
        case ChatTemplateKind::qwen4: return "qwen4";
        case ChatTemplateKind::gemma4: return "gemma4";
        case ChatTemplateKind::deepseek: return "deepseek";
        case ChatTemplateKind::mistral: return "mistral";
        case ChatTemplateKind::phi: return "phi";
        case ChatTemplateKind::glm: return "glm";
        case ChatTemplateKind::harmony: return "harmony";
    }
    return "generic";
}

inline const char* chat_template_source_name(ChatTemplateSource s) {
    switch (s) {
        case ChatTemplateSource::none: return "none";
        case ChatTemplateSource::gguf: return "gguf";
        case ChatTemplateSource::jinja_file: return "chat_template.jinja";
        case ChatTemplateSource::tokenizer_config: return "tokenizer_config";
        case ChatTemplateSource::cli_override: return "cli_override";
        case ChatTemplateSource::cli_file: return "cli_file";
    }
    return "none";
}

// Only explicitly supplied metadata; missing fields must not override engine defaults.
struct ModelSamplingDefaults {
    std::optional<float> temperature, top_p, min_p, repeat_penalty, presence_penalty;
    std::optional<int> top_k, repeat_last_n;
    std::optional<bool> do_sample;
    std::string architecture, name, basename, finetune;

    bool has_any_sampling() const {
        return temperature || top_p || min_p || repeat_penalty || presence_penalty || top_k || repeat_last_n || do_sample;
    }
};

class BpeTokenizer {
public:
    BpeTokenizer() = default;

    // Initialize from GGUF metadata (tokenizer.ggml.tokens / merges)
    bool load_from_gguf(const GgufFile& gguf);

    // Initialize from HuggingFace tokenizer.json
    bool load_from_json(const std::string& path, std::string* err = nullptr);

    // Initialize a minimal byte-level fallback vocab (256 byte tokens + special tokens)
    void init_byte_fallback(int vocab_size = 512);

    std::vector<int32_t> encode(const std::string& text, bool add_bos = true) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    std::string decode_token(int32_t id) const;
    std::string format_chat_messages(const std::vector<ChatMessage>& msgs,
                                     bool add_generation_prompt = true,
                                     std::vector<size_t>* image_offsets = nullptr) const;
    bool is_end_of_generation(int32_t id) const;
    bool has_compatible_vocab(const BpeTokenizer& other) const {
        return eos_id_ == other.eos_id_ && id_to_token_ == other.id_to_token_ &&
               gpt2_byte_bpe_ == other.gpt2_byte_bpe_ && sentencepiece_ == other.sentencepiece_;
    }
    const ModelSamplingDefaults& sampling_defaults() const { return sampling_defaults_; }
    bool recipient_template() const;
    ChatFormat chat_format() const;
    ChatTemplateKind chat_template_kind() const;
    ChatTemplateSource chat_template_source() const { return chat_template_source_; }
    std::string_view chat_template() const { return chat_template_; }
    std::string_view pretokenizer() const { return pretokenizer_; }
    bool set_chat_template_override(std::string_view spec, bool is_file, std::string* err = nullptr);
    std::string chat_template_warning() const;

    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int32_t token_id(std::string_view token) const {
        const auto it = token_to_id_.find(std::string(token));
        return it == token_to_id_.end() ? -1 : it->second;
    }
    bool add_bos_default() const { return add_bos_default_; }
    bool has_chatml() const { return token_to_id_.count("<|im_start|>") && token_to_id_.count("<|im_end|>"); }
    int vocab_size() const { return static_cast<int>(id_to_token_.size()); }

private:
    struct AddedToken {
        std::string content;
        int32_t id;
        bool special = false;
        bool single_word = false;
        bool lstrip = false;
        bool rstrip = false;
        bool normalized = false;
        std::string normalized_content{};
    };

    struct HfPipeline {
        bool enabled = false;
        bool byte_fallback = false;
        bool ignore_merges = false;
        bool normalize_space = false;
        bool normalize_nfc = false;
        bool split_metaspace = false;
        bool prepend_always = false;
        bool strip_space = false;
        bool template_bos = false;
        std::string space_replacement;
    };
    std::string normalize_hf(std::string_view text) const;

    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int> merge_ranks_;
    std::vector<AddedToken> added_tokens_;
    std::unordered_map<int32_t, size_t> hf_added_index_;
    ModelSamplingDefaults sampling_defaults_;
    HfPipeline hf_pipeline_;
    std::string chat_template_;
    ChatTemplateSource chat_template_source_ = ChatTemplateSource::none;
    std::optional<ChatFormat> chat_format_override_;
    std::optional<ChatTemplateKind> chat_kind_override_;
    std::string pretokenizer_;
    std::vector<int32_t> end_ids_;
    std::vector<int32_t> token_types_;
    std::vector<float> token_scores_;
    int32_t bos_id_ = 1;
    int32_t eos_id_ = 2;
    int32_t unk_id_ = 3;
    bool add_bos_default_ = true;
    bool add_space_prefix_ = false;
    bool sentencepiece_ = false;
    bool byte_fallback_only_ = false;
    bool gpt2_byte_bpe_ = false;
};

}  // namespace fusionrt
