#pragma once

#include "../core/spec_cost.h"
#include "fusionrt/tokenizer.h"

#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>

namespace fusionrt {

class SamDraftRuntime {
public:
    using Clock = std::chrono::steady_clock;

    explicit SamDraftRuntime(std::shared_ptr<const SamDraftIndex> corpus, size_t max_window = 0,
                             const BpeTokenizer* tokenizer = nullptr, size_t prompt_len = 0)
        : corpus_(std::move(corpus)), max_window_(max_window),
          tokenizer_(tokenizer), prompt_len_(prompt_len), shadow_gen_cursor_(prompt_len) {}

    template <typename Fits = std::nullptr_t>
    int propose(std::span<const int32_t> history, int limit, std::vector<int32_t>& input,
                const std::atomic_bool* cancel, Fits fits = nullptr, int min_match_override = 0,
                int min_width_override = 1) {
        gate_.advance();
        decision_ = {};
        if (limit <= 0) return 0;
        const auto start = Clock::now();
        sync_history(history);
        maybe_build_shadows(history);
        const auto tail = history.last(std::min<size_t>(64, history.size()));
        const int dyn_min = std::max(SamDraftGate::min_match_dynamic, min_match_override);
        const int corp_min = std::max(SamDraftGate::min_match_corpus, min_match_override);
        const auto dynamic = index_.lookup_self(limit, dyn_min, dynamic_, cancel);
        const auto corpus = corpus_ ? corpus_->lookup_query(tail, limit, corp_min, external_, cancel)
                                    : SamDraftMatch{};
        const auto shadow_json = shadow_json_
            ? shadow_json_->lookup_query(tail, limit, corp_min, shadow_json_buf_, cancel)
            : SamDraftMatch{};
        const auto shadow_diff = shadow_diff_
            ? shadow_diff_->lookup_query(tail, limit, corp_min, shadow_diff_buf_, cancel)
            : SamDraftMatch{};
        const auto take = [&](SamDraftMatch match, const auto& draft, const int32_t*& selected) {
            if (!match.draft_len || match.draft_len < min_width_override) return;
            uint64_t key = UINT64_C(0xcbf29ce484222325);
            for (const auto token : tail.last(std::min<size_t>(8, match.match_len)))
                key = (key ^ static_cast<uint32_t>(token)) * UINT64_C(0x100000001b3);
            const auto decision = gate_.choose(match, key, limit);
            if (!decision.width || decision.width < min_width_override || (decision_.width &&
                (decision.rate < decision_.rate || (decision.rate == decision_.rate && match.match_len <= match_.match_len))))
                return;
            match_ = match;
            suffix_ = key;
            decision_ = decision;
            selected = draft.data();
        };
        for (;;) {
            const int32_t* selected = nullptr;
            decision_ = {};
            take(dynamic, dynamic_, selected);
            take(corpus, external_, selected);
            take(shadow_json, shadow_json_buf_, selected);
            take(shadow_diff, shadow_diff_buf_, selected);
            if (!selected) break;
            if constexpr (!std::is_same_v<Fits, std::nullptr_t>) {
                if (!fits(decision_.width)) {
                    limit = decision_.width - 1;
                    continue;
                }
            }
            input.resize(1);
            input.insert(input.end(), selected, selected + decision_.width);
            break;
        }
        gate_.observe_lookup(elapsed(start));
        return decision_.width;
    }

    void observe_ar(Clock::time_point start, int steps = 1) {
        gate_.advance(steps - 1);
        gate_.observe_ar(elapsed(start) / steps);
    }
    void observe_baseline(double ms_per_token, int committed_tokens) {
        if (committed_tokens > 1) gate_.advance(committed_tokens - 1);
        if (ms_per_token > 0.0 && std::isfinite(ms_per_token)) gate_.observe_ar(ms_per_token);
    }
    void observe_verify(Clock::time_point start, int accepted, int checked) {
        gate_.advance(accepted);
        gate_.observe_verify(match_, suffix_, decision_, accepted, checked, elapsed(start));
    }

    bool has_json_shadow() const { return shadow_json_.has_value(); }
    bool has_diff_shadow() const { return shadow_diff_.has_value(); }

private:
    static constexpr size_t kShadowPromptCap = 16384;

    void sync_history(std::span<const int32_t> history) {
        if (history.empty()) return;
        if (!index_.size()) {
            base_offset_ = (max_window_ > 0 && history.size() > max_window_)
                ? (history.size() - max_window_) : 0;
            const auto slice = history.subspan(base_offset_);
            index_.reserve(slice.size() + 256);
            index_.append(slice);
            return;
        }
        const size_t indexed_end = base_offset_ + index_.size();
        if (history.size() > indexed_end) {
            index_.append(history.subspan(indexed_end));
        }
    }

    std::string decode_prompt_slice(std::span<const int32_t> history) const {
        const size_t avail = std::min(prompt_len_, history.size());
        const size_t start = avail > kShadowPromptCap ? (avail - kShadowPromptCap) : 0;
        std::string text;
        text.reserve((avail - start) * 4);
        for (size_t i = start; i < avail; ++i) {
            text += tokenizer_->decode_token(history[i]);
        }
        return text;
    }

    // Lazily materialize BPE-reencoded shadow indices only when the model's
    // own output enters JSON-escaped strings (e.g. write_file/edit tool args)
    // or unified diff hunks. Zero overhead on ordinary prose/code.
    void maybe_build_shadows(std::span<const int32_t> history) {
        if (!tokenizer_ || prompt_len_ == 0 || (shadow_json_built_ && shadow_diff_built_)) return;
        if (history.size() <= shadow_gen_cursor_) return;
        for (size_t i = shadow_gen_cursor_; i < history.size(); ++i) {
            recent_gen_text_ += tokenizer_->decode_token(history[i]);
        }
        shadow_gen_cursor_ = history.size();
        if (recent_gen_text_.size() > 384) {
            recent_gen_text_.erase(0, recent_gen_text_.size() - 256);
        }

        if (!shadow_json_built_ &&
            (recent_gen_text_.find("\\n") != std::string::npos ||
             recent_gen_text_.find("\\\"") != std::string::npos)) {
            shadow_json_built_ = true;
            const std::string raw = decode_prompt_slice(history);
            std::string escaped;
            escaped.reserve(raw.size() + raw.size() / 8);
            for (char c : raw) {
                switch (c) {
                    case '\\': escaped += "\\\\"; break;
                    case '"':  escaped += "\\\""; break;
                    case '\n': escaped += "\\n"; break;
                    case '\r': escaped += "\\r"; break;
                    case '\t': escaped += "\\t"; break;
                    default:   escaped.push_back(c); break;
                }
            }
            const auto ids = tokenizer_->encode(escaped, false);
            if (ids.size() >= 16) {
                shadow_json_.emplace();
                shadow_json_->reserve(ids.size());
                shadow_json_->append(ids);
            }
        }

        if (!shadow_diff_built_ &&
            (recent_gen_text_.find("\n@@ ") != std::string::npos ||
             (recent_gen_text_.find("\n+") != std::string::npos &&
              recent_gen_text_.find("\n-") != std::string::npos))) {
            shadow_diff_built_ = true;
            const std::string raw = decode_prompt_slice(history);
            std::string diff_text;
            diff_text.reserve(raw.size() * 3 + 64);
            for (char prefix : {'+', '-', ' '}) {
                size_t pos = 0;
                while (pos < raw.size()) {
                    const size_t nl = raw.find('\n', pos);
                    const size_t end = (nl == std::string::npos) ? raw.size() : (nl + 1);
                    diff_text.push_back(prefix);
                    diff_text.append(raw, pos, end - pos);
                    pos = end;
                }
                diff_text += "\n\n";
            }
            const auto ids = tokenizer_->encode(diff_text, false);
            if (ids.size() >= 16) {
                shadow_diff_.emplace();
                shadow_diff_->reserve(ids.size());
                shadow_diff_->append(ids);
            }
        }
    }

    static double elapsed(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }

    SamDraftIndex index_;
    std::shared_ptr<const SamDraftIndex> corpus_;
    size_t max_window_ = 0;
    size_t base_offset_ = 0;
    const BpeTokenizer* tokenizer_ = nullptr;
    size_t prompt_len_ = 0;
    size_t shadow_gen_cursor_ = 0;
    std::string recent_gen_text_;
    bool shadow_json_built_ = false;
    bool shadow_diff_built_ = false;
    std::optional<SamDraftIndex> shadow_json_;
    std::optional<SamDraftIndex> shadow_diff_;
    SamDraftGate gate_;
    SamDraftGate::Decision decision_;
    SamDraftMatch match_;
    uint64_t suffix_ = 0;
    std::array<int32_t, SamDraftGate::max_draft> dynamic_{}, external_{},
        shadow_json_buf_{}, shadow_diff_buf_{};
};

}  // namespace fusionrt
