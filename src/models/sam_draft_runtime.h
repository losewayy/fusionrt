#pragma once

#include "../core/spec_cost.h"

#include <chrono>
#include <memory>
#include <type_traits>

namespace fusionrt {

class SamDraftRuntime {
public:
    using Clock = std::chrono::steady_clock;

    explicit SamDraftRuntime(std::shared_ptr<const SamDraftIndex> corpus, size_t max_window = 0)
        : corpus_(std::move(corpus)), max_window_(max_window) {}

    template <typename Fits = std::nullptr_t>
    int propose(std::span<const int32_t> history, int limit, std::vector<int32_t>& input,
                const std::atomic_bool* cancel, Fits fits = nullptr, int min_match_override = 0,
                int min_width_override = 1) {
        gate_.advance();
        decision_ = {};
        if (limit <= 0) return 0;
        const auto start = Clock::now();
        sync_history(history);
        const auto tail = history.last(std::min<size_t>(64, history.size()));
        const int dyn_min = std::max(SamDraftGate::min_match_dynamic, min_match_override);
        const int corp_min = std::max(SamDraftGate::min_match_corpus, min_match_override);
        const auto dynamic = index_.lookup_self(limit, dyn_min, dynamic_, cancel);
        const auto corpus = corpus_ ? corpus_->lookup_query(tail, limit, corp_min, external_, cancel)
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

private:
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

    static double elapsed(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }

    SamDraftIndex index_;
    std::shared_ptr<const SamDraftIndex> corpus_;
    size_t max_window_ = 0;
    size_t base_offset_ = 0;
    SamDraftGate gate_;
    SamDraftGate::Decision decision_;
    SamDraftMatch match_;
    uint64_t suffix_ = 0;
    std::array<int32_t, SamDraftGate::max_draft> dynamic_{}, external_{};
};

}  // namespace fusionrt
