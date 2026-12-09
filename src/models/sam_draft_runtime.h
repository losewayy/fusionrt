#pragma once

#include "../core/spec_cost.h"

#include <chrono>
#include <memory>
#include <type_traits>

namespace fusionrt {

#ifdef FUSIONRT_TEST_SAM_GATE
// Integration fixtures exercise production decisions without depending on GPU clocks.
inline thread_local bool sam_test_fixed_costs = false;
#endif

class SamDraftRuntime {
public:
    using Clock = std::chrono::steady_clock;

    explicit SamDraftRuntime(std::shared_ptr<const SamDraftIndex> corpus) : corpus_(std::move(corpus)) {
#ifdef FUSIONRT_TEST_SAM_GATE
        if (sam_test_fixed_costs) gate_.observe_ar(10);
#endif
    }

    template <typename Fits = std::nullptr_t>
    int propose(std::span<const int32_t> history, int limit, std::vector<int32_t>& input,
                const std::atomic_bool* cancel, Fits fits = nullptr) {
        gate_.advance();
        decision_ = {};
        if (limit <= 0) return 0;
        const auto start = Clock::now();
        if (!index_.size()) {
            index_.reserve(history.size());
            index_.append(history);
        }
        index_.append(history.subspan(index_.size()));
        const auto tail = history.last(std::min<size_t>(64, history.size()));
        const auto dynamic = index_.lookup_self(limit, SamDraftGate::min_match_dynamic, dynamic_, cancel);
        const auto corpus = corpus_ ? corpus_->lookup_query(tail, limit, SamDraftGate::min_match_corpus, external_, cancel)
                                    : SamDraftMatch{};
        const auto take = [&](SamDraftMatch match, const auto& draft, const int32_t*& selected) {
            if (!match.draft_len) return;
            uint64_t key = UINT64_C(0xcbf29ce484222325);
            for (const auto token : tail.last(std::min<size_t>(8, match.match_len)))
                key = (key ^ static_cast<uint32_t>(token)) * UINT64_C(0x100000001b3);
            const auto decision = gate_.choose(match, key, limit);
            if (!decision.width || (decision_.width &&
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
#ifdef FUSIONRT_TEST_SAM_GATE
        if (!sam_test_fixed_costs)
#endif
            gate_.observe_lookup(elapsed(start));
        return decision_.width;
    }

    void observe_ar(Clock::time_point start, int steps = 1) {
        gate_.advance(steps - 1);
#ifdef FUSIONRT_TEST_SAM_GATE
        if (sam_test_fixed_costs) return;
#endif
        gate_.observe_ar(elapsed(start) / steps);
    }
    void observe_verify(Clock::time_point start, int accepted, int checked) {
        gate_.advance(accepted);
        double ms = elapsed(start);
#ifdef FUSIONRT_TEST_SAM_GATE
        if (sam_test_fixed_costs) ms = 1;
#endif
        gate_.observe_verify(match_, suffix_, decision_, accepted, checked, ms);
    }

private:
    static double elapsed(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }

    SamDraftIndex index_;
    std::shared_ptr<const SamDraftIndex> corpus_;
    SamDraftGate gate_;
    SamDraftGate::Decision decision_;
    SamDraftMatch match_;
    uint64_t suffix_ = 0;
    std::array<int32_t, SamDraftGate::max_draft> dynamic_{}, external_{};
};

}  // namespace fusionrt
