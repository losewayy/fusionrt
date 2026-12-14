#pragma once

#include "draft_provider.h"
#include <algorithm>
#include <cmath>
#include <optional>
#include <span>

namespace fusionrt {

// Per request. Width includes the pending target token, not just proposals.
class AdaptiveDraft {
public:
    AdaptiveDraft(std::optional<bool> requested, bool partial_offload, int capacity)
        : enabled_(requested.value_or(partial_offload) && partial_offload && capacity == 7) {}

    static constexpr bool bucket(int width) {
        return width >= 2 && width <= 8 && width % 2 == 0;
    }

    bool enabled() const { return enabled_; }
    void fallback() { enabled_ = false; }
    float mean_accepted() const { return accepted_; }

    void observe(int accepted) {
        // EMA span 8, in draft tokens, not the accept/propose ratio.
        accepted_ += (2.f / 9.f) * (static_cast<float>(accepted) - accepted_);
    }

    int proposals(std::span<const DraftToken> path, float l1_hit, bool sampling = false) {
        const int count = choose(path, l1_hit);
        // A sampled path conditions later rows on earlier random draws. Using
        // its confidence to truncate that same path would bias rejection sampling.
        if (!sampling || !enabled_ || !(l1_hit < 1.f)) return count;
        const int previous = next_sample_count_;
        next_sample_count_ = count;
        return std::min(previous, static_cast<int>(path.size()));
    }

private:
    int choose(std::span<const DraftToken> path, float l1_hit) const {
        const int available = static_cast<int>(path.size());
        if (!enabled_ || available < 2 || available > 7 || !(l1_hit < 1.f)) return available;

        // Trade expected committed rows against additional cold expert work.
        // A round always pays for the draft and the anchor; beyond the anchor
        // charge one row per cold fraction, discounted for longer recent runs.
        const float cold = 1.f - std::clamp(l1_hit, 0.f, 1.f);
        const float marginal = cold / (1.f + accepted_);
        float prefix = 1.f, useful = 1.f, best = 0.f;
        int count = 1;
        for (int k = 1; k <= available; ++k) {
            const float p = path[k - 1].confidence;
            if (!(p >= 0.f && p <= 1.f)) return available;
            prefix *= p;
            useful += prefix;
            if (!bucket(k + 1)) continue;
            const float gain = useful / (1.f + marginal * k);
            if (gain >= best) {
                count = k;
                best = gain;
            }
        }
        return count;
    }

    bool enabled_;
    int next_sample_count_ = 7;
    float accepted_ = 3.f;
};

}  // namespace fusionrt
