#pragma once

#include "draft_provider.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <span>

namespace fusionrt {

// Per request. Width includes the pending target token, not just proposals.
class AdaptiveDraft {
public:
    AdaptiveDraft(std::optional<bool> requested, bool partial_offload, int capacity)
        : enabled_(requested.value_or(partial_offload) && partial_offload && capacity >= 2 && capacity <= 7),
          next_sample_count_(std::clamp(capacity, 1, 7)) {}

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

    // Calibrate confidence -> empirical per-position acceptance rate across
    // 8 confidence buckets. In stochastic mode with block verification, raw
    // top-1 confidence underestimates actual acceptance; online Beta-prior
    // EWMA converges smoothly to true per-bucket acceptance while keeping
    // raw confidence as the cold-start prior.
    void observe_round(std::span<const float> confidences, int accepted) {
        observe(accepted);
        const int n = static_cast<int>(confidences.size());
        const int checked = std::min(n, std::max(0, accepted) + 1);
        constexpr float kDecay = 0.98f;
        for (int i = 0; i < checked; ++i) {
            const float c = confidences[static_cast<size_t>(i)];
            if (!(c >= 0.f && c <= 1.f)) continue;
            const int b = conf_bucket(c);
            const float hit = (i < accepted) ? 1.f : 0.f;
            bucket_hits_[b] = bucket_hits_[b] * kDecay + hit;
            bucket_trials_[b] = bucket_trials_[b] * kDecay + 1.f;
        }
    }

    float calibrated_prob(float conf) const {
        const float clamped = std::clamp(conf, 0.f, 1.f);
        const int b = conf_bucket(clamped);
        const float trials = bucket_trials_[b];
        if (trials <= 0.f) return clamped;
        constexpr float kPriorWeight = 4.f;
        return std::clamp((kPriorWeight * clamped + bucket_hits_[b]) / (kPriorWeight + trials), 0.f, 1.f);
    }

    // Time from proposing through the target result, including any overlap.
    // Ignore first use of each shape (capture), then use the median of up to
    // three recent observations so an isolated stall does not price a shape.
    void observe_window(int width, double ms) {
        if (!enabled_ || !bucket(width) || !std::isfinite(ms) || ms <= 0) return;
        auto& cost = costs_[width / 2];
        if (!cost.warm) {
            cost.warm = true;
            return;
        }
        cost.samples[2] = cost.samples[1];
        cost.samples[1] = cost.samples[0];
        cost.samples[0] = ms;
    }

    int proposals(std::span<const DraftToken> path, float l1_hit, bool sampling = false) {
        int selected = choose(path, l1_hit);
        if (enabled_ && l1_hit < 1.f && selected >= 3 && bucket(selected + 1)) {
            // A high hit rate makes extra CPU transfers cheap, but does not
            // eliminate the work on GPU. Compare measured costs after the first replay.
            const double full = costs_[(selected + 1) / 2].median();
            if (full > 0) {
                double prefix = 1, useful = 1, best = 0;
                int timed = selected;
                for (int i = 1; i <= selected; ++i) {
                    const float raw = path[i - 1].confidence;
                    if (!(raw >= 0.f && raw <= 1.f)) {
                        timed = selected;
                        break;
                    }
                    prefix *= calibrated_prob(raw);
                    useful += prefix;
                    if (!bucket(i + 1)) continue;
                    const double ms = i == 1 ? pair_ms() : costs_[(i + 1) / 2].median();
                    if (ms > 0 && useful / ms >= best) {
                        best = useful / ms;
                        timed = i;
                    }
                }
                selected = timed;
            }
        }
        // A sampled path conditions later rows on earlier random draws. Using
        // its confidence to truncate that same path would bias rejection sampling,
        // so apply both heuristic and measured-cost decisions with a 1-round lag.
        if (!sampling || !enabled_ || !(l1_hit < 1.f)) return selected;
        const int previous = next_sample_count_;
        next_sample_count_ = selected;
        return std::min(previous, static_cast<int>(path.size()));
    }

private:
    static int conf_bucket(float conf) {
        return std::clamp(static_cast<int>(conf * 8.f), 0, 7);
    }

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
            const float raw = path[k - 1].confidence;
            if (!(raw >= 0.f && raw <= 1.f)) return available;
            prefix *= calibrated_prob(raw);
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

    struct WindowCost {
        bool warm = false;
        std::array<double, 3> samples{};
        double median() const {
            const auto [a, b, c] = samples;
            if (!b) return a;
            if (!c) return (a + b) * 0.5;
            return std::clamp(a, std::min(b, c), std::max(b, c));
        }
    };
    std::array<WindowCost, 5> costs_{};
    // A two-row graph normally runs just at the tail and may never see
    // a second use. Bootstrap it from the nearest measured slope, bounding
    // the initial estimate by proportional work. Once replayed, only actual
    // two-row times count. Do not issue any extra window just to probe.
    double pair_ms() const {
        if (const auto ms = costs_[1].median(); ms > 0) return ms;
        const double four = costs_[2].median();
        if (four <= 0) return 0;
        for (int shape = 3; shape <= 4; ++shape) {
            const double high = costs_[shape].median();
            // Ignore startup stalls that imply a negative fixed cost.
            if (high > four && high < four * shape / 2)
                return four - (high - four) / (shape - 2);
        }
        return 0;
    }

    bool enabled_;
    int next_sample_count_ = 7;
    float accepted_ = 3.f;
    std::array<float, 8> bucket_hits_{};
    std::array<float, 8> bucket_trials_{};
};

}  // namespace fusionrt
