#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "sam_draft.h"

namespace fusionrt {

inline bool prefix_restore_worthwhile(double restore_ms, double recompute_ms) {
    return restore_ms >= 0 && std::isfinite(recompute_ms) && restore_ms < recompute_ms;
}

inline double prefix_copy_ms(std::size_t bytes, std::size_t copies, double gbps, double latency_us) {
    if (bytes == 0) return 0;
    if (gbps <= 0) return std::numeric_limits<double>::infinity();
    return static_cast<double>(bytes) / (gbps * 1e6) + copies * latency_us / 1000;
}

class MtpDepthController {
public:
    static constexpr int max_depth = 7;

    // Acceptance at depth d is conditional on reaching that proposal.
    void observe_acceptance(int depth, double probability) {
        if (depth >= 1 && depth <= max_depth) acceptance_[depth - 1].observe(probability);
    }
    void observe_verify(int width, double ms) {
        if (width < 1 || width > max_depth + 1 || !std::isfinite(ms) || ms <= 0) return;
        auto& cost = verify_[width - 1];
        // A width switch can include graph preparation. Replace its provisional
        // estimate with the first consecutive replay, then track steady state.
        if (previous_width_ == width && !replayed_[width - 1]) {
            cost = {ms, true};
            replayed_[width - 1] = true;
        } else if (!replayed_[width - 1] || previous_width_ == width) {
            cost.add(ms, true);
        }
        previous_width_ = width;
    }
    void observe_draft(double ms) { draft_.add(ms, true); }
    void observe_draft_state(double ms) { draft_state_.add(ms, true); }
    void observe_catchup(int rows, double ms) { if (rows > 0) catchup_.add(ms / rows, true); }
    void observe_rewind(int kept_rows, double ms) {
        if (kept_rows >= 0 && kept_rows <= max_depth) {
            rewind_[kept_rows].add(ms, true);
            typical_rewind_.add(ms, true);
        }
    }

    int best_depth(int cap, int catchup_rows = 0) const {
        return select(cap, catchup_rows, false);
    }

private:
    int select(int cap, int catchup_rows, bool explore) const {
        cap = std::clamp(cap, 0, max_depth);
        int best = 0;
        double best_rate = 0;
        double survival = 1;
        double conditional = 0;
        double accepted = 0;
        double expected_rewind = 0;
        double target_ms = 0;
        for (int k = 0; k <= cap; ++k) {
            if (k > 0) {
                const auto& p = acceptance_[k - 1];
                if (p.measured) conditional = p.mean;
                else if (explore && !verify_[k].measured) conditional = std::min(p.mean, conditional);
                const double next_survival = survival * conditional;
                const auto& rewind = rewind_[k];
                expected_rewind += (survival - next_survival) * (rewind.measured ? rewind.mean : typical_rewind_.mean);
                survival = next_survival;
                accepted += survival;
            }
            if (k && !draft_.measured) break;
            // A shared weight read can cover several proposals. Predict the
            // best untried width at flat verification cost, charging every
            // draft step and discounting the yield by prefix survival.
            if (verify_[k].measured) target_ms = verify_[k].mean;
            else if (!explore || attempted_[k] || target_ms <= 0) continue;
            const double draft_ms = k > 0 ? k * draft_.mean + catchup_rows * catchup_.mean +
                (k > 1 ? draft_state_.mean : 0.0) : 0.0;
            const double ms = draft_ms + target_ms + expected_rewind;
            if (ms <= 0) continue;
            const double rate = (1 + accepted) / ms;
            if (rate > best_rate) {
                best = k;
                best_rate = rate;
            }
        }
        return best;
    }

public:
    // Only numeric device costs survive a request. Acceptance depends on the
    // new prompt; use the measured shallower conditional rate until checked.
    void begin_request(bool predict_widths = false) {
        predict_widths_ = predict_widths;
        if (!predict_widths_) replayed_.fill(false);
        acceptance_ = {};
        previous_width_ = 0;
        incumbent_ = -1;
        pending_ = -1;
        attempted_.fill(false);
    }

    int choose_depth(int cap, int catchup_rows = 0) {
        cap = std::clamp(cap, 0, max_depth);
        if (!cap) return 0;
        ++rounds_;
        // A first call may capture a graph. Retry once, but never spin on
        // unreachable widths when the draft confidence cutoff fires.
        const int retry = pending_;
        pending_ = -1;
        if (retry >= 0 && retry <= cap && !verify_[retry].measured) return retry;
        auto probe = [&](int k) {
            attempted_[k] = true;
            pending_ = k;
            return k;
        };
        if (!verify_[0].measured && !attempted_[0]) return probe(0);
        if (!acceptance_[0].measured && !attempted_[1]) return probe(1);

        const int best = select(cap, catchup_rows, predict_widths_);
        if (!predict_widths_) {
            // Sampled verification also pays for distribution construction
            // and rejection sampling. Retain incremental calibration there.
            if (best > 0 && previous_width_ == best + 1 && !replayed_[best]) return best;
            if (best < cap && !verify_[best + 1].measured && !attempted_[best + 1])
                return probe(best + 1);
        } else {
            if (!verify_[best].measured) return probe(best);
            // A one-step change in the posterior should not cause a round
            // trip through another CUDA graph. Confirm a switch on the next
            // decision; never extend a proposal past the outstanding budget.
            const int current = previous_width_ - 1;
            if (current > 0 && current <= cap && best > 0 && best != current &&
                retry < 0 && incumbent_ == current) {
                incumbent_ = best;
                return current;
            }
            incumbent_ = best;
        }
        // Sparse independent probes can discover a second optimum beyond
        // a latency cliff. Back off as the timing table fills.
        if (rounds_ >= refresh_at_) {
            refresh_at_ = rounds_ + refresh_interval_;
            refresh_interval_ = std::min(refresh_interval_ * 2, max_depth * max_depth);
            for (int offset = 0; offset <= cap; ++offset) {
                const int k = (next_probe_ + offset) % (cap + 1);
                if (k == best || (attempted_[k] && !verify_[k].measured)) continue;
                next_probe_ = (k + 1) % (cap + 1);
                return probe(k);
            }
        }
        return best;
    }

private:
    struct Average {
        double mean = 0;
        bool measured = false;
        void add(double value, bool fast_warm_drop = false) {
            if (!std::isfinite(value) || value < 0) return;
            // Fast-recover when warm steady-state latency drops far below an earlier cold sample,
            // while damping isolated cold-miss spikes so they do not starve speculation.
            if (fast_warm_drop && measured && value < 0.65 * mean) {
                mean = value < 0.50 * mean ? value : std::lerp(mean, value, 0.70);
                return;
            }
            const double alpha = (measured && value > 2.2 * mean) ? 0.04 : 0.22;
            mean = measured ? std::lerp(mean, value, alpha) : value;
            measured = true;
        }
    };
    struct ConditionalRate {
        double mean = 0.5;
        bool measured = false;
        double samples = 1;
        double observations = 0;
        void observe(double value) {
            if (!(value >= 0 && value <= 1)) return;
            if (!measured && value > 0 && value < 1) samples = 0;
            measured = true;
            // Discount old evidence as the content changes during a long answer.
            samples = std::min(samples + 1, 1.0 + std::sqrt(1.0 + observations++));
            mean += (value - mean) / samples;
        }
    };
    std::array<ConditionalRate, max_depth> acceptance_{};
    std::array<Average, max_depth + 1> verify_{};
    Average draft_;
    Average draft_state_;
    Average catchup_;
    std::array<Average, max_depth + 1> rewind_{};
    Average typical_rewind_;
    uint64_t rounds_ = 0;
    int next_probe_ = 2;
    bool predict_widths_ = false;
    int incumbent_ = -1;
    int previous_width_ = 0;
    std::array<bool, max_depth + 1> replayed_{};
    int pending_ = -1;
    std::array<bool, max_depth + 1> attempted_{};
    uint64_t refresh_at_ = max_depth + 1;
    int refresh_interval_ = max_depth + 1;
};

class SamDraftGate {
public:
    static constexpr int max_draft = 7;
    static constexpr int min_match_dynamic = 4;
    static constexpr int min_match_corpus = 6;

    struct Decision {
        int width = 0;  // Number of proposals, not including the anchor.
        double rate = 0;
        bool probe = false;
    };

    void advance(int steps = 1) {
        if (steps <= 0) return;
        generated_ += static_cast<uint64_t>(steps);
        for (auto& source : sources_) {
            source.cooldown = std::max(0, source.cooldown - steps);
            for (auto& bucket : source.buckets) {
                if (bucket.probes && generated_ >= bucket.refill_at) bucket.probes = 0;
            }
        }
    }
    void observe_ar(double ms) { ar_.add(ms); }
    void observe_lookup(double ms) {
        if (!std::isfinite(ms) || ms < 0) return;
        lookup_.add(ms);
        net_savings_ms_ -= ms;
    }

    Decision choose(SamDraftMatch match, uint64_t suffix, int limit) const {
        if (match.match_len < (match.from_corpus ? min_match_corpus : min_match_dynamic) || ar_.mean <= 0) return {};
        const auto& source = sources_[match.from_corpus];
        if (source.cooldown && (match.match_len < 8 || suffix == source.failed_suffix)) return {};
        if (std::any_of(source.failed_probes.begin(), source.failed_probes.end(), [&](const auto& failed) {
                return failed.suffix == suffix && generated_ < failed.expires;
            })) return {};
        const auto& bucket = source.buckets[bucket_index(match)];
        const auto cap = std::min({match.draft_len, limit, max_draft});
        // Recover request-level lookup/verify losses over a bounded horizon. A
        // poor cold measurement can tighten admission, but not stop exploration.
        const double debt_per_step = std::max(0.0, -net_savings_ms_) / probe_refill_tokens;
        Decision best;
        double survival = 1, accepted = 0;
        for (int k = 1; k <= cap; ++k) {
            survival *= bucket.acceptance[k - 1].mean;
            accepted += survival;
            if (verify_[k - 1].mean <= 0 || !bucket.acceptance[0].measured) continue;
            const double rate = (1 + accepted) / (verify_[k - 1].mean + lookup_.mean + debt_per_step);
            if (rate > minimum_rate() && rate > best.rate) best = {k, rate, false};
        }
        const size_t probe_budget = match.match_len <= 5 ? 1 : bucket.probe_suffixes.size();
        if (cap <= 0 || bucket.probes >= probe_budget ||
            std::find(bucket.probe_suffixes.begin(), bucket.probe_suffixes.begin() + bucket.probes, suffix) !=
                bucket.probe_suffixes.begin() + bucket.probes) return best;

        int probe = match.match_len < 8 ? std::min(3, cap) : cap;
        if (bucket.probes != 0 && probe == bucket.last_probe_width) {
            // Sample a different width directly; there is no sequential ramp.
            // Sample the 4-row graph regime after a wider eager probe.
            if (match.match_len >= 8 && probe > 3) probe = 3;
            else if (match.match_len < 8 && cap > probe && best.width) probe = cap;
            else if (probe > 1) probe = (probe + 1) / 2;
            else return best;
        }
        if (probe != best.width && (!best.width || !verify_[probe - 1].measured))
            return {probe, best.rate, true};
        return best;
    }

    void observe_verify(SamDraftMatch match, uint64_t suffix, Decision decision,
                        int accepted, int checked, double ms) {
        if (decision.width <= 0 || decision.width > max_draft || !(ms > 0) || !std::isfinite(ms)) return;
        auto& source = sources_[match.from_corpus];
        auto& bucket = source.buckets[bucket_index(match)];
        auto& verify = verify_[decision.width - 1];
        // A warm retry should not keep paying the first probe's capture/miss spike.
        if (decision.probe && ms < verify.mean / 2) verify = {};
        verify.add(ms);
        net_savings_ms_ += (1 + accepted) * ar_.mean - ms;
        for (int i = 0; i < std::min(checked, decision.width); ++i)
            bucket.acceptance[i].add(i < accepted ? 1.0 : 0.0);
        if (decision.probe && bucket.probes < bucket.probe_suffixes.size()) {
            if (!bucket.probes) bucket.refill_at = generated_ + probe_refill_tokens;
            bucket.probe_suffixes[bucket.probes++] = suffix;
            bucket.last_probe_width = decision.width;
        }
        if (!accepted || (1 + accepted) / (ms + lookup_.mean) <= minimum_rate()) {
            if (decision.probe) {
                auto entry = std::min_element(source.failed_probes.begin(), source.failed_probes.end(),
                    [](const auto& a, const auto& b) { return a.expires < b.expires; });
                *entry = {suffix, generated_ + failed_probe_ttl};
            }
            source.failed_suffix = suffix;
            source.cooldown = source.next_cooldown;
            source.next_cooldown = std::min(128, source.next_cooldown * 2);
        } else {
            source.cooldown = 0;
            source.next_cooldown = 32;
        }
    }

private:
    struct Average {
        double mean = 0;
        bool measured = false;

        void add(double sample) {
            if (!std::isfinite(sample) || sample < 0) return;
            mean = measured ? std::lerp(mean, sample, 0.22) : sample;
            measured = true;
        }
    };
    struct Bucket {
        std::array<Average, max_draft> acceptance;
        std::array<uint64_t, 2> probe_suffixes{};
        size_t probes = 0;
        int last_probe_width = 0;
        uint64_t refill_at = 0;
    };
    struct FailedProbe { uint64_t suffix = 0, expires = 0; };
    struct Source {
        std::array<Bucket, 3> buckets{};
        std::array<FailedProbe, 5> failed_probes{};
        uint64_t failed_suffix = 0;
        int cooldown = 0;
        int next_cooldown = 32;
    };

    static size_t bucket_index(SamDraftMatch match) {
        return match.match_len >= 8 ? 2 : match.match_len >= 6 ? 1 : 0;
    }
    double minimum_rate() const { return 1.03 / ar_.mean; }

    static constexpr uint64_t failed_probe_ttl = 128;
    static constexpr uint64_t probe_refill_tokens = 128;
    uint64_t generated_ = 0;
    double net_savings_ms_ = 0;
    Average ar_, lookup_;
    std::array<Average, max_draft> verify_{};
    std::array<Source, 2> sources_{};
};

}  // namespace fusionrt
