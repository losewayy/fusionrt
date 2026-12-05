#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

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
    void observe_acceptance(int depth, double probability) { acceptance_[depth - 1].add(probability); }
    void observe_verify(int width, double ms) { verify_[width - 1].add(ms); }
    void observe_draft(double ms) { draft_.add(ms); }
    void observe_draft_state(double ms) { draft_state_.add(ms); }
    void observe_catchup(int rows, double ms) { if (rows > 0) catchup_.add(ms / rows); }
    void observe_rewind(int kept_rows, double ms) {
        if (kept_rows >= 0 && kept_rows <= max_depth) {
            rewind_[kept_rows].add(ms);
            typical_rewind_.add(ms);
        }
    }

    int best_depth(int cap, int catchup_rows = 0) const {
        cap = std::clamp(cap, 0, max_depth);
        int best = 0;
        double best_rate = 0;
        double survival = 1;
        double accepted = 0;
        double expected_rewind = 0;
        for (int k = 0; k <= cap; ++k) {
            if (k > 0) {
                const double next_survival = survival * acceptance_[k - 1].mean;
                const auto& rewind = rewind_[k];
                expected_rewind += (survival - next_survival) * (rewind.measured ? rewind.mean : typical_rewind_.mean);
                survival = next_survival;
                accepted += survival;
            }
            if (!verify_[k].measured || (k > 0 && !draft_.measured)) continue;
            const double draft_ms = k > 0 ? k * draft_.mean + catchup_rows * catchup_.mean +
                (k > 1 ? draft_state_.mean : 0.0) : 0.0;
            const double ms = draft_ms + verify_[k].mean + expected_rewind;
            if (ms <= 0) continue;
            const double rate = (1 + accepted) / ms;
            if (rate > best_rate) {
                best = k;
                best_rate = rate;
            }
        }
        return best;
    }

    int choose_depth(int cap, int catchup_rows = 0) {
        cap = std::clamp(cap, 0, max_depth);
        const auto round = rounds_++;
        if (cap == 0 || round == 0) return 0;
        if (round == 1) return 1;
        // If round 1 skipped recording (e.g. initial CUDA graph capture), measure k=1 immediately on round 2.
        if (round == 2 && !verify_[1].measured && cap >= 1) return 1;
        const int best = best_depth(cap, catchup_rows);
        const unsigned exploration_interval =
            (round >= 8 && best == 0 && (!acceptance_[0].measured || acceptance_[0].mean >= 0.40)) ? 4u : 8u;
        if (round % exploration_interval != 0) return best;
        // Visit unmeasured widths even when a local optimum borders a slow width.
        // A confidence cutoff can prevent a width from being measured on a probe.
        for (int offset = 0; offset <= cap; ++offset) {
            const int k = (next_probe_ + offset) % (cap + 1);
            if (!verify_[k].measured) {
                next_probe_ = k + 1;
                return k;
            }
        }
        return std::clamp(best + ((round / exploration_interval) % 2 ? 1 : -1), 0, cap);
    }

private:
    struct Average {
        double mean = 0;
        bool measured = false;
        void add(double value) {
            if (!std::isfinite(value) || value < 0) return;
            // Damp isolated cold-miss latency spikes so early L1 cache misses do not starve speculation.
            const double alpha = (measured && value > 2.2 * mean) ? 0.04 : 0.22;
            mean = measured ? std::lerp(mean, value, alpha) : value;
            measured = true;
        }
    };
    std::array<Average, max_depth> acceptance_{};
    std::array<Average, max_depth + 1> verify_{};
    Average draft_;
    Average draft_state_;
    Average catchup_;
    std::array<Average, max_depth + 1> rewind_{};
    Average typical_rewind_;
    uint64_t rounds_ = 0;
    int next_probe_ = 2;
};

}  // namespace fusionrt
