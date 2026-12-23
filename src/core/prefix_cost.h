#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <tuple>

namespace fusionrt {

inline bool prefix_restore_worthwhile(double restore_ms, double recompute_ms) {
    return restore_ms >= 0 && std::isfinite(recompute_ms) && restore_ms < recompute_ms;
}

// Compare only validated donors. Until a cold prefill and the required
// transfer rates are known, use the number of reusable tokens directly.
// Complete cached logits avoid replaying the final row with different math.
inline auto prefix_reuse_rank(int tokens, bool cached_logits, bool append,
                              double restore_ms, double prefill_ms_per_token) {
    const double charge = prefill_ms_per_token > 0 && std::isfinite(restore_ms)
        ? restore_ms / prefill_ms_per_token : 0;
    return std::tuple(cached_logits, tokens - charge, append, tokens);
}

inline double prefix_copy_ms(std::size_t bytes, std::size_t copies, double gbps, double latency_us) {
    if (bytes == 0) return 0;
    if (gbps <= 0) return std::numeric_limits<double>::infinity();
    return static_cast<double>(bytes) / (gbps * 1e6) + copies * latency_us / 1000;
}

}  // namespace fusionrt
