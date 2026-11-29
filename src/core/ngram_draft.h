#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <vector>

namespace fusionrt {

inline void lookup_draft(const std::vector<int32_t>& history, int limit, std::vector<int32_t>& input,
                         const std::atomic_bool* cancel) {
    const auto cancelled = [&] { return cancel && cancel->load(std::memory_order_relaxed); };
    if (cancelled()) return;
    const int count = static_cast<int>(history.size());
    for (int n = std::min(3, count); n >= 2; --n) {
        for (int end = count - 1; end >= n; --end) {
            if ((end & 255) == 0 && cancelled()) return;
            if (std::equal(history.end() - n, history.end(), history.begin() + end - n)) {
                input.insert(input.end(), history.begin() + end, history.begin() + end + std::min(limit, count - end));
                return;
            }
        }
    }
}

}  // namespace fusionrt
