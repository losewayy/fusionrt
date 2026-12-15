#pragma once

#include "../src/core/moe_window_layout.h"

#include <stdexcept>

namespace fusionrt::test {

inline void check_moe_window_layout() {
    constexpr size_t unit = 589824;
    using Triple = std::array<size_t, 3>;
    constexpr Triple stride{unit, unit, unit};
    const auto check = [&](size_t slots, size_t a, size_t b, size_t chunk) {
        const size_t old = std::max(a, b) + 2 * chunk;
        const Triple bytes{chunk * unit, chunk * unit, chunk * unit};
        const auto plan = detail::plan_moe_windows(slots, slots - old, a, b, stride, bytes, 256);
        size_t optimum = old;
        for (size_t i = 0; i <= 6; ++i)
            for (size_t j = 0; j <= 6 - i; ++j)
                optimum = std::min(optimum, std::max({a + i * chunk, b + j * chunk, (6 - i - j) * chunk}));
        if (optimum == old) {
            if (plan) throw std::runtime_error("Unnecessary MoE window remap");
            return;
        }
        if (!plan || plan->retained != slots - optimum)
            throw std::runtime_error("Incorrect retained MoE slot count");
        Triple end{slots - a, slots - b, slots};
        for (const auto& window : plan->windows) {
            for (const auto& slice : window) {
                if (slice.first < plan->retained || slice.first + chunk != end.at(slice.bank))
                    throw std::runtime_error("MoE window overlaps weights or scratch");
                end.at(slice.bank) = slice.first;
            }
        }
    };
    check(2240, 915, 979, 237);
    check(3164, 915, 979, 215);
    for (size_t a = 0; a < 16; ++a)
        for (size_t b = 0; b < 16; ++b)
            for (size_t n = 1; n <= 8; ++n) check(32, a, b, n);
    constexpr Triple bytes{unit, unit, unit};
    if (detail::plan_moe_windows(10, 1, 5, 5, {unit, 0, unit}, bytes, 256) ||
        detail::plan_moe_windows(10, 1, 5, 5, stride, {unit, unit, unit + 1}, 256) ||
        detail::plan_moe_windows(10, 1, 5, 5, stride, bytes, 0) ||
        detail::plan_moe_windows(10, 1, 11, 5, stride, bytes, 256) ||
        detail::plan_moe_windows(10, 1, 5, 5, stride, {unit + 1, unit + 1, unit + 1}, 256) ||
        detail::plan_moe_windows(2, 0, 1, 1, stride, bytes, 256))
        throw std::runtime_error("Invalid MoE window plan accepted");
}

}  // namespace fusionrt::test
