#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>

namespace fusionrt::detail {

// Each of the two upload windows has three independent plane pointers.
// Offsets and scratch reservations are counted in physical expert slots.
struct MoeWindowLayout {
    struct Slice {
        size_t bank;
        size_t first;
    };
    std::array<std::array<Slice, 3>, 2> windows{};
    size_t retained = 0;
};

inline std::optional<MoeWindowLayout> plan_moe_windows(
    size_t slots, size_t previous_cutoff, size_t scratch, size_t aux,
    const std::array<size_t, 3>& stride, const std::array<size_t, 3>& plane_bytes,
    size_t alignment) noexcept {
    const size_t unit = stride[0];
    if (!unit || !alignment || unit % alignment || stride[1] != unit || stride[2] != unit ||
        !plane_bytes[0] || plane_bytes[0] % unit || plane_bytes[1] != plane_bytes[0] ||
        plane_bytes[2] != plane_bytes[0] || scratch > slots || aux > slots)
        return std::nullopt;
    const size_t chunk = plane_bytes[0] / unit;
    std::array<size_t, 3> remaining{slots - scratch, slots - aux, slots};
    MoeWindowLayout result;
    // Equal slices: take the largest remaining contiguous tail each time.
    // Work backwards from scratch so a slice cannot overlap its reservation.
    for (auto& window : result.windows) {
        for (auto& slice : window) {
            const auto it = std::max_element(remaining.begin(), remaining.end());
            if (*it < chunk) return std::nullopt;
            *it -= chunk;
            slice = {static_cast<size_t>(it - remaining.begin()), *it};
        }
    }
    result.retained = *std::min_element(remaining.begin(), remaining.end());
    // Moving the cutoff forward can only shrink the cold complement.
    if (result.retained <= previous_cutoff) return std::nullopt;
    return result;
}

}  // namespace fusionrt::detail
