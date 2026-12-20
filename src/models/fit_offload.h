#pragma once

#include "fusionrt/types.h"

#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace fusionrt::fit_offload {

// cudaMemGetInfo already excludes the allocated scratch arena. This is extra
// headroom for lazy CUDA/library allocations and one speculative state snapshot.
inline constexpr size_t kRuntimeHeadroom = 128 * 1024 * 1024;

inline size_t kv_page_bytes(DType dtype, int page_tokens, int heads, int dim, bool latent) {
    const auto elements = int64_t{page_tokens} * heads * dim;
    return latent ? row_nbytes(dtype, elements) : kv_row_nbytes(dtype, elements);
}

inline size_t kv_commitment(size_t page_bytes, size_t explicit_bytes, size_t desired_pages) {
    return page_bytes ? (explicit_bytes ? explicit_bytes / page_bytes : desired_pages) * page_bytes : 0;
}

// One sequence is already funded. The pool grows in whole pages and uses
// signed page indices, even when the device budget is larger.
inline size_t extra_slot_kv_bytes(size_t page_bytes, size_t committed, int slots, size_t spare) {
    if (!page_bytes || slots <= 1) return 0;
    const size_t pages = committed / page_bytes;
    const size_t limit = std::numeric_limits<int>::max();
    if (!pages || pages >= limit) return 0;
    return std::min({spare / page_bytes, pages * static_cast<size_t>(slots - 1), limit - pages}) * page_bytes;
}

struct Budget {
    size_t device_bytes;
    size_t arena_bytes;  // Remaining capacity of a preallocated arena, or unlimited.
    size_t shared_weights;  // Includes any explicitly pinned expert bytes.
    size_t session_bytes;
    size_t kv_bytes;
    bool charge_resident_weights;  // False if the resident arena was already allocated.
};

struct Plan {
    bool fits = false;
    size_t resident_layers = 0;
    size_t resident_weights = 0;
    std::array<size_t, 2> slots{};
    size_t window_bytes = 0;  // Total device bytes across both slots.
    size_t device_bytes = 0;
    size_t minimum_device_bytes = 0;
};

inline size_t add(size_t a, size_t b) {
    if (b > std::numeric_limits<size_t>::max() - a) throw std::overflow_error("--fit byte count overflow");
    return a + b;
}

struct WddmMemory { size_t budget, usage; };

inline size_t residency_headroom(size_t cuda_free, std::optional<WddmMemory> wddm, size_t reclaimable) {
    size_t free = add(cuda_free, reclaimable);
    if (wddm) {
        const auto usage = wddm->usage - std::min(wddm->usage, reclaimable);
        free = std::min(free, wddm->budget - std::min(wddm->budget, usage));
    }
    return free;
}

inline size_t slot_for(size_t layer, size_t resident_prefix, bool double_buffered) {
    return double_buffered ? (layer - resident_prefix) % 2 : 0;
}

// Prefer full residency. Otherwise reserve at most two precisely-sized transfer
// windows; if even the smallest double-buffered placement won't fit, use one.
// KV and recurrent state stay on-device even for layers with streamed weights.
inline Plan plan(const Budget& budget, std::span<const size_t> layers, bool overlap = true) {
    std::vector<std::array<size_t, 2>> windows(layers.size() + 1);
    for (size_t i = layers.size(); i > 0; --i)
        windows[i - 1] = {std::max(windows[i][1], layers[i - 1]), windows[i][0]};
    const auto state = add(budget.session_bytes, budget.kv_bytes);
    size_t resident = budget.shared_weights;
    const auto base = add(state, budget.charge_resident_weights ? resident : 0);
    Plan single, pipelined;
    size_t minimum = add(base, std::max(windows.front()[0], windows.front()[1]));
    if (budget.shared_weights <= budget.arena_bytes) minimum = std::numeric_limits<size_t>::max();
    for (size_t n = 0; n <= layers.size() && resident <= budget.arena_bytes; ++n) {
        const auto fixed = add(state, budget.charge_resident_weights ? resident : 0);
        const auto slots = windows[n];
        const auto window = std::max(slots[0], slots[1]);
        const auto device = add(fixed, window);
        minimum = std::min(minimum, device);
        if (device <= budget.device_bytes) single = {true, n, resident, {window, 0}, window, device};
        if (overlap && slots[0] && slots[1] && slots[0] <= budget.device_bytes &&
            slots[1] <= budget.device_bytes - slots[0]) {
            const auto both = slots[0] + slots[1];
            if (fixed <= budget.device_bytes - both) pipelined = {true, n, resident, slots, both, fixed + both};
        }
        if (n < layers.size()) resident = add(resident, layers[n]);
    }
    auto best = single.fits && (layers.size() - single.resident_layers <= 1 || !pipelined.fits) ? single : pipelined;
    best.minimum_device_bytes = minimum;
    return best;
}

inline std::string failure_message(const Budget& budget, const Plan& plan) {
    return "--fit cannot load model: at least " + std::to_string(plan.minimum_device_bytes) +
        " device bytes needed even with weight streaming, but only " +
        std::to_string(budget.device_bytes) + " available after reserve; shared weights and pinned experts require " +
        std::to_string(budget.shared_weights) + " arena bytes (" +
        (budget.arena_bytes == std::numeric_limits<size_t>::max() ? std::string("resizable") :
         "limit " + std::to_string(budget.arena_bytes)) + "). Use a smaller model or reduce context/KV footprint.";
}

}  // namespace fusionrt::fit_offload
