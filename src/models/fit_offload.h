#pragma once

#include "fusionrt/types.h"

#include <algorithm>
#include <limits>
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
    size_t window_bytes = 0;
    size_t device_bytes = 0;
    size_t minimum_device_bytes = 0;
};

inline size_t add(size_t a, size_t b) {
    if (b > std::numeric_limits<size_t>::max() - a) throw std::overflow_error("--fit byte count overflow");
    return a + b;
}

// Evaluate every resident prefix, using just one transfer window for its suffix.
// This maximizes the number of resident layers in the contiguous placement policy.
// KV and recurrent state stay on-device even for layers with streamed weights.
inline Plan plan(const Budget& budget, std::span<const size_t> layers) {
    std::vector<size_t> window(layers.size() + 1);
    for (size_t i = layers.size(); i > 0; --i) window[i - 1] = std::max(window[i], layers[i - 1]);
    const auto state = add(budget.session_bytes, budget.kv_bytes);
    size_t resident = budget.shared_weights;
    const auto base = add(state, budget.charge_resident_weights ? resident : 0);
    Plan best;
    // With an external arena, more resident weights can reduce the device charge.
    best.minimum_device_bytes = std::numeric_limits<size_t>::max();
    for (size_t n = 0; n <= layers.size() && resident <= budget.arena_bytes; ++n) {
        const auto device = add(add(state, budget.charge_resident_weights ? resident : 0), window[n]);
        best.minimum_device_bytes = std::min(best.minimum_device_bytes, device);
        if (device <= budget.device_bytes) {
            best.fits = true;
            best.resident_layers = n;
            best.resident_weights = resident;
            best.window_bytes = window[n];
            best.device_bytes = device;
        }
        if (n < layers.size()) resident = add(resident, layers[n]);
    }
    if (budget.shared_weights > budget.arena_bytes) best.minimum_device_bytes = add(base, window.front());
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
