#include "../src/models/fit_offload.h"
#include "fusionrt/cost_model.h"

#include <array>
#include <iostream>
#include <numeric>
#include <utility>

using fusionrt::DType;
using namespace fusionrt::fit_offload;

namespace {
constexpr size_t MiB = 1024 * 1024;
constexpr auto unlimited = std::numeric_limits<size_t>::max();

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void fully_resident_and_boundaries() {
    constexpr std::array<size_t, 4> layers{30, 40, 20, 50};
    Budget b{200, unlimited, 20, 10, 30, true};
    auto p = plan(b, layers);
    require(p.fits && p.resident_layers == 4 && p.resident_weights == 160 && p.window_bytes == 0 &&
            p.device_bytes == 200, "Exact budget should keep every layer on the GPU");
    --b.device_bytes;
    p = plan(b, layers);
    require(p.fits && p.resident_layers == 2 && p.window_bytes == 50 && p.device_bytes == 180,
            "Streaming only one layer cannot save space; charge its full window");
    b.device_bytes = 110;
    p = plan(b, layers);
    require(p.fits && p.resident_layers == 0 && p.window_bytes == 50 && p.minimum_device_bytes == 110,
            "Zero resident trunk layers still require one reusable window");
    --b.device_bytes;
    p = plan(b, layers);
    require(!p.fits && p.minimum_device_bytes == 110, "One byte below the minimum must reject");
    const auto message = failure_message(b, p);
    require(message.find("110 device bytes") != std::string::npos &&
            message.find("109 available") != std::string::npos && message.find("reduce context") != std::string::npos,
            "Low-VRAM error should report both byte counts and remediation");
}

void mixed_27b_like_window() {
    // Synthetic 64-layer hybrid layout with a measured WDDM-like effective budget.
    // The per-layer costs are deliberately heterogeneous, not copied from a model.
    std::array<size_t, 64> layers{};
    for (size_t i = 0; i < layers.size(); ++i) layers[i] = (126 + (i % 4 == 3 ? 22 : 0) + i % 3) * MiB;
    const auto total = std::accumulate(layers.begin(), layers.end(), size_t{0});
    constexpr size_t effective_wddm = 9'773'776'896ULL;
    require(fusionrt::wddm_model_available(12 * (1ULL << 30), 1'500'512'256, 0) == effective_wddm,
            "WDDM headroom must use effective bytes, not advertised VRAM");
    constexpr size_t ssm = 130 * MiB;
    Budget b{effective_wddm - kRuntimeHeadroom - ssm, unlimited, 10'171'149'824ULL - total - ssm, ssm,
             kv_commitment(16 * kv_page_bytes(DType::K8V4, 128, 4, 256, false), 0, 250), true};
    const auto p = plan(b, layers);
    require(p.fits && p.resident_layers > 0 && p.resident_layers < layers.size(), "27B-like model needs a mixed plan");
    require(p.window_bytes == *std::max_element(layers.begin() + p.resident_layers, layers.end()),
            "Window must be sized to the biggest streamed layer");
    require(p.device_bytes == p.resident_weights + p.window_bytes + b.session_bytes + b.kv_bytes &&
            p.device_bytes <= b.device_bytes, "Mixed plan must charge state and the full active KV commitment");
    auto candidate = layers.begin() + p.resident_layers;
    const auto next_window = candidate + 1 == layers.end() ? 0 : *std::max_element(candidate + 1, layers.end());
    require(p.device_bytes - p.window_bytes + *candidate + next_window > b.device_bytes,
            "Plan must select the largest feasible resident prefix");
    b.kv_bytes = kv_commitment(16 * kv_page_bytes(DType::F16, 128, 4, 256, false), 0, 250);
    require(plan(b, layers).resident_layers < p.resident_layers, "Larger KV should leave space for fewer resident layers");
    b.kv_bytes = kv_commitment(17 * kv_page_bytes(DType::Q8_0, 128, 4, 256, false), 0, 1);
    b.shared_weights += 430 * MiB; // hypothetical pinned NextN block and head
    const auto mtp = plan(b, layers);
    require(mtp.fits && mtp.window_bytes > 0, "Integrated NextN is charged outside the streamed trunk");
}

void kv_types_and_rounding() {
    constexpr int tokens = 128, heads = 4, dim = 256;
    for (const auto [type, bytes_per_32] : std::array<std::pair<DType, int>, 7>{{
             {DType::F32, 256}, {DType::F16, 128}, {DType::BF16, 128}, {DType::F8_E4M3, 64},
             {DType::Q8_0, 68}, {DType::K8V4, 52}, {DType::K4V4, 36}}}) {
        require(kv_page_bytes(type, tokens, heads, dim, false) == tokens * heads * dim / 32 * bytes_per_32,
                "KV page must include both keys and values in the selected dtype");
    }
    constexpr int latent_dim = 576;
    require(kv_page_bytes(DType::Q8_0, tokens, 1, latent_dim, true) == tokens * latent_dim / 32 * 34,
            "MLA pays for one latent, not two projected K/V matrices");
    const auto page = kv_page_bytes(DType::K8V4, tokens, heads, dim, false);
    require(kv_commitment(page, 0, 250) == 250 * page && kv_commitment(page, 2 * page - 1, 250) == page &&
            kv_commitment(page, page - 1, 250) == 0 && kv_commitment(0, 0, 250) == 0,
            "KV commitment must round explicit caps down to whole pages");
}

void preallocated_arena() {
    constexpr std::array<size_t, 3> layers{30, 25, 20};
    Budget b{35, 70, 20, 5, 5, false};
    auto p = plan(b, layers);
    require(p.fits && p.resident_layers == 1 && p.device_bytes == 35 && p.window_bytes == 25,
            "Existing arena is not charged twice but its remaining capacity must limit placement");
    b.arena_bytes = 19;
    p = plan(b, layers);
    require(!p.fits && failure_message(b, p).find("limit 19") != std::string::npos,
            "A fixed arena too small for shared weights must reject even if a window fits");
    b = {10, 95, 20, 5, 5, false};
    require(plan(b, layers).resident_layers == 3, "Full external arena can fit without a new window");
}
}  // namespace

int main() {
    try {
        fully_resident_and_boundaries();
        mixed_27b_like_window();
        kv_types_and_rounding();
        preallocated_arena();
        std::cout << "Fit planner: 4 CPU test groups passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Fit planner test failed: " << e.what() << '\n';
        return 1;
    }
}
