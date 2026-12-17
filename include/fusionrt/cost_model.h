#pragma once

#include "fusionrt/device_profile.h"
#include "fusionrt/types.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <queue>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace fusionrt {

constexpr size_t wddm_residency_reserve(size_t budget) {
    // Leave room for residency changes and allocations outside the model arenas.
    return budget / 8;
}

constexpr size_t wddm_model_available(size_t budget, size_t usage, size_t reclaimable) {
    const auto resident_limit = budget - wddm_residency_reserve(budget);
    usage -= std::min(usage, reclaimable);
    return resident_limit - std::min(resident_limit, usage);
}

// --- Adaptive host KV / checkpoint cache budget ---

namespace cost_detail {

inline size_t host_memory_bytes(bool available) {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) return 0;
    return available ? static_cast<size_t>(status.ullAvailPhys) : static_cast<size_t>(status.ullTotalPhys);
#elif defined(__linux__)
    std::ifstream meminfo("/proc/meminfo");
    const std::string key = available ? "MemAvailable:" : "MemTotal:";
    std::string line;
    while (std::getline(meminfo, line)) {
        if (line.compare(0, key.size(), key) != 0) continue;
        return static_cast<size_t>(std::strtoull(line.c_str() + key.size(), nullptr, 10)) * 1024;
    }
    return 0;
#else
    (void)available;
    return 0;
#endif
}

}  // namespace cost_detail

inline size_t query_host_available_memory_bytes() { return cost_detail::host_memory_bytes(true); }
inline size_t query_host_total_memory_bytes() { return cost_detail::host_memory_bytes(false); }

struct HostCacheBudget {
    size_t kv_bytes = 0;
    size_t checkpoint_bytes = 0;
    size_t pinned_bytes = 0;  // Pinned ceiling; the remainder falls back to pageable memory.
};

// Reserve CPU-resident weights plus a system safety cushion of max(4 GiB, 15%
// total RAM), then spend half of the remainder (capped at 12 GiB) on host cache,
// split 75/25 between spilled KV and recurrent-state checkpoints. Pinned
// allocations never exceed 25% of available memory. An explicit --host-kv-mb
// bypasses this selection entirely. Unknown platforms report zero and disable
// the adaptive cache.
inline HostCacheBudget select_host_cache_budget(size_t host_avail, size_t host_total, size_t cpu_weight_bytes) {
    constexpr size_t gib = size_t{1} << 30;
    const size_t cushion = std::max(4 * gib, host_total / 100 * 15);
    const size_t after_weights = host_avail - std::min(host_avail, cpu_weight_bytes);
    const size_t spare = after_weights - std::min(after_weights, cushion);
    const size_t cache = std::min(spare / 2, 12 * gib);
    HostCacheBudget budget;
    budget.kv_bytes = cache / 4 * 3;
    budget.checkpoint_bytes = cache - budget.kv_bytes;
    budget.pinned_bytes = std::min(cache, host_avail / 4);
    return budget;
}

struct CostHardware {
    int sm_count = 0;
    double hbm_bw_gbps = 0;
    double int8_tc_tflops = 0;
    double fp16_tc_tflops = 0;
    size_t l2_bytes = 0;
    double cpu_q4_gemv_gbps = 0;
    double pcie_h2d_gbps = 0;
    double pcie_latency_us = 0;
    double l2_bw_gbps = 0;
    double sm_clock_ghz = 0;
    int shared_bytes_per_sm = 100 * 1024;
    int shared_bytes_per_block = 96 * 1024;
    std::vector<MmqMeasurement> mmq_measurements{};
};

struct CudaGemvTuning {
    int warps, rows_per_warp, mmq_crossover_m;
};

inline CudaGemvTuning select_cuda_gemv(const DeviceProfile& profile) {
    const int warps = profile.preferred_gemv_warps;
    const int rows = profile.preferred_gemv_rows_per_warp;
    return {warps == 4 || warps == 8 ? warps : 0, rows == 1 || rows == 2 ? rows : 0,
            std::max(1, profile.mmq_crossover_m)};
}

struct VulkanGemvTuning {
    int rows;
    bool int_dot;
};

inline VulkanGemvTuning select_vulkan_gemv(const DeviceProfile& profile,
                                           std::span<const int> supported_rows, bool supports_int_dot) {
    const int rows = profile.preferred_vk_gemv_rows;
    return {rows > 0 && std::find(supported_rows.begin(), supported_rows.end(), rows) != supported_rows.end() ? rows : 0,
            supports_int_dot && profile.vk_supports_int_dot};
}

class RuntimeElasticityController {
public:
    using Clock = std::chrono::steady_clock;

    struct Memory {
        size_t free = 0, budget = 0;
    };
    struct Decision {
        DType kv_dtype;
        bool pause_admission;
    };

    std::chrono::milliseconds cooldown_ms{5000};
    double low_watermark_ratio = 0.12;
    double recover_watermark_ratio = 0.25;
    std::optional<Clock::time_point> last_adjust_time;
    uint64_t adjust_count = 0;

    size_t reserve(size_t budget) const {
        if (low_watermark_ratio >= 1.0) return budget;
        if (!(low_watermark_ratio > 0.0)) return wddm_residency_reserve(budget);
        return std::max(wddm_residency_reserve(budget), static_cast<size_t>(budget * low_watermark_ratio));
    }

    bool begin_sample(Clock::time_point now) {
        if (!cooled_down(now) || (last_sample_time_ && now - *last_sample_time_ < cooldown_ms)) return false;
        last_sample_time_ = now;
        return true;
    }

    std::optional<Decision> evaluate(Memory memory, Clock::time_point now, DType current, DType initial,
                                     bool supports_k8v4, bool can_change_kv, bool dynamic_cache,
                                     bool in_decode, bool full_session_reset,
                                     bool supports_k4v4 = false) const {
        if (in_decode || !memory.budget || !cooled_down(now)) return {};
        Decision decision{current, admission_paused_};
        if (memory.free < reserve(memory.budget)) {
            decision.pause_admission = dynamic_cache;
            if (can_change_kv && current == DType::F16) decision.kv_dtype = DType::Q8_0;
            else if (can_change_kv && current == DType::Q8_0 && supports_k8v4) decision.kv_dtype = DType::K8V4;
            else if (can_change_kv && current == DType::K8V4 && supports_k4v4) decision.kv_dtype = DType::K4V4;
        } else if (memory.free > memory.budget * recover_watermark_ratio) {
            decision.pause_admission = false;
            if (can_change_kv && full_session_reset) decision.kv_dtype = initial;
        }
        if (decision.kv_dtype == current && decision.pause_admission == admission_paused_) return {};
        return decision;
    }

    void commit(Decision decision, Clock::time_point now) {
        admission_paused_ = decision.pause_admission;
        last_adjust_time = now;
        ++adjust_count;
    }

    bool admission_paused() const { return admission_paused_; }

private:
    bool cooled_down(Clock::time_point now) const {
        return !last_adjust_time || now - *last_adjust_time >= cooldown_ms;
    }

    std::optional<Clock::time_point> last_sample_time_;
    bool admission_paused_ = false;
};

struct MoeLayerCost {
    int experts = 0, top_k = 0, hidden = 0;
    std::array<size_t, 3> expert_tensor_bytes{};
    bool mapped_slots = false;

    size_t gpu_bytes(int resident) const {
        size_t bytes = 0;
        for (const auto unit : expert_tensor_bytes) bytes += (unit * resident + 255) & ~size_t{255};
        if (mapped_slots && resident > 0) bytes += (experts * sizeof(int32_t) + 255) & ~size_t{255};
        return bytes;
    }
};

struct MoePlacement {
    std::vector<int> gpu_experts;
    std::array<double, 4> candidate_us{};
    int choice = 0;
    std::vector<std::vector<int32_t>> ranked_experts;
};

struct MoeLayerHeat {
    std::vector<int32_t> ranked_experts;
    std::vector<double> cumulative_hits;

    explicit MoeLayerHeat(std::span<const double> frequencies) {
        ranked_experts.resize(frequencies.size());
        std::iota(ranked_experts.begin(), ranked_experts.end(), 0);
        std::stable_sort(ranked_experts.begin(), ranked_experts.end(),
            [&](int lhs, int rhs) { return frequencies[lhs] > frequencies[rhs]; });
        cumulative_hits.resize(frequencies.size() + 1);
        const double total = std::accumulate(frequencies.begin(), frequencies.end(), 0.0);
        for (size_t i = 0; i < frequencies.size(); ++i)
            cumulative_hits[i + 1] = cumulative_hits[i] + (total > 0 ?
                frequencies[ranked_experts[i]] / total : 1.0 / frequencies.size());
        if (!frequencies.empty()) cumulative_hits.back() = 1.0;
    }
};

namespace cost_detail {

inline auto moe_legacy_counts(std::span<const MoeLayerCost> layers, size_t available) {
    std::array<std::vector<int>, 3> counts;
    for (auto& candidate : counts) candidate.resize(layers.size());
    int common = 0, maximum = 0;
    for (const auto& layer : layers) maximum = std::max(maximum, layer.experts);
    auto uniform_bytes = [&](int resident) {
        size_t bytes = 0;
        for (const auto& layer : layers) bytes += layer.gpu_bytes(std::min(layer.experts, resident));
        return bytes;
    };
    for (int hi = maximum; common < hi;) {
        const int n = common + (hi - common + 1) / 2;
        if (uniform_bytes(n) <= available) common = n;
        else hi = n - 1;
    }
    size_t remainder = available - uniform_bytes(common);
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto& layer = layers[i];
        auto& n = counts[0][i];
        n = std::min(common, layer.experts);
        if (n < layer.experts) {
            const auto extra = layer.gpu_bytes(n + 1) - layer.gpu_bytes(n);
            if (extra <= remainder) {
                ++n;
                remainder -= extra;
            }
        }
    }

    remainder = available;
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto& layer = layers[i];
        const auto full = layer.gpu_bytes(layer.experts);
        if (full <= remainder) {
            counts[1][i] = counts[2][i] = layer.experts;
            remainder -= full;
        } else {
            while (counts[2][i] < layer.experts && layer.gpu_bytes(counts[2][i] + 1) <= remainder)
                ++counts[2][i];
            break;
        }
    }

    return counts;
}

inline double moe_layer_us(const MoeLayerCost& l, int gpu, double bytes, double hit, double all_hot,
                           const CostHardware& hw, double dispatch_us) {
    if (!l.experts) return 0.0;
    const double hot = l.top_k * hit;
    const double cpu_bw = std::max(1.0, hw.cpu_q4_gemv_gbps) * 1000;
    const double gpu_bw = std::max(1.0, hw.hbm_bw_gbps) * 1000;
    const double pci_bw = std::max(1.0, hw.pcie_h2d_gbps) * 1000;
    const double serial = gpu < l.experts ? hw.pcie_latency_us +
        (l.hidden * sizeof(float) + l.top_k * (sizeof(float) + sizeof(int32_t))) / pci_bw : 0.0;
    const double cpu = (l.top_k - hot) * bytes / cpu_bw + (1.0 - all_hot) * dispatch_us;
    return serial + std::max(cpu, hot * bytes / gpu_bw) +
        (1.0 - all_hot) * (hw.pcie_latency_us + l.hidden * sizeof(float) / pci_bw);
}

}  // namespace cost_detail

inline MoePlacement select_moe_placement(std::span<const MoeLayerCost> layers, size_t available,
                                        const CostHardware& hw, double cpu_dispatch_us) {
    for (const auto& layer : layers)
        if (layer.experts < 0 || layer.top_k < 0 || layer.top_k > layer.experts)
            throw std::invalid_argument("Invalid MoE placement geometry");
    auto counts = cost_detail::moe_legacy_counts(layers, available);
    MoePlacement result;
    for (size_t candidate = 0; candidate < counts.size(); ++candidate) {
        auto& us = result.candidate_us[candidate];
        for (size_t i = 0; i < layers.size(); ++i) {
            const auto& l = layers[i];
            if (l.experts == 0) continue;
            const int gpu = counts[candidate][i];
            const double bytes = static_cast<double>(l.gpu_bytes(l.experts)) / l.experts;
            double all_hot = 1.0;
            for (int k = 0; k < l.top_k; ++k)
                all_hot *= static_cast<double>(std::max(0, gpu - k)) / (l.experts - k);
            us += cost_detail::moe_layer_us(l, gpu, bytes, static_cast<double>(gpu) / l.experts, all_hot,
                                          hw, cpu_dispatch_us);
        }
        if (us < result.candidate_us[result.choice]) result.choice = static_cast<int>(candidate);
    }
    result.gpu_experts = std::move(counts[result.choice]);
    return result;
}

inline MoePlacement select_moe_placement(std::span<const MoeLayerCost> layers, size_t available,
    const CostHardware& hw, double dispatch_us, std::span<const MoeLayerHeat> heat, bool balanced = false) {
    if (heat.empty()) return select_moe_placement(layers, available, hw, dispatch_us);
    if (heat.size() != layers.size()) throw std::invalid_argument("MoE heat profile layer count mismatch");
    for (size_t i = 0; i < layers.size(); ++i)
        if (heat[i].ranked_experts.size() != static_cast<size_t>(layers[i].experts))
            throw std::invalid_argument("MoE heat profile expert count mismatch");
    auto legacy = cost_detail::moe_legacy_counts(layers, available);
    auto layer_us = [&](size_t i, int n) {
        const double hit = heat[i].cumulative_hits[n];
        // The histogram gives the marginal hit probability, not the joint top-k distribution.
        const double all_hot = n >= layers[i].top_k ? std::pow(hit, layers[i].top_k) : 0.0;
        const auto& l = layers[i];
        const double bytes = std::accumulate(l.expert_tensor_bytes.begin(), l.expert_tensor_bytes.end(), 0.0);
        return cost_detail::moe_layer_us(l, n, bytes, hit, all_hot, hw, dispatch_us);
    };
    auto score = [&](const std::vector<int>& counts) {
        double total = 0.0;
        for (size_t i = 0; i < layers.size(); ++i) total += layer_us(i, counts[i]);
        return total;
    };
    MoePlacement result;
    for (size_t j = 0; j < legacy.size(); ++j) {
        result.candidate_us[j] = score(legacy[j]);
        if (!balanced && result.candidate_us[j] < result.candidate_us[result.choice])
            result.choice = static_cast<int>(j);
    }

    // Score each next slot by expected cold-expert time saved per allocated byte.
    // Without a trace, reserve the same baseline count in every layer that can afford it.
    auto counts = balanced ? legacy[0] : std::vector<int>(layers.size());
    using Gain = std::pair<double, size_t>;
    std::priority_queue<Gain> next;
    auto push = [&](size_t i) {
        const int n = counts[i];
        const auto& l = layers[i];
        if (n == l.experts) return;
        const size_t bytes = l.gpu_bytes(n + 1) - l.gpu_bytes(n);
        const double hit_gain = heat[i].cumulative_hits[n + 1] - heat[i].cumulative_hits[n];
        const double compute_saved = l.top_k * hit_gain *
            std::accumulate(l.expert_tensor_bytes.begin(), l.expert_tensor_bytes.end(), 0.0);
        next.emplace(compute_saved / std::max<size_t>(1, bytes), i);
    };
    size_t remaining = available;
    for (size_t i = 0; i < layers.size(); ++i) {
        remaining -= layers[i].gpu_bytes(counts[i]);
        push(i);
    }
    while (!next.empty()) {
        const size_t i = next.top().second;
        next.pop();
        auto& n = counts[i];
        const size_t bytes = layers[i].gpu_bytes(n + 1) - layers[i].gpu_bytes(n);
        if (bytes > remaining) continue;
        remaining -= bytes;
        ++n;
        push(i);
    }
    result.candidate_us[3] = score(counts);
    if (result.candidate_us[3] <= result.candidate_us[result.choice]) {
        result.choice = 3;
        result.gpu_experts = std::move(counts);
    } else {
        result.gpu_experts = std::move(legacy[result.choice]);
    }
    for (const auto& layer : heat) result.ranked_experts.push_back(layer.ranked_experts);
    return result;
}

inline bool moe_cache_move_pays(const CostHardware& hw, size_t expert_bytes, size_t mapping_bytes,
                               int copies, double expected_future_hits) {
    if (!expert_bytes || !(hw.pcie_h2d_gbps > 0) || !(hw.cpu_q4_gemv_gbps > 0)) return false;
    const double move_us = (static_cast<double>(expert_bytes) + mapping_bytes) / (hw.pcie_h2d_gbps * 1000) +
        copies * hw.pcie_latency_us;
    const double miss_us = static_cast<double>(expert_bytes) / (hw.cpu_q4_gemv_gbps * 1000);
    return move_us < expected_future_hits * miss_us;
}

struct MoeKvPlacement {
    DType dtype;
    MoePlacement experts;
};

inline MoeKvPlacement select_moe_kv_precision(std::span<const MoeLayerCost> layers, size_t available,
    size_t arena_limit, size_t f16_bytes, size_t q8_bytes, const CostHardware& hw, double dispatch_us,
    std::span<const MoeLayerHeat> heat, bool balanced) {
    auto placement = [&](size_t kv) {
        return select_moe_placement(layers, std::min(available - kv, arena_limit), hw, dispatch_us, heat, balanced);
    };
    if (f16_bytes > available) {
        if (q8_bytes <= available) return {DType::Q8_0, placement(q8_bytes)};
        return {DType::F16, {}};
    }
    auto half = placement(f16_bytes);
    const auto resident = [](const MoePlacement& p) {
        return std::accumulate(p.gpu_experts.begin(), p.gpu_experts.end(), 0);
    };
    const int total = std::accumulate(layers.begin(), layers.end(), 0,
        [](int n, const MoeLayerCost& l) { return n + l.experts; });
    if (resident(half) < total && q8_bytes < f16_bytes) {
        auto quant = placement(q8_bytes);
        if (resident(quant) > resident(half) && quant.candidate_us[quant.choice] < half.candidate_us[half.choice])
            return {DType::Q8_0, std::move(quant)};
    }
    return {DType::F16, std::move(half)};
}

inline MoeKvPlacement select_moe_kv_precision(std::span<const MoeLayerCost> layers, size_t available,
    size_t arena_limit, size_t f16_bytes, size_t q8_bytes, const CostHardware& hw, double dispatch_us) {
    return select_moe_kv_precision(layers, available, arena_limit, f16_bytes, q8_bytes, hw, dispatch_us, {}, false);
}

inline bool use_wide_codec_mmq(DType dtype, int m, int n, const CostHardware& hw) {
    // Wide PTQ tiles reuse the same ternary expansion across more queries.
    // Keep the small tile if a wide grid cannot fill one wave.
    return dtype == DType::PTQ1_0 && hw.sm_count > 0 && m >= 128 && n >= 128 &&
           int64_t{m / 128} * (n / 128) >= hw.sm_count;
}

#define FUSIONRT_MMQ_TILES(X) \
    X(M16N32, 0, "m16n32k256-w1x1-s2", 16, 32, 1, 1, 8, 2) \
    X(M32N32, 1, "m32n32k256-w2x1-s2", 32, 32, 2, 1, 8, 2) \
    X(M32N64, 2, "m32n64k128-w2x2-s2", 32, 64, 2, 2, 4, 2) \
    X(M64N32, 3, "m64n32k128-w4x1-s2", 64, 32, 4, 1, 4, 2) \
    X(M64N64, 4, "m64n64k128-w2x2-s2", 64, 64, 2, 2, 4, 2) \
    X(M64N64K256, 5, "m64n64k256-w2x2-s2", 64, 64, 2, 2, 8, 2) \
    X(M64N64W1, 6, "m64n64k128-w4x1-s2", 64, 64, 4, 1, 4, 2) \
    X(M64N128, 7, "m64n128k128-w4x2-s2", 64, 128, 4, 2, 4, 2) \
    X(M128N64, 8, "m128n64k128-w2x2-s2", 128, 64, 2, 2, 4, 2) \
    X(M128N96, 9, "m128n96k128-w4x2-s2", 128, 96, 4, 2, 4, 2) \
    X(M128N128, 10, "m128n128k128-w4x2-s2", 128, 128, 4, 2, 4, 2) \
    X(M128N96Reuse, 11, "m128n96k128-w4x3-s2", 128, 96, 4, 3, 4, 2) \
    X(M128N128Reuse, 12, "m128n128k128-w4x4-s2", 128, 128, 4, 4, 4, 2) \
    X(M64N128Single, 13, "m64n128k128-w4x2-s1", 64, 128, 4, 2, 4, 1) \
    X(M128N64Single, 14, "m128n64k128-w4x2-s1", 128, 64, 4, 2, 4, 1) \
    X(M128N96Single, 15, "m128n96k128-w4x2-s1", 128, 96, 4, 2, 4, 1) \
    X(M128N128Single, 16, "m128n128k128-w8x2-s1", 128, 128, 8, 2, 4, 1) \
    X(M128N128SingleW2, 17, "m128n128k128-w4x2-s1", 128, 128, 4, 2, 4, 1) \
    X(M128N128Expanded, 18, "m128n128k128-w4x4-s1-expanded", 128, 128, 4, 4, 4, 1)

enum class MmqTileConfig : uint8_t {
#define FUSIONRT_MMQ_ENUM(name, ordinal, key, m, n, wm, wn, k, stages) name = ordinal,
    FUSIONRT_MMQ_TILES(FUSIONRT_MMQ_ENUM)
#undef FUSIONRT_MMQ_ENUM
    Invalid = 255
};

namespace cost_detail {

struct MmqTile {
    const char* id;
    int m, n;
    int warp_m, warp_n;  // 16x8 MMA fragments per warp
    int k_groups;       // 32-element quant groups per pipeline stage
    int stages = 2;

    constexpr int warps() const { return (m / (16 * warp_m)) * (n / (8 * warp_n)); }
};

inline constexpr auto mmq_tiles = [] {
    std::array<MmqTile, 0
#define FUSIONRT_MMQ_COUNT(...) + 1
        FUSIONRT_MMQ_TILES(FUSIONRT_MMQ_COUNT)
#undef FUSIONRT_MMQ_COUNT
    > tiles{};
#define FUSIONRT_MMQ_GEOMETRY(name, ordinal, key, m, n, wm, wn, k, stages) \
    tiles[ordinal] = {key, m, n, wm, wn, k, stages};
    FUSIONRT_MMQ_TILES(FUSIONRT_MMQ_GEOMETRY)
#undef FUSIONRT_MMQ_GEOMETRY
    return tiles;
}();
#undef FUSIONRT_MMQ_TILES

// dtype, block type, wrapper stem, weight alignment, wide candidate menu.
#define FUSIONRT_TUNED_MMQ_FORMATS(X) \
    X(Q4_A, BlockQ4_A, q4_a, 16, false) \
    X(Q4_KA, BlockQ4_KA, q4_ka, 16, true) \
    X(Q4_K, BlockQ4_K, q4_k, 16, false) \
    X(Q5_K, BlockQ5_K, q5_k, 16, true) \
    X(Q5_KA, BlockQ5_KA, q5_ka, 16, true) \
    X(Q6_A, BlockQ6_A, q6_a, 16, true) \
    X(Q6_K, BlockQ6_K, q6_k, 2, true) \
    X(Q8_A, BlockQ8_A, q8_a, 16, true)

inline constexpr DType tuned_mmq_formats[] = {
#define FUSIONRT_MMQ_DTYPE(dtype, block, stem, alignment, wide) DType::dtype,
    FUSIONRT_TUNED_MMQ_FORMATS(FUSIONRT_MMQ_DTYPE)
#undef FUSIONRT_MMQ_DTYPE
};

inline constexpr size_t mmq_weight_alignment(DType type) {
    switch (type) {
#define FUSIONRT_MMQ_ALIGN(dtype, block, stem, alignment, wide) case DType::dtype: return alignment;
        FUSIONRT_TUNED_MMQ_FORMATS(FUSIONRT_MMQ_ALIGN)
#undef FUSIONRT_MMQ_ALIGN
        default: return 0;
    }
}

inline std::optional<unsigned> mmq_candidate_id(std::string_view stable_id) {
    for (unsigned i = 0; i < std::size(mmq_tiles); ++i)
        if (stable_id == mmq_tiles[i].id) return i;
    return std::nullopt;
}

inline constexpr bool mmq_tile_supports_rows(const MmqTile& tile, int m, bool wide) {
    return (wide || (tile.m != 128 && tile.n != 128)) && (tile.stages == 2 || m >= 256);
}

struct MmqResidency {
    int registers_per_sm = 0;
    int warps_per_sm = 0;
    int blocks_per_sm = 0;
    int reserved_shared_per_block = 0;
    std::array<int, std::size(mmq_tiles)> registers_per_thread{};
    std::optional<std::array<int, std::size(mmq_tiles)>> active_ctas{};

    int ctas_per_sm(unsigned id, int shared_per_sm, int shared_per_block) const {
        if (active_ctas) return (*active_ctas)[id];
        // Retain the analytical estimate for callers without CUDA occupancy.
        const int regs = (registers_per_thread[id] + 7) / 8 * 8;
        if (regs == 0) return 0;
        const int warps = mmq_tiles[id].warps();
        return std::min({blocks_per_sm, warps_per_sm / warps, registers_per_sm / (regs * warps * 32),
                         shared_per_sm / (shared_per_block + reserved_shared_per_block)});
    }
};

inline std::optional<DType> codec_mmq_dtype(size_t bytes_per_256, unsigned compiled_tiles) {
    if (bytes_per_256 == sizeof(BlockQ4_K)) {
        const auto has = [&](MmqTileConfig tile) {
            return (compiled_tiles & (1u << static_cast<unsigned>(tile))) != 0;
        };
        // The three 144-byte encodings are distinguished by their compiled menus.
        if (has(MmqTileConfig::M64N64W1)) return DType::Q4_K;
        if (has(MmqTileConfig::M64N128)) return DType::Q4_A;
        if (has(MmqTileConfig::M128N96)) return DType::Q4_KA;
    }
    if (bytes_per_256 == sizeof(BlockQ5_K)) return DType::Q5_K;
    if (bytes_per_256 == sizeof(BlockQ6_K)) return DType::Q6_K;
    if (bytes_per_256 == sizeof(BlockQ6_A)) return DType::Q6_A;
    if (bytes_per_256 == sizeof(BlockQ8_A)) return DType::Q8_A;
    return std::nullopt;
}

constexpr int64_t ceil_div(int64_t n, int64_t d) {
    return n / d + (n % d != 0);
}

inline double l2_bandwidth(const CostHardware& hw, double hbm) {
    const double estimated = 32 * std::max(1, hw.sm_count) * hw.sm_clock_ghz;
    return std::max(hbm, hw.l2_bw_gbps > 0 ? hw.l2_bw_gbps : estimated);
}

struct MmqIssueCost {
    double dense_mma_periods;
    int ready_warps;
    int extra_registers;
};

inline std::optional<MmqIssueCost> mmq_issue_cost(std::optional<DType> dtype) {
    // Estimate issue time in multiples of a dense INT8 MMA period. Affine
    // weights add integer-to-float conversion, scale and min correction; Q5
    // also expands a high bit plane. Split-scale Q6 issues two dependent
    // K16 dot/scale chains and needs more eligible warps to hide their latency.
    if (dtype == DType::Q4_KA) return MmqIssueCost{4.0, 12, 0};
    if (dtype == DType::Q5_K || dtype == DType::Q5_KA) return MmqIssueCost{4.25, 12, 0};
    if (dtype == DType::Q6_A || dtype == DType::Q6_K) return MmqIssueCost{5.0, 20, 12};
    if (dtype == DType::Q8_A) return MmqIssueCost{3.5, 12, 0};
    return std::nullopt;
}

inline int64_t mmq_ctas_per_sm(const CostHardware& hw, const MmqIssueCost& issue, const MmqTile& tile,
                               int warps, int shared) {
    constexpr int warp_size = 32;
    constexpr int registers_per_sm = 64 * 1024;
    constexpr int register_granularity = 8;
    // Allow for staged operands and addressing, plus four FP32 accumulators
    // per warp fragment. This is a residency estimate for the codec launcher.
    const int registers_per_thread = 48 + 4 * tile.warp_m * tile.warp_n + issue.extra_registers;
    const auto registers = register_granularity * ceil_div(registers_per_thread, register_granularity);
    return std::max<int64_t>(1, std::min<int64_t>(
        hw.shared_bytes_per_sm / shared, registers_per_sm / (registers * warps * warp_size)));
}

}  // namespace cost_detail

inline MmqTileConfig select_mmq_tile(const CostHardware& hw, int M, int N, int K,
                                     size_t bytes_per_256, bool supports_128_tile, bool supports_async,
                                     unsigned compiled_tiles, const int* shared_bytes,
                                     std::optional<DType> weight_dtype, const cost_detail::MmqResidency* residency) {
    using namespace cost_detail;
    if (M <= 0 || N <= 0 || K <= 0) return MmqTileConfig::Invalid;

    // The legacy overload also accepts shared-memory arrays for the original menu.
    constexpr unsigned legacy_count = static_cast<unsigned>(MmqTileConfig::M128N128) + 1;
    const unsigned count = residency ? std::size(mmq_tiles) : legacy_count;
    const auto viable = [&](unsigned i, int shared) {
        const auto& tile = mmq_tiles[i];
        return (compiled_tiles & (1u << i)) && mmq_tile_supports_rows(tile, M, supports_128_tile) &&
               shared > 0 && shared <= hw.shared_bytes_per_block;
    };
    const auto shared_for = [&](unsigned i) {
        const auto& tile = mmq_tiles[i];
        return shared_bytes ? shared_bytes[i] : tile.stages * tile.k_groups * (tile.m + tile.n) * 40;
    };
    const int sm_count = std::max(1, hw.sm_count);
    const double hbm = std::max(1.0, hw.hbm_bw_gbps);
    const double l2 = l2_bandwidth(hw, hbm);
    const double int8_tc = std::max(0.001, hw.int8_tc_tflops);
    const double x_row = K / 32.0 * sizeof(BlockQ8_1);
    const double w_row = K / 256.0 * static_cast<double>(bytes_per_256);
    const double x_bytes = M * x_row;
    const double w_bytes = N * w_row;
    const double output_bytes = static_cast<double>(M) * N * sizeof(float);
    const double cache_bytes = static_cast<double>(hw.l2_bytes);
    const auto dtype = weight_dtype ? weight_dtype :
        shared_bytes ? codec_mmq_dtype(bytes_per_256, compiled_tiles) : std::nullopt;
    const auto issue = hw.sm_count > 0 && hw.int8_tc_tflops > 0 ? mmq_issue_cost(dtype) : std::nullopt;

    std::array<double, std::size(mmq_tiles)> measured{};
    if (!hw.mmq_measurements.empty() && shared_bytes && K % 256 == 0) {
        const bool l2_resident = x_bytes + w_bytes + output_bytes <= cache_bytes;
        for (const auto& sample : hw.mmq_measurements) {
            const unsigned id = sample.candidate_id;
            if (dtype == sample.dtype && sample.m == M && sample.n == N && sample.k == K &&
                sample.l2_resident == l2_resident && id < count && sample.shared_bytes == shared_bytes[id] &&
                std::isfinite(sample.median_us) && sample.median_us > 0) {
                // Multiple observations of the same candidate must be reduced offline.
                measured[id] = measured[id] == 0.0 ? sample.median_us : -1.0;
            }
        }
    }

    auto best = MmqTileConfig::Invalid;
    auto measured_best = best;
    double best_us = std::numeric_limits<double>::infinity();
    double measured_best_us = best_us, measured_best_estimate = best_us;
    bool complete_measurements = true;
    for (unsigned i = 0; i < count; ++i) {
        const auto& tile = mmq_tiles[i];
        const int shared = shared_for(i);
        if (!viable(i, shared)) continue;
        const auto id = static_cast<MmqTileConfig>(i);
        const double observed = measured[i];
        const bool expanded = id == MmqTileConfig::M128N128Expanded;
        // Version 1 races lack the expanded tile. Require a measurement for it.
        if (expanded && observed == 0.0) continue;
        const int warps = tile.warps();
        const auto resident_ctas = residency ? residency->ctas_per_sm(i, hw.shared_bytes_per_sm, shared) : 0;
        if (residency && resident_ctas == 0) continue;
        const int64_t m_tiles = ceil_div(M, tile.m);
        const int64_t n_tiles = ceil_div(N, tile.n);
        const int64_t tiles = m_tiles * n_tiles;

        // All CTAs stage their operands. A is repeated across columns and
        // packed weights are repeated across rows.
        const double x_staged = x_bytes * static_cast<double>(n_tiles);
        const double w_staged = w_bytes * static_cast<double>(m_tiles);
        const double l2_us = (x_staged + w_staged + output_bytes) / (l2 * 1e3);
        const double padded_ops = 2.0 * tile.m * tile.n * K * static_cast<double>(tiles);
        const double fragment_load_periods = 0.5 / tile.warp_m + 0.5 / tile.warp_n;
        const int64_t k_stages = ceil_div(K, 32 * tile.k_groups);
        const int64_t barriers = tile.stages == 1 ? 2 * k_stages - 1 : k_stages;
        const double cta_sync_us = hw.sm_clock_ghz > 0
            ? static_cast<double>(barriers * warps) / (hw.sm_clock_ghz * 1e3) : 0.0;
        double time_us;
        if (issue) {
            const auto ctas = residency ? resident_ctas : mmq_ctas_per_sm(hw, *issue, tile, warps, shared);
            const auto slots = sm_count * ctas;
            const auto waves = ceil_div(tiles, slots);
            const double active_slots = static_cast<double>(std::min(tiles, slots));
            const double active_warps = active_slots * warps / sm_count;
            // With raw Q6 weights spilling out of L2, staging dominates sooner.
            // Wider tiles cut the repeated reads without needing as many ready warps.
            const int ready_warps = dtype == DType::Q6_K && cache_bytes > 0 && w_bytes > cache_bytes
                ? 12 : issue->ready_warps;
            const double issue_eff = std::min(1.0, active_warps / ready_warps);
            const double periods = issue->dense_mma_periods + fragment_load_periods;
            double math_us = padded_ops * periods / (int8_tc * 1e6 * issue_eff);
            if (residency) {
                const auto tail = ceil_div(tiles - (waves - 1) * slots, sm_count);
                const auto padded_slots = ((waves - 1) * ctas + tail) * sm_count - tiles;
                // With multiple resident CTAs, their slots turn over independently.
                // Charge one resident CTA's share of the idle slots to math.
                math_us *= 1.0 + static_cast<double>(padded_slots) / (ctas * static_cast<double>(tiles));
            }
            const double compute_us = math_us + cta_sync_us * waves;
            // Additional sweeps refill the portion that spilled past L2.
            // Refills sit on the staging path, alongside the L2 reads.
            const double refill_bytes = std::max(0.0, w_bytes - cache_bytes) * (m_tiles - 1) +
                                        std::max(0.0, x_bytes - cache_bytes) * (n_tiles - 1);
            const double refill_us = refill_bytes / (hbm * 1e3);
            const double dram_us = (x_bytes + w_bytes + output_bytes) / (hbm * 1e3) + refill_us;
            const double staging_us = l2_us + refill_us;
            time_us = supports_async ? std::max(dram_us, compute_us + staging_us)
                                    : compute_us + std::max(dram_us, staging_us);
        } else {
            constexpr int issue_warps = 8;
            const auto occ = residency ? resident_ctas : std::max<int64_t>(1, std::min<int64_t>(
                hw.shared_bytes_per_sm / shared, ceil_div(issue_warps, warps)));
            const int64_t slots = sm_count * occ;
            const double wave_eff = static_cast<double>(tiles) / (ceil_div(tiles, slots) * static_cast<double>(slots));
            const double issue_eff = std::min(1.0, static_cast<double>(warps * occ) / issue_warps);
            const double mma_us = padded_ops * (1.0 + fragment_load_periods) / (int8_tc * 1e6 * issue_eff);
            const double compute_us = (mma_us + cta_sync_us * static_cast<double>(tiles) / sm_count) / wave_eff;
            const bool operands_fit = x_bytes + w_bytes + output_bytes <= cache_bytes;
            const double x_hbm = operands_fit ? x_bytes : x_staged;
            const double w_hbm = operands_fit ? w_bytes : w_staged;
            const double hbm_us = (x_hbm + w_hbm + output_bytes) / (hbm * 1e3);
            const double memory_us = std::max(hbm_us, l2_us);
            time_us = supports_async ? std::max(memory_us, compute_us) : memory_us + compute_us;
        }
        if (!expanded && time_us < best_us) {
            best_us = time_us;
            best = id;
        }
        complete_measurements &= observed > 0.0;
        if (observed > 0.0 && (observed < measured_best_us ||
            (observed == measured_best_us && time_us < measured_best_estimate))) {
            measured_best = id;
            measured_best_us = observed;
            measured_best_estimate = time_us;
        }
    }
    // Compare timings only for a complete race across the viable candidates.
    return complete_measurements ? measured_best : best;
}

inline MmqTileConfig select_mmq_tile(const CostHardware& hw, int M, int N, int K,
                                     size_t bytes_per_256, bool supports_128_tile, bool supports_async,
                                     unsigned compiled_tiles = ~0u, const int* shared_bytes = nullptr) {
    return select_mmq_tile(hw, M, N, K, bytes_per_256, supports_128_tile, supports_async,
                           compiled_tiles, shared_bytes, std::nullopt, nullptr);
}

inline bool should_repack_q6_a(const CostHardware& hw, int64_t N, int64_t K, bool is_vocab_head) {
    if (N <= 0 || K <= 0 || K % 256 != 0) return false;
    const double blocks = static_cast<double>(N) * (K / 256.0);
    const double hbm = std::max(1.0, hw.hbm_bw_gbps);
    const double decode_tax = blocks * (sizeof(BlockQ6_A) - sizeof(BlockQ6_K)) / (hbm * 1e9);
    // Per 32 weights, raw Q6 gathers four scalar words for each of four
    // lane groups. Q6_A issues two vector loads. The output head uses GEMV.
    constexpr size_t gathered_bytes = 8 * 4 * 4 * sizeof(uint32_t);
    constexpr size_t vector_bytes = 8 * 2 * 16;
    const double prefill_savings = is_vocab_head ? 0 :
        blocks * (gathered_bytes - vector_bytes) / (cost_detail::l2_bandwidth(hw, hbm) * 1e9);
    return prefill_savings > decode_tax;
}

inline constexpr int kDecodeSplitBucketTokens = 4096;

inline unsigned decode_split_context_bucket(int length) {
    return std::bit_ceil(static_cast<unsigned>(1 + (std::max(length, 1) - 1) / kDecodeSplitBucketTokens));
}

inline int select_decode_splits(const CostHardware& hw, int kv_len, int blocks_per_split, int max_splits,
                                bool long_paged_f16 = false) {
    using cost_detail::ceil_div;
    if (kv_len <= 0 || blocks_per_split <= 0 || max_splits <= 1) return 1;
    // T32 can keep more tokens per CTA and needs fewer partials in the merge.
    // Keep the launch size fixed across the long decode window, bounded by scratch capacity.
    if (long_paged_f16 && kv_len >= 4096) return std::min(max_splits, 17);
    constexpr int page_tokens = 128;
    if (hw.sm_count <= 0) return static_cast<int>(std::min<int64_t>(max_splits, ceil_div(kv_len, page_tokens)));

    // Bucket the context so decode graphs can reuse the same reduction size.
    // Each target split processes several 32-token attention tiles.
    constexpr int split_tokens = 2 * page_tokens;
    constexpr int bucket_tokens = kDecodeSplitBucketTokens;
    const int64_t window = bucket_tokens * static_cast<int64_t>(decode_split_context_bucket(kv_len));
    // Short reductions have little KV traffic per CTA and pay for every
    // partial in the merge. Longer contexts benefit from more resident work.
    const int64_t ctas_per_sm = std::min<int64_t>(4, 1 + window / bucket_tokens);
    const int64_t slots = ctas_per_sm * hw.sm_count;
    const int64_t fill = ceil_div(slots, blocks_per_split);
    const auto cap = std::min<int64_t>(max_splits, window / split_tokens);
    if (window == bucket_tokens)
        return static_cast<int>(std::min(cap, std::max(fill, window / (2 * split_tokens))));

    // Align long reductions to the context bucket, with enough CTAs for
    // latency hiding. Score complete waves at the longest split's page count.
    // Ties favor fewer partials for the merge.
    const auto pages = window / page_tokens;
    const auto minimum = std::min(cap, std::max(fill, window / (4 * split_tokens)));
    const auto wave_work = [&](int64_t splits) {
        return ceil_div(splits * blocks_per_split, slots) * ceil_div(pages, splits);
    };
    int64_t best = cap;
    int64_t best_work = wave_work(cap);
    for (int64_t splits = std::bit_ceil(static_cast<uint64_t>(minimum)); splits < cap; splits *= 2) {
        const auto work = wave_work(splits);
        if (work < best_work || (work == best_work && splits < best)) {
            best = splits;
            best_work = work;
        }
    }
    return static_cast<int>(best);
}

enum class ColdExpertPath { CpuInPlace, PcieStream };

// Pinned batching still reads and writes the weights on the host and runs
// the projected rows on GPU. Unknown bandwidth/compute costs keep work on CPU.
inline double cold_expert_staging_ns(const CostHardware& hw, size_t expert_bytes, double gpu_flops) {
    if (hw.pcie_h2d_gbps <= 0 || hw.hbm_bw_gbps <= 0 || hw.int8_tc_tflops <= 0)
        return std::numeric_limits<double>::infinity();
    const auto host_bw = hw.cpu_q4_gemv_gbps > 0 ? hw.cpu_q4_gemv_gbps : hw.pcie_h2d_gbps;
    const auto bytes = static_cast<double>(expert_bytes);
    return hw.pcie_latency_us * 1000 + 2 * bytes / host_bw + bytes / hw.pcie_h2d_gbps +
           bytes / hw.hbm_bw_gbps + gpu_flops / (1000 * hw.int8_tc_tflops);
}

// Bound an admission batch by the time to transfer one pinned slot. Reading
// and packing the mapped source also costs host bandwidth. Missing calibration
// leaves the original sparse admission cadence in control.
inline int moe_rotation_budget(const CostHardware& hw, size_t slot_bytes, size_t expert_bytes,
                               int eligible_slots) noexcept {
    if (eligible_slots <= 0 || !expert_bytes || expert_bytes > slot_bytes ||
        !(hw.pcie_h2d_gbps > 0.0) || !(hw.cpu_q4_gemv_gbps > 0.0)) return 0;
    const double cost = cold_expert_staging_ns(hw, expert_bytes, 0.0);
    const double interval = static_cast<double>(slot_bytes) / hw.pcie_h2d_gbps;
    if (!(cost > 0.0) || !std::isfinite(cost) || !std::isfinite(interval)) return 0;
    return static_cast<int>(std::min<double>(eligible_slots, interval / cost));
}

inline ColdExpertPath select_cold_expert_path_by_time(const CostHardware& hw, size_t expert_bytes, double cpu_ns) {
    if (!expert_bytes || !(cpu_ns > 0) || hw.pcie_h2d_gbps <= 0 || hw.hbm_bw_gbps <= 0)
        return ColdExpertPath::CpuInPlace;
    const double bytes = static_cast<double>(expert_bytes);
    const double pcie_ns = hw.pcie_latency_us * 1000 + bytes / hw.pcie_h2d_gbps + bytes / hw.hbm_bw_gbps;
    return pcie_ns < cpu_ns ? ColdExpertPath::PcieStream : ColdExpertPath::CpuInPlace;
}

inline ColdExpertPath select_cold_expert_path(const CostHardware& hw, size_t expert_bytes, int cpu_passes = 1) {
    const double cpu_ns = hw.cpu_q4_gemv_gbps > 0 ? cpu_passes * double(expert_bytes) / hw.cpu_q4_gemv_gbps : 0.;
    return select_cold_expert_path_by_time(hw, expert_bytes, cpu_ns);
}

// --- MoE large-T prefill batching and small-T dual-bus split ---

inline constexpr int kMoePrefillUntiledRows = 2048;
inline constexpr int kMoePrefillUbatchMax = 8192;
inline constexpr int kMoePrefillLayerTileRows = 1024;
// Non-tileable per-token scratch (normalized input packet, router outputs and
// the MoE output tile) at hidden sizes up to 4096. The grouped route workspace
// and attention/GDN tiles shrink themselves to the remaining arena.
inline constexpr size_t kMoePrefillResidentScratchPerToken = 32 * 1024;
inline constexpr size_t kCudaPrefillDefaultScratchBytes = size_t{320} << 20;

inline constexpr size_t cuda_prefill_scratch_budget(int rows) {
    // 4096 rows runs tiled (sub_rows=1024) and fits comfortably inside the default 384 MiB arena.
    const size_t extra_rows = static_cast<size_t>(std::max(0, rows - 4096));
    return kCudaPrefillDefaultScratchBytes + extra_rows * kMoePrefillResidentScratchPerToken;
}

// Cold-expert MoE prefill rescans the whole host expert set once per ubatch.
// Grow the block while the resident scratch stays safe. Large tiles additionally
// needs a roomy arena and a measured PCIe link so streaming stays the bound.
inline int select_moe_prefill_ubatch(const CostHardware& hw, size_t layer_missing_bytes,
                                     size_t scratch_budget, int max_seq) {
    const int ceiling = std::min(max_seq, kMoePrefillUbatchMax);
    if (!layer_missing_bytes || ceiling <= 512) return std::max(1, std::min(512, ceiling));
    const bool roomy = scratch_budget >= kCudaPrefillDefaultScratchBytes && hw.pcie_h2d_gbps > 0;
    for (const int candidate : {kMoePrefillUbatchMax, 4096, 2048, 1024, 512}) {
        if (candidate > ceiling || (candidate >= 4096 &&
            (!roomy || scratch_budget < cuda_prefill_scratch_budget(candidate)))) continue;
        if (static_cast<size_t>(candidate) * kMoePrefillResidentScratchPerToken <= scratch_budget)
            return candidate;
    }
    return std::max(1, std::min(512, ceiling));
}

// Fraction of a decode layer's cold-expert bytes moved over PCIe while the CPU
// thread pool computes the rest. Solves the exact min-max latency balance
//   frac * (bytes/pcie + bytes/hbm) + 2*lat = (1 - frac) * (bytes/cpu)
// without a hardcoded 15% cap, so PCIe 5.0 hosts utilize their link proportionally.
inline double select_moe_pcie_frac(const CostHardware& hw, int cold_experts, size_t cold_bytes, double requested) {
    if (requested == 0.0 || !cold_bytes || cold_experts <= 0) return 0.0;
    if (requested > 0.0) return std::min(requested, 0.5);
    if (cold_experts < 4 || !(hw.pcie_h2d_gbps > 0) || !(hw.cpu_q4_gemv_gbps > 0)) return 0.0;
    const double bytes = static_cast<double>(cold_bytes);
    const double cpu_ns = bytes / hw.cpu_q4_gemv_gbps;
    const double hbm_gbps = hw.hbm_bw_gbps > 0.0 ? hw.hbm_bw_gbps : hw.pcie_h2d_gbps;
    const double gpu_ns_full = bytes / hw.pcie_h2d_gbps + bytes / hbm_gbps;
    const double lat_ns = 2.0 * hw.pcie_latency_us * 1000.0;
    if (cpu_ns <= lat_ns) return 0.0;
    const double frac = std::clamp((cpu_ns - lat_ns) / (cpu_ns + gpu_ns_full), 0.0, 0.5);
    const double split_ns = std::max(frac * gpu_ns_full + lat_ns, (1.0 - frac) * cpu_ns);
    return split_ns < cpu_ns ? frac : 0.0;
}

// Fraction of large-T cold-expert prefill handed to the CPU so the GPU tensor
// cores stay fed by the elastic streaming ring. Expresses both CPU and GPU pipelines
// in identical physical units (effective model weight bytes/s for a prefill batch)
// via Roofline analysis rather than mixing TFLOP/s and GB/s directly.
inline double select_moe_prefill_cpu_share(const CostHardware& hw, bool nvfp4_native,
                                           int tokens_per_expert = 32) {
    const double cpu_gbps = hw.cpu_q4_gemv_gbps;
    const double pcie_gbps = hw.pcie_h2d_gbps;
    const double tflops = hw.int8_tc_tflops > 0 ? hw.int8_tc_tflops
                                               : (hw.fp16_tc_tflops > 0 ? hw.fp16_tc_tflops : 0.0);
    if (!(cpu_gbps > 0.0) || !(pcie_gbps > 0.0) || !(tflops > 0.0)) return 0.0;
    const int batch = std::max(1, tokens_per_expert);
    // Arithmetic intensity in FLOPs per weight byte: ~2 FLOPs/weight * batch / bytes_per_weight.
    const double bytes_per_weight = nvfp4_native ? 0.5625 : 0.625;
    const double flops_per_byte = (2.0 * static_cast<double>(batch)) / bytes_per_weight;
    const double tc_gbps = (tflops * 1000.0) / flops_per_byte;
    const double hbm_gbps = hw.hbm_bw_gbps > 0.0 ? hw.hbm_bw_gbps : tc_gbps;
    const double gpu_eff_gbps = std::min({pcie_gbps, hbm_gbps, tc_gbps});
    // CPU tiles ~8 rows per pass over an expert's weights during prefill.
    const double cpu_passes = std::max(1.0, std::ceil(static_cast<double>(batch) / 8.0));
    const double cpu_eff_gbps = cpu_gbps / cpu_passes;
    return std::clamp(cpu_eff_gbps / (cpu_eff_gbps + gpu_eff_gbps), 0.0, 0.5);
}

}  // namespace fusionrt
