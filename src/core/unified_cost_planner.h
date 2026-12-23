#pragma once

#include "fusionrt/cost_hardware.h"
#include "fusionrt/types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>

namespace fusionrt {

// Unified end-to-end resource planning objective.
// Evaluates candidate KV precisions jointly with dense layer residency (--fit)
// and MoE L1 expert residency under one physical decode-step latency model (us/token),
// replacing fragmented F16/Q8-only heuristics while preserving quality via explicit
// minimum-speedup hysteresis when VRAM is not constrained.

struct UnifiedKvCandidate {
    DType dtype = DType::F16;
    size_t kv_bytes = 0;
    size_t kv_page_bytes = 0;
    bool fits = false;
    bool reaches_desired_pages = false;
    size_t resident_layers = 0;
    size_t total_layers = 0;
    size_t resident_weight_bytes = 0;
    size_t offloaded_trunk_bytes = 0;
    size_t host_spill_kv_bytes = 0;
    bool has_double_buffer = false;
    double moe_step_us = 0.0;
    int moe_resident_experts = 0;
    int moe_total_experts = 0;
};

// Relative attention-scan overhead factor for quantized KV codecs (dequant/rotation
// overhead vs raw F16 HBM read). Smaller byte footprint still dominates at long context.
inline constexpr double kv_scan_overhead_factor(DType dtype, bool prefer_nvfp4_kv = false) noexcept {
    switch (dtype) {
        case DType::F32:
        case DType::F16:
        case DType::BF16:     return 1.00;
        case DType::F8_E4M3:
        case DType::F8_E5M2:  return 1.04;
        case DType::NVFP4:
        case DType::NVFP4_SCALED: return prefer_nvfp4_kv ? 1.04 : 1.08;
        case DType::Q8_0:     return 1.08;
        case DType::K8V4:     return 1.12;
        case DType::K4V4:     return 1.15;
        case DType::TQ3:      return 1.28;
        default:              return 1.15;
    }
}

// Quality rank (higher = less quantization distortion) used as tie-breaker and to
// require larger measured latency wins before stepping down to lower-bit KV codecs.
// Empirically, 16-element micro-scaled NVFP4 (4.5 bpw) beats 32-element K8V4 (6.5 bpw)
// and K4V4 (4.5 bpw) on outlier KV channels, making it the primary compressed tier.
inline constexpr int kv_quality_rank(DType dtype) noexcept {
    switch (dtype) {
        case DType::F32:      return 9;
        case DType::F16:
        case DType::BF16:     return 8;
        case DType::Q8_0:     return 7;
        case DType::F8_E4M3:
        case DType::F8_E5M2:  return 6;
        case DType::NVFP4:
        case DType::NVFP4_SCALED: return 5;
        case DType::K8V4:     return 4;
        case DType::K4V4:     return 2;
        case DType::TQ3:      return 1;
        default:              return 0;
    }
}

// Minimum relative end-to-end step-time reduction required to justify stepping down
// from a higher-quality feasible KV precision to `dtype` when both already fit the
// requested context and same layer residency.
inline constexpr double kv_stepdown_min_gain(DType dtype, bool prefer_nvfp4_kv = false) noexcept {
    switch (dtype) {
        case DType::Q8_0:
        case DType::F8_E4M3:  return 0.03;
        case DType::NVFP4:
        case DType::NVFP4_SCALED: return prefer_nvfp4_kv ? 0.05 : 0.10;
        case DType::K8V4:     return 0.10;
        case DType::K4V4:     return 0.14;
        case DType::TQ3:      return 0.22;
        default:              return 0.05;
    }
}

// Predict decode step latency (microseconds) combining:
//   1. Active KV cache scan time over HBM (scaled by codec dequant factor)
//   2. Offloaded dense trunk weight streaming over PCIe (--fit)
//   3. MoE cold-expert decode penalty (from select_moe_placement)
inline double estimate_unified_step_us(const UnifiedKvCandidate& c, const CostHardware& hw,
                                       double active_fill_fraction = 0.5,
                                       bool prefer_nvfp4_kv = false) noexcept {
    if (!c.fits) return std::numeric_limits<double>::infinity();
    const double hbm_gbps = hw.hbm_bw_gbps > 0.0 ? hw.hbm_bw_gbps : 300.0;
    const double pcie_gbps = hw.pcie_h2d_gbps > 0.0 ? hw.pcie_h2d_gbps : 12.0;
    const double pcie_lat_us = hw.pcie_latency_us > 0.0 ? hw.pcie_latency_us : 12.0;

    const double fill = std::clamp(active_fill_fraction, 0.05, 1.0);
    // Fixed per-step GPU dispatch/sync floor derived from host-device round-trip latency,
    // preventing tiny sub-millisecond caches from triggering unnecessary KV quantization.
    const double launch_floor_us = std::max(50.0, pcie_lat_us * 5.0);
    const double resident_us = static_cast<double>(c.resident_weight_bytes) / (hbm_gbps * 1000.0);
    const double active_kv = static_cast<double>(c.kv_bytes) * fill;
    const double spill_kv = std::min(active_kv, static_cast<double>(c.host_spill_kv_bytes) * fill);
    const double vram_kv_us = ((active_kv - spill_kv) * kv_scan_overhead_factor(c.dtype, prefer_nvfp4_kv)) /
                              (hbm_gbps * 1000.0);
    const double spill_kv_us = spill_kv > 0.0
        ? spill_kv / (pcie_gbps * 1000.0) + pcie_lat_us
        : 0.0;
    const size_t offloaded_layers = c.total_layers > c.resident_layers
        ? (c.total_layers - c.resident_layers) : 0;
    const double trunk_us = c.offloaded_trunk_bytes > 0
        ? static_cast<double>(c.offloaded_trunk_bytes) / (pcie_gbps * 1000.0) +
          static_cast<double>(offloaded_layers) * pcie_lat_us * (c.has_double_buffer ? 0.5 : 1.0)
        : 0.0;
    return launch_floor_us + resident_us + vram_kv_us + spill_kv_us + trunk_us + c.moe_step_us;
}

// Select the optimal KV precision candidate (returns index into `candidates`, or 0 if empty).
// Candidates may be passed in any order; higher-quality candidates are evaluated first
// and only replaced when a tighter KV dtype rescues feasibility/context capacity,
// unlocks more GPU-resident trunk layers / pipelining, or delivers a material net
// step-time reduction exceeding `kv_stepdown_min_gain(dtype)`.
inline size_t select_unified_kv_candidate(std::span<const UnifiedKvCandidate> candidates,
                                          const CostHardware& hw,
                                          double active_fill_fraction = 0.5,
                                          bool prefer_nvfp4_kv = false) noexcept {
    if (candidates.empty()) return 0;

    // Rank indices from highest quality to lowest quality.
    size_t order_buf[16]{};
    const size_t n = std::min(candidates.size(), std::size(order_buf));
    for (size_t i = 0; i < n; ++i) order_buf[i] = i;
    std::stable_sort(order_buf, order_buf + n, [&](size_t a, size_t b) {
        return kv_quality_rank(candidates[a].dtype) > kv_quality_rank(candidates[b].dtype);
    });

    size_t best = order_buf[0];
    double best_us = estimate_unified_step_us(candidates[best], hw, active_fill_fraction, prefer_nvfp4_kv);

    for (size_t idx = 1; idx < n; ++idx) {
        const size_t ci = order_buf[idx];
        const auto& cur = candidates[ci];
        const auto& prev = candidates[best];
        const double cur_us = estimate_unified_step_us(cur, hw, active_fill_fraction, prefer_nvfp4_kv);

        // Feasibility and requested context commitment strictly dominate.
        if (!prev.fits && cur.fits) {
            best = ci;
            best_us = cur_us;
            continue;
        }
        if (!cur.fits) continue;
        if (!prev.reaches_desired_pages && cur.reaches_desired_pages) {
            best = ci;
            best_us = cur_us;
            continue;
        }
        if (prev.reaches_desired_pages && !cur.reaches_desired_pages) continue;

        // Unlocking additional resident dense trunk layers or double-buffer overlap
        // always wins if total predicted step latency improves.
        const bool structural_win =
            (cur.resident_layers > prev.resident_layers) ||
            (cur.resident_layers == prev.resident_layers && cur.has_double_buffer && !prev.has_double_buffer);
        if (structural_win && cur_us < best_us) {
            best = ci;
            best_us = cur_us;
            continue;
        }

        // Otherwise require a material net step-time reduction before stepping down KV bits.
        const double min_gain = kv_stepdown_min_gain(cur.dtype, prefer_nvfp4_kv);
        if (best_us > 0.0 && cur_us < best_us * (1.0 - min_gain)) {
            best = ci;
            best_us = cur_us;
        }
    }
    return best;
}

// Workload-aware host KV + recurrent checkpoint cache planner.
// Replaces fixed 75%/25% splits and arbitrary 12 GiB ceilings:
//   - Pure GQA models (recurrent_snapshot_bytes == 0) allocate 0 bytes to checkpoints.
//   - The fixed recurrent state sizes the ordinary target. Longer prefixes
//     can also need pooled keys, logits and optional MTP state.
//   - Host KV budget is bounded by actual model max_kv_bytes, spare RAM, and pin headroom.
inline HostCacheBudget plan_workload_host_cache_budget(
    size_t available, size_t total, size_t resident_weights, size_t ram_reserve,
    size_t pin_headroom, bool readonly_mapped, size_t recurrent_snapshot_bytes,
    size_t max_kv_bytes) noexcept {
    if (total) available = std::min(available, total);
    const size_t after_weights = available - std::min(available, resident_weights);
    const size_t spare = after_weights - std::min(after_weights, ram_reserve);
    if (spare == 0) return {};

    // Leave OS/page-cache room on mapped models (1/3 of spare) vs half on resident models,
    // without capping large-RAM workstations at an arbitrary 12 GiB if max_kv_bytes needs more.
    const size_t cache_cap = readonly_mapped ? (spare / 3) : (spare / 2);
    const size_t pins = std::min({cache_cap, spare / 3, pin_headroom});

    size_t checkpoint_target = 0;
    if (recurrent_snapshot_bytes > 0) {
        // Keep the existing placement split for ordinary snapshots. This is
        // neither an allocation nor a limit on the size of a restorable prompt.
        constexpr size_t kTargetSnapshots = 8;
        const size_t desired = recurrent_snapshot_bytes <= (std::numeric_limits<size_t>::max() / kTargetSnapshots)
            ? recurrent_snapshot_bytes * kTargetSnapshots : cache_cap;
        checkpoint_target = std::min(desired, cache_cap / 2);
    }

    const size_t kv_room = cache_cap - std::min(cache_cap, checkpoint_target);
    const size_t kv_cap = max_kv_bytes > 0 ? std::min(kv_room, max_kv_bytes) : kv_room;
    const size_t kv = std::min(kv_cap, pins);
    const size_t checkpoint = recurrent_snapshot_bytes > 0
        ? std::min(checkpoint_target, cache_cap - kv) : 0;
    // Pinned room may be zero while plenty of RAM is pageable. Required
    // snapshots can use this slack before competing for unused host KV.
    const size_t pageable_spare = recurrent_snapshot_bytes ? cache_cap - kv - checkpoint : 0;
    return {kv, checkpoint, pins - kv, pageable_spare};
}

}  // namespace fusionrt
