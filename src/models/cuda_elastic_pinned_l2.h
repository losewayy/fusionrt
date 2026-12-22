#pragma once

#include "fusionrt/cost_model.h"
#include "fusionrt/elastic_host_memory.h"
#include "expert_store.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/cuda_backend.h"
#include "../core/cpu_moe.h"
#endif

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace fusionrt {

// Physical RAM floor for the elastic pinned L2 tier: respect both the OS-scaled
// elastic host comfort watermark and any user-configured --ram-reserve-mib.
inline size_t compute_pin_l2_floor_bytes(int ram_reserve_mib,
                                         size_t os_watermark_bytes = elastic_host::free_watermark_bytes()) noexcept {
    const size_t reserve = static_cast<size_t>(std::max(0, ram_reserve_mib)) << 20;
    return std::max(os_watermark_bytes, reserve);
}

// Lower RAM floor for pageable anonymous CPU-L2 slabs while still honoring any
// larger explicit user-configured --ram-reserve-mib.
inline size_t compute_pageable_l2_floor_bytes(int ram_reserve_mib,
                                              size_t os_watermark_bytes = elastic_host::pageable_l2_floor_bytes()) noexcept {
    const size_t reserve = ram_reserve_mib > 0 ? (static_cast<size_t>(ram_reserve_mib) << 20) : 0;
    return std::max(reserve, os_watermark_bytes);
}

// The loader has already split the global budget. A pool may shrink its
// share if host memory has fallen since planning, but cannot expand it.
inline size_t pin_l2_budget_bytes(size_t available, size_t floor, size_t cap) noexcept {
    return available > floor ? std::min(available - floor, cap) : 0;
}

struct PinL2TierBudgets {
    size_t pinned_bytes = 0;
    size_t total_bytes = 0;
};

// Two-tier host L2 budget split: total_bytes covers both DMA-pinned slabs and
// anonymous CPU-only L2 slabs; pinned_bytes is further capped by WDDM NON_LOCAL
// headroom so CPU-only workers can use free host RAM beyond the DXGI pin cap.
inline PinL2TierBudgets pin_l2_tier_budgets(size_t available, size_t floor,
                                            size_t pageable_floor_bytes,
                                            size_t pinned_cap, size_t total_cap) noexcept {
    const size_t pinned = pin_l2_budget_bytes(available, floor, pinned_cap);
    const size_t total = pin_l2_budget_bytes(available, pageable_floor_bytes, total_cap);
    return {std::min(pinned, total), total};
}

inline PinL2TierBudgets pin_l2_tier_budgets(size_t available, size_t floor,
                                            size_t pinned_cap, size_t total_cap) noexcept {
    return pin_l2_tier_budgets(available, floor, floor, pinned_cap, total_cap);
}

// A prefetched window may fault its full payload into the working set.
inline bool fits_prefetched_window(size_t available, size_t floor, size_t window) noexcept {
    return available > floor && window <= available - floor;
}

// Physical prefill-borrow tail width: double-buffered prefill borrows up to ~2*E
// slots for its two cold-expert windows plus any transient single-sweep scratch
// and aux tail borrowed from the end of L1.
inline int compute_pin_l2_borrow_cover(int l1_slots, int num_experts,
                                       size_t unit_bytes = 0,
                                       size_t extra_borrow_bytes = 0) noexcept {
    if (l1_slots <= 0) return 0;
    size_t cover_width = static_cast<size_t>(std::max(0, num_experts)) * 2;
    if (unit_bytes > 0 && extra_borrow_bytes > 0) {
        cover_width += (extra_borrow_bytes + unit_bytes - 1) / unit_bytes;
    }
    const size_t slots = static_cast<size_t>(l1_slots);
    return cover_width >= slots ? 0 : static_cast<int>(slots - cover_width);
}

// Each slab plane is a separate CUDA host allocation. Adjacent virtual
// addresses alone cannot establish that a single DMA covers both slots.
struct PinnedL2Run {
    uint8_t* dst = nullptr;
    const uint8_t* src = nullptr;
    size_t bytes = 0;
    size_t remaining_slots = 0;

    bool can_extend(uint8_t* next_dst, const uint8_t* next_src) const noexcept {
        return remaining_slots && dst + bytes == next_dst && src + bytes == next_src;
    }
};

#ifdef FUSIONRT_ENABLE_CUDA

struct PinL2Candidate {
    int pl = 0;
    int e = 0;
    int tier = 0;   // 0 = cold, 1 = elastic tail, 2 = prefill-borrow tail
    int l1_slot = -1;
    double heat = 0.0;
};

// Non-blocking, OS-pressure-elastic pinned L2 expert slab cache.
//
// Populates pinned host slabs asynchronously on a single background thread so
// model load and cold TTFT pay zero startup stall, preserves all GPU/CPU fast
// paths (ranked_moe, native ModelOptNvfp4 prefill, mapped_rotations, window
// restore), and releases tail slabs back to the OS whenever free RAM dips
// below the comfort floor.
class ElasticPinnedL2 {
public:
    static constexpr int kSlabSlots = 128;
    static constexpr int kTrickleSlabSlots = 16;
    static constexpr int kSwapSpareSlots = 16;

    struct Slab {
        int slot_begin = 0;
        int count = 0;
        bool pinned = true;
        std::shared_ptr<uint8_t> gate_host;
        std::shared_ptr<uint8_t> up_host;
        std::shared_ptr<uint8_t> down_host;
    };

    ~ElasticPinnedL2() { release(); }

    void start(int device_id,
               int num_layers,
               int num_experts,
               size_t unit_gate,
               size_t unit_up,
               size_t unit_down,
               int ram_reserve_mib,
               std::vector<std::shared_ptr<const ExpertStore>> stores,
               std::vector<PinL2Candidate> candidates,
               size_t pinned_budget_cap_bytes,
               size_t total_budget_cap_bytes = 0);

    void release();

    bool active() const noexcept {
        return active_.load(std::memory_order_acquire) && ready_slots_.load(std::memory_order_acquire) > 0;
    }

    bool enabled() const noexcept { return active_.load(std::memory_order_acquire); }
    bool packing() const noexcept { return packing_.load(std::memory_order_acquire); }
    void begin_foreground() noexcept { foreground_busy_.fetch_add(1, std::memory_order_release); }
    void end_foreground() noexcept { foreground_busy_.fetch_sub(1, std::memory_order_release); }

    // Re-ranks remaining unpacked L2 candidates using freshly observed prefill
    // route heat (e.g., zero-.fprof first launch) so the hottest cold experts
    // jump immediately to the front of the background packing queue.
    void reprioritize_unpacked(std::span<const double> lifetime_heat) {
        if (!packing_.load(std::memory_order_acquire) || lifetime_heat.empty()) return;
        {
            std::lock_guard lock(heat_mu_);
            pending_heat_.assign(lifetime_heat.begin(), lifetime_heat.end());
        }
        heat_dirty_.store(true, std::memory_order_release);
    }
    bool can_stage_prefetched_window(size_t bytes) const noexcept {
        return active() && !packing() && fits_prefetched_window(query_host_available_memory_bytes(), floor_bytes_, bytes);
    }
    int ready_slots() const noexcept { return ready_slots_.load(std::memory_order_acquire); }
    int target_slots() const noexcept { return target_slots_; }
    size_t bytes_for_slots(int slots) const noexcept {
        return static_cast<size_t>(std::max(0, slots)) * (unit_gate_ + unit_up_ + unit_down_);
    }
    size_t target_bytes() const noexcept {
        return bytes_for_slots(target_slots_);
    }

    int32_t slot_of(int pool_layer, int expert) const noexcept {
        if (!active_.load(std::memory_order_acquire) || !map_ || pool_layer < 0 || expert < 0 || expert >= E_)
            return -1;
        const size_t idx = static_cast<size_t>(pool_layer) * static_cast<size_t>(E_) + static_cast<size_t>(expert);
        return idx < map_size_ ? map_[idx].load(std::memory_order_acquire) : -1;
    }

    bool is_slot_pinned(int32_t slot) const noexcept {
        if (slot < 0) return false;
        const size_t s = static_cast<size_t>(slot);
        return s < slot_pinned_.size() && slot_pinned_[s] != 0;
    }

    bool has(int pool_layer, int expert) const noexcept {
        return slot_of(pool_layer, expert) >= 0;
    }

    const uint8_t* ptr(int pool_layer, int expert, size_t plane,
                       size_t* slab_tail = nullptr, bool require_pinned = false) const noexcept {
        const int32_t slot = slot_of(pool_layer, expert);
        if (slot < 0) return nullptr;
        const size_t s = static_cast<size_t>(slot);
        if (require_pinned && (s >= slot_pinned_.size() || slot_pinned_[s] == 0)) return nullptr;
        if (slab_tail) *slab_tail = s < slab_tail_.size() ? slab_tail_[s] : 0;
        if (plane == 0) return s < gate_ptrs_.size() ? gate_ptrs_[s] : nullptr;
        if (plane == 1) return s < up_ptrs_.size() ? up_ptrs_[s] : nullptr;
        if (plane == 2) return s < down_ptrs_.size() ? down_ptrs_[s] : nullptr;
        return nullptr;
    }

    // Exclusive L1<->L2 swap-back recycling over DMA-pinned slots.
    // `dst_slot` stays unmapped while swap_stream D2H writes the evicted L1
    // expert; `src_slot` is quarantined on commit and only returned to the free
    // list at the next quiescent finish_async_step() when zero CPU workers run.
    int32_t acquire_swap_spare() noexcept;
    void release_unused_swap_spare(int32_t slot) noexcept;
    uint8_t* writable_ptr(int32_t slot, size_t plane) noexcept;
    void commit_swap(int victim_pl, int victim_e, int32_t dst_slot,
                     int promo_pl, int promo_e, int32_t src_slot) noexcept;
    void reclaim_quarantined_spares() noexcept;

    // Populates `out` for cold routed experts resident in pinned L2.
    // When `allow_partial` is false, requires EVERY cold expert in `routes` to be
    // resident (for callers without per-expert fallback); when `allow_partial` is
    // true (e.g. mapped NVFP4 with per-expert fallback), returns true if at least
    // one cold expert is pinned so pinned hits read locked RAM without faulting mmap.
    bool fill_cpu_slabs(int pool_layer, std::span<const int32_t> routes,
                        const int32_t* mapping, std::span<const int32_t> offloaded,
                        std::vector<int32_t>& scratch_map, CpuMoeL2Slabs& out,
                        bool allow_partial = false) const {
        if (!active() || pool_layer < 0 || pool_layer >= num_layers_ || routes.empty()) return false;
        const size_t base = static_cast<size_t>(pool_layer) * static_cast<size_t>(E_);
        if (base + static_cast<size_t>(E_) > map_size_) return false;
        scratch_map.assign(static_cast<size_t>(E_), -1);
        bool any_hit = false;
        for (const int32_t e : routes) {
            if (e < 0 || e >= E_) continue;
            const bool is_resident = (mapping && mapping[e] >= 0) ||
                                     (!offloaded.empty() && static_cast<size_t>(e) < offloaded.size() &&
                                      offloaded[static_cast<size_t>(e)] >= 0);
            if (is_resident) continue;
            const int32_t s = map_[base + static_cast<size_t>(e)].load(std::memory_order_acquire);
            if (s < 0) {
                if (!allow_partial) return false;
                continue;
            }
            any_hit = true;
            scratch_map[static_cast<size_t>(e)] = s;
        }
        if (!any_hit) return false;
        out.slab_slots = 1;
        out.unit_gate = unit_gate_;
        out.unit_up = unit_up_;
        out.unit_down = unit_down_;
        out.gate_slabs = gate_ptrs_;
        out.up_slabs = up_ptrs_;
        out.down_slabs = down_ptrs_;
        out.expert_to_l2_slot = scratch_map.data();
        out.num_experts = E_;
        return true;
    }

    // Must be called ONLY at quiescent boundaries (after GPU copy streams and
    // CPU MoE workers are synchronized/idle) so no consumer holds slab pointers.
    // Releases lowest-priority tail slabs back to the OS whenever free RAM dips
    // below the active tail tier's floor (anon_floor_bytes_ for pageable tails,
    // floor_bytes_ for pinned tails).
    size_t trim_if_pressured(size_t simulated_avail_bytes = 0, bool force_simulated = false);

private:
    void stop_worker();

    static std::shared_ptr<uint8_t> alloc_pinned(size_t bytes);
    static std::shared_ptr<uint8_t> alloc_pageable(size_t bytes);

    void populate_loop(std::stop_token stop,
                       const std::vector<std::shared_ptr<const ExpertStore>>& stores,
                       std::vector<PinL2Candidate> cands);

    int device_id_ = -1;
    int num_layers_ = 0;
    int E_ = 0;
    size_t unit_gate_ = 0;
    size_t unit_up_ = 0;
    size_t unit_down_ = 0;
    size_t floor_bytes_ = 0;
    size_t anon_floor_bytes_ = 0;
    int target_slots_ = 0;
    int pinned_slots_cap_ = 0;

    std::atomic<bool> active_{false};
    std::atomic<bool> packing_{false};
    std::atomic<int> foreground_busy_{0};
    std::atomic<int> ready_slots_{0};
    std::unique_ptr<std::atomic<int32_t>[]> map_;
    size_t map_size_ = 0;

    mutable std::mutex mu_;
    mutable std::mutex heat_mu_;
    std::vector<double> pending_heat_;
    std::atomic<bool> heat_dirty_{false};
    struct PendingDemotion {
        int32_t pinned_slot = -1;
        int32_t anon_slot = -1;
        int32_t gid = -1;
    };

    std::vector<Slab> slabs_;
    Slab swap_spare_slab_;
    std::vector<int32_t> swap_free_slots_;
    std::vector<int32_t> quarantine_spares_;
    std::vector<PendingDemotion> quarantine_demotions_;
    std::vector<const uint8_t*> gate_ptrs_;
    std::vector<const uint8_t*> up_ptrs_;
    std::vector<const uint8_t*> down_ptrs_;
    std::vector<uint8_t> slot_pinned_;
    // Number of subsequent slots in the same allocation, published with map_.
    static_assert(std::max({kSlabSlots, kTrickleSlabSlots, kSwapSpareSlots}) - 1 <= std::numeric_limits<uint8_t>::max());
    std::vector<uint8_t> slab_tail_;
    std::vector<int32_t> slot_to_gid_;
    std::jthread worker_;
};

#endif  // FUSIONRT_ENABLE_CUDA

}  // namespace fusionrt
