#pragma once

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
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <tuple>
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

// One partition for both startup and recovery. Reserve every pool's share of
// true cold experts before spending any residual budget on replicas of L1.
struct PinL2Share {
    size_t cold = 0, tail = 0, all_cold = 0, all_tail = 0;
    size_t user_cap = std::numeric_limits<size_t>::max();
    size_t swap_wave = 0;

    PinL2Share observed(size_t own, size_t total) const noexcept {
        return {cold, tail + own, all_cold, all_tail + total, user_cap, swap_wave};
    }

    // When cold coverage is already partial, keep a destination for each
    // concurrent victim as long as a matching source wave still fits.
    bool can_rotate_partial(size_t slots, size_t pins, size_t missing_cold) const noexcept {
        return slots < missing_cold && swap_wave && pins >= swap_wave && slots / 2 >= swap_wave;
    }

    // A promotion can evict at most one L1 expert. Preserve the full cold
    // complement first. Cold rows can use ordinary pages, but simultaneous
    // D2H copies each need a distinct pinned destination until completion.
    size_t swap_slots(size_t slots, size_t pins, size_t missing_cold) const noexcept {
        return std::min({swap_wave, slots - std::min(slots, missing_cold), pins});
    }

    size_t bytes(size_t budget) const noexcept {
        budget = std::min(budget, user_cap);
        auto part = [](size_t room, size_t demand, size_t total) -> size_t {
            if (!total || !demand) return 0;
            if (room >= total) return demand;
            return static_cast<size_t>(static_cast<double>(demand) *
                (static_cast<double>(room) / static_cast<double>(total)));
        };
        return part(budget, cold, all_cold) +
            (budget > all_cold ? part(budget - all_cold, tail, all_tail) : 0);
    }
};

// One CUDA pin consumes both the process pin allowance and, on WDDM, shared
// GPU memory. Charge outstanding commitments once against the tighter limit.
inline size_t pin_l2_room(size_t nonlocal_free, size_t pin_limit, size_t pin_reserved, size_t pending) noexcept {
    const auto room = std::min(nonlocal_free, pin_limit - std::min(pin_limit, pin_reserved));
    return room - std::min(room, pending);
}

inline bool pin_l2_check_due(int64_t previous, int64_t current, int period) noexcept {
    // Each arena's placement interval is a natural point to reconsider
    // backing. Verification can cross an interval without landing on it.
    return previous > current || previous / period != current / period;
}

// Allocation and retention need different thresholds. Chasing the pin
// admission watermark can evict an entire pool as each miss faults the
// original weights back in. On a healthy system use the same lower
// retention floor for every pool, independent of its last allocation.
struct PinL2Pressure {
    size_t available, floor;
    bool soft;

    size_t deficit() const noexcept { return floor - std::min(floor, available); }
    // A soft watermark can include clean mapped pages used by this decode.
    // Revisit those pages at the next prefill boundary, unless even one
    // eviction unit no longer fits or the OS / user reserve requires relief.
    bool can_defer_during_decode(size_t slab_bytes) const noexcept {
        return soft && slab_bytes && available >= slab_bytes;
    }
    bool release(size_t bytes, size_t freed = 0) const noexcept {
        const size_t need = deficit();
        return need > freed && (!soft || available < bytes || bytes <= need - freed);
    }
};

inline PinL2Pressure pin_l2_pressure(size_t available, size_t floor, size_t anon_floor,
                                    size_t reserve, bool pinned, bool healthy) noexcept {
    const bool soft = healthy && available >= reserve;
    return {available, pinned && !healthy ? floor : anon_floor, soft};
}

// Growth leaves one eviction unit untouched. Releasing a slab to cover a
// deficit therefore cannot itself trigger a read of that same slab.
inline size_t pin_l2_refill_bytes(const PinL2Share& share, size_t available,
        size_t floor, size_t anon_floor, size_t eviction_unit,
        size_t resident, size_t pool_resident) noexcept {
    if (available <= eviction_unit || resident < pool_resident || resident >= share.user_cap) return 0;
    const size_t free = available - eviction_unit;
    const size_t comfort = free > floor ? free - floor : 0;
    const size_t cold = free > anon_floor ? free - anon_floor : 0;
    // A sibling can still hold slabs admitted under an earlier distribution.
    // Charge actual residency even when this pool's proportional share grows.
    const size_t room = std::min(share.user_cap - resident, std::max(comfort, std::min(cold,
        share.all_cold > resident ? share.all_cold - resident : 0)));
    const size_t assigned = share.bytes(resident + room);
    return assigned > pool_resident ? std::min(room, assigned - pool_resident) : 0;
}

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

inline size_t pin_l2_user_limit(int gib) noexcept {
    return gib < 0 ? std::numeric_limits<size_t>::max() : static_cast<size_t>(gib) << 30;
}

// Each promotion can return one resident victim. Both static and elastic
// pools have at most one wave in flight, bounded by the issuing scheduler.
inline size_t pin_l2_swap_slots(size_t cold, size_t resident, size_t layers,
                                size_t per_layer, size_t max_moves) noexcept {
    const size_t pairs = std::min({cold, resident, max_moves});
    return per_layer && layers > pairs / per_layer ? pairs : layers * per_layer;
}

inline PinL2TierBudgets pin_l2_static_room(size_t available, int ram_reserve_mib, int pin_l2_gib,
                                          size_t pin_room, size_t owned_bytes = 0) noexcept {
    const auto floor = compute_pin_l2_floor_bytes(ram_reserve_mib);
    const auto pageable = std::min(floor, compute_pageable_l2_floor_bytes(ram_reserve_mib));
    const auto limit = pin_l2_user_limit(pin_l2_gib);
    return pin_l2_tier_budgets(available, floor, pageable, pin_room, limit - std::min(limit, owned_bytes));
}

// A prefetched window may fault its full payload into the working set.
inline bool fits_prefetched_window(size_t available, size_t floor, size_t window) noexcept {
    return available > floor && window <= available - floor;
}

// KV and prefill borrow overlapping suffixes of the same slots. The normal KV
// floor excludes emergency-only WDDM eviction. Only count a wider prefill
// suffix once the actual window/scratch layout identifies this pool as donor.
inline int pin_l2_tail_begin(int slots, int kv_minimum, int layers, int retained = -1) noexcept {
    const int kv = kv_minimum > 0 ? std::min(slots, std::max(layers, kv_minimum)) : slots;
    return retained >= 0 ? std::min(kv, retained) : kv;
}

// Deduct already-planned host reservations that haven't allocated RAM yet
// (host KV spillover, checkpoint pool, lazy tier-3 PLE/ngram RAM LRU) so
// ElasticPinnedL2 cannot double-count them against host headroom.
inline size_t pin_l2_host_available_after_reservations(size_t available,
                                                       size_t host_kv_budget,
                                                       size_t host_checkpoint_budget,
                                                       size_t tier3_ram_lru_budget) noexcept {
    auto sat_add = [](size_t a, size_t b) noexcept {
        return b > std::numeric_limits<size_t>::max() - a ? std::numeric_limits<size_t>::max() : a + b;
    };
    const size_t reserved = sat_add(sat_add(host_kv_budget, host_checkpoint_budget), tier3_ram_lru_budget);
    return available > reserved ? (available - reserved) : 0;
}

// Clear a trim's eviction_slack guard once independent host RAM recovery rises
// above the floor + guard + hysteresis band (or well above the post-trim sample),
// preventing one past overshoot from permanently withholding RAM across siblings.
inline bool pin_l2_eviction_guard_recovered(size_t available,
                                            size_t floor_bytes,
                                            size_t post_trim_avail,
                                            size_t eviction_guard,
                                            size_t min_hysteresis) noexcept {
    if (eviction_guard == 0) return false;
    auto sat_add = [](size_t a, size_t b) noexcept {
        return b > std::numeric_limits<size_t>::max() - a ? std::numeric_limits<size_t>::max() : a + b;
    };
    const size_t recover_floor = sat_add(sat_add(floor_bytes, eviction_guard), min_hysteresis);
    const size_t recover_post = sat_add(post_trim_avail, std::max(eviction_guard, min_hysteresis));
    return available >= recover_floor || available > recover_post;
}

// Multi-pool trim_epoch gate: when a sibling pool trims, available RAM rises
// from that sibling's release rather than independent OS recovery. Re-baseline
// post_trim_avail and keep this pool's eviction_guard intact until an epoch-stable
// sample actually clears the recovery hysteresis.
inline bool pin_l2_eviction_guard_recovered_with_epoch(size_t available,
                                                       size_t floor_bytes,
                                                       size_t& post_trim_avail,
                                                       size_t eviction_guard,
                                                       size_t min_hysteresis,
                                                       uint64_t current_epoch,
                                                       uint64_t& last_seen_epoch) noexcept {
    if (current_epoch != last_seen_epoch) {
        last_seen_epoch = current_epoch;
        if (available > post_trim_avail) post_trim_avail = available;
        return false;
    }
    return pin_l2_eviction_guard_recovered(available, floor_bytes, post_trim_avail,
                                           eviction_guard, min_hysteresis);
}

// Strict bandwidth ordering for expert uploads across L2 tiers and storage.
enum class ExpertUploadTier { PinnedL2, PageableL2, Store };

inline ExpertUploadTier select_expert_upload_tier(bool has_l2_slot, bool l2_pinned) noexcept {
    if (has_l2_slot && l2_pinned) return ExpertUploadTier::PinnedL2;
    if (has_l2_slot) return ExpertUploadTier::PageableL2;
    return ExpertUploadTier::Store;
}

// Value metadata for eviction-aware L2 slab trimming and replacement.
struct PinL2SlabHeat {
    size_t index = 0;
    double heat = 0.0;
    bool is_replica = false;
    bool is_pinned = false;
    int count = 0;
};

// Select the lowest-value slab to evict under RAM pressure:
//   1. Prefer L1 replicas over true cold experts (replicas still live in VRAM).
//   2. When prefer_pageable is set, prefer pageable slabs only if no replica
//      needs dropping first (or within same replica class).
//   3. Prefer strictly lowest average heat.
//   4. Tie-break highest index (tail-first).
inline size_t pick_coldest_pin_l2_slab(std::span<const PinL2SlabHeat> slabs,
                                       bool prefer_pageable) noexcept {
    if (slabs.empty()) return std::numeric_limits<size_t>::max();
    size_t best = 0;
    const auto key = [prefer_pageable](const PinL2SlabHeat& s) noexcept {
        // Smaller tuple = better eviction victim.
        const int replica_rank = s.is_replica ? 0 : 1;
        const int pin_rank = prefer_pageable ? (s.is_pinned ? 1 : 0) : 0;
        return std::tuple{replica_rank, pin_rank, s.heat, -static_cast<ptrdiff_t>(s.index)};
    };
    auto best_key = key(slabs[0]);
    for (size_t i = 1; i < slabs.size(); ++i) {
        const auto cur_key = key(slabs[i]);
        if (cur_key < best_key) {
            best_key = cur_key;
            best = i;
        }
    }
    return slabs[best].index;
}

inline bool should_replace_cold_pin_l2_slab(double incoming_heat,
                                            double resident_slab_heat,
                                            double hysteresis = 1.25) noexcept {
    return incoming_heat > 0.0 && incoming_heat > resident_slab_heat * hysteresis;
}

// Pause background L2 Direct I/O while foreground prefill runs or foreground
// recently hit NVMe storage, avoiding bandwidth contention with user TTFT/decode.
inline bool should_pause_l2_background_io(bool prefill_active,
                                          int64_t now_ns,
                                          int64_t last_fg_io_ns,
                                          int64_t cooldown_ns) noexcept {
    if (prefill_active) return true;
    if (last_fg_io_ns > 0 && now_ns >= last_fg_io_ns && (now_ns - last_fg_io_ns) < cooldown_ns) {
        return true;
    }
    return false;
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

struct PinL2HostBudget {
    std::atomic<size_t> resident{0};
    // One OS free-memory reading includes overshoot from every pool's last
    // eviction. It cannot be spent again by any sibling on the next check.
    std::atomic<size_t> eviction_slack{0};
    // Incremented whenever any pool trims slabs so siblings re-baseline their
    // post_trim_avail_ instead of mistaking a sibling's trim for external RAM.
    std::atomic<uint64_t> trim_epoch{0};
    std::atomic<size_t> observed_tail{0};
    std::atomic<int> workers{0};
    std::mutex admission;
    // Serialize the final live probe + allocation across startup and refill.
    // Anonymous allocations need not fault pages in until packing is complete.
    std::mutex allocation;
    size_t pending_pageable = 0;
    size_t room_locked() const {
        const size_t free = available();
        return free > pending_pageable ? free - pending_pageable : 0;
    }
    bool wddm = false;
    // Keep startup, background admission and later recovery on the same
    // per-model memory probes. Production uses live OS and driver samples.
    static size_t live_nonlocal_room(int device, bool required);
    std::function<size_t()> available = query_host_available_memory_bytes;
    std::function<size_t(int, bool)> nonlocal_room = live_nonlocal_room;
    std::function<size_t()> pending_pins;
    size_t net_pin_room(size_t nonlocal_free) const {
        const auto pending = pending_pins ? pending_pins() : 0;
        const auto pins = cuda_pinned_host_usage();
        return pin_l2_room(nonlocal_free, pins.limit_bytes, pins.reserved_bytes, pending);
    }
    size_t pin_room(int device) const { return net_pin_room(nonlocal_room(device, wddm)); }
    std::function<cudaError_t(void*, size_t, unsigned)> register_pages = cuda_host_register;
    std::function<cudaError_t(void*)> unregister_pages = cuda_host_unregister;
};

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

    struct Slab {
        int slot_begin = 0;
        int count = 0;
        size_t allocation_bytes = 0;
        double avg_heat = 0.0;
        bool has_replica = false;
        // One allocation, three non-owning plane views. Keep registration
        // with the allocation so a move or a failed unpin cannot separate them.
        enum class Kind { cuda, pageable, registered };
        struct Free {
            Kind kind;
            void operator()(uint8_t* ptr) const noexcept;
        };
        std::unique_ptr<uint8_t, Free> backing{nullptr, Free{Kind::pageable}};
        uint8_t* gate_host = nullptr;
        uint8_t* up_host = nullptr;
        uint8_t* down_host = nullptr;
        Kind& kind() noexcept { return backing.get_deleter().kind; }
        bool pinned() const noexcept { return backing.get_deleter().kind != Kind::pageable; }
        bool registered() const noexcept { return backing.get_deleter().kind == Kind::registered; }
        bool allocate(size_t bytes, bool pin);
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
               size_t total_budget_cap_bytes = 0,
               PinL2Share share = {},
               std::shared_ptr<PinL2HostBudget> budget = {});

    void release();
    void observe_tail(int retained) noexcept;
    int retained_slots() const noexcept { return retained_slots_; }

    bool active() const noexcept {
        return active_.load(std::memory_order_acquire) && ready_slots_.load(std::memory_order_acquire) > 0;
    }

    bool enabled() const noexcept { return active_.load(std::memory_order_acquire); }
    bool packing() const noexcept { return packing_.load(std::memory_order_acquire); }
    void begin_foreground() noexcept { foreground_busy_.fetch_add(1, std::memory_order_release); }
    void end_foreground() noexcept { foreground_busy_.fetch_sub(1, std::memory_order_release); }
    void begin_foreground_prefill() noexcept { foreground_prefill_busy_.fetch_add(1, std::memory_order_release); }
    void end_foreground_prefill() noexcept { foreground_prefill_busy_.fetch_sub(1, std::memory_order_release); }
    void note_foreground_storage_read() noexcept;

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
        return active() && !packing() && fits_prefetched_window(budget_->available(), floor_bytes_, bytes);
    }
    int ready_slots() const noexcept { return ready_slots_.load(std::memory_order_acquire); }
    int target_slots() const noexcept { return target_slots_.load(std::memory_order_acquire); }
    size_t bytes_for_slots(int slots) const noexcept {
        return static_cast<size_t>(std::max(0, slots)) * (unit_gate_ + unit_up_ + unit_down_);
    }
    size_t target_bytes() const noexcept {
        return bytes_for_slots(target_slots());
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
        return s < slot_pinned_.size() && slot_pinned_[s].load(std::memory_order_acquire) != 0;
    }

    bool has(int pool_layer, int expert) const noexcept {
        return slot_of(pool_layer, expert) >= 0;
    }

    const uint8_t* ptr(int pool_layer, int expert, size_t plane,
                       size_t* slab_tail = nullptr, bool require_pinned = false) const noexcept {
        return slot_ptr(slot_of(pool_layer, expert), plane, slab_tail, require_pinned);
    }

    // Look up all planes of a leased DMA source by its physical slot, even
    // if a concurrent promotion has already retired its expert mapping.
    const uint8_t* slot_ptr(int32_t slot, size_t plane, size_t* slab_tail = nullptr,
                            bool require_pinned = true) const noexcept {
        if (slot < 0) return nullptr;
        const size_t s = static_cast<size_t>(slot);
        if (s >= slot_pinned_.size() || (require_pinned && !is_slot_pinned(slot))) return nullptr;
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
    int32_t acquire_swap_spare(int32_t victim_gid = -1) noexcept;
    void release_unused_swap_spare(int32_t slot) noexcept;
    uint8_t* writable_ptr(int32_t slot, size_t plane) noexcept;
    void commit_swap(int victim_pl, int victim_e, int32_t dst_slot,
                     int promo_pl, int promo_e, int32_t src_slot) noexcept;
    void reclaim_quarantined_spares(int32_t leased_slot = -1) noexcept;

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
    // Trim at physical slab boundaries. Explicit reserves, simulated pressure
    // and a low-memory notification take priority over the soft watermarks.
    enum class TrimOutcome { none, unpinned, evicted };
    size_t trim_if_pressured(size_t simulated_avail_bytes = 0, bool force_simulated = false,
                             TrimOutcome* outcome = nullptr);
    // Probe before synchronizing. Mutate only at the same quiescent boundaries
    // as trimming, using a fresh snapshot of L1 placement (including swaps).
    bool maintenance_due(bool during_decode = false) const;
    // In-place upgrades leave addresses and map entries stable. They never
    // need an upload fence; each slab is published only after registration.
    bool try_repin();
    bool refill(std::vector<PinL2Candidate> candidates);
    bool replace_cold_with_hot(std::vector<PinL2Candidate> candidates);

private:
    struct SlotRange {
        int begin = 0;
        int count = 0;
    };
    struct ReplacementJob {
        int slot_begin = 0;
        int count = 0;
        size_t slab_index = 0;
        std::vector<PinL2Candidate> cands;
    };
    void stop_worker();
    bool launch(std::vector<PinL2Candidate> candidates, Slab* upgrade = nullptr,
                std::optional<ReplacementJob> replace = std::nullopt);
    void register_slab(Slab& slab);
    void pack_replacement_slab(std::stop_token stop, ReplacementJob job);
    size_t victim_slab_index_locked(bool prefer_pageable) const noexcept;
    bool slab_busy_locked(const Slab& slab) const noexcept;
    void add_free_range_locked(int begin, int count);
    int take_free_range_locked(int& max_slots) noexcept;
    bool has_pageable_slab_locked() const noexcept;
    bool pin_room(size_t bytes) const;
    size_t refill_bytes(size_t available) const;
    void install_spares(Slab spare_slab);
    size_t allocate_spares(size_t slots, size_t pins, size_t missing_cold);
    bool spare_busy_locked() const;
    PinL2Pressure pressure_locked(size_t available, bool simulated) const;
    bool trim_due(size_t available, bool simulated, bool during_decode = false) const;
    void maybe_clear_eviction_guard(size_t available) const;
    void maybe_clear_eviction_guard_locked(size_t available) const;

    bool revoke_registration(Slab& slab);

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
    size_t reserve_bytes_ = 0;
    std::atomic<int> target_slots_{0};
    int pinned_slots_cap_ = 0;
    int capacity_slots_ = 0; // includes the spare allocation, excludes pointer metadata
    int candidate_count_ = 0;
    PinL2Share share_;
    int retained_slots_ = -1;
    size_t observed_tail_ = 0;
    size_t allocation_limit_ = 0; // immutable for the lifetime of each worker
    std::shared_ptr<PinL2HostBudget> budget_;
    std::vector<std::shared_ptr<const ExpertStore>> stores_;
    size_t retry_available_ = 0;
    size_t pin_failures_ = 0, pin_skip_ = 0;
    mutable size_t eviction_guard_ = 0;
    mutable size_t post_trim_avail_ = 0;
    mutable uint64_t last_seen_trim_epoch_ = 0;
    size_t resident_bytes_ = 0;  // includes plane padding and the swap allocation
    int slot_cursor_ = 0;        // bump allocator high-water mark inside [0, capacity_slots_)
    std::vector<SlotRange> free_ranges_;

    std::atomic<bool> active_{false};
    std::atomic<bool> packing_{false};
    // Written and queried by the model thread only, immutable for each job.
    std::vector<uint8_t> packing_targets_;
    std::atomic<int> foreground_busy_{0};
    std::atomic<int> foreground_prefill_busy_{0};
    std::atomic<int64_t> last_fg_io_ns_{0};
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
    std::vector<std::atomic<uint8_t>> slot_pinned_;
    // Number of subsequent slots in the same allocation, published with map_.
    static_assert(std::max(kSlabSlots, kTrickleSlabSlots) - 1 <= std::numeric_limits<uint8_t>::max());
    std::vector<uint8_t> slab_tail_;
    std::vector<int32_t> slot_to_gid_;
    std::jthread worker_;
};

#endif  // FUSIONRT_ENABLE_CUDA

}  // namespace fusionrt
