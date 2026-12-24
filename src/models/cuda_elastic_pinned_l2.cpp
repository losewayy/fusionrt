#include "cuda_elastic_pinned_l2.h"
#include "cuda_memory_budget.h"
#include "../core/elastic_working_set.h"
#include "../io/direct_mapped_reader.h"

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <syncstream>
#include <utility>

#ifdef _WIN32
#include <malloc.h>
#include <windows.h>
#endif

namespace fusionrt {
namespace {

struct SlabLayout {
    size_t gate_off = 0;
    size_t up_off = 0;
    size_t down_off = 0;
    size_t total_bytes = 0;
    bool valid = false;
};

SlabLayout compute_slab_layout(size_t count,
                               size_t unit_gate,
                               size_t unit_up,
                               size_t unit_down) noexcept {
    constexpr size_t kAlign = 64;
    auto align_up = [](size_t v, size_t& out) noexcept -> bool {
        if (v > std::numeric_limits<size_t>::max() - (kAlign - 1)) return false;
        out = (v + (kAlign - 1)) & ~(kAlign - 1);
        return true;
    };
    auto add_plane = [&](size_t unit_bytes, size_t& cursor, size_t& plane_off) noexcept -> bool {
        plane_off = cursor;
        if (unit_bytes == 0 || count == 0) return true;
        if (count > std::numeric_limits<size_t>::max() / unit_bytes) return false;
        size_t padded = 0;
        if (!align_up(count * unit_bytes, padded)) return false;
        if (cursor > std::numeric_limits<size_t>::max() - padded) return false;
        cursor += padded;
        return true;
    };

    SlabLayout out;
    size_t cursor = 0;
    if (!add_plane(unit_gate, cursor, out.gate_off)) return {};
    if (!add_plane(unit_up, cursor, out.up_off)) return {};
    if (!add_plane(unit_down, cursor, out.down_off)) return {};
    out.total_bytes = cursor;
    out.valid = (cursor > 0);
    return out;
}

bool fill_slab_single_alloc(ElasticPinnedL2::Slab& slab,
                            const SlabLayout& layout,
                            size_t unit_gate,
                            size_t unit_up,
                            size_t unit_down,
                            bool pin) {
    if (!layout.valid || !slab.allocate(layout.total_bytes, pin)) return false;
    if (unit_gate > 0) slab.gate_host = slab.backing.get() + layout.gate_off;
    if (unit_up > 0) slab.up_host = slab.backing.get() + layout.up_off;
    if (unit_down > 0) slab.down_host = slab.backing.get() + layout.down_off;
    return true;
}

void sort_candidates(std::vector<PinL2Candidate>& candidates) {
    // Priority order: cold experts (hottest first), then elastic tail,
    // then prefill-borrow tail (highest L1 slot first, matching borrow order).
    std::sort(candidates.begin(), candidates.end(), [](const PinL2Candidate& a, const PinL2Candidate& b) {
        if (a.tier != b.tier) return a.tier < b.tier;
        if (a.tier > 0 && a.l1_slot != b.l1_slot) return a.l1_slot > b.l1_slot;
        if (a.heat != b.heat) return a.heat > b.heat;
        return a.pl != b.pl ? a.pl < b.pl : a.e < b.e;
    });
}

void sort_locality_bands(std::vector<PinL2Candidate>& cands, size_t start_offset = 0) {
    // Preserve heat/tier priority across 256-slot bands while sorting each band
    // by (layer, expert) so NVMe reads become ascending sequential I/O.
    constexpr size_t kLocalityBand = 256;
    for (size_t off = start_offset; off < cands.size(); off += kLocalityBand) {
        const size_t end = std::min(cands.size(), off + kLocalityBand);
        std::sort(cands.begin() + static_cast<std::ptrdiff_t>(off),
                  cands.begin() + static_cast<std::ptrdiff_t>(end),
                  [](const PinL2Candidate& a, const PinL2Candidate& b) {
                      // Never sort L1 backups in front of cold experts: only
                      // the latter may use the lower pageable floor.
                      if (a.tier != b.tier) return a.tier < b.tier;
                      return a.pl != b.pl ? a.pl < b.pl : a.e < b.e;
                  });
    }
}

}  // namespace

size_t PinL2HostBudget::live_nonlocal_room(int device, bool required) {
    if (const auto nl = query_wddm_nonlocal_memory(device))
        return nl->budget - std::min(nl->budget, nl->usage);
    return required ? 0 : std::numeric_limits<size_t>::max();
}

void ElasticPinnedL2::start(int device_id,
                            int num_layers,
                            int num_experts,
                            size_t unit_gate,
                            size_t unit_up,
                            size_t unit_down,
                            int ram_reserve_mib,
                            std::vector<std::shared_ptr<const ExpertStore>> stores,
                            std::vector<PinL2Candidate> candidates,
                            size_t pinned_budget_cap_bytes,
                            size_t total_budget_cap_bytes,
                            PinL2Share share,
                            std::shared_ptr<PinL2HostBudget> budget) {
    release();
    const size_t unit = unit_gate + unit_up + unit_down;
    if (num_layers <= 0 || num_experts <= 0 || unit == 0 || candidates.empty()) return;

    // Upload pages are retired once by the loader, before it partitions RAM.
    // A per-pool trim here could evict a sibling's newly populated CPU tier.
    const size_t total_cap = total_budget_cap_bytes == 0 ? pinned_budget_cap_bytes : total_budget_cap_bytes;
    if (!budget) {
        budget = std::make_shared<PinL2HostBudget>();
        if (!share.all_cold && !share.all_tail) share = {total_cap, 0, total_cap, 0, total_cap};
    }
    const size_t avail = budget->available();
    floor_bytes_ = compute_pin_l2_floor_bytes(ram_reserve_mib);
    anon_floor_bytes_ = std::min(floor_bytes_, compute_pageable_l2_floor_bytes(ram_reserve_mib));
    reserve_bytes_ = static_cast<size_t>(std::max(0, ram_reserve_mib)) << 20;
    const PinL2TierBudgets tiers = pin_l2_tier_budgets(
        avail, floor_bytes_, anon_floor_bytes_, pinned_budget_cap_bytes, total_cap);
    // Reserve pointer indices only. Later layouts may borrow a different
    // pool; the initial worker still receives just its admitted byte share.
    const size_t total_gids = static_cast<size_t>(num_layers) * static_cast<size_t>(num_experts);
    const size_t capacity = std::min(share.user_cap / unit, total_gids + share.swap_wave);
    allocation_limit_ = share.bytes(share.user_cap);
    if (!capacity || allocation_limit_ < unit) return;
    capacity_slots_ = static_cast<int>(capacity);
    candidate_count_ = static_cast<int>(candidates.size());
    share_ = share;
    budget_ = std::move(budget);
    stores_ = std::move(stores);

    sort_candidates(candidates);

    device_id_ = device_id;
    num_layers_ = num_layers;
    E_ = num_experts;
    unit_gate_ = unit_gate;
    unit_up_ = unit_up;
    unit_down_ = unit_down;
    slot_cursor_ = 0;
    free_ranges_.clear();
    last_seen_trim_epoch_ = budget_->trim_epoch.load(std::memory_order_acquire);

    map_size_ = total_gids;
    packing_targets_.resize(total_gids);
    map_ = std::make_unique<std::atomic<int32_t>[]>(total_gids);
    for (size_t i = 0; i < total_gids; ++i) map_[i].store(-1, std::memory_order_relaxed);

    // Never resize these arrays after publication: CPU workers hold spans
    // and GPU DMA may still be reading an earlier slot during population.
    const size_t ptr_count = capacity + share_.swap_wave;
    gate_ptrs_.assign(ptr_count, nullptr);
    if (unit_up_ > 0) up_ptrs_.assign(ptr_count, nullptr);
    down_ptrs_.assign(ptr_count, nullptr);
    slot_pinned_ = std::vector<std::atomic<uint8_t>>(ptr_count);
    slab_tail_.assign(ptr_count, 0);
    slot_to_gid_.assign(ptr_count, -1);
    swap_free_slots_.clear();
    quarantine_spares_.clear();
    quarantine_demotions_.clear();
    const size_t pins = std::min(capacity, tiers.pinned_bytes / unit);
    const size_t slots = std::min(capacity, tiers.total_bytes / unit);
    const size_t spare_count = allocate_spares(slots, pins, share_.cold / unit);
    const size_t target = std::min(candidates.size(), slots - spare_count);
    candidates.resize(target);
    sort_locality_bands(candidates);
    target_slots_ = static_cast<int>(target);
    pinned_slots_cap_ = static_cast<int>(std::min(target, pins - spare_count));

    ready_slots_.store(0, std::memory_order_relaxed);
    active_.store(true, std::memory_order_release);

    const size_t planned_pinned_slots = static_cast<size_t>(pinned_slots_cap_) + static_cast<size_t>(spare_count);
    const size_t planned_anon_slots = target - static_cast<size_t>(pinned_slots_cap_);
    std::clog << "MoE elastic pinned L2: async target_slots=" << target
              << " target_mib=" << ((target * unit) >> 20)
              << " pinned_mib=" << ((planned_pinned_slots * unit) >> 20)
              << " cpu_l2_mib=" << ((planned_anon_slots * unit) >> 20)
              << " spare_slots=" << spare_count
              << " avail_mib=" << (avail >> 20)
              << " floor_mib=" << (floor_bytes_ >> 20)
              << " anon_floor_mib=" << (anon_floor_bytes_ >> 20) << '\n';

    // Populate slabs asynchronously on a dedicated low-contention background
    // thread so model load / cold TTFT pay zero stall and inference CPU workers
    // remain 100% uncontended.
    if (target) launch(std::move(candidates));
}

size_t ElasticPinnedL2::allocate_spares(size_t slots, size_t pins, size_t missing_cold) {
    // Repartition only our own empty startup grant. Never displace live
    // experts on refill, or turn complete cold coverage into partial coverage.
    const bool partial = !resident_bytes_ && share_.can_rotate_partial(slots, pins, missing_cold);
    if (partial) missing_cold = slots - share_.swap_wave;
    if (swap_spare_slab_.count || !share_.swap_slots(slots, pins, missing_cold)) return 0;
    std::lock_guard lock(budget_->allocation);
    const size_t unit = bytes_for_slots(1);
    const size_t avail = budget_->room_locked();
    // Startup workers have disjoint grants but can see a smaller live
    // window. Keep every pool's outstanding cold share ahead of staging.
    const size_t debt = share_.all_cold - std::min(share_.all_cold, budget_->resident.load());
    const size_t cold = partial ? 0 : std::max(missing_cold * unit, debt - std::min(debt, budget_->pending_pageable));
    const size_t free = avail - std::min(avail, floor_bytes_);
    if (free <= cold) return 0;
    const auto page = cuda_host_page_span(1);
    const auto surplus = free - cold;
    const auto grant = allocation_limit_ - std::min(allocation_limit_, resident_bytes_);
    if (grant / unit <= missing_cold) return 0;
    const auto room = std::min(page ? surplus - surplus % page : 0, grant - missing_cold * unit);
    const auto physical = std::min(free, budget_->pin_room(device_id_));
    const auto pin_bytes = page ? physical - physical % page : 0;
    const auto count = share_.swap_slots(slots, std::min(pins, pin_bytes / unit), missing_cold);
    for (size_t n = std::min(count, room / unit); n; --n) {
        const auto layout = compute_slab_layout(n, unit_gate_, unit_up_, unit_down_);
        if (!layout.valid || layout.total_bytes > pin_bytes || layout.total_bytes > room) continue;
        Slab slab;
        if (!fill_slab_single_alloc(slab, layout, unit_gate_, unit_up_, unit_down_, true)) break;
        slab.count = static_cast<int>(n);
        install_spares(std::move(slab));
        return n;
    }
    return 0;
}

void ElasticPinnedL2::install_spares(Slab spare_slab) {
    const int spare_count = spare_slab.count;
    swap_free_slots_.reserve(static_cast<size_t>(spare_count));
    spare_slab.slot_begin = capacity_slots_;
    for (int i = 0; i < spare_count; ++i) {
        const size_t s = static_cast<size_t>(capacity_slots_) + static_cast<size_t>(i);
        if (unit_gate_ > 0) gate_ptrs_[s] = spare_slab.gate_host + static_cast<size_t>(i) * unit_gate_;
        if (unit_up_ > 0) up_ptrs_[s] = spare_slab.up_host + static_cast<size_t>(i) * unit_up_;
        if (unit_down_ > 0) down_ptrs_[s] = spare_slab.down_host + static_cast<size_t>(i) * unit_down_;
        slot_pinned_[s] = 1;
        slab_tail_[s] = 0;  // Unordered victims are never a contiguous expert run.
        slot_to_gid_[s] = -1;
    }
    for (int i = spare_count - 1; i >= 0; --i) {
        swap_free_slots_.push_back(static_cast<int32_t>(static_cast<size_t>(capacity_slots_) + static_cast<size_t>(i)));
    }
    swap_spare_slab_ = std::move(spare_slab);
    resident_bytes_ += swap_spare_slab_.allocation_bytes;
    budget_->resident.fetch_add(swap_spare_slab_.allocation_bytes);
}

bool ElasticPinnedL2::launch(std::vector<PinL2Candidate> candidates, Slab* upgrade,
                             std::optional<ReplacementJob> replace) {
    const bool is_replace = replace.has_value();
    // Upgrades and replacements modify existing slabs. A refill publishes
    // only its own destinations, so unrelated evictions can still swap back.
    std::fill(packing_targets_.begin(), packing_targets_.end(), upgrade || is_replace);
    for (const auto& c : candidates) {
        if (c.pl < 0 || c.pl >= num_layers_ || c.e < 0 || c.e >= E_) continue;
        packing_targets_[static_cast<size_t>(c.pl) * E_ + c.e] = 1;
    }
    target_slots_.store((upgrade || is_replace) ? ready_slots() : (ready_slots() + static_cast<int>(candidates.size())),
                        std::memory_order_release);
    budget_->workers.fetch_add(1);
    packing_.store(true, std::memory_order_release);
    const auto finish = [this](std::exception_ptr error = {}) noexcept {
        if (error) {
            // Unpublished experts still have their immutable backing. Do not
            // allocate a log buffer on a memory-pressure failure.
            try {
                std::rethrow_exception(error);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "MoE elastic L2 worker failed; keeping published slots: %s\n", e.what());
            } catch (...) {
                std::fputs("MoE elastic L2 worker failed; keeping published slots\n", stderr);
            }
        }
        target_slots_.store(ready_slots(), std::memory_order_release);
        budget_->workers.fetch_sub(1);
        packing_.store(false, std::memory_order_release);
    };
    try {
        worker_ = std::jthread([this, finish, upgrade, rep = std::move(replace),
                                cands = std::move(candidates)](std::stop_token stop) mutable {
            try {
                if (rep.has_value()) pack_replacement_slab(stop, std::move(*rep));
                else if (!upgrade) populate_loop(stop, stores_, std::move(cands));
                else if (!stop.stop_requested()) register_slab(*upgrade);
            } catch (...) {
                return finish(std::current_exception());
            }
            finish();
        });
    } catch (...) {
        finish(std::current_exception());
        return false;
    }
    return true;
}

void ElasticPinnedL2::note_foreground_storage_read() noexcept {
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    last_fg_io_ns_.store(ns, std::memory_order_release);
}

void ElasticPinnedL2::release() {
    stop_worker();
    packing_.store(false, std::memory_order_release);
    active_.store(false, std::memory_order_release);
    if (map_) {
        for (size_t i = 0; i < map_size_; ++i) map_[i].store(-1, std::memory_order_relaxed);
    }
    std::lock_guard lock(mu_);
    if (budget_) {
        budget_->resident.fetch_sub(resident_bytes_);
        budget_->observed_tail.fetch_sub(observed_tail_);
        budget_->eviction_slack.fetch_sub(eviction_guard_);
    }
    retained_slots_ = -1;
    observed_tail_ = 0;
    resident_bytes_ = 0;
    budget_.reset();
    capacity_slots_ = 0;
    pin_failures_ = pin_skip_ = 0;
    stores_.clear();
    retry_available_ = 0;
    eviction_guard_ = 0;
    post_trim_avail_ = 0;
    last_seen_trim_epoch_ = 0;
    slot_cursor_ = 0;
    free_ranges_.clear();
    foreground_prefill_busy_.store(0, std::memory_order_relaxed);
    last_fg_io_ns_.store(0, std::memory_order_relaxed);
    slabs_.clear();
    swap_spare_slab_ = {};
    swap_free_slots_.clear();
    quarantine_spares_.clear();
    quarantine_demotions_.clear();
    gate_ptrs_.clear();
    up_ptrs_.clear();
    down_ptrs_.clear();
    slot_pinned_.clear();
    slab_tail_.clear();
    slot_to_gid_.clear();
    map_.reset();
    map_size_ = 0;
    ready_slots_.store(0, std::memory_order_relaxed);
    target_slots_ = 0;
    pinned_slots_cap_ = 0;
}

int32_t ElasticPinnedL2::acquire_swap_spare(int32_t victim_gid) noexcept {
    if (!enabled()) return -1;
    std::lock_guard lock(mu_);
    if (swap_free_slots_.empty()) return -1;
    if (victim_gid >= 0) {
        const auto gid = static_cast<size_t>(victim_gid);
        if (gid >= map_size_ || (packing() && packing_targets_[gid]) ||
            map_[gid].load(std::memory_order_acquire) >= 0) return -1;
    } else if (packing()) {
        return -1;
    }
    const int32_t slot = swap_free_slots_.back();
    swap_free_slots_.pop_back();
    return slot;
}

void ElasticPinnedL2::release_unused_swap_spare(int32_t slot) noexcept {
    if (slot < 0) return;
    std::lock_guard lock(mu_);
    const size_t s = static_cast<size_t>(slot);
    if (s < slot_pinned_.size() && slot_pinned_[s] != 0) {
        swap_free_slots_.push_back(slot);
    }
}

uint8_t* ElasticPinnedL2::writable_ptr(int32_t slot, size_t plane) noexcept {
    if (slot < 0) return nullptr;
    const size_t s = static_cast<size_t>(slot);
    if (s >= slot_pinned_.size() || slot_pinned_[s] == 0) return nullptr;
    if (plane == 0) return s < gate_ptrs_.size() ? const_cast<uint8_t*>(gate_ptrs_[s]) : nullptr;
    if (plane == 1) return s < up_ptrs_.size() ? const_cast<uint8_t*>(up_ptrs_[s]) : nullptr;
    if (plane == 2) return s < down_ptrs_.size() ? const_cast<uint8_t*>(down_ptrs_[s]) : nullptr;
    return nullptr;
}

void ElasticPinnedL2::commit_swap(int victim_pl, int victim_e, int32_t dst_slot,
                                  int promo_pl, int promo_e, int32_t src_slot) noexcept {
    if (!active_.load(std::memory_order_acquire) || !map_) return;
    std::lock_guard lock(mu_);
    int32_t mapped_v_gid = -1;
    if (victim_pl >= 0 && victim_pl < num_layers_ && victim_e >= 0 && victim_e < E_ && dst_slot >= 0) {
        const size_t v_gid = static_cast<size_t>(victim_pl) * static_cast<size_t>(E_) + static_cast<size_t>(victim_e);
        const size_t d = static_cast<size_t>(dst_slot);
        if (v_gid < map_size_ && d < slot_to_gid_.size()) {
            slot_to_gid_[d] = static_cast<int32_t>(v_gid);
            if (d < slab_tail_.size()) slab_tail_[d] = 0;
            map_[v_gid].store(dst_slot, std::memory_order_release);
            mapped_v_gid = static_cast<int32_t>(v_gid);
        }
    }
    if (promo_pl >= 0 && promo_pl < num_layers_ && promo_e >= 0 && promo_e < E_ && src_slot >= 0) {
        const size_t p_gid = static_cast<size_t>(promo_pl) * static_cast<size_t>(E_) + static_cast<size_t>(promo_e);
        const size_t s = static_cast<size_t>(src_slot);
        if (p_gid < map_size_ && s < slot_to_gid_.size() &&
            map_[p_gid].load(std::memory_order_relaxed) == src_slot) {
            map_[p_gid].store(-1, std::memory_order_release);
            slot_to_gid_[s] = -1;
            if (s < slab_tail_.size()) slab_tail_[s] = 0;
            if (s < slot_pinned_.size() && slot_pinned_[s] != 0) {
                quarantine_spares_.push_back(src_slot);
            } else if (mapped_v_gid >= 0 && dst_slot >= 0) {
                // Anonymous CPU-L2 slot: keep victim live in pinned dst_slot until
                // the next quiescent step boundary, then copy dst->src and recycle
                // the DMA-pinned dst_slot back to swap_free_slots_.
                quarantine_demotions_.push_back({dst_slot, src_slot, mapped_v_gid});
            }
        }
    }
}

void ElasticPinnedL2::reclaim_quarantined_spares(int32_t leased_slot) noexcept {
    std::lock_guard lock(mu_);
    // A prefetch can lease the pinned victim of a pending demotion after
    // publication. Keep that slot out of the D2H free list until its copy
    // completes; the maintenance path already drains the copy stream.
    if (leased_slot >= 0 &&
        (std::find(quarantine_spares_.begin(), quarantine_spares_.end(), leased_slot) != quarantine_spares_.end() ||
         std::any_of(quarantine_demotions_.begin(), quarantine_demotions_.end(),
                     [&](const auto& dem) { return dem.pinned_slot == leased_slot; }))) return;
    if (!quarantine_spares_.empty()) {
        swap_free_slots_.insert(swap_free_slots_.end(), quarantine_spares_.begin(), quarantine_spares_.end());
        quarantine_spares_.clear();
    }
    if (!quarantine_demotions_.empty()) {
        for (const auto& dem : quarantine_demotions_) {
            const size_t d = static_cast<size_t>(dem.pinned_slot);
            const size_t s = static_cast<size_t>(dem.anon_slot);
            const size_t gid = static_cast<size_t>(dem.gid);
            if (dem.pinned_slot < 0 || dem.anon_slot < 0 || dem.gid < 0 ||
                gid >= map_size_ || d >= slot_to_gid_.size() || s >= slot_to_gid_.size()) {
                continue;
            }
            if (map_[gid].load(std::memory_order_relaxed) != dem.pinned_slot ||
                slot_to_gid_[d] != dem.gid) {
                continue;
            }
            if ((unit_gate_ > 0 && (!gate_ptrs_[d] || !gate_ptrs_[s])) ||
                (unit_up_ > 0 && (!up_ptrs_[d] || !up_ptrs_[s])) ||
                (unit_down_ > 0 && (!down_ptrs_[d] || !down_ptrs_[s]))) {
                continue;
            }
            if (unit_gate_ > 0) std::memcpy(const_cast<uint8_t*>(gate_ptrs_[s]), gate_ptrs_[d], unit_gate_);
            if (unit_up_ > 0) std::memcpy(const_cast<uint8_t*>(up_ptrs_[s]), up_ptrs_[d], unit_up_);
            if (unit_down_ > 0) std::memcpy(const_cast<uint8_t*>(down_ptrs_[s]), down_ptrs_[d], unit_down_);
            slot_to_gid_[s] = dem.gid;
            if (s < slab_tail_.size()) slab_tail_[s] = 0;
            map_[gid].store(dem.anon_slot, std::memory_order_release);
            slot_to_gid_[d] = -1;
            if (d < slot_pinned_.size() && slot_pinned_[d] != 0) {
                swap_free_slots_.push_back(dem.pinned_slot);
            }
        }
        quarantine_demotions_.clear();
    }
}

void ElasticPinnedL2::observe_tail(int retained) noexcept {
    if (!enabled() || retained < 0 || retained == retained_slots_ ||
        static_cast<size_t>(retained) > map_size_) return;
    // Model-thread metadata only. Never stop a startup worker or change its
    // grant. The next ordinary refill samples all donors in the same budget.
    retained_slots_ = retained;
    candidate_count_ = static_cast<int>(map_size_) - retained;
    const size_t desired = bytes_for_slots(candidate_count_);
    const size_t extra = desired - std::min(desired, share_.cold + share_.tail);
    if (extra > observed_tail_) budget_->observed_tail.fetch_add(extra - observed_tail_);
    if (extra < observed_tail_) budget_->observed_tail.fetch_sub(observed_tail_ - extra);
    observed_tail_ = extra;
}

size_t ElasticPinnedL2::refill_bytes(size_t available) const {
    if (packing() || budget_->workers.load() || available < retry_available_) return 0;
    const int ready = ready_slots();
    const int held = ready + swap_spare_slab_.count;
    if (capacity_slots_ <= held) return 0;
    const bool spare_only = candidate_count_ <= ready;
    if (spare_only && (!share_.swap_wave || swap_spare_slab_.count || pin_skip_ ||
                       slabs_.empty() || has_pageable_slab_locked())) return 0;
    const auto live = share_.observed(observed_tail_, budget_->observed_tail.load());
    const size_t bytes = pin_l2_refill_bytes(live, available, floor_bytes_, anon_floor_bytes_,
        budget_->eviction_slack.load(), budget_->resident.load(), resident_bytes_);
    if (bytes < bytes_for_slots(1)) return 0;
    if (spare_only) {
        const auto one = compute_slab_layout(1, unit_gate_, unit_up_, unit_down_);
        if (!one.valid || one.total_bytes > bytes || !pin_room(cuda_host_page_span(one.total_bytes))) return 0;
    }
    return std::min(bytes, bytes_for_slots(capacity_slots_ - held));
}

PinL2Pressure ElasticPinnedL2::pressure_locked(size_t available, bool simulated) const {
    bool healthy = false;
#ifdef _WIN32
    healthy = !simulated && elastic_host::host_memory_healthy();
#else
    (void)simulated;
#endif
    const size_t idx = victim_slab_index_locked(available >= anon_floor_bytes_);
    const bool victim_pinned = idx < slabs_.size() ? slabs_[idx].pinned() : true;
    return pin_l2_pressure(available, floor_bytes_, anon_floor_bytes_, reserve_bytes_,
                           victim_pinned, healthy);
}

bool ElasticPinnedL2::has_pageable_slab_locked() const noexcept {
    return std::ranges::any_of(slabs_, [](const Slab& s) { return !s.pinned(); });
}

size_t ElasticPinnedL2::victim_slab_index_locked(bool prefer_pageable) const noexcept {
    if (slabs_.empty()) return std::numeric_limits<size_t>::max();
    std::vector<PinL2SlabHeat> meta;
    meta.reserve(slabs_.size());
    for (size_t i = 0; i < slabs_.size(); ++i) {
        const auto& s = slabs_[i];
        meta.push_back({i, s.avg_heat, s.has_replica, s.pinned(), s.count});
    }
    return pick_coldest_pin_l2_slab(meta, prefer_pageable);
}

bool ElasticPinnedL2::slab_busy_locked(const Slab& slab) const noexcept {
    const int begin = slab.slot_begin;
    const int end = slab.slot_begin + slab.count;
    return std::any_of(quarantine_demotions_.begin(), quarantine_demotions_.end(),
                       [begin, end](const PendingDemotion& dem) {
                           return dem.anon_slot >= begin && dem.anon_slot < end;
                       });
}

void ElasticPinnedL2::add_free_range_locked(int begin, int count) {
    if (count <= 0) return;
    free_ranges_.push_back({begin, count});
    std::sort(free_ranges_.begin(), free_ranges_.end(),
              [](const SlotRange& a, const SlotRange& b) { return a.begin < b.begin; });
    std::vector<SlotRange> merged;
    merged.reserve(free_ranges_.size());
    for (const auto& r : free_ranges_) {
        if (!merged.empty() && merged.back().begin + merged.back().count == r.begin) {
            merged.back().count += r.count;
        } else {
            merged.push_back(r);
        }
    }
    while (!merged.empty() && merged.back().begin + merged.back().count >= slot_cursor_) {
        slot_cursor_ = std::min(slot_cursor_, merged.back().begin);
        merged.pop_back();
    }
    free_ranges_ = std::move(merged);
}

int ElasticPinnedL2::take_free_range_locked(int& max_slots) noexcept {
    if (max_slots <= 0) return -1;
    if (!free_ranges_.empty()) {
        auto r = free_ranges_.front();
        free_ranges_.erase(free_ranges_.begin());
        if (r.count > max_slots) {
            free_ranges_.insert(free_ranges_.begin(), {r.begin + max_slots, r.count - max_slots});
        } else {
            max_slots = r.count;
        }
        return r.begin;
    }
    if (slot_cursor_ >= capacity_slots_) return -1;
    max_slots = std::min(max_slots, capacity_slots_ - slot_cursor_);
    const int begin = slot_cursor_;
    slot_cursor_ += max_slots;
    return begin;
}

bool ElasticPinnedL2::trim_due(size_t available, bool simulated, bool during_decode) const {
    if ((!simulated && !available) || available >= floor_bytes_) return false;
    std::lock_guard lock(mu_);
    if (slabs_.empty() && (!swap_spare_slab_.count || spare_busy_locked())) return false;
    const size_t idx = victim_slab_index_locked(available >= anon_floor_bytes_);
    const auto& victim = idx < slabs_.size() ? slabs_[idx] : swap_spare_slab_;
    if (!victim.pinned() && available >= anon_floor_bytes_) return false;
    const auto pressure = pressure_locked(available, simulated);
    if (during_decode && pressure.can_defer_during_decode(victim.allocation_bytes)) return false;
    // Revoke a reversible registration before considering eviction.
    if (victim.registered() && available >= anon_floor_bytes_) {
        const auto begin = slot_to_gid_.begin() + victim.slot_begin;
        if (std::all_of(begin, begin + victim.count, [](int gid) { return gid >= 0; })) return true;
    }
    return pressure.release(victim.allocation_bytes);
}

void ElasticPinnedL2::maybe_clear_eviction_guard_locked(size_t available) const {
    if (!budget_) return;
    const uint64_t cur_epoch = budget_->trim_epoch.load(std::memory_order_acquire);
    if (eviction_guard_ == 0) {
        last_seen_trim_epoch_ = cur_epoch;
        return;
    }
    const size_t min_hysteresis = bytes_for_slots(kTrickleSlabSlots);
    if (!pin_l2_eviction_guard_recovered_with_epoch(available, floor_bytes_, post_trim_avail_,
                                                    eviction_guard_, min_hysteresis,
                                                    cur_epoch, last_seen_trim_epoch_)) {
        return;
    }
    budget_->eviction_slack.fetch_sub(eviction_guard_);
    eviction_guard_ = 0;
    post_trim_avail_ = 0;
}

void ElasticPinnedL2::maybe_clear_eviction_guard(size_t available) const {
    if (!budget_) return;
    std::lock_guard lock(mu_);
    maybe_clear_eviction_guard_locked(available);
}

bool ElasticPinnedL2::maintenance_due(bool during_decode) const {
    if (!enabled()) return false;
    const size_t available = budget_->available();
    if (!available) return false;
    maybe_clear_eviction_guard(available);
    return trim_due(available, false, during_decode) || refill_bytes(available);
}

bool ElasticPinnedL2::refill(std::vector<PinL2Candidate> candidates) {
    if (!enabled() || packing()) return false;
    // Startup workers have disjoint shares. Refill workers sample actual
    // remaining RAM and WDDM room, so admit only one per model at a time.
    std::unique_lock admission(budget_->admission, std::try_to_lock);
    if (!admission) return false;
    const size_t avail = budget_->available();
    if (avail) maybe_clear_eviction_guard(avail);
    const size_t grant = refill_bytes(avail);
    if (!grant) return false;
    stop_worker();
    allocation_limit_ = resident_bytes_ + grant;
    size_t slots = grant / bytes_for_slots(1);
    const size_t ready = static_cast<size_t>(ready_slots());
    std::erase_if(candidates, [this](const PinL2Candidate& c) {
        return has(c.pl, c.e) || c.pl < 0 || static_cast<size_t>(c.pl) >= stores_.size() ||
               !stores_[static_cast<size_t>(c.pl)] || c.e < 0 || c.e >= E_;
    });
    sort_candidates(candidates);
    // Existing mapped victims in the spare allocation are also hits; never
    // repack them, even if they were absent from the original cold list.
    candidate_count_ = static_cast<int>(ready + candidates.size());
    const size_t unit = bytes_for_slots(1);
    // Cold-only growth may consume the lower pageable allowance. Do not
    // turn that allowance into freshly pinned slots near the upper watermark.
    const size_t pin_room_with_guard = avail > floor_bytes_ ? avail - floor_bytes_ : 0;
    const auto slack = budget_->eviction_slack.load();
    size_t pin_room = pin_room_with_guard > slack ? pin_room_with_guard - slack : 0;
    if (has_pageable_slab_locked()) pin_room = 0;
    if (pin_room) pin_room = std::min(pin_room, budget_->pin_room(device_id_));
    size_t pins = std::min(slots, pin_room / unit);
    const size_t missing_cold = std::ranges::count(candidates, 0, &PinL2Candidate::tier);
    const size_t spare_count = allocate_spares(slots, pins, missing_cold);
    if (candidates.empty() || slots == spare_count) {
        if (!spare_count && !slabs_.empty() && !has_pageable_slab_locked()) {
            // Avoid repeatedly fencing a full cache if the allocation
            // refused a seemingly sufficient grant. Share repin backoff.
            pin_failures_ = std::min(slabs_.size(), 2 * pin_failures_ + 1);
            pin_skip_ = pin_failures_;
        }
        return spare_count != 0;
    }
    pins -= spare_count;
    slots -= spare_count;
    slots = std::min(slots, candidates.size());
    pinned_slots_cap_ = static_cast<int>(ready + std::min(slots, pins));
    candidates.resize(slots);
    sort_locality_bands(candidates);
    retry_available_ = 0;
    return launch(std::move(candidates));
}

bool ElasticPinnedL2::replace_cold_with_hot(std::vector<PinL2Candidate> candidates) {
    if (!enabled() || packing() || budget_->workers.load()) return false;
    if (foreground_busy_.load(std::memory_order_acquire) > 0 ||
        foreground_prefill_busy_.load(std::memory_order_acquire) > 0) return false;
    std::erase_if(candidates, [this](const PinL2Candidate& c) {
        return c.tier != 0 || has(c.pl, c.e) || c.pl < 0 ||
               static_cast<size_t>(c.pl) >= stores_.size() ||
               !stores_[static_cast<size_t>(c.pl)] || c.e < 0 || c.e >= E_;
    });
    if (candidates.empty()) return false;
    std::sort(candidates.begin(), candidates.end(), [](const PinL2Candidate& a, const PinL2Candidate& b) {
        if (a.heat != b.heat) return a.heat > b.heat;
        return a.pl != b.pl ? a.pl < b.pl : a.e < b.e;
    });

    std::unique_lock admission(budget_->admission, std::try_to_lock);
    if (!admission) return false;
    stop_worker();

    ReplacementJob job;
    {
        std::lock_guard lock(mu_);
        if (slabs_.empty()) return false;
        const size_t victim_idx = victim_slab_index_locked(false);
        if (victim_idx >= slabs_.size()) return false;
        auto& victim = slabs_[victim_idx];
        if (victim.count <= 0 || slab_busy_locked(victim)) return false;
        const size_t take = std::min(candidates.size(), static_cast<size_t>(victim.count));
        double sum_heat = 0.0;
        for (size_t i = 0; i < take; ++i) sum_heat += candidates[i].heat;
        const double incoming_avg = sum_heat / static_cast<double>(victim.count);
        if (!victim.has_replica && !should_replace_cold_pin_l2_slab(incoming_avg, victim.avg_heat)) {
            return false;
        }
        if (victim.has_replica && !(incoming_avg > 0.0)) {
            return false;
        }
        // Unmap victim's old gids cleanly before launching background pack.
        for (int i = 0; i < victim.count; ++i) {
            const size_t s = static_cast<size_t>(victim.slot_begin + i);
            if (s < slot_to_gid_.size() && slot_to_gid_[s] >= 0) {
                const size_t idx = static_cast<size_t>(slot_to_gid_[s]);
                if (idx < map_size_) map_[idx].store(-1, std::memory_order_release);
                slot_to_gid_[s] = -1;
            }
            if (s < slab_tail_.size()) slab_tail_[s] = 0;
        }
        ready_slots_.fetch_sub(victim.count, std::memory_order_release);
        victim.avg_heat = incoming_avg;
        victim.has_replica = false;
        job.slot_begin = victim.slot_begin;
        job.count = static_cast<int>(take);
        job.slab_index = victim_idx;
        job.cands.assign(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(take));
        sort_locality_bands(job.cands);
    }
    return launch({}, nullptr, std::move(job));
}

bool ElasticPinnedL2::spare_busy_locked() const {
    // A checked-out D2H destination is neither mapped nor on the free list.
    // Keep the entire allocation until the owner commits or returns it.
    for (int32_t s = capacity_slots_; s < capacity_slots_ + swap_spare_slab_.count; ++s) {
        if (slot_to_gid_[s] < 0 &&
            std::find(swap_free_slots_.begin(), swap_free_slots_.end(), s) == swap_free_slots_.end()) return true;
    }
    return false;
}

size_t ElasticPinnedL2::trim_if_pressured(size_t simulated_avail_bytes, bool force_simulated,
                                          TrimOutcome* outcome) {
    if (outcome) *outcome = TrimOutcome::none;
    if (!enabled()) return 0;
    size_t avail = force_simulated ? simulated_avail_bytes : budget_->available();
    if (avail) maybe_clear_eviction_guard(avail);
    if (!trim_due(avail, force_simulated)) return 0;

    if (!force_simulated) {
        // Before destroying pinned/pageable L2 expert slabs, retire clean
        // read-only file-backed mappings (e.g. PLE table / model mmaps faulted
        // into the active working set during a 1M prefill) back to Standby so
        // ullAvailPhys reflects real host pressure rather than stale mmap pages.
#ifdef _WIN32
        (void)elastic_host::retire_registered_readonly_views();
        avail = budget_->available();
        if (avail) maybe_clear_eviction_guard(avail);
        if (!trim_due(avail, false)) return 0;
#endif
        elastic_host::reclaim_after_inference_phase();
        avail = budget_->available();
        if (avail) maybe_clear_eviction_guard(avail);
        if (!trim_due(avail, false)) return 0;
    }

    // Stop background population before mutating slabs_ so no new slabs are pushed.
    stop_worker();
    packing_.store(false, std::memory_order_release);

    if (!force_simulated) {
        avail = budget_->available();
        if (avail) maybe_clear_eviction_guard(avail);
        if (!avail || avail >= floor_bytes_) return 0;
    }
    std::lock_guard lock(mu_);
    // An upgraded coldest/eligible slab already has its own pageable storage. Drop the
    // registration alone when that suffices. A hole may still be serving
    // as an exclusive swap destination, so never reclassify such a slab.
    if (!slabs_.empty() && avail >= anon_floor_bytes_) {
        const size_t reg_idx = victim_slab_index_locked(true);
        if (reg_idx < slabs_.size() && slabs_[reg_idx].registered()) {
            auto& victim = slabs_[reg_idx];
            const auto begin = slot_to_gid_.begin() + victim.slot_begin;
            if (std::all_of(begin, begin + victim.count, [](int gid) { return gid >= 0; })) {
                if (!revoke_registration(victim)) return 0;
                for (int i = 0; i < victim.count; ++i)
                    slot_pinned_[static_cast<size_t>(victim.slot_begin + i)].store(0, std::memory_order_release);
                if (outcome) *outcome = TrimOutcome::unpinned;
                return 0;
            }
        }
    }
    const auto pressure = pressure_locked(avail, force_simulated);
    const size_t active_floor = pressure.floor;
    const size_t deficit = pressure.deficit();
    if (!deficit) return 0;
    size_t freed_bytes = 0;
    int freed_slabs = 0;
    while (freed_bytes < deficit) {
        const size_t victim_idx = victim_slab_index_locked(avail >= anon_floor_bytes_);
        const bool spare = (victim_idx >= slabs_.size());
        if (spare && (!swap_spare_slab_.count || spare_busy_locked())) break;
        Slab& tail = spare ? swap_spare_slab_ : slabs_[victim_idx];
        if (!pressure.release(tail.allocation_bytes, freed_bytes)) break;
        // Keep the mapping, accounting and storage together if the driver
        // refuses to release the registration. A later trim can retry.
        if (!revoke_registration(tail)) break;
        const int begin = tail.slot_begin;
        const int end = tail.slot_begin + tail.count;
        const auto in_tail = [begin, end](int32_t slot) { return slot >= begin && slot < end; };
        std::erase_if(swap_free_slots_, in_tail);
        std::erase_if(quarantine_spares_, in_tail);
        std::erase_if(quarantine_demotions_, [&](const PendingDemotion& dem) {
            if (!in_tail(dem.anon_slot) && !in_tail(dem.pinned_slot)) return false;
            if (dem.pinned_slot >= 0 && !in_tail(dem.pinned_slot)) {
                const size_t d = static_cast<size_t>(dem.pinned_slot);
                const size_t gid = static_cast<size_t>(dem.gid);
                if (dem.gid >= 0 && gid < map_size_ && d < slot_to_gid_.size() &&
                    map_[gid].load(std::memory_order_relaxed) == dem.pinned_slot &&
                    slot_to_gid_[d] == dem.gid) {
                    map_[gid].store(-1, std::memory_order_release);
                    slot_to_gid_[d] = -1;
                    if (d < slot_pinned_.size() && slot_pinned_[d] != 0) {
                        swap_free_slots_.push_back(dem.pinned_slot);
                    }
                }
            }
            return true;
        });
        for (int i = 0; i < tail.count; ++i) {
            const size_t s = static_cast<size_t>(begin + i);
            if (s < slot_to_gid_.size() && slot_to_gid_[s] >= 0) {
                const size_t idx = static_cast<size_t>(slot_to_gid_[s]);
                if (idx < map_size_) map_[idx].store(-1, std::memory_order_release);
                slot_to_gid_[s] = -1;
            }
            if (s < gate_ptrs_.size()) gate_ptrs_[s] = nullptr;
            if (s < up_ptrs_.size()) up_ptrs_[s] = nullptr;
            if (s < down_ptrs_.size()) down_ptrs_[s] = nullptr;
            if (s < slot_pinned_.size()) slot_pinned_[s] = 0;
            if (s < slab_tail_.size()) slab_tail_[s] = 0;
        }
        const size_t slab_bytes = tail.allocation_bytes;
        const int slab_count = tail.count;
        if (spare) {
            swap_spare_slab_ = {};
        } else {
            ready_slots_.fetch_sub(slab_count, std::memory_order_release);
            slabs_.erase(slabs_.begin() + static_cast<std::ptrdiff_t>(victim_idx));
            add_free_range_locked(begin, slab_count);
        }
        freed_bytes += slab_bytes;
        ++freed_slabs;
    }
    if (freed_slabs > 0) {
        resident_bytes_ -= freed_bytes;
        budget_->resident.fetch_sub(freed_bytes);
        // Bump shared trim_epoch so sibling pools re-baseline post_trim_avail_
        // instead of clearing their eviction_guard_ on our released RAM.
        const uint64_t new_epoch = budget_->trim_epoch.fetch_add(1, std::memory_order_acq_rel) + 1;
        last_seen_trim_epoch_ = new_epoch;
        // An increase by exactly this overshoot is not new external RAM.
        // Keep it across partial refills so one successful allocation cannot
        // trigger a second transfer funded by the preceding eviction.
        const auto slack = freed_bytes > deficit ? freed_bytes - deficit : 0;
        if (slack > eviction_guard_) budget_->eviction_slack.fetch_add(slack - eviction_guard_);
        if (slack < eviction_guard_) budget_->eviction_slack.fetch_sub(eviction_guard_ - slack);
        eviction_guard_ = slack;
        post_trim_avail_ = freed_bytes > std::numeric_limits<size_t>::max() - avail
            ? std::numeric_limits<size_t>::max()
            : avail + freed_bytes;
        retry_available_ = 0;
        if (outcome) *outcome = TrimOutcome::evicted;
        target_slots_.store(ready_slots(), std::memory_order_release);
        std::clog << "MoE elastic pinned L2 trim: freed_slabs=" << freed_slabs
                  << " freed_mib=" << (freed_bytes >> 20)
                  << " remaining_slots=" << ready_slots_.load(std::memory_order_relaxed)
                  << " avail_mib=" << (avail >> 20)
                  << " active_floor_mib=" << (active_floor >> 20)
                  << " floor_mib=" << (floor_bytes_ >> 20)
                  << " anon_floor_mib=" << (anon_floor_bytes_ >> 20) << '\n';
    }
    return freed_bytes;
}

void ElasticPinnedL2::stop_worker() {
    if (worker_.joinable()) {
        worker_.request_stop();
        worker_.join();
    }
}

bool ElasticPinnedL2::Slab::allocate(size_t bytes, bool pin) {
    if (!bytes || backing) return false;
    void* p = nullptr;
    if (pin) {
        if (cuda_host_alloc(&p, bytes, cudaHostAllocPortable) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    } else {
        // Independent registrations must never overlap on a host page.
        const size_t alignment = cuda_host_page_span(1);
        if (!alignment) return false;
#ifdef _WIN32
        p = _aligned_malloc(bytes, alignment);
        if (!p) return false;
#else
        if (posix_memalign(&p, alignment, bytes) != 0) return false;
#endif
    }
    allocation_bytes = bytes;
    kind() = pin ? Kind::cuda : Kind::pageable;
    backing.reset(static_cast<uint8_t*>(p));
    return true;
}

void ElasticPinnedL2::Slab::Free::operator()(uint8_t* ptr) const noexcept {
    if (kind == Kind::cuda) {
        (void)cuda_host_free(ptr);
        return;
    }
    // At teardown ownership cannot be retained for a retry. Never hand
    // still-registered storage back to the process allocator.
    if (kind == Kind::registered && cuda_host_unregister(ptr) != cudaSuccess) return;
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

bool ElasticPinnedL2::revoke_registration(Slab& slab) {
    if (slab.kind() != Slab::Kind::registered) return true;
    if (budget_->unregister_pages(slab.backing.get()) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    slab.kind() = Slab::Kind::pageable;
    return true;
}

bool ElasticPinnedL2::pin_room(size_t bytes) const {
    // Registration can fault the entire slab back in. Do not spend the
    // pageable allowance or consume the guard just established by a trim.
    const size_t available = budget_->available();
    const auto slack = budget_->eviction_slack.load();
    if (!bytes || available <= slack ||
        !fits_prefetched_window(available - slack, floor_bytes_, bytes)) return false;
    return budget_->pin_room(device_id_) >= bytes;
}

bool ElasticPinnedL2::try_repin() {
    if (!enabled() || packing() || budget_->workers.load() || slabs_.empty()) return false;
    if (pin_skip_) { --pin_skip_; return false; }
    Slab* best_slab = nullptr;
    for (auto& s : slabs_) {
        if (s.pinned()) continue;
        if (!best_slab || s.avg_heat > best_slab->avg_heat) best_slab = &s;
    }
    if (!best_slab) return false;
    std::unique_lock admission(budget_->admission, std::try_to_lock);
    if (!admission) return false;
    if (!pin_room(cuda_host_page_span(best_slab->allocation_bytes))) return false;
    stop_worker();
    return launch({}, best_slab);
}

void ElasticPinnedL2::register_slab(Slab& slab) {
    // The worker owns the slab until trim/release joins it. Never hold mu_
    // over a CUDA call: CPU readers can keep using the same pageable bytes.
    if (cudaSetDevice(device_id_) != cudaSuccess) { (void)cudaGetLastError(); return; }
    std::unique_lock submission(cuda_graph_submission_mutex(), std::try_to_lock);
    if (!submission) return;
    const std::lock_guard allocation(budget_->allocation);
    const size_t bytes = cuda_host_page_span(slab.allocation_bytes);
    if (!pin_room(bytes)) return;
    auto* base = slab.backing.get();
    if (budget_->register_pages(base, slab.allocation_bytes, cudaHostRegisterPortable) != cudaSuccess) {
        (void)cudaGetLastError();
        // A driver rejection can persist after DXGI reports room. Back off
        // up to one pass over the slabs, then retry even on a flat sample.
        pin_failures_ = std::min(slabs_.size(), 2 * pin_failures_ + 1);
        pin_skip_ = pin_failures_;
        return;
    }
    pin_failures_ = pin_skip_ = 0;
    std::lock_guard lock(mu_);
    slab.kind() = Slab::Kind::registered;
    for (int i = 0; i < slab.count; ++i)
        slot_pinned_[static_cast<size_t>(slab.slot_begin + i)].store(1, std::memory_order_release);
}

void ElasticPinnedL2::populate_loop(std::stop_token stop,
                                    const std::vector<std::shared_ptr<const ExpertStore>>& stores,
                                    std::vector<PinL2Candidate> cands) {
    const auto t0 = std::chrono::steady_clock::now();
    int prev = -1;
    (void)cudaGetDevice(&prev);
    if (device_id_ >= 0) (void)cudaSetDevice(device_id_);

    const size_t unit = unit_gate_ + unit_up_ + unit_down_;
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned pack_threads = std::clamp(hw >= 8 ? hw / 2 : 4u, 2u, 12u);
    DirectMappedReader direct_reader;
    std::vector<DirectMappedReader::ThreadScratch> scratches(pack_threads);
    std::atomic<uint64_t> direct_io_planes{0};
    std::atomic<uint64_t> fallback_planes{0};
    bool low_prio_active = false;
    auto set_worker_low_priority = [&](bool low) {
        if (low == low_prio_active) return;
        low_prio_active = low;
#ifdef _WIN32
        (void)SetThreadPriority(GetCurrentThread(),
                                low ? THREAD_PRIORITY_BELOW_NORMAL : THREAD_PRIORITY_NORMAL);
#endif
    };

    // Track continuous foreground busy duration so short bursts / cold prefill get
    // 100% uncontended WDDM + NVMe, while long continuous VRAM/L2-hit Agent sessions
    // still make steady low-priority trickle progress. Any foreground prefill or
    // recent foreground storage read completely pauses background Direct I/O.
    constexpr auto kYieldGrace = std::chrono::milliseconds(1500);
    constexpr auto kTrickleCooldown = std::chrono::milliseconds(120);
    constexpr int64_t kFgIoCooldownNs = 2000LL * 1000LL * 1000LL;
    auto now_ns = []() noexcept -> int64_t {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    auto fg_io_paused = [&]() noexcept -> bool {
        return should_pause_l2_background_io(
            foreground_prefill_busy_.load(std::memory_order_acquire) > 0,
            now_ns(),
            last_fg_io_ns_.load(std::memory_order_acquire),
            kFgIoCooldownNs);
    };
    auto busy_since = std::chrono::steady_clock::time_point{};
    bool was_busy = false;

    // Persistent helper pool launched once for the entire warmup loop so slabs
    // avoid repeated OS thread spawn/join overhead. Trickle mode leaves all
    // helpers parked and executes exclusively on coordinator thread 0.
    struct PackPoolState {
        std::mutex mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
        uint64_t generation = 0;
        bool shutdown = false;
        unsigned active_threads = 1;
        unsigned remaining_helpers = 0;

        size_t cursor = 0;
        int cap = 0;
        uint8_t* gate_base = nullptr;
        uint8_t* up_base = nullptr;
        uint8_t* down_base = nullptr;
        bool yield_on_fg = false;
        std::atomic<int> next_i{0};
        std::atomic<bool> aborted{false};
        std::exception_ptr failure;
    } pool;

    auto pack_range = [&](unsigned tid, size_t slab_cursor, int slab_cap, uint8_t* gate_base,
                          uint8_t* up_base, uint8_t* down_base, bool yield_on_fg) {
        auto fg_mid_since = std::chrono::steady_clock::time_point{};
        bool fg_mid_seen = false;
        bool mid_trickle = false;
        while (!pool.aborted.load(std::memory_order_relaxed)) {
            if (stop.stop_requested()) {
                pool.aborted.store(true, std::memory_order_relaxed);
                break;
            }
            // Always pause completely during foreground prefill or recent foreground
            // storage reads so background Direct I/O never contends on NVMe.
            if (fg_io_paused()) {
                fg_mid_seen = false;
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                continue;
            }
            // In idle burst mode, if a new foreground request arrives mid-slab,
            // yield for the grace window; if the request continues past grace
            // without hitting NVMe, drop helper threads (tid > 0) and let tid 0
            // finish gently at low priority so mid-slab work never starves.
            if (yield_on_fg && foreground_busy_.load(std::memory_order_acquire) > 0) {
                const auto now = std::chrono::steady_clock::now();
                if (!fg_mid_seen) {
                    fg_mid_seen = true;
                    fg_mid_since = now;
                }
                if (now - fg_mid_since < kYieldGrace) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(15));
                    continue;
                }
                if (tid > 0) break;
                if (!mid_trickle) {
                    mid_trickle = true;
                    set_worker_low_priority(true);
                }
            } else {
                fg_mid_seen = false;
            }
            const int i = pool.next_i.fetch_add(1, std::memory_order_relaxed);
            if (i >= slab_cap) break;
            const auto& c = cands[slab_cursor + static_cast<size_t>(i)];
            if (c.pl < 0 || c.pl >= num_layers_ || static_cast<size_t>(c.pl) >= stores.size() ||
                !stores[static_cast<size_t>(c.pl)] || c.e < 0 || c.e >= E_)
                throw std::out_of_range("Invalid elastic L2 candidate or missing expert source");
            const auto& store = *stores[static_cast<size_t>(c.pl)];
            auto& scratch = scratches[tid];
            auto pack_plane = [&](size_t plane, uint8_t* dst, size_t unit_bytes) {
                if (unit_bytes == 0) return;
                if (direct_reader.pack_expert_plane_or_fallback(store, plane, c.e, dst, unit_bytes, scratch)) {
                    direct_io_planes.fetch_add(1, std::memory_order_relaxed);
                } else {
                    fallback_planes.fetch_add(1, std::memory_order_relaxed);
                }
            };
            if (unit_gate_ > 0)
                pack_plane(0, gate_base + static_cast<size_t>(i) * unit_gate_, unit_gate_);
            if (unit_up_ > 0)
                pack_plane(1, up_base + static_cast<size_t>(i) * unit_up_, unit_up_);
            if (unit_down_ > 0)
                pack_plane(2, down_base + static_cast<size_t>(i) * unit_down_, unit_down_);
            if (mid_trickle) std::this_thread::sleep_for(std::chrono::milliseconds(8));
        }
    };

    // Keep the coordinator and helpers on the same completion path. A failed
    // range cannot unwind a slab while another helper is still writing it.
    const auto run_slab_work = [&](auto... args) noexcept {
        try {
            pack_range(args...);
        } catch (...) {
            pool.aborted.store(true, std::memory_order_relaxed);
            std::lock_guard lock(pool.mu);
            if (!pool.failure) pool.failure = std::current_exception();
        }
    };

    std::vector<std::thread> helpers;
    // Construct before the first thread: even a partially started crew must
    // receive shutdown and join before the coordinator reports the failure.
    struct PoolGuard {
        PackPoolState& pool;
        std::vector<std::thread>& helpers;
        ~PoolGuard() {
            {
                std::lock_guard lock(pool.mu);
                pool.shutdown = true;
                ++pool.generation;
            }
            pool.cv_work.notify_all();
            for (auto& th : helpers) {
                if (th.joinable()) th.join();
            }
        }
    } pool_guard{pool, helpers};

    if (pack_threads > 1) {
        helpers.reserve(pack_threads - 1);
        for (unsigned t = 1; t < pack_threads; ++t) {
            helpers.emplace_back([&, t]() {
                uint64_t seen_gen = 0;
                for (;;) {
                    size_t s_cursor = 0;
                    int s_cap = 0;
                    uint8_t* s_gate = nullptr;
                    uint8_t* s_up = nullptr;
                    uint8_t* s_down = nullptr;
                    bool s_yield = false;
                    {
                        std::unique_lock lock(pool.mu);
                        pool.cv_work.wait(lock, [&]() {
                            return pool.shutdown || (pool.generation != seen_gen && t < pool.active_threads);
                        });
                        if (pool.shutdown) break;
                        seen_gen = pool.generation;
                        s_cursor = pool.cursor;
                        s_cap = pool.cap;
                        s_gate = pool.gate_base;
                        s_up = pool.up_base;
                        s_down = pool.down_base;
                        s_yield = pool.yield_on_fg;
                    }
                    run_slab_work(t, s_cursor, s_cap, s_gate, s_up, s_down, s_yield);
                    {
                        std::lock_guard lock(pool.mu);
                        if (--pool.remaining_helpers == 0) {
                            pool.cv_done.notify_one();
                        }
                    }
                }
            });
        }
    }

    auto acquire_pack_mode = [&]() -> int {
        // Returns 0 if stopped, 1 for low-priority foreground trickle, 2 for full idle burst.
        while (!stop.stop_requested()) {
            if (fg_io_paused()) {
                was_busy = true;
                busy_since = std::chrono::steady_clock::now();
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                continue;
            }
            if (foreground_busy_.load(std::memory_order_acquire) <= 0) {
                was_busy = false;
                set_worker_low_priority(false);
                return 2;
            }
            const auto now = std::chrono::steady_clock::now();
            if (!was_busy) {
                was_busy = true;
                busy_since = now;
            }
            if (now - busy_since >= kYieldGrace) {
                set_worker_low_priority(true);
                return 1;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        return 0;
    };

    size_t cursor = 0;
    size_t packed_total = 0;
    size_t pinned_slots_used = 0;
    size_t anon_slots_used = 0;
    {
        std::lock_guard lock(mu_);
        for (const auto& slab : slabs_) {
            (slab.pinned() ? pinned_slots_used : anon_slots_used) += static_cast<size_t>(slab.count);
        }
    }
    bool pinned_exhausted = (pinned_slots_cap_ <= 0);
    while (cursor < cands.size() && !stop.stop_requested()) {
        const int mode = acquire_pack_mode();
        if (mode == 0) break;
        if (heat_dirty_.exchange(false, std::memory_order_acq_rel)) {
            std::vector<double> heat_snap;
            {
                std::lock_guard lock(heat_mu_);
                heat_snap.swap(pending_heat_);
            }
            if (!heat_snap.empty()) {
                for (size_t idx = cursor; idx < cands.size(); ++idx) {
                    auto& c = cands[idx];
                    const size_t gid = static_cast<size_t>(c.pl) * static_cast<size_t>(E_) +
                                       static_cast<size_t>(c.e);
                    if (gid < heat_snap.size() && heat_snap[gid] > c.heat) {
                        c.heat = heat_snap[gid];
                    }
                }
                std::sort(cands.begin() + static_cast<std::ptrdiff_t>(cursor), cands.end(),
                          [](const PinL2Candidate& a, const PinL2Candidate& b) {
                              if (a.tier != b.tier) return a.tier < b.tier;
                              if (a.heat != b.heat) return a.heat > b.heat;
                              if (a.l1_slot != b.l1_slot) return a.l1_slot > b.l1_slot;
                              if (a.pl != b.pl) return a.pl < b.pl;
                              return a.e < b.e;
                          });
                sort_locality_bands(cands, cursor);
            }
        }
        const bool trickle = (mode == 1);

        const int slab_limit = trickle ? kTrickleSlabSlots : kSlabSlots;
        const size_t used_slots = pinned_slots_used + anon_slots_used;
        const bool want_pinned = !pinned_exhausted && used_slots < static_cast<size_t>(pinned_slots_cap_);
        size_t max_cap = std::min<size_t>(static_cast<size_t>(slab_limit), cands.size() - cursor);
        if (want_pinned) {
            max_cap = std::min(max_cap, static_cast<size_t>(pinned_slots_cap_) - used_slots);
        }
        // Split at the cold/replica boundary so a single L1 backup cannot
        // keep an otherwise admissible cold prefix out of pageable RAM.
        const bool cold = cands[cursor].tier == 0;
        if (cold) {
            size_t n = 1;
            while (n < max_cap && cands[cursor + n].tier == 0) ++n;
            max_cap = n;
        }
        const size_t pageable_floor = cold ? anon_floor_bytes_ : floor_bytes_;
        // Reserve a physical slot range (reusing any hole freed by value-ordered trim).
        int reserved_begin = -1;
        int reserved_count = static_cast<int>(max_cap);
        {
            std::lock_guard lock(mu_);
            reserved_begin = take_free_range_locked(reserved_count);
        }
        if (reserved_begin < 0 || reserved_count <= 0) break;
        max_cap = static_cast<size_t>(reserved_count);
        struct ReservedRangeGuard {
            ElasticPinnedL2& self;
            int begin;
            int count;
            void trim_to(int used) {
                if (used < count) {
                    const int tail_begin = begin + used;
                    const int tail_count = count - used;
                    count = used;
                    std::lock_guard lock(self.mu_);
                    self.add_free_range_locked(tail_begin, tail_count);
                }
            }
            void commit() noexcept { count = 0; }
            ~ReservedRangeGuard() {
                if (count > 0) {
                    std::lock_guard lock(self.mu_);
                    self.add_free_range_locked(begin, count);
                }
            }
        } reserved_guard{*this, reserved_begin, reserved_count};
        // Packing is optional. If room disappeared after admission, take
        // a smaller slab or stop; never empty the working set to fit it.

        Slab slab;
        slab.slot_begin = reserved_begin;
        {
            // Startup workers have disjoint planned shares but can see the
            // same newly reduced host/DXGI margin. Recheck and take the
            // allocation together; never hold this lock for disk or packing.
            const std::lock_guard allocation(budget_->allocation);
            const size_t avail = budget_->room_locked();
            const size_t remaining = allocation_limit_ - resident_bytes_;
            auto allocate = [&](size_t room, bool pinned) {
                room = std::min(room, remaining);
                for (size_t n = std::min(max_cap, room / unit); n; --n) {
                    const auto layout = compute_slab_layout(n, unit_gate_, unit_up_, unit_down_);
                    if (!layout.valid || layout.total_bytes > room) continue;
                    slab.count = static_cast<int>(n);
                    return fill_slab_single_alloc(slab, layout, unit_gate_, unit_up_, unit_down_, pinned);
                }
                return false;
            };
            if (want_pinned) {
                size_t room = avail > floor_bytes_ ? avail - floor_bytes_ : 0;
                room = std::min(room, budget_->pin_room(device_id_));
                // cuda_host_alloc charges whole OS pages; a logical pool
                // share may still end part-way through its final host page.
                const auto page = cuda_host_page_span(1);
                room = page ? room - room % page : 0;
                if (!allocate(room, true)) pinned_exhausted = true;
            }
            if (!want_pinned || pinned_exhausted) {
                if (avail <= pageable_floor || !allocate(avail - pageable_floor, false)) {
                    // A sibling can temporarily reserve the remaining window.
                    // Wait for the actual next slot, not an increase over a
                    // second OS sample which may already include its release.
                    const size_t one = compute_slab_layout(1, unit_gate_, unit_up_, unit_down_).total_bytes;
                    retry_available_ = pageable_floor + one;
                    if (fits_prefetched_window(avail, pageable_floor, one))
                        retry_available_ = avail + unit;  // allocator refused a fitting slot
                    break;
                }
                budget_->pending_pageable += slab.allocation_bytes;
            }
        }
        const int cap = slab.count;
        reserved_guard.trim_to(cap);
        const size_t slab_bytes = slab.allocation_bytes;

        pool.next_i.store(0, std::memory_order_relaxed);
        pool.aborted.store(false, std::memory_order_relaxed);
        const unsigned n_threads = trickle ? 1u : std::min<unsigned>(pack_threads, static_cast<unsigned>(cap));
        if (n_threads <= 1) {
            run_slab_work(0u, cursor, cap, slab.gate_host, slab.up_host,
                          slab.down_host, /*yield_on_fg=*/!trickle);
        } else {
            {
                std::lock_guard lock(pool.mu);
                pool.cursor = cursor;
                pool.cap = cap;
                pool.gate_base = slab.gate_host;
                pool.up_base = slab.up_host;
                pool.down_base = slab.down_host;
                pool.yield_on_fg = true;
                pool.active_threads = n_threads;
                pool.remaining_helpers = n_threads - 1;
                ++pool.generation;
            }
            pool.cv_work.notify_all();
            run_slab_work(0u, cursor, cap, slab.gate_host, slab.up_host,
                          slab.down_host, /*yield_on_fg=*/true);
            std::unique_lock lock(pool.mu);
            pool.cv_done.wait(lock, [&]() { return pool.remaining_helpers == 0; });
        }
        if (!slab.pinned()) {
            const std::lock_guard allocation(budget_->allocation);
            budget_->pending_pageable -= slab_bytes;
        }
        if (pool.failure) {
            std::rethrow_exception(pool.failure);
        }
        if (pool.aborted.load(std::memory_order_relaxed)) {
            break;
        }

        double heat_sum = 0.0;
        bool has_rep = false;
        for (int i = 0; i < cap; ++i) {
            const auto& c = cands[cursor + static_cast<size_t>(i)];
            heat_sum += c.heat;
            has_rep |= (c.tier > 0);
        }
        slab.avg_heat = cap > 0 ? heat_sum / static_cast<double>(cap) : 0.0;
        slab.has_replica = has_rep;

        // Vector growth can throw. Commit storage before a reader can see any
        // slot, then publish each pointer through its release-store to map_.
        {
            std::lock_guard lock(mu_);
            const auto& published = slabs_.emplace_back(std::move(slab));
            reserved_guard.commit();
            const uint8_t is_pinned = published.pinned() ? 1 : 0;
            for (int i = 0; i < cap; ++i) {
                const size_t s = static_cast<size_t>(reserved_begin + i);
                const auto& c = cands[cursor + static_cast<size_t>(i)];
                if (unit_gate_ > 0) gate_ptrs_[s] = published.gate_host + static_cast<size_t>(i) * unit_gate_;
                if (unit_up_ > 0) up_ptrs_[s] = published.up_host + static_cast<size_t>(i) * unit_up_;
                if (unit_down_ > 0) down_ptrs_[s] = published.down_host + static_cast<size_t>(i) * unit_down_;
                slot_pinned_[s].store(is_pinned, std::memory_order_relaxed);
                const size_t idx = static_cast<size_t>(c.pl) * static_cast<size_t>(E_) + static_cast<size_t>(c.e);
                slab_tail_[s] = static_cast<uint8_t>(cap - i - 1);
                slot_to_gid_[s] = static_cast<int32_t>(idx);
                map_[idx].store(static_cast<int32_t>(s), std::memory_order_release);
            }
            if (published.pinned()) pinned_slots_used += static_cast<size_t>(cap);
            else anon_slots_used += static_cast<size_t>(cap);
        }
        resident_bytes_ += slab_bytes;
        budget_->resident.fetch_add(slab_bytes);
        ready_slots_.fetch_add(cap, std::memory_order_release);
        cursor += static_cast<size_t>(cap);
        packed_total += static_cast<size_t>(cap);

        if (trickle) {
            // Duty-cycle between micro-slabs during continuous foreground decode;
            // wake early if foreground goes idle so burst mode resumes immediately.
            const auto wake_at = std::chrono::steady_clock::now() + kTrickleCooldown;
            while (!stop.stop_requested() &&
                   foreground_busy_.load(std::memory_order_acquire) > 0 &&
                   !fg_io_paused() &&
                   std::chrono::steady_clock::now() < wake_at) {
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
            }
        }
    }
    set_worker_low_priority(false);
    if (fallback_planes.load(std::memory_order_relaxed) &&
        foreground_busy_.load(std::memory_order_acquire) <= 0) {
        elastic_host::reclaim_after_inference_phase();
    }
    if (prev >= 0 && prev != device_id_) (void)cudaSetDevice(prev);
    if (!stop.stop_requested() && packed_total > 0) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        // Multiple pools can finish together. Keep each worker's counters on one line.
        std::osyncstream(std::clog) << "MoE elastic pinned L2 ready: slots=" << ready_slots_.load(std::memory_order_relaxed)
                                    << "/" << candidate_count_
                                    << " packed=" << packed_total
                                    << " pinned_mib=" << (((pinned_slots_used + static_cast<size_t>(swap_spare_slab_.count)) * unit) >> 20)
                                    << " cpu_l2_mib=" << ((anon_slots_used * unit) >> 20)
                                    << " spare_slots=" << swap_spare_slab_.count
                                    << " bg_pack_ms=" << ms
                                    << " direct_io_planes=" << direct_io_planes.load(std::memory_order_relaxed)
                                    << " fallback_planes=" << fallback_planes.load(std::memory_order_relaxed) << '\n';
    }
}

void ElasticPinnedL2::pack_replacement_slab(std::stop_token stop, ReplacementJob job) {
    if (job.count <= 0 || job.cands.empty()) return;
    int prev = -1;
    (void)cudaGetDevice(&prev);
    if (device_id_ >= 0) (void)cudaSetDevice(device_id_);
    uint8_t* gate_base = nullptr;
    uint8_t* up_base = nullptr;
    uint8_t* down_base = nullptr;
    {
        std::lock_guard lock(mu_);
        if (job.slab_index >= slabs_.size()) return;
        const auto& slab = slabs_[job.slab_index];
        if (slab.slot_begin != job.slot_begin || job.count > slab.count) return;
        gate_base = slab.gate_host;
        up_base = slab.up_host;
        down_base = slab.down_host;
    }
    DirectMappedReader direct_reader;
    DirectMappedReader::ThreadScratch scratch;
    constexpr int64_t kFgIoCooldownNs = 2000LL * 1000LL * 1000LL;
    const auto paused = [&]() noexcept {
        const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        return should_pause_l2_background_io(
            foreground_prefill_busy_.load(std::memory_order_acquire) > 0,
            now_ns,
            last_fg_io_ns_.load(std::memory_order_acquire),
            kFgIoCooldownNs);
    };
    const int n = std::min(job.count, static_cast<int>(job.cands.size()));
    int packed = 0;
    for (int i = 0; i < n && !stop.stop_requested(); ++i) {
        while (!stop.stop_requested() && paused()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (stop.stop_requested()) break;
        const auto& c = job.cands[static_cast<size_t>(i)];
        if (c.pl < 0 || c.pl >= num_layers_ || static_cast<size_t>(c.pl) >= stores_.size() ||
            !stores_[static_cast<size_t>(c.pl)] || c.e < 0 || c.e >= E_) break;
        const auto& store = *stores_[static_cast<size_t>(c.pl)];
        if (unit_gate_ > 0)
            (void)direct_reader.pack_expert_plane_or_fallback(
                store, 0, c.e, gate_base + static_cast<size_t>(i) * unit_gate_, unit_gate_, scratch);
        if (unit_up_ > 0)
            (void)direct_reader.pack_expert_plane_or_fallback(
                store, 1, c.e, up_base + static_cast<size_t>(i) * unit_up_, unit_up_, scratch);
        if (unit_down_ > 0)
            (void)direct_reader.pack_expert_plane_or_fallback(
                store, 2, c.e, down_base + static_cast<size_t>(i) * unit_down_, unit_down_, scratch);
        ++packed;
    }
    if (packed > 0) {
        std::lock_guard lock(mu_);
        if (job.slab_index < slabs_.size() && slabs_[job.slab_index].slot_begin == job.slot_begin) {
            const uint8_t is_pinned = slabs_[job.slab_index].pinned() ? 1 : 0;
            for (int i = 0; i < packed; ++i) {
                const size_t s = static_cast<size_t>(job.slot_begin + i);
                const auto& c = job.cands[static_cast<size_t>(i)];
                if (unit_gate_ > 0) gate_ptrs_[s] = gate_base + static_cast<size_t>(i) * unit_gate_;
                if (unit_up_ > 0) up_ptrs_[s] = up_base + static_cast<size_t>(i) * unit_up_;
                if (unit_down_ > 0) down_ptrs_[s] = down_base + static_cast<size_t>(i) * unit_down_;
                slot_pinned_[s].store(is_pinned, std::memory_order_relaxed);
                const size_t idx = static_cast<size_t>(c.pl) * static_cast<size_t>(E_) + static_cast<size_t>(c.e);
                slab_tail_[s] = static_cast<uint8_t>(packed - i - 1);
                slot_to_gid_[s] = static_cast<int32_t>(idx);
                map_[idx].store(static_cast<int32_t>(s), std::memory_order_release);
            }
            ready_slots_.fetch_add(packed, std::memory_order_release);
        }
    }
    if (prev >= 0 && prev != device_id_) (void)cudaSetDevice(prev);
}

}  // namespace fusionrt
