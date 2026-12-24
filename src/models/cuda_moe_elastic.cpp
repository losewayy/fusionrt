#include "cuda_moe_pool.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "../core/moe_elastic_budget.h"
#include "cuda_memory_budget.h"
#include "fusionrt/transition_profile.h"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <vector>

namespace fusionrt {

namespace {

size_t tensor_slice_bytes(int64_t d1, int64_t d2, DType dt) {
    if (d1 <= 0 || d2 <= 0) return 0;
    return Tensor::make_contiguous({1, d1, d2}, dt, Backend::CUDA, nullptr).nbytes();
}

}  // namespace

void CudaMoePool::sync_slot_maps(CudaContext& ctx, int new_slots) {
    l1_slots = new_slots;
    if (gpu_gate_up_w.data) gpu_gate_up_w.shape[0] = new_slots;
    if (gpu_up_w.data) gpu_up_w.shape[0] = new_slots;
    if (gpu_down_w.data) gpu_down_w.shape[0] = new_slots;

    const auto slot_map = arena.slot_map();
    const size_t n_layers = layers.size();
    for (size_t pl = 0; pl < n_layers; ++pl) {
        auto* layer = layers[pl].layer;
        if (!layer) continue;
        if (layer->gpu_gate_up_w.data) layer->gpu_gate_up_w.shape[0] = new_slots;
        if (layer->gpu_up_w.data) layer->gpu_up_w.shape[0] = new_slots;
        if (layer->gpu_down_w.data) layer->gpu_down_w.shape[0] = new_slots;
        const size_t base = pl * static_cast<size_t>(E);
        int count = 0;
        layer->expert_to_slot.resize(static_cast<size_t>(E));
        for (int e = 0; e < E; ++e) {
            const int32_t s = slot_map[base + static_cast<size_t>(e)];
            layer->expert_to_slot[static_cast<size_t>(e)] = s;
            if (s >= 0) ++count;
        }
        layer->cfg.gpu_resident_experts = count;
    }
    if (pinned_slot_maps && !slot_map.empty()) {
        std::memcpy(pinned_slot_maps.get(), slot_map.data(), slot_map.size() * sizeof(int32_t));
    }
    if (d_slot_map.data && !slot_map.empty()) {
        const void* src = pinned_slot_maps ? static_cast<const void*>(pinned_slot_maps.get())
                                           : static_cast<const void*>(slot_map.data());
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(d_slot_map.ptr(), src, slot_map.size() * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, ctx.stream()));
    }
}

bool CudaMoePool::init_vmm_banks(CudaContext& ctx, int max_slots, int min_slots, size_t kv_floor_bytes,
                                 int64_t gu1, int64_t gu2, DType gu_dt,
                                 int64_t up1, int64_t up2, DType up_dt,
                                 int64_t d1, int64_t d2, DType d_dt,
                                 size_t unit_g_override, size_t unit_u_override, size_t unit_d_override) {
    release_vmm_banks();
    // Equal limits leave only the WDDM pressure band below the KV floor.
    if (max_slots <= 0 || min_slots <= 0 || min_slots > max_slots) return false;
    const size_t g_unit = unit_g_override ? unit_g_override : tensor_slice_bytes(gu1, gu2, gu_dt);
    const size_t u_unit = up1 > 0 ? (unit_u_override ? unit_u_override : tensor_slice_bytes(up1, up2, up_dt)) : 0;
    const size_t d_unit = unit_d_override ? unit_d_override : tensor_slice_bytes(d1, d2, d_dt);
    if (!g_unit || !d_unit) return false;

    const int dev = ctx.info().device_id;
    int physical_floor = min_slots;
#ifdef _WIN32
    const auto live = sample_cuda_memory(ctx);
    if (live.uses_wddm && live.total && ctx.device_profile().elastic_vram) {
        // Back the full placement. Segment the tail to let a tighter
        // process budget borrow from it after KV has used its own share.
        const size_t need = live.capture_reserve(ctx.device_profile().elastic_vram);
        const size_t stride = g_unit + u_unit + d_unit;
        physical_floor -= static_cast<int>(std::min(static_cast<size_t>(min_slots - 1),
            need / stride + static_cast<size_t>(need % stride != 0)));
    }
#endif
    // Keep the prefill floor as a scheduling constraint, not a single
    // irrevocable allocation. The WDDM budget can fall after loading.
    prefill_floor_slots = physical_floor;
    if (physical_floor < min_slots) physical_floor = 0;
    auto make_bank = [&](size_t cell_bytes) -> std::unique_ptr<VmmElasticKv> {
        VmmElasticKv::Config cfg{};
        cfg.cell_bytes = cell_bytes;
        cfg.max_cells = max_slots;
        // Finish the pressure-only portion at the old KV boundary so the
        // ordinary tail has the same chunk boundaries as before.
        cfg.initial_cells = physical_floor < min_slots ? min_slots : max_slots;
        cfg.fixed_cells = physical_floor;
        cfg.chunk_bytes = detail::kMoeBankChunkBytes;
        cfg.device = dev;
        auto bank = std::make_unique<VmmElasticKv>();
        if (!bank->init(cfg) || bank->backed_cells() < cfg.initial_cells) return nullptr;
        if (cfg.initial_cells < max_slots && !bank->ensure_cells(max_slots)) return nullptr;
        if (bank->backed_cells() < max_slots) return nullptr;
        return bank;
    };

    auto bg = make_bank(g_unit);
    std::unique_ptr<VmmElasticKv> bu;
    if (u_unit > 0) bu = make_bank(u_unit);
    auto bd = make_bank(d_unit);
    if (!bg || (u_unit > 0 && !bu) || !bd) return false;

    vmm_gate = std::move(bg);
    vmm_up = std::move(bu);
    vmm_down = std::move(bd);
    max_l1_slots = max_slots;
    // With no KV loan, keep the pressure band in the ordinary host-backed
    // tail. This also works for multiple pools without a mapped-load prefix.
    min_l1_slots = min_slots == max_slots ? prefill_floor_slots : min_slots;
    elastic_kv_floor_bytes = kv_floor_bytes;
    deferred_l1_slots = 0;
    l1_slots = max_slots;
    unit_gate = g_unit;
    unit_up = u_unit;
    unit_down = d_unit;
    gpu_gate_up_w = Tensor::make_contiguous({max_slots, gu1, gu2}, gu_dt, Backend::CUDA, vmm_gate->base());
    if (vmm_up) gpu_up_w = Tensor::make_contiguous({max_slots, up1, up2}, up_dt, Backend::CUDA, vmm_up->base());
    gpu_down_w = Tensor::make_contiguous({max_slots, d1, d2}, d_dt, Backend::CUDA, vmm_down->base());

    std::clog << "MoE VMM elastic banks: max_l1_slots=" << max_l1_slots
              << " min_l1_slots=" << min_l1_slots
              << " prefill_floor=" << prefill_floor_slots
              << " physical_floor=" << physical_floor
              << " backed_bytes=" << elastic_vram_bytes()
              << " kv_floor_bytes=" << elastic_kv_floor_bytes << '\n';
    return true;
}

void CudaMoePool::release_vmm_banks() {
    vmm_gate.reset();
    vmm_up.reset();
    vmm_down.reset();
    max_l1_slots = 0;
    min_l1_slots = 0;
    prefill_floor_slots = 0;
    deferred_l1_slots = 0;
    elastic_kv_floor_bytes = 0;
}

size_t CudaMoePool::elastic_vram_bytes() const {
    size_t total = 0;
    if (vmm_gate) total += vmm_gate->backed_bytes();
    if (vmm_up) total += vmm_up->backed_bytes();
    if (vmm_down) total += vmm_down->backed_bytes();
    return total;
}

static size_t backing_for_slots(const CudaMoePool& pool, int slots) {
    const int eff = pool.effective_l1_slots();
    const auto plane = [&](const auto& bank) -> size_t {
        if (!bank) return 0;
        const auto target = bank->backing_for_cells(slots);
        // A previous partial allocation or failed unmap can leave one plane
        // with spare backing. Growing a different plane never releases it.
        return slots < eff ? target : std::max(target, bank->backed_bytes());
    };
    return plane(pool.vmm_gate) + plane(pool.vmm_down) + plane(pool.vmm_up);
}

// The three planes have independent VMM chunk boundaries. Maximize usable
// slots under a single byte budget instead of growing the first plane until
// it consumes the space needed by the other two.
static int backed_slot_target(const CudaMoePool& pool, int low, int high, size_t budget) {
    while (low < high) {
        const int mid = low + (high - low + 1) / 2;
        const auto total = backing_for_slots(pool, mid);
        if (total <= budget) low = mid;
        else high = mid - 1;
    }
    return low;
}

size_t CudaMoePool::reclaim_elastic_vram(CudaContext& ctx, size_t target_kv_bytes, size_t retry_bytes) {
    if (!has_elastic_vmm() || !readonly_cache || prefill_active || prefetch_slots > 0) return 0;
    const int min_safe = std::max(min_l1_slots, static_cast<int>(layers.size()));
    if (!retry_bytes && !has_deferred_regrow() && l1_slots <= min_safe) return 0;

    const size_t kv_over = target_kv_bytes > elastic_kv_floor_bytes ? (target_kv_bytes - elastic_kv_floor_bytes) : 0;
    const size_t already_yielded = backing_for_slots(*this, max_l1_slots) - elastic_vram_bytes();
    if (!retry_bytes && kv_over <= already_yielded) return 0;

    size_t need = kv_over > already_yielded ? (kv_over - already_yielded) : 0;
    need = std::max(need, retry_bytes);
    // Proactive KV borrowing stays above min_l1_slots; an actual allocation failure
    // (retry_bytes > 0) is live VRAM pressure and may yield down to physical_floor
    // so 1M QSA/KV growth completes instead of failing with OOM.
    if (!retry_bytes && vmm_gate->config().fixed_cells < min_l1_slots) {
        const auto floor_bytes = backing_for_slots(*this, min_safe);
        const auto now = elastic_vram_bytes();
        if (now <= floor_bytes) return 0;
        need = std::min(need, now - floor_bytes);
    }
    return yield_elastic_vram(ctx, need, /*live_pressure=*/retry_bytes != 0);
}

static int reclaim_floor(const CudaMoePool& pool, bool live_pressure) {
    const int host_begin = pool.disjoint_l2 || pool.prefetch ? -1 : pool.host_copy_begin;
    const bool recoverable = live_pressure && host_begin < 0 && pool.readonly_cache &&
        !pool.disjoint_l2 && !pool.prefetch && !pool.layers.empty() &&
        std::ranges::all_of(pool.layers, [](const auto& ref) {
            return ref.layer && ref.layer->expert_store;
        });
    return detail::elastic_expert_floor(pool.min_l1_slots, pool.prefill_floor_slots,
                                        pool.vmm_gate->config().fixed_cells, host_begin, live_pressure, recoverable);
}

size_t CudaMoePool::yield_elastic_vram(CudaContext& ctx, size_t bytes, bool live_pressure) {
    if (!bytes || !has_elastic_vmm() || !readonly_cache || prefill_active || prefetch_slots > 0) return 0;
    size_t freed_deferred = 0;
    if (has_deferred_regrow()) {
        const size_t before_def = elastic_vram_bytes();
        const size_t live_bytes = backing_for_slots(*this, l1_slots);
        const size_t def_avail = before_def > live_bytes ? (before_def - live_bytes) : 0;
        if (def_avail > 0) {
            const int new_def = backed_slot_target(*this, l1_slots, deferred_l1_slots,
                                                   before_def - std::min(def_avail, bytes));
            const int clamped = new_def > l1_slots ? new_def : l1_slots;
            if (!vmm_gate->shrink_to_cells(clamped))
                std::clog << "MoE VMM deferred shrink retained gate backing: target_slots=" << clamped << '\n';
            if (vmm_up && !vmm_up->shrink_to_cells(clamped))
                std::clog << "MoE VMM deferred shrink retained up backing: target_slots=" << clamped << '\n';
            if (!vmm_down->shrink_to_cells(clamped))
                std::clog << "MoE VMM deferred shrink retained down backing: target_slots=" << clamped << '\n';
            deferred_l1_slots = clamped > l1_slots ? clamped : 0;
            clear_deferred_plan();
            const size_t after_def = elastic_vram_bytes();
            freed_deferred = before_def > after_def ? (before_def - after_def) : 0;
            if (freed_deferred >= bytes) return freed_deferred;
            bytes -= freed_deferred;
        } else {
            deferred_l1_slots = 0;
            clear_deferred_plan();
        }
    }
    // Respect the same recoverability floor used to advertise capacity.
    const int floor = reclaim_floor(*this, live_pressure);
    const int min_safe = std::max(floor, static_cast<int>(layers.size()));
    if (l1_slots <= min_safe) return freed_deferred;
    const auto before_bytes = elastic_vram_bytes();
    const auto available = elastic_shrinkable_bytes(/*allocation_failed=*/true, live_pressure);
    if (!available) return freed_deferred;
    const int new_slots = backed_slot_target(*this, min_safe, l1_slots, before_bytes - std::min(available, bytes));
    if (new_slots >= l1_slots) return freed_deferred;

    const auto device = ctx.activate();
    finish_async_step(ctx, ctx.stream(), true);
    drain_swaps(ctx.stream());
    FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));

    const int old_slots = l1_slots;
    if (!arena.shrink_l1_slots(new_slots)) return freed_deferred;
    sync_slot_maps(ctx, new_slots);
    FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));

    if (!vmm_gate->shrink_to_cells(new_slots))
        std::clog << "MoE VMM elastic shrink retained gate backing: target_slots=" << new_slots
                  << " backed_cells=" << vmm_gate->backed_cells()
                  << " status=" << vmm_gate->status() << '\n';
    if (vmm_up && !vmm_up->shrink_to_cells(new_slots))
        std::clog << "MoE VMM elastic shrink retained up backing: target_slots=" << new_slots
                  << " backed_cells=" << vmm_up->backed_cells()
                  << " status=" << vmm_up->status() << '\n';
    if (!vmm_down->shrink_to_cells(new_slots))
        std::clog << "MoE VMM elastic shrink retained down backing: target_slots=" << new_slots
                  << " backed_cells=" << vmm_down->backed_cells()
                  << " status=" << vmm_down->status() << '\n';

    const size_t after_bytes = elastic_vram_bytes();
    const size_t freed = before_bytes > after_bytes ? (before_bytes - after_bytes) : 0;
    std::clog << "MoE VMM elastic shrink: l1_slots=" << old_slots << "->" << new_slots
              << " freed_bytes=" << freed << " requested_bytes=" << bytes << '\n';
    return freed_deferred + freed;
}

size_t CudaMoePool::regrow_elastic_vram(CudaContext& ctx, size_t kv_reserved_bytes, size_t grow_bytes,
                                        bool reserve_graph, bool defer_uploads) {
    if (!has_elastic_vmm() || !readonly_cache || prefill_active || prefetch_slots > 0) return 0;
    const int base_slots = effective_l1_slots();
    if (base_slots >= max_l1_slots) {
        if (!defer_uploads && has_deferred_regrow()) (void)commit_deferred_regrow(ctx);
        return 0;
    }
    const size_t kv_over = kv_reserved_bytes > elastic_kv_floor_bytes ? (kv_reserved_bytes - elastic_kv_floor_bytes) : 0;
    const auto before_bytes = elastic_vram_bytes();
    const auto yielded = backing_for_slots(*this, max_l1_slots) - before_bytes;
    if (yielded <= kv_over) {
        if (!defer_uploads && has_deferred_regrow()) (void)commit_deferred_regrow(ctx);
        return 0;
    }
    const bool elastic = ctx.device_profile().elastic_vram;
    const auto live_room = sample_cuda_memory(ctx).expert_room(elastic, reserve_graph, 0);
    grow_bytes = std::min({grow_bytes, yielded - kv_over, live_room.grow_bytes});
    const int target_slots = backed_slot_target(*this, base_slots, max_l1_slots, before_bytes + grow_bytes);
    if (target_slots <= base_slots) {
        if (!defer_uploads && has_deferred_regrow()) (void)commit_deferred_regrow(ctx);
        return 0;
    }

    const auto device = ctx.activate();
    finish_async_step(ctx, ctx.stream(), true);
    drain_swaps(ctx.stream());
    size_t remaining_budget = grow_bytes;
    // Preserve the loan boundary after a pressure-only shrink. A mapping
    // crossing it could otherwise pin a partial chunk at the next repayment.
    // Re-sample WDDM-safe headroom per bank and deduct each bank's actual growth
    // from remaining_budget so sequential banks neither self-abort nor overshoot
    // capture_reserve / static_reserve.
    const auto grow = [&](VmmElasticKv& bank) {
        if (!remaining_budget) return;
        const size_t bank_before = bank.backed_bytes();
        const size_t bank_live_cap = sample_cuda_memory(ctx).expert_room(elastic, reserve_graph, 0).grow_bytes;
        const size_t bank_allow = std::min(remaining_budget, bank_live_cap);
        if (!bank_allow) return;
        const size_t live_now = bank.device_free_bytes();
        const size_t bank_keep_free = live_now > bank_allow ? (live_now - bank_allow) : live_now;
        if (base_slots < min_l1_slots && target_slots > min_l1_slots &&
            !bank.ensure_cells(min_l1_slots, bank_keep_free)) {
            const size_t used = bank.backed_bytes() > bank_before ? (bank.backed_bytes() - bank_before) : 0;
            remaining_budget -= std::min(remaining_budget, used);
            return;
        }
        (void)bank.ensure_cells(target_slots, bank_keep_free);
        const size_t used = bank.backed_bytes() > bank_before ? (bank.backed_bytes() - bank_before) : 0;
        remaining_budget -= std::min(remaining_budget, used);
    };
    const auto vmm_t0 = TransitionProfiler::Clock::now();
    grow(*vmm_gate);
    if (vmm_up) grow(*vmm_up);
    grow(*vmm_down);

    int backed = std::min(vmm_gate->backed_cells(), vmm_down->backed_cells());
    if (vmm_up) backed = std::min(backed, vmm_up->backed_cells());
    const int actual_slots = std::clamp(backed, base_slots, target_slots);
    if (actual_slots < target_slots) {
        if (!vmm_gate->shrink_to_cells(actual_slots))
            std::clog << "MoE VMM elastic regrow partial shrink retained gate backing: target_slots=" << actual_slots
                      << " status=" << vmm_gate->status() << '\n';
        if (vmm_up && !vmm_up->shrink_to_cells(actual_slots))
            std::clog << "MoE VMM elastic regrow partial shrink retained up backing: target_slots=" << actual_slots
                      << " status=" << vmm_up->status() << '\n';
        if (!vmm_down->shrink_to_cells(actual_slots))
            std::clog << "MoE VMM elastic regrow partial shrink retained down backing: target_slots=" << actual_slots
                      << " status=" << vmm_down->status() << '\n';
        if (actual_slots <= base_slots) {
            TransitionProfiler::instance().vmm_regrow_ns.fetch_add(
                TransitionProfiler::elapsed_ns(vmm_t0), std::memory_order_relaxed);
            if (!defer_uploads && has_deferred_regrow()) (void)commit_deferred_regrow(ctx);
            return 0;
        }
    }
    TransitionProfiler::instance().vmm_regrow_ns.fetch_add(
        TransitionProfiler::elapsed_ns(vmm_t0), std::memory_order_relaxed);

    const int old_slots = l1_slots;
    if (defer_uploads) {
        // Keep l1_slots and live arena untouched so no kernel can ever read
        // unpopulated weights; prefill windows borrow [l1_slots, deferred_l1_slots)
        // cleanly and commit_deferred_regrow() populates them once after prefill.
        deferred_l1_slots = actual_slots;
        clear_deferred_plan();
        const size_t after_bytes = elastic_vram_bytes();
        const size_t added_bytes = after_bytes > before_bytes ? (after_bytes - before_bytes) : 0;
        if (added_bytes) {
            TransitionProfiler::instance().vmm_regrow_added_bytes.fetch_add(
                added_bytes, std::memory_order_relaxed);
        }
        std::clog << "MoE VMM elastic deferred regrow: l1_slots=" << old_slots
                  << " deferred_slots=" << deferred_l1_slots
                  << " added_bytes=" << added_bytes
                  << " kv_reserved_bytes=" << kv_reserved_bytes << '\n';
        return added_bytes;
    }

    const int rollback_slots = has_deferred_regrow() ? deferred_l1_slots : old_slots;
    bool committed = false;
    struct RegrowRollback {
        CudaMoePool& pool;
        CudaContext& ctx;
        int rollback_slots;
        bool& committed;
        ~RegrowRollback() {
            if (committed) return;
            (void)cudaStreamSynchronize(ctx.stream());
            (void)cudaGetLastError();
            if (!pool.vmm_gate->shrink_to_cells(rollback_slots))
                std::clog << "MoE VMM elastic regrow rollback failed for gate bank: "
                          << pool.vmm_gate->status() << '\n';
            if (pool.vmm_up && !pool.vmm_up->shrink_to_cells(rollback_slots))
                std::clog << "MoE VMM elastic regrow rollback failed for up bank: "
                          << pool.vmm_up->status() << '\n';
            if (!pool.vmm_down->shrink_to_cells(rollback_slots))
                std::clog << "MoE VMM elastic regrow rollback failed for down bank: "
                          << pool.vmm_down->status() << '\n';
        }
    } rollback{*this, ctx, rollback_slots, committed};

    // Prepare against backed capacity. Keep the live map intact until the new
    // weights are resident, including when packing or submitting an upload fails.
    auto next = arena;
    const auto added = next.grow_l1_slots(actual_slots);
    if (added.empty()) return 0;

    upload_experts_tiered(added, actual_slots, ctx.stream(), ExpertUploadPhase::Restore);
    FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    arena = std::move(next);
    deferred_l1_slots = 0;
    clear_deferred_plan();
    committed = true;
    sync_slot_maps(ctx, actual_slots);
    FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    pinned_l2.observe_tail(pin_l2_begin());

    const size_t after_bytes = elastic_vram_bytes();
    const size_t added_bytes = after_bytes > before_bytes ? (after_bytes - before_bytes) : 0;
    if (added_bytes) {
        TransitionProfiler::instance().vmm_regrow_added_bytes.fetch_add(
            added_bytes, std::memory_order_relaxed);
    }
    std::clog << "MoE VMM elastic regrow: l1_slots=" << old_slots << "->" << actual_slots
              << " added_bytes=" << added_bytes << " kv_reserved_bytes=" << kv_reserved_bytes << '\n';
    return added_bytes;
}

void CudaMoePool::prepare_deferred_capture(int capture_limit) {
    clear_deferred_plan();
    if (!has_deferred_regrow() || !has_elastic_vmm() || capture_limit <= l1_slots) return;
    const int limit = std::min(capture_limit, deferred_l1_slots);
    if (limit <= l1_slots) return;
    auto next = std::make_unique<GlobalExpertArena>(arena);
    auto added = next->grow_l1_slots(deferred_l1_slots);
    if (added.empty()) return;
    // Partition [l1_slots, deferred_l1_slots) by physical backing while keeping the
    // exact same hottest expert set: non-L2 (disk-backed) experts go into the D2D
    // capture prefix [l1_slots, limit) so they are read from disk only once during
    // prefill, while L2-resident experts shift into the overlap tail
    // [limit, deferred_l1_slots) for cheap RAM->VRAM upload in commit_deferred_regrow.
    if (limit < deferred_l1_slots &&
        added.size() == static_cast<size_t>(deferred_l1_slots - l1_slots)) {
        std::vector<int32_t> ordered_gids;
        ordered_gids.reserve(added.size());
        for (const auto& [slot, gid] : added) ordered_gids.push_back(gid);
        std::stable_partition(ordered_gids.begin(), ordered_gids.end(), [&](int32_t gid) {
            if (gid < 0 || E <= 0) return true;
            int pl = -1, e = -1;
            GlobalExpertArena::split_id(gid, E, &pl, &e);
            return !(pl >= 0 && e >= 0 && pinned_l2.has(pl, e));
        });
        if (next->reorder_l1_range(l1_slots, deferred_l1_slots, ordered_gids)) {
            for (size_t i = 0; i < added.size(); ++i) {
                added[i].second = ordered_gids[i];
            }
        }
    }
    const size_t total_gids = layers.size() * static_cast<size_t>(E);
    deferred_slot_by_gid_.assign(total_gids, -1);
    for (const auto& [slot, gid] : added) {
        if (slot >= l1_slots && slot < limit && gid >= 0 && static_cast<size_t>(gid) < total_gids) {
            deferred_slot_by_gid_[static_cast<size_t>(gid)] = slot;
        }
    }
    deferred_captured_.assign(static_cast<size_t>(deferred_l1_slots), 0);
    deferred_arena_ = std::move(next);
    deferred_added_ = std::move(added);
    deferred_capture_limit_ = limit;
}

bool CudaMoePool::commit_deferred_regrow(CudaContext& ctx) {
    if (!has_deferred_regrow() || !has_elastic_vmm() || !readonly_cache || prefill_active) return false;
    const int old_slots = l1_slots;
    int backed = std::min(vmm_gate->backed_cells(), vmm_down->backed_cells());
    if (vmm_up) backed = std::min(backed, vmm_up->backed_cells());
    const int target_slots = std::clamp(std::min(deferred_l1_slots, backed), old_slots, max_l1_slots);
    if (target_slots <= old_slots) {
        deferred_l1_slots = 0;
        clear_deferred_plan();
        return false;
    }

    const auto commit_t0 = TransitionProfiler::Clock::now();
    const auto device = ctx.activate();
    GlobalExpertArena next;
    std::vector<std::pair<int32_t, int32_t>> to_upload;
    size_t captured_d2d = 0;
    size_t total_added = 0;
    if (deferred_arena_ && target_slots == deferred_l1_slots && !deferred_added_.empty()) {
        next = std::move(*deferred_arena_);
        total_added = deferred_added_.size();
        to_upload.reserve(deferred_added_.size());
        for (const auto& entry : deferred_added_) {
            const int slot = entry.first;
            if (slot >= 0 && static_cast<size_t>(slot) < deferred_captured_.size() &&
                deferred_captured_[static_cast<size_t>(slot)]) {
                ++captured_d2d;
            } else {
                to_upload.push_back(entry);
            }
        }
    } else {
        next = arena;
        to_upload = next.grow_l1_slots(target_slots);
        total_added = to_upload.size();
    }
    clear_deferred_plan();
    if (total_added == 0) {
        discard_deferred_regrow(ctx);
        return false;
    }

    if (!to_upload.empty()) {
        upload_experts_tiered(to_upload, target_slots, ctx.stream(), ExpertUploadPhase::Restore);
    }
    FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    arena = std::move(next);
    deferred_l1_slots = 0;
    sync_slot_maps(ctx, target_slots);
    FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    pinned_l2.observe_tail(pin_l2_begin());

    auto& prof = TransitionProfiler::instance();
    prof.deferred_commit_ns.fetch_add(TransitionProfiler::elapsed_ns(commit_t0), std::memory_order_relaxed);
    if (captured_d2d) prof.deferred_captured_d2d.fetch_add(captured_d2d, std::memory_order_relaxed);
    if (!to_upload.empty()) {
        prof.deferred_uploaded_experts.fetch_add(to_upload.size(), std::memory_order_relaxed);
        prof.deferred_uploaded_bytes.fetch_add(
            static_cast<uint64_t>(to_upload.size()) * static_cast<uint64_t>(slot_weight_bytes()),
            std::memory_order_relaxed);
    }

    std::clog << "MoE VMM elastic deferred commit: l1_slots=" << old_slots << "->" << target_slots
              << " added_experts=" << total_added << " captured_d2d=" << captured_d2d
              << " uploaded=" << to_upload.size() << '\n';
    return true;
}

void CudaMoePool::discard_deferred_regrow(CudaContext& ctx) {
    clear_deferred_plan();
    if (!has_deferred_regrow() || !has_elastic_vmm()) {
        deferred_l1_slots = 0;
        return;
    }
    const auto device = ctx.activate();
    (void)cudaStreamSynchronize(ctx.stream());
    const int keep = std::max(l1_slots, 1);
    (void)vmm_gate->shrink_to_cells(keep);
    if (vmm_up) (void)vmm_up->shrink_to_cells(keep);
    (void)vmm_down->shrink_to_cells(keep);
    deferred_l1_slots = 0;
}

size_t CudaMoePool::elastic_shrinkable_bytes(bool allocation_failed, bool live_pressure) const {
    if (!has_elastic_vmm() || !readonly_cache || prefill_active || prefetch_slots > 0) return 0;
    const int floor = allocation_failed ? reclaim_floor(*this, live_pressure) : min_l1_slots;
    const int min_safe = std::max(floor, static_cast<int>(layers.size()));
    const size_t now = elastic_vram_bytes();
    const size_t deferred_bytes = has_deferred_regrow()
        ? (now > backing_for_slots(*this, l1_slots) ? now - backing_for_slots(*this, l1_slots) : 0)
        : 0;
    if (l1_slots <= min_safe) return deferred_bytes;
    const size_t floor_bytes = backing_for_slots(*this, min_safe);
    return now > floor_bytes ? (now - floor_bytes) : deferred_bytes;
}

namespace {

std::vector<detail::ElasticPoolState> snapshot_elastic_pools(std::span<CudaMoePool* const> pools,
                                                             bool allocation_failed,
                                                             bool live_pressure = false) {
    std::vector<detail::ElasticPoolState> states;
    states.reserve(pools.size());
    for (const auto* pool : pools) {
        const auto full = backing_for_slots(*pool, pool->max_l1_slots);
        states.push_back({
            .capacity_bytes = full - backing_for_slots(*pool, pool->min_l1_slots),
            .yielded_bytes = full - pool->elastic_vram_bytes(),
            .kv_floor_bytes = pool->elastic_kv_floor_bytes,
            .shrinkable_bytes = pool->elastic_shrinkable_bytes(allocation_failed, live_pressure),
        });
    }
    return states;
}

bool yield_across_pools(CudaContext& ctx, std::span<CudaMoePool* const> pools, size_t total_need,
                        bool allocation_failed, bool live_pressure = false) {
    if (!total_need || pools.empty()) return false;
    bool changed = false;
    size_t remaining = total_need;
    std::vector<bool> blocked(pools.size());
    while (remaining > 0) {
        std::vector<size_t> weights(pools.size(), 0);
        size_t total_avail = 0;
        for (size_t i = 0; i < pools.size(); ++i) {
            if (blocked[i]) continue;
            weights[i] = pools[i]->elastic_shrinkable_bytes(allocation_failed, live_pressure);
            total_avail += weights[i];
        }
        if (!total_avail) break;
        const auto shares = detail::distribute_weighted_bytes(std::min(remaining, total_avail), weights);
        for (size_t i = 0; i < pools.size() && remaining > 0; ++i) {
            if (!shares[i]) continue;
            const size_t ask = std::min({shares[i], remaining, weights[i]});
            if (!ask) continue;
            const int old_slots = pools[i]->l1_slots;
            const size_t freed = pools[i]->yield_elastic_vram(ctx, ask, live_pressure);
            changed |= pools[i]->l1_slots != old_slots;
            // Each iteration either repays bytes or drops a pool that could
            // not back its offer. Reassign the remainder to working pools.
            if (!freed) blocked[i] = true;
            remaining -= std::min(remaining, freed);
        }
    }
    return changed;
}

}  // namespace

bool CudaMoePool::reclaim_elastic_pools(CudaContext& ctx, std::span<CudaMoePool* const> pools,
                                        size_t target_kv_bytes, size_t retry_bytes, size_t extra_state_bytes) {
    std::vector<CudaMoePool*> active;
    active.reserve(pools.size());
    for (auto* pool : pools) {
        if (pool && pool->has_elastic_vmm()) active.push_back(pool);
    }
    if (active.empty()) return false;
    if (active.size() == 1 && !extra_state_bytes) {
        const int old_slots = active.front()->l1_slots;
        active.front()->reclaim_elastic_vram(ctx, target_kv_bytes, retry_bytes);
        return active.front()->l1_slots != old_slots;
    }
    const bool live_pressure = retry_bytes != 0;
    const auto states = snapshot_elastic_pools(active, retry_bytes != 0, live_pressure);
    const size_t total_need = detail::aggregate_elastic_reclaim_need(states, target_kv_bytes, retry_bytes,
                                                                   extra_state_bytes);
    return yield_across_pools(ctx, active, total_need, retry_bytes || extra_state_bytes, live_pressure);
}

bool CudaMoePool::yield_elastic_pools(CudaContext& ctx, std::span<CudaMoePool* const> pools, size_t bytes,
                                      bool live_pressure) {
    std::vector<CudaMoePool*> active;
    active.reserve(pools.size());
    for (auto* pool : pools) {
        if (pool && pool->has_elastic_vmm()) active.push_back(pool);
    }
    if (active.empty() || !bytes) return false;
    if (active.size() == 1) {
        const int old_slots = active.front()->l1_slots;
        active.front()->yield_elastic_vram(ctx, bytes, live_pressure);
        return active.front()->l1_slots != old_slots;
    }
    return yield_across_pools(ctx, active, bytes, /*allocation_failed=*/true, live_pressure);
}

bool CudaMoePool::regrow_elastic_pools(CudaContext& ctx, std::span<CudaMoePool* const> pools,
                                       size_t kv_reserved_bytes, size_t grow_bytes,
                                       bool reserve_graph, bool defer_uploads) {
    std::vector<CudaMoePool*> active;
    active.reserve(pools.size());
    for (auto* pool : pools) {
        if (pool && pool->has_elastic_vmm()) active.push_back(pool);
    }
    if (active.empty() || !grow_bytes) return false;
    if (active.size() == 1) {
        const int old_slots = active.front()->l1_slots;
        const int old_deferred = active.front()->deferred_l1_slots;
        active.front()->regrow_elastic_vram(ctx, kv_reserved_bytes, grow_bytes, reserve_graph, defer_uploads);
        return active.front()->l1_slots != old_slots || active.front()->deferred_l1_slots != old_deferred;
    }
    const auto states = snapshot_elastic_pools(active, /*allocation_failed=*/false);
    const auto plan = detail::plan_elastic_regrow(states, kv_reserved_bytes, grow_bytes,
        [&](size_t i, size_t budget) -> size_t {
            const auto& pool = *active[i];
            if (!budget || !pool.readonly_cache || pool.prefill_active || pool.prefetch_slots > 0) return 0;
            const size_t before = pool.elastic_vram_bytes();
            const int eff = pool.effective_l1_slots();
            const int target = backed_slot_target(pool, eff, pool.max_l1_slots, before + budget);
            const size_t after = backing_for_slots(pool, target);
            return after > before ? after - before : 0;
        });
    bool changed = false;
    size_t remaining = grow_bytes;
    for (size_t i = 0; i < active.size() && remaining > 0; ++i) {
        if (!plan.pool_grow_bytes[i]) continue;
        const size_t budget = std::min(plan.pool_grow_bytes[i], remaining);
        const int old_slots = active[i]->l1_slots;
        const int old_deferred = active[i]->deferred_l1_slots;
        const size_t added = active[i]->regrow_elastic_vram(ctx, plan.pool_kv_reserved[i], budget,
                                                            reserve_graph, defer_uploads);
        changed |= (active[i]->l1_slots != old_slots || active[i]->deferred_l1_slots != old_deferred);
        remaining -= std::min(remaining, added);
    }
    return changed;
}

}  // namespace fusionrt
#endif
