#pragma once

#include "fit_offload.h"
#include "fusionrt/cost_model.h"

namespace fusionrt {

// Charge the requested margin once. An oversized request exhausts the
// budget so the usual placement failure path reports the unmet commitments.
constexpr size_t cuda_moe_arena_reserve(size_t available, int requested_mib) noexcept {
    if (requested_mib <= 0) return 0;
    constexpr size_t mib = 1024 * 1024;
    const auto count = static_cast<size_t>(requested_mib);
    return count > available / mib ? available : count * mib;
}

struct CudaMoeDeviceBudget {
    bool fits = false;
    size_t expert_bytes = 0;
    size_t graph_bytes = 0;
    size_t graph_growth_bytes = 0;
};

// Available bytes are net of the static reserve and any already-budgeted
// growth. Mandatory weights, state and active KV must fit even in eager mode.
inline CudaMoeDeviceBudget cuda_moe_device_budget(size_t available, size_t fixed, size_t kv,
                                               size_t graph, size_t unbudgeted_growth) {
    if (fixed > available || kv > available - fixed) return {};
    const auto spare = available - fixed - kv;
    if (graph && graph <= spare) {
        const auto growth = std::min(unbudgeted_growth, spare - graph);
        return {true, spare - graph - growth, graph, growth};
    }
    return {true, spare, 0, 0};
}

struct CudaGraphHeadroomError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// A resource refusal is valid only for the current allocation window.
// A compiler/driver error must not be retried on each new KV page.
struct DecodeGraphAdmission {
    int retry_page = 0;
    bool failed = false;
    bool allows(int page) const { return !failed && page >= retry_page; }
    void denied(int page, bool temporary) {
        failed = !temporary;
        retry_page = page + 1;
    }
};

// Per request and verification width. A failed capture can still be in use
// until the current traversal commits. Only prepare on a later traversal.
struct VerificationGraphAdmission {
    bool prepared = false;
    int retry_page = 0;

    void denied(int page) {
        if (!retry_page) {
            prepared = false;  // one immediate chance to yield elastic memory
            retry_page = page + 1;
        }
    }

    bool prepare(int page, auto&& recovered) {
        if (prepared) {
            if (!retry_page || page < retry_page) return false;
            retry_page = page + 1;
            if (!recovered()) return false;
        }
        prepared = true;
        return true;
    }
};

struct CudaMemoryBudget {
    size_t free = 0, total = 0;
    std::optional<fit_offload::WddmMemory> wddm;
    bool uses_wddm = false;
    std::optional<size_t> nvml_free = std::nullopt;

    size_t headroom(size_t reclaimable = 0) const {
        const auto process_headroom = fit_offload::residency_headroom(free, wddm, reclaimable);
        if (!nvml_free) return process_headroom;
        // Do not assume that all releasable allocations are locally resident.
        const auto resident = wddm ? std::min(wddm->usage, total - std::min(total, *nvml_free)) : 0;
        return std::min(process_headroom, fit_offload::add(*nvml_free, std::min(reclaimable, resident)));
    }

    // A dense model can forgo a graph and optional device checkpoints to keep
    // its trunk resident. Never relax the margin without live physical accounting.
    size_t tight_eager_headroom(size_t reclaimable = 0) const {
        if (!nvml_free) return 0;
        const auto bytes = headroom(reclaimable);
        return bytes - std::min(bytes, fit_offload::kRuntimeHeadroom);
    }

    size_t graph_reserve() const { return uses_wddm ? 256 * 1024 * 1024 : 0; }

    size_t capture_reserve(bool elastic) const {
        return fit_offload::add(static_reserve(elastic), graph_reserve());
    }

    bool has_graph_headroom(bool elastic, size_t pending_kv = 0) const {
        if (!uses_wddm) return true;
        const auto reserve = capture_reserve(elastic);
        const auto free_bytes = headroom();
        return free_bytes >= reserve && pending_kv <= free_bytes - reserve;
    }

    size_t budget() const { return wddm ? std::min(wddm->budget, total) : total; }
    struct ExpertRoom {
        size_t yield_bytes;
        size_t grow_bytes;

        // A WDDM demotion can persist when the process is below budget.
        // Make space once per increase, never once per token or per turn.
        // Once covered, keep the persisting demoted footprint as a headroom
        // reserve rather than blocking regrowth forever after large KV frees.
        ExpertRoom account_demotion(size_t demoted, size_t& covered, size_t returned_backing = 0) const {
            if (!demoted) {
                covered = 0;
                return *this;
            }
            // A prefix transition can return entire KV/QSA slabs before the first
            // WDDM sample. Don't demand the same release again from experts.
            // Require both a physical release and independent live headroom;
            // the full displaced footprint still stays reserved below.
            if (!yield_bytes && grow_bytes > demoted && returned_backing >= demoted)
                covered = std::max(covered, demoted);
            const size_t extra = demoted - std::min(demoted, covered);
            covered = std::max(covered, demoted);
            const size_t yield = std::max(yield_bytes, extra);
            const size_t grow = (!yield && grow_bytes > demoted) ? (grow_bytes - demoted) : 0;
            return {yield, grow};
        }
    };

    // CUDA reports zero free bytes even when the WDDM budget has shrunk
    // below current usage. Repay that debt before recapturing a graph.
    ExpertRoom expert_room(bool elastic, bool graph, size_t pending_kv) const {
        const auto reserve = graph ? capture_reserve(elastic) : static_reserve(elastic);
        return room_for(fit_offload::add(reserve, pending_kv));
    }

    ExpertRoom room_for(size_t needed) const {
        const auto live = headroom();
        if (live >= needed) return {0, live - needed};
        const auto debt = wddm && wddm->usage > wddm->budget ? wddm->usage - wddm->budget : 0;
        return {fit_offload::add(needed - live, debt), 0};
    }

    std::optional<size_t> profile_headroom(double vram_total_mb, size_t reclaimable = 0,
                                           size_t known_resident = 0) const {
        const double bytes = vram_total_mb * 1024.0 * 1024.0;
        if (!(bytes > 0 && bytes < static_cast<double>(total))) return std::nullopt;
        const auto limit = static_cast<size_t>(bytes);
        const auto measured = wddm ? wddm->usage : total - std::min(total, free);
        const auto used = std::max(known_resident, measured - std::min(measured, reclaimable));
        return limit - std::min(limit, used);
    }


    size_t static_reserve(bool elastic) const {
        if (!uses_wddm) return 0;
        constexpr size_t mib = 1024 * 1024;
        // NVML already deducts all desktop clients. Only reserve local growth.
        if (nvml_free) return std::min(budget(), 256 * mib);
        if (!wddm || !elastic) return wddm_residency_reserve(budget());
        // DXGI reports a live process budget, not guaranteed local residency.
        // Leave room for driver allocations and budget changes during inference.
        return std::min(budget(), std::clamp(budget() / 16, 512 * mib, 1024 * mib));
    }
};

struct CudaResourcePlan {
    size_t live_headroom;
    size_t residency_reserve;
    size_t pending_device_bytes;
    std::optional<size_t> profile_headroom;

    size_t available(size_t headroom_without_reserve) const noexcept {
        const size_t capped = std::min(headroom_without_reserve, profile_headroom.value_or(live_headroom));
        return capped - std::min(capped, pending_device_bytes);
    }
};

// Partial MoE uses live physical headroom. A performance estimate carried by
// a saved profile is not an operator-specified cap for this placement.
inline CudaResourcePlan plan_cuda_resources(const CudaMemoryBudget& memory, bool live_expert_budget,
                                            double profile_mib, size_t reclaimable, size_t known_resident,
                                            size_t pending, bool elastic) {
    auto headroom = memory.headroom(reclaimable);
    if (live_expert_budget) {
        // Attachments known to the caller are a lower bound on occupancy when
        // DXGI lags allocation. Do not charge them twice against live free bytes.
        headroom = std::min(headroom, memory.total - std::min(memory.total, known_resident));
    }
    return {headroom, memory.static_reserve(elastic), pending,
            live_expert_budget ? std::nullopt
                               : memory.profile_headroom(profile_mib, reclaimable, known_resident)};
}

#ifdef FUSIONRT_ENABLE_CUDA
class CudaContext;
CudaMemoryBudget sample_cuda_memory(const CudaContext& ctx, bool required = false);
std::optional<size_t> cuda_local_demotion(const CudaContext& ctx);
// Shared GPU-mapped system memory used for pinned buffers. Unavailable on Linux/TCC.
std::optional<fit_offload::WddmMemory> query_wddm_nonlocal_memory(int device_id);
#endif

}  // namespace fusionrt
