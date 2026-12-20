#pragma once

#ifdef FUSIONRT_ENABLE_CUDA
#include "cuda_moe_pool.h"
#include "expert_store.h"
#include "loaded_model_weights.h"
#include "../core/cpu_moe.h"

#include <algorithm>
#include <array>
#include <future>
#include <map>
#include <stdexcept>
#include <system_error>

namespace fusionrt::resident_upload {

struct PoolAssign {
    std::shared_ptr<CudaMoePool> pool;
    int pool_layer = -1;
    int slot_offset = 0;
    int moe_index = -1;
    std::vector<int32_t> slot_assignment;
};

// A plan is all-or-nothing: every resident slot has a unique destination and
// an immutable source. Keep its mappings alive even if a partially built
// layer is destroyed while the loader unwinds.
struct ResidentPlan {
    std::vector<std::shared_ptr<const ExpertStore>> sources;
    std::vector<ExpertUpload> copies;
};

inline ResidentPlan plan_resident_upload(model_io::LoadedModelRaw& raw,
                                         std::span<const std::shared_ptr<CudaMoePool>> pools,
                                         std::span<const PoolAssign> assignments,
                                         const std::vector<std::vector<int32_t>>& ranks) {
    if (assignments.size() != raw.layers.size() || pools.empty()) return {};
    ResidentPlan plan;
    std::map<const CudaMoePool*, std::vector<bool>> slots;
    for (const auto& pool : pools) {
        if (pool->disjoint_l2 || pool->layers.size() < 2 || pool->l1_slots <= 0 ||
            pool->readonly_cache != pools.front()->readonly_cache) return {};
        slots[pool.get()].resize(static_cast<size_t>(pool->l1_slots));
    }
    for (size_t i = 0; i < assignments.size(); ++i) {
        auto& layer = raw.layers[i];
        if (layer.router_w.bytes().empty()) continue;
        const auto& pa = assignments[i];
        const auto it = slots.find(pa.pool.get());
        if (it == slots.end() || pa.pool_layer < 0 || pa.slot_assignment.empty()) return {};
        auto& assigned = it->second;
        const auto count = assigned.size();
        const auto& pool = *pa.pool;
        const std::array banks{&pool.gpu_gate_up_w, &pool.gpu_up_w, &pool.gpu_down_w};
        const std::array units{pool.unit_gate, pool.unit_up, pool.unit_down};
        auto& store = layer.expert_store;
        if (!store) store = ExpertStore::from_mapped(layer.experts_gate_up, layer.experts_up, layer.experts_down);
        if (!store || (store->has_encoded_planes() && store->mapped_layout() != MappedWeightLayout::ModelOptNvfp4))
            return {};
        for (size_t p = 0; p < banks.size(); ++p)
            if (store->expert_bytes(p) != units[p] ||
                (units[p] && (!banks[p]->data || banks[p]->nbytes() / count < units[p]))) return {};
        plan.sources.push_back(store);
        for (size_t s = 0; s < pa.slot_assignment.size(); ++s) {
            const int id = ranks.empty() || ranks.at(i).empty() ? static_cast<int>(s) : ranks.at(i).at(s);
            const auto slot = static_cast<size_t>(pa.slot_assignment[s]);
            if (slot >= count || assigned[slot]) throw std::logic_error("Invalid resident expert slot");
            assigned[slot] = true;
            for (size_t p = 0; p < banks.size(); ++p) {
                if (!units[p]) continue;
                const auto source = store->expert(p, id);
                if (source.size() != units[p]) throw std::logic_error("Invalid resident expert size");
                plan.copies.push_back({banks[p]->ptr<uint8_t>() + units[p] * slot, source});
            }
        }
    }
    for (const auto& [pool, assigned] : slots)
        if (std::find(assigned.begin(), assigned.end(), false) != assigned.end()) return {};
    // Read neighboring projections together, preserving the original rank-to-slot map.
    std::sort(plan.copies.begin(), plan.copies.end(), [](const ExpertUpload& a, const ExpertUpload& b) {
        return reinterpret_cast<uintptr_t>(a.source.values) < reinterpret_cast<uintptr_t>(b.source.values);
    });
    return plan;
}

// The caller owns the stream in its active context. Destroy the async future
// first so exception unwinding joins before releasing the stream or the pool.
struct ResidentUpload {
private:
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)>
        stream{nullptr, cudaStreamDestroy};
    std::future<void> completion;

public:
    bool queued() const noexcept { return completion.valid(); }
    void finish() {
        if (queued()) completion.get();
    }

    ResidentUpload() = default;
    ResidentUpload(const ResidentUpload&) = delete;
    ResidentUpload& operator=(const ResidentUpload&) = delete;

    void start(CudaContext& ctx, model_io::LoadedModelRaw& raw,
               std::span<const std::shared_ptr<CudaMoePool>> pools,
               std::span<const PoolAssign> assignments, const std::vector<std::vector<int32_t>>& ranks) {
        if (pools.empty() || !pools.front()->readonly_cache || ctx.cost_hardware().pcie_h2d_gbps <= 0.0) return;
        ResidentPlan plan;
        std::unique_ptr<CpuWorkers> team;
        try {
            plan = plan_resident_upload(raw, pools, assignments, ranks);
            if (plan.copies.empty()) return;
            const int workers = ctx.cpu_workers().count();
            if (workers < 2) return;
            // Dense compression owns the context team during the layer walk.
            team = std::make_unique<CpuWorkers>(workers / 2 + workers % 2);
        } catch (const std::system_error&) {
            return;
        } catch (const std::bad_alloc&) {
            return;
        }
        ctx.synchronize();
        cudaStream_t handle = nullptr;
        const auto status = cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking);
        if (status == cudaErrorMemoryAllocation || status == cudaErrorNotSupported) {
            (void)cudaGetLastError();
            return;
        }
        FUSIONRT_CUDA_CHECK(status);
        stream.reset(handle);
        try {
            completion = std::async(std::launch::async,
                [device = ctx.driver_context(), cache = pools.front()->readonly_cache, handle,
                 plan = std::move(plan), team = std::move(team)] {
                    const CudaDeviceGuard guard(device);
                    try {
                        cache->upload_resident(plan.copies, handle, *team);
                        FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(handle));
                    } catch (...) {
                        (void)cudaStreamSynchronize(handle);
                        throw;
                    }
                });
        } catch (...) {
            // Only launch errors reach this catch (including native scheduler
            // failures). Worker exceptions are observed later through get().
            stream.reset();
        }
    }
};

}  // namespace fusionrt::resident_upload
#endif
