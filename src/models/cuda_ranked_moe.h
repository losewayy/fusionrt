#pragma once

#include "cuda_moe_pool.h"
#include "expert_store.h"
#include "../core/cpu_moe.h"
#include "../cuda/matmul/moe_device_dispatch.cuh"
#include "../cuda/matmul/ranked_moe.h"
#include "fusionrt/model_types.h"

#include <cstring>
#include <optional>
#include <stdexcept>

namespace fusionrt::ranked_moe {

inline bool can_allocate(const CudaMoePool& pool, CudaContext& ctx) {
    return pool.preserve_ranks && pool.readonly_cache && !pool.prefetch_slots && ctx.cpu_moe_q8() &&
           ctx.cpu_workers().count() > 1 && (pool.dtype_gate == DType::F8_E4M3_SCALED
               ? cpu_moe_ranked_fp8_gate_up(CpuMoeMode::ParallelQ8_1) != nullptr
               : cpu_moe_ranked_gate_up(CpuMoeMode::ParallelQ8_1) != nullptr);
}

// The mapped CPU dot and the GPU dot must use matching scales and lane order.
// Unpacked planes, a direct slot map, and a complete rank workspace are required
// on every supported width. The ordinary path still owns other representations.
inline std::optional<cuda_ops::RankedMoe> plan(const CudaSparseMoELayer& layer, const CudaMoePool& pool,
                                               int rows, const int32_t* ids, const float* weights) {
    const auto& c = layer.cfg;
    if (layer.geglu || c.gpu_resident_experts <= 0 || layer.borrowed_gate_up_w.data ||
        !pool.preserve_ranks || !layer.gpu_up_w.data || !layer.expert_store ||
        layer.gpu_gate_up_w.dtype != pool.dtype_gate || layer.gpu_up_w.dtype != pool.dtype_gate ||
        layer.gpu_down_w.dtype != pool.dtype_gate ||
        layer.expert_to_slot.size() != static_cast<size_t>(c.num_experts) ||
        !pool.readonly_cache || pool.disjoint_l2 || pool.prefetch_slots ||
        !pool.async_ring || !pool.async_ring->device_ranks() ||
        c.top_k > pool.async_ring->max_k() || c.top_k > 8 || c.hidden_size != pool.async_ring->hidden()) return {};
    const bool channel = pool.dtype_gate == DType::F8_E4M3_SCALED;
    if (channel) {
        const auto mapped = layer.expert_store->cpu_mapped_fp8(CpuMoeMode::ParallelQ8_1);
        if (!mapped || !mapped.rows || !mapped.gate_up_chunk || !mapped.down_chunk) return {};
    } else {
        if (pool.dtype_gate != DType::NVFP4 || layer.cpu_gate_scale.bytes().empty() ||
            layer.cpu_up_scale.bytes().empty()) return {};
        const auto mapped = layer.expert_store->cpu_mapped_nvfp4(CpuMoeMode::ParallelQ8_1);
        if (!mapped || !mapped.rows || !mapped.gate_up_chunk || !mapped.down_chunk) return {};
    }
    cuda_ops::RankedMoe route{c.hidden_size, c.intermediate_size, c.num_experts, c.top_k, rows,
        layer.d_expert_to_slot.ptr<int32_t>(), ids, weights,
        layer.gpu_gate_up_w.ptr<uint8_t>(), layer.gpu_up_w.ptr<uint8_t>(), layer.gpu_down_w.ptr<uint8_t>(),
        layer.gate_scale.ptr<float>(), layer.up_scale.ptr<float>(), channel};
    if (!route.supported(pool.unit_gate, pool.unit_up, pool.unit_down)) return {};
    return route;
}

// Validate the completed routes. Only staged projections still need copying.
inline void publish(const CpuMoeWorkspace& work, const cuda_ops::MoeAsyncSlotMeta& meta,
                    cuda_ops::MoeAsyncRingState& ring, bool direct) {
    const auto& jobs = work.jobs;
    const auto hidden = static_cast<size_t>(ring.hidden());
    auto* out = ring.host_ranks();
    if (!out || meta.K > ring.max_k() || meta.M > cuda_ops::kMoeAsyncMaxM ||
        jobs.size() != static_cast<size_t>(meta.miss_count) ||
        (!direct && work.down_dots.size() != jobs.size() * hidden))
        throw std::logic_error("Invalid mapped expert workspace");
    for (size_t j = 0; j < jobs.size(); ++j) {
        const auto rank = static_cast<size_t>(jobs[j].row);
        if (rank >= static_cast<size_t>(meta.M) * meta.K || !meta.miss_mask[rank])
            throw std::logic_error("Invalid cold expert rank");
        if (!direct) std::memcpy(out + rank * hidden, work.down_dots.data() + j * hidden, hidden * sizeof(float));
    }
}

}  // namespace fusionrt::ranked_moe
