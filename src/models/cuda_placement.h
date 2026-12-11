#pragma once

#include "cuda_weights.h"
#include "model_loader.h"
#include "../core/global_expert_arena.h"
#include "fusionrt/json.h"
#include <memory>

#ifdef FUSIONRT_ENABLE_CUDA
namespace fusionrt {

bool mapped_moe_slots(const MoEConfig&);
std::vector<MoeLayerHeat> load_moe_heat(std::span<const MoeLayerCost>, const MoEConfig&);

struct CudaWeightPlacement {
    CudaPlacementCommitment commitment;
    CudaPlacementReport report;
    std::shared_ptr<GlobalExpertArena> global_arena;
    bool offload_tok_embeddings = false;
    bool readonly_expert_cache = false;
    bool gather_tok_embeddings = false;
    bool fprof_seeded = false;
    int elastic_vmm_min_slots = 0;
    size_t elastic_kv_floor_bytes = 0;
    size_t elastic_kv_share_bytes = 0;
};

CudaWeightPlacement plan_cuda_placement(CudaContext&, model_io::LoadedModelRaw&, int override_count,
    const CudaLoadSettings&, DType&, bool owns_arena, size_t reclaim_bytes,
    MoePlacement&, bool* pack_native, fit_offload::Plan*, std::span<size_t> trunk_bytes,
    bool persist_heat_profile = false);

JsonObject cuda_placement_json(const CudaPlacementReport&);

}  // namespace fusionrt
#endif
