#pragma once

#include "cuda_weights.h"
#include "fusionrt/cost_model.h"
#include "model_loader.h"
#include "../core/global_expert_arena.h"
#include "fusionrt/json.h"
#include <memory>

#ifdef FUSIONRT_ENABLE_CUDA
namespace fusionrt {

bool mapped_moe_slots(const MoEConfig&);
std::vector<MoeLayerHeat> load_moe_heat(std::span<const MoeLayerCost>, const MoEConfig&);

// Planning and upload must use identical physical banks, including codec
// distinctions which do not necessarily change the number of bytes per slot.
struct CudaMoeBucket {
    struct Key {
        DType gu_dt, up_dt, d_dt;
        int64_t gu1, gu2, up1, up2, d1, d2;
        size_t unit_g, unit_u, unit_d;
        int E;
        bool geglu;
        bool operator==(const Key&) const = default;
    } key;
    std::vector<size_t> raw_layers;
    int total_slots = 0;
    std::shared_ptr<CudaMoePool> pool;
};

std::vector<CudaMoeBucket> cuda_moe_buckets(const model_io::LoadedModelRaw&, std::span<const int> placement);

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
    std::vector<int> elastic_pool_min_slots;
};

CudaWeightPlacement plan_cuda_placement(CudaContext&, model_io::LoadedModelRaw&, int override_count,
    const CudaLoadSettings&, DType&, bool owns_arena, size_t reclaim_bytes,
    MoePlacement&, bool* pack_native, fit_offload::Plan*, std::span<size_t> trunk_bytes,
    bool persist_heat_profile = false);

JsonObject cuda_placement_json(const CudaPlacementReport&);

}  // namespace fusionrt
#endif
