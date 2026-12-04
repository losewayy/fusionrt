#pragma once

#include "cuda_weights.h"
#include "model_loader.h"
#include "../core/global_expert_arena.h"
#include "fusionrt/json.h"
#include <memory>

#ifdef FUSIONRT_ENABLE_CUDA
namespace fusionrt {

DType cuda_matrix_dtype(const CostHardware&, const HostTensor&, bool is_vocab_head);
size_t cuda_mxfp4_panel_bytes(const HostTensor&);
DType mla_weight_dtype(DType);
bool mapped_moe_slots(const MoEConfig&);
std::vector<MoeLayerHeat> load_moe_heat(std::span<const MoeLayerCost>, const MoEConfig&);

struct CudaWeightPlacement {
    CudaPlacementCommitment commitment;
    CudaPlacementReport report;
    std::shared_ptr<GlobalExpertArena> global_arena;
};

size_t cuda_model_arena_bytes(const model_io::LoadedModelRaw&, const CostHardware&,
                             std::span<const int> placements = {}, bool pack_native = false,
                             const fit_offload::Plan* fit = nullptr, std::span<size_t> trunk_bytes = {});
CudaWeightPlacement plan_cuda_placement(CudaContext&, model_io::LoadedModelRaw&, int override_count,
    const CudaLoadSettings&, DType&, bool owns_arena, size_t reclaim_bytes,
    MoePlacement&, bool* pack_native, fit_offload::Plan*, std::span<size_t> trunk_bytes,
    bool persist_heat_profile = false);

JsonObject cuda_placement_json(const CudaPlacementReport&);

}  // namespace fusionrt
#endif
