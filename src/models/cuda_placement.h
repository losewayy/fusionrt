#pragma once

#include "cuda_weights.h"
#include "model_loader.h"
#include "../core/global_expert_arena.h"
#include "fusionrt/json.h"
#include <memory>

#ifdef FUSIONRT_ENABLE_CUDA
namespace fusionrt {

DType cuda_matrix_dtype(const CostHardware&, const HostTensor&, bool is_vocab_head);

// Dense-weight compression for large, partially-offloaded Safetensors MoE models
// (e.g. NVFP4 expert weights). When enabled, cuda_matrix_dtype() routes eligible
// 2D BF16 dense projections / lm_head / HC matrices to Q8_0 so the VRAM they
// would have consumed becomes extra L1 expert slots. The flag is thread-local
// and only set for the duration of a model load, so budget and upload agree.
void set_cuda_dense_q8_compression(bool enabled);
bool cuda_dense_q8_compression();
size_t raw_heap_storage_bytes(const model_io::LoadedModelRaw& raw);
size_t cuda_mxfp4_panel_bytes(const HostTensor&);
DType mla_weight_dtype(DType);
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
};

size_t cuda_model_arena_bytes(const model_io::LoadedModelRaw&, const CostHardware&,
                             std::span<const int> placements = {}, bool pack_native = false,
                             const fit_offload::Plan* fit = nullptr, std::span<size_t> trunk_bytes = {},
                             bool offload_tok_embeddings = false);
CudaWeightPlacement plan_cuda_placement(CudaContext&, model_io::LoadedModelRaw&, int override_count,
    const CudaLoadSettings&, DType&, bool owns_arena, size_t reclaim_bytes,
    MoePlacement&, bool* pack_native, fit_offload::Plan*, std::span<size_t> trunk_bytes,
    bool persist_heat_profile = false);

JsonObject cuda_placement_json(const CudaPlacementReport&);

}  // namespace fusionrt
#endif
