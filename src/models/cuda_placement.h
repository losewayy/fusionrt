#pragma once

#include "cuda_weights.h"
#include "model_loader.h"

#ifdef FUSIONRT_ENABLE_CUDA
namespace fusionrt {

DType cuda_matrix_dtype(const CostHardware&, const HostTensor&, bool is_vocab_head);
size_t cuda_mxfp4_panel_bytes(const HostTensor&);
DType mla_weight_dtype(DType);
bool mapped_moe_slots(const MoEConfig&);
std::vector<MoeLayerHeat> load_moe_heat(std::span<const MoeLayerCost>, const MoEConfig&);

size_t cuda_model_arena_bytes(const model_io::LoadedModelRaw&, const CostHardware&,
                             std::span<const int> placements = {}, bool pack_native = false,
                             const fit_offload::Plan* fit = nullptr, std::span<size_t> trunk_bytes = {});
CudaPlacementCommitment place_cuda_experts(CudaContext&, model_io::LoadedModelRaw&, int override_count,
    size_t requested_kv_bytes, int active_tokens, int slots, DType&, bool owns_arena, size_t reclaim_bytes,
    MoePlacement&, size_t attached_device_bytes, size_t attached_resident_device_bytes,
    bool* pack_native, fit_offload::Plan*, std::span<size_t> trunk_bytes);

}  // namespace fusionrt
#endif
