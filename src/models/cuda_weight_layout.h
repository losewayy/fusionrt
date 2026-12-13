#pragma once

#include "fit_offload.h"
#include "fusionrt/model_types.h"
#include <span>
#include <vector>

#ifdef FUSIONRT_ENABLE_CUDA
namespace fusionrt {
namespace model_io { struct LoadedModelRaw; }

DType cuda_matrix_dtype(const CostHardware&, const HostTensor&, bool is_vocab_head, bool keep_q8 = false);

// Dense-weight compression for large, partially-offloaded Safetensors MoE models
// (e.g. NVFP4 expert weights). When enabled, cuda_matrix_dtype() routes eligible
// 2D BF16 dense projections / lm_head / HC matrices to Q8_A so the VRAM they
// would have consumed becomes extra L1 expert slots. The flag is thread-local
// and only set for the duration of a model load, so budget and upload agree.
void set_cuda_dense_q8_compression(bool enabled);
bool cuda_dense_q8_compression();
size_t raw_heap_storage_bytes(const model_io::LoadedModelRaw& raw);
size_t cuda_mxfp4_panel_bytes(const HostTensor&);
DType mla_weight_dtype(DType);

size_t cuda_model_arena_bytes(const model_io::LoadedModelRaw&, const CostHardware&,
                             std::span<const int> placements = {}, bool pack_native = false,
                             const fit_offload::Plan* fit = nullptr, std::span<size_t> trunk_bytes = {},
                             bool offload_tok_embeddings = false, bool vmm_pooled_experts = false,
                             std::span<const std::vector<int32_t>> ranked_experts = {});

}  // namespace fusionrt
#endif
