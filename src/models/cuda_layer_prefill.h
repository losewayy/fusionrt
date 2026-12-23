#pragma once

#include "cuda_ir.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <atomic>

namespace fusionrt {

class CudaSessionManager;
class CudaPrefillProgress;

// Each segment ends at a routed layer with exactly one live residual, or at
// the end of the graph. Unproven boundaries keep the usual token-major path.
std::vector<CudaIRSegment> plan_cuda_layer_prefill(CudaIRWorkspace&);

size_t cuda_dense_prefill_floats_per_row(const DenseGQAConfig& d, std::span<const CudaDenseGQALayer> layers);

size_t cuda_layer_prefill_scratch_bytes(const CudaModelWeights&, int logical_rows, int tile_rows,
                                        size_t grouped_floor);

void execute_cuda_layer_prefill(CudaContext&, CudaIRWorkspace&, const CudaSessionManager&,
                                std::span<const CudaIRSegment>, Tensor& hidden, const Tensor& ids,
                                Tensor& logits, int position, int rows, int tile_rows,
                                bool compute_logits, const std::atomic_bool* cancel, CudaPrefillProgress* progress,
                                int rope_offset = 0);

}  // namespace fusionrt
#endif
