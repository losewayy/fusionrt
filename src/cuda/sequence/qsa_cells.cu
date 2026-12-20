#include <climits>
#include "qsa_attention.h"
#include "qsa_prompt.h"
#include "../cuda_common.cuh"
#include "attention_common.cuh"
#include "attention_mma.cuh"

#include <type_traits>

namespace fusionrt::cuda_ops {

#include "qsa_prompt.cuh"
#include "qsa_cells.cuh"

// Keep the flat and packed prompt kernels together so edits to their shared
// helpers do not instantiate the general sparse attention kernels again.
void qsa_detail::launch_qsa_prompt_256(const float* q, const half* k, const half* v, const int32_t* ids,
                                      float* out, int rows, int stride, int start, int blocks, float scale,
                                      cudaStream_t stream) {
    k_qsa_prompt_async_256<<<dim3(rows, 2), 128, 0, stream>>>(q, k, v, ids, out, stride, start, blocks, scale);
}

}  // namespace fusionrt::cuda_ops
