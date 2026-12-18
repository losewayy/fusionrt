#pragma once

#include "fusionrt/types.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace fusionrt {
class CudaArena;
}

namespace fusionrt::cuda_ops {

struct Nvfp4VerifyTarget {
    const void* weight = nullptr;
    DType dtype = DType::NVFP4;
    float* output = nullptr;
    int N = 0;
};

// Blackwell SM120 narrow-batch (M = 2..8) NVFP4 / NVFP4_SCALED native FP4 Tensor Core
// verify path using transposed m16n8k64 (A=16 weight rows, B=M<=8 activations) with
// 2-term residual activation quantization and optional fused residual add + RMSNorm.
bool try_nvfp4_verify_tc_f32(const float* x, const float* residual, const float* norm_w,
                             float* res_out, const void* w, DType w_dtype, float* y,
                             int M, int N, int K, float eps,
                             CudaArena& scratch, cudaStream_t stream);

// Shared-input variant: quantizes x once to 2-term NVFP4 and executes all NVFP4 /
// NVFP4_SCALED targets via the SM120 transposed m16n8k64 Tensor Core verify kernel.
bool try_nvfp4_verify_tc_shared_f32(const float* x, const Nvfp4VerifyTarget* targets,
                                    int target_count, int M, int K,
                                    CudaArena& scratch, cudaStream_t stream);

// Blackwell SM120 narrow-batch (M = 2..8) MXFP4 native FP4 Tensor Core verify path
// using transposed m16n8k64 with 2-term residual UE8M0 activation quantization and
// direct on-the-fly BlockMxfp4 or prepacked-panel weight consumption.
bool try_mxfp4_verify_tc_f32(const float* x, const float* residual, const float* norm_w,
                             float* res_out, const void* w, const void* prepacked, float* y,
                             int M, int N, int K, float eps,
                             CudaArena& scratch, cudaStream_t stream);

}  // namespace fusionrt::cuda_ops

namespace fusionrt::cuda_ops::nvfp4_sm120 {

void quantize_add_rmsnorm_f32(const float* x, const float* residual, const float* norm_w,
                              float* res_out, float eps, void* act_buf,
                              int rows, int K, cudaStream_t stream);

void gemm_verify_tc(const void* act_buf, const void* w, DType w_dtype, float* y,
                    int M, int N, int K, cudaStream_t stream);

}  // namespace fusionrt::cuda_ops::nvfp4_sm120

namespace fusionrt::cuda_ops::mxfp4_sm120 {

size_t verify_act_bytes(int rows, int K);

void launch_verify_tc_f32(const float* x, const float* residual, const float* norm_w,
                          float* res_out, const void* w, const void* prepacked, float* y,
                          int M, int N, int K, float eps, void* scratch, cudaStream_t stream);

}  // namespace fusionrt::cuda_ops::mxfp4_sm120
#endif
