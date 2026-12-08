#pragma once

#include "fusionrt/types.h"
#include <cuda.h>
#include <string>

namespace fusionrt {
class CudaContext;
namespace cuda_jit {

enum class DecodeOp { norm, add_norm, swiglu, geglu, gemv, pair };

struct DecodeSpec {
    DecodeOp op = DecodeOp::gemv;
    DType dtype = DType::F32;
    int n = 0;
    int k = 0;
    int secondary_n = 0;
    int warps = 0;
    int rows = 0;
};

struct DecodeKernel {
    DecodeSpec spec;
    CUfunction function = nullptr;
    unsigned grid = 0;
    unsigned shared = 0;
};

struct DecodeArguments {
    const void* input = nullptr;
    const void* weight = nullptr;
    float* output = nullptr;
    const float* residual = nullptr;
    const float* norm = nullptr;
    float* residual_out = nullptr;
    float epsilon = 0;
    const void* secondary_weight = nullptr;
    float* secondary_out = nullptr;
    void* test_q8 = nullptr;
};

bool supported(DecodeSpec);
std::string decode_source(DecodeSpec);
DecodeKernel prewarm_decode(CudaContext&, DecodeSpec);
void launch_decode(const DecodeKernel&, CUstream, DecodeArguments);

} // namespace cuda_jit
} // namespace fusionrt
