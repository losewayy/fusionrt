#pragma once

#include "fusionrt/types.h"
#include <cuda.h>
#include <atomic>
#include <memory>
#include <stdexcept>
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

struct DecodeRejection {
    std::atomic_bool disabled{false};
    std::shared_ptr<std::atomic_uint64_t> generation;
};

struct DecodeKernel {
    DecodeSpec spec;
    CUfunction function = nullptr;
    unsigned grid = 0;
    unsigned shared = 0;
    std::shared_ptr<DecodeRejection> rejection;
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
CUresult launch_decode(const DecodeKernel&, CUstream, DecodeArguments);

// Unrecoverable driver errors must bypass capture handlers that retry runtime errors.
class JitDeviceError : public std::exception {
public:
    JitDeviceError(CUresult, const char* operation);
    const char* what() const noexcept override { return message_.c_str(); }

private:
    std::string message_;
};

struct JitCaptureRejected : std::runtime_error {
    using std::runtime_error::runtime_error;
};

bool jit_launch_rejected(CUresult);
void require_jit_stream_healthy(CUstream, const char* operation);
void require_eager_jit_fallback(CUresult, CUstream);

} // namespace cuda_jit
} // namespace fusionrt
