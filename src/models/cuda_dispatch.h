#pragma once

#include "fusionrt/model_types.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/cuda_kernels.h"

namespace fusionrt {
namespace cuda_jit { struct DecodeKernel; struct DecodeArguments; }

enum class CudaLinearExecution {
    Unobserved, Fp32Simt, Fp16Tensor, Bf16Tensor, CublasFp16, CublasSgemm, CublasBf16x9,
    Int8Tensor, Dp4a, Mixed, CublasBf16, Mxfp4Tensor
};

struct CudaLinearObservation {
    CudaLinearExecution execution = CudaLinearExecution::Unobserved;
    bool batched = false;
    bool fused_rotation = false;

    static void record(CudaLinearObservation* out, CudaLinearExecution value) {
        if (!out) return;
        if (out->execution == CudaLinearExecution::Unobserved) out->execution = value;
        else if (out->execution != value) out->execution = CudaLinearExecution::Mixed;
    }
};

using DecodeGemv = decltype(&cuda_ops::gemv_q4_a_q8_1);
using PrefillMmq = decltype(&cuda_ops::mmq_q4_a_q8_1);
DecodeGemv decode_gemv(DType dtype);
#ifdef FUSIONRT_HAS_NVRTC
bool try_decode_jit(CudaContext&, const cuda_jit::DecodeKernel*, cuda_jit::DecodeArguments, CudaLinearObservation*);
#endif
PrefillMmq prefill_mmq(DType dtype);
bool supports_cuda_mmq_prefill(DType dtype);
int cuda_mmq_prefill_min_rows(const CudaContext& ctx);
void dispatch_q8_1_decode_rows(CudaContext&, const void* q8, const Tensor& weight, float* out,
                                int rows, int cols, int width, CudaLinearObservation* = nullptr);
struct SharedLinearTarget {
    const Tensor* w = nullptr;
    float* y = nullptr;
};
bool dispatch_shared_q8_1_linears(CudaContext& ctx, const float* x, int M, int K,
                                  std::span<const SharedLinearTarget> targets,
                                  bool use_fused, bool verify = false);
bool use_codec_mmq(const CudaContext& ctx, int rows, bool allow_prefill);
bool use_batched_q8_1(const CudaContext& ctx, const Tensor& w, int rows, int cols, bool use_fused, bool verify);
bool use_hadamard_q8_1(const CudaContext& ctx, const Tensor& w, int rows, bool use_fused, bool verify);

class CudaModelWeights;
// Device-planned zero-doorbell MoE hooks. `moe_device_codec_eligible` is the
// format-polymorphic gate (Q4_K/Q4_0/IQ4_XS/MXFP4/NVFP4) shared by every
// model family; the other two mirror the arena slot map and launch a plan.
bool cuda_moe_device_codec_eligible(DType dtype);
void cuda_moe_device_sync_slots(CudaContext& ctx, CudaModelWeights& weights);
bool cuda_moe_device_plan(CudaContext& ctx, CudaModelWeights& weights, int layer,
                          const int32_t* d_routed_ids, const float* d_routed_weights,
                          int T, int K);
void dispatch_linear(CudaContext& ctx, const float* x, const Tensor& w, float* y, int M, int N, int K,
                     bool use_fused, bool verify = false, CudaLinearObservation* observed = nullptr,
                     bool independent_decode = false, const cuda_jit::DecodeKernel* jit = nullptr);
struct Bf16PairGate {
    const float* input = nullptr;
    int stride = 0;
    int offset = 0;
};
bool try_dense_ple_prefill(CudaContext& ctx, const float* x, const Tensor& w, float* y, int M, int N, int K,
                           CudaLinearObservation* observed = nullptr, Bf16PairGate gate = {});
void dispatch_rmsnorm_linear(CudaContext& ctx, const float* x, const Tensor& norm_w, const Tensor& w,
                             float* y, int M, int N, int K, float eps, bool use_fused, bool verify = false,
                             CudaLinearObservation* observed = nullptr, bool independent_decode = false,
                             const cuda_jit::DecodeKernel* jit = nullptr);
void dispatch_add_rmsnorm_linear(CudaContext& ctx, const float* a, const float* b,
                                 const Tensor& norm_w, const Tensor& w,
                                 float* res_out, float* y, int M, int N, int K, float eps, bool use_fused,
                                 bool verify = false, CudaLinearObservation* observed = nullptr,
                                 bool independent_decode = false, const cuda_jit::DecodeKernel* jit = nullptr);

inline Tensor cuda_scratch(CudaContext& ctx, std::initializer_list<int64_t> shape, DType dtype = DType::F32) {
    Tensor t = Tensor::make_contiguous(shape, dtype, Backend::CUDA);
    t.data = ctx.scratch_arena().alloc(t.nbytes());
    return t;
}

namespace model_io {
void vision_linear_cuda(CudaContext& ctx, const Tensor& input, const Tensor& weight, Tensor& output, int rows);
}  // namespace model_io

}  // namespace fusionrt
#endif
