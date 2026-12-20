#pragma once

#include "fusionrt/cuda_backend.h"
#include "fusionrt/quant_basis.h"
#include "fusionrt/tensor.h"

#include <utility>
#include <vector>

namespace fusionrt::cuda_ops {

void linear_f32(const float* x, const float* w, float* y,
                int M, int N, int K, cudaStream_t stream);

// Mixed-precision linear: F32 activations, F16/BF16 weights -> F32 outputs (supports M >= 1)
void linear_w_f16_f32(const float* x, const uint16_t* w, float* y,
                      int M, int N, int K, cudaStream_t stream);

void linear_w_bf16_f32(const float* x, const uint16_t* w, float* y,
                       int M, int N, int K, cudaStream_t stream);

void linear_q8_0_unfused(const float* x, const void* w_q8, float* y,
                         int M, int N, int K, void* scratch_f32_w, cudaStream_t stream);

void linear_q4_0_unfused(const float* x, const void* w_q4, float* y,
                         int M, int N, int K, void* scratch_f32_w, cudaStream_t stream);

void gemv_q4_a_q8_1(const void* x_q8, const void* w_q4_a, float* y, int N, int K, cudaStream_t stream,
                   GemvGeometry geometry = {});
void gemv_q8_a_q8_1(const void* x_q8, const void* w_q8_a, float* y, int N, int K, cudaStream_t stream,
                   GemvGeometry geometry = {});
void gemv_q6_k_q8_1(const void* x_q8, const void* w_q6_k, float* y, int N, int K, cudaStream_t stream,
                   GemvGeometry geometry = {});
void gemv_q4_k_q8_1(const void* x_q8, const void* w_q4_k, float* y, int N, int K, cudaStream_t stream,
                   GemvGeometry geometry = {});
void gemv_q4_ka_q8_1(const void* x, const void* w, float* y, int N, int K, cudaStream_t stream,
                     GemvGeometry geometry = {});
void gemv_q6_a_q8_1(const void* x, const void* w, float* y, int N, int K, cudaStream_t stream,
                     GemvGeometry geometry = {});
void gemv_q5_ka_q8_1(const void* x, const void* w, float* y, int N, int K, cudaStream_t stream,
                      GemvGeometry geometry);
void gemv_batched_q5_ka_q8_1(const void* x, const void* w, float* y, int M, int N, int K,
                              cudaStream_t stream, GemvGeometry geometry);
void linear_q5_ka_f32(const float* x, const void* w, float* y, int M, int N, int K, cudaStream_t stream);
void gemv_q5_k_q8_1(const void* x_q8, const void* w_q5_k, float* y, int N, int K, cudaStream_t stream,
                   GemvGeometry geometry = {});

bool gemv_batched_q8_1(const void* x, const void* w, DType dtype, float* y, int M, int N, int K,
                       cudaStream_t stream, GemvGeometry geometry, bool cache_activations);
bool gemv_batched_q8_1(const void* x, const void* w, DType dtype, float* y, int M, int N, int K,
                       cudaStream_t stream, GemvGeometry geometry, bool cache_activations, bool& used_mma);
bool gemv_batched_q8_1_indexed(const void* x, const void* w, DType dtype, const int32_t* row_ids,
                               float* y, int M, int N, int K, cudaStream_t stream);

// Small packed-weight projection with explicit Q8_1 activation precision.
// Returns false for unsupported types or shapes, without writing the output.
bool supports_packed_gemv_q8_1(DType dtype);
// Set decode_order for rows that must reproduce single-token IQ accumulation.
bool packed_gemv_q8_1(const void* x, const void* w, DType dtype, float* y, int M, int N, int K,
                      cudaStream_t stream, GemvGeometry geometry = {}, bool decode_order = false);

bool project_q4_a_and_q8_a(const void* x, const void* q4, const void* q8, float* y4, float* y8,
                          int M, int N4, int N8, int K, cudaStream_t stream, GemvGeometry geometry);

void mmq_q4_a_q8_1(const void* x_q8, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw = {});
void mmq_q8_a_q8_1(const void* x_q8, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw = {});
void mmq_q6_k_q8_1(const void* x_q8, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw = {});
void mmq_q4_k_q8_1(const void* x_q8, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw = {});
void mmq_q4_ka_q8_1(const void* x_q8, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw = {});
void mmq_q6_a_q8_1(const void* x_q8, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw = {});
void mmq_q5_ka_q8_1(const void* x_q8, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw);
void mmq_q5_k_q8_1(const void* x_q8, const void* w, float* y, int M, int N, int K, cudaStream_t stream,
                     const CostHardware& hw = {});
void mmq_tuned_q8_1(const void* x, const void* w, DType dtype, float* y, int M, int N, int K,
                    cudaStream_t stream, const CostHardware& hw, CudaArena* scratch);
std::vector<std::pair<unsigned, int>> mmq_calibration_candidates(DType type, int m);
void launch_mmq_calibration_candidate(DType type, unsigned id, const void* x_q8, const void* w, float* y,
                                      int m, int n, int k, cudaStream_t stream);
// The first inter_dim weight rows are gate and the next inter_dim are up.
void mmq_gated_q8_1(const void* x_q8, const void* w, DType weight_dtype, void* out_q8,
                     int M, int inter_dim, int K, bool geglu, cudaStream_t stream);

void fused_add_rmsnorm_linear_q4_a(const float* a, const float* b, const float* norm_w,
                                   const void* weight_q4_a, float* res_out, float* y,
                                   int N, int K, float eps, cudaStream_t stream);
void fused_add_rmsnorm_linear_q8_a(const float* a, const float* b, const float* norm_w,
                                   const void* weight_q8_a, float* res_out, float* y,
                                   int N, int K, float eps, cudaStream_t stream);

void codec_gemv_f32(const float* x, const void* weight, DType dtype, float* out,
                     int rows, int out_cols, int in_cols, cudaStream_t stream);
constexpr size_t codec_verify_scratch_bytes(int rows, int cols) {
    if (rows < 2 || rows > 8) return 0;
    const int padded = rows == 2 ? 2 : rows <= 4 ? 4 : 8;
    return static_cast<size_t>(cols / 32) * 9 * padded * sizeof(int32_t);
}
void codec_gemv_q8_1(const void* x, const void* weight, DType dtype, float* out,
                     int M, int N, int K, cudaStream_t stream, int* verification_scratch,
                     const float* quantize_rows = nullptr, bool reuse_activation = false);
void hadamard_pack_decode_q8(const float* x, const float* norm, const int8_t* signs, int32_t* packed,
                             int rows, int cols, int block, float eps, int head_dim, int key_heads,
                             const Q8ActivationSpec& spec, cudaStream_t stream);
void ptq_gemv_packed_decode_q8(const int32_t* packed, const void* weights, float* out,
                              int M, int N, int K, cudaStream_t stream);
void ptq_gemv_planar_q8(const int32_t* packed, const void* weights, float* out,
                        int M, int N, int K, cudaStream_t stream, GemvGeometry geometry = {4, 2});
// Four records per K32, each [low Q8 word, high Q8 word, negative integer sum, FP32 scale bits].
constexpr size_t ptq_decode_activation_bytes(int K) {
    return static_cast<size_t>(K / 32) * 4 * 4 * sizeof(int32_t);
}
void hadamard_pack_ptq_decode(const float* x, const float* norm, const int8_t* signs, void* out,
                              int K, int block, float eps, int head_dim, int key_heads, cudaStream_t stream);
bool try_gated_pack_ptq_decode(const float* gate_up, const int8_t* signs, void* out, int K, int block,
                                int head_dim, int key_heads, bool gelu, cudaStream_t stream);
bool try_add_rmsnorm_pack_ptq_decode(const float* a, const float* b, const float* norm, float* residual,
                                     const int8_t* signs, void* out, int K, int block, float eps,
                                     int head_dim, int key_heads, cudaStream_t stream);
void ptq_gemv_soa(const void* x_q8, const void* w, float* y, int N, int K, cudaStream_t stream);
struct alignas(16) BlockQ8MmqD4 {
    int32_t qs[4][8];
    float scales[4];
};
static_assert(sizeof(BlockQ8MmqD4) == 144);
// K-major packs D4 records as [K / 128, M], instead of [M, K / 128].
void hadamard_pack_mmq_q8(const float* x, const float* norm, const int8_t* signs, BlockQ8MmqD4* out,
                          int rows, int cols, int block, float eps, int head_dim, int key_heads,
                          cudaStream_t stream, bool k_major = false);
void ptq_mmq_d4_k_major(const BlockQ8MmqD4* x, const void* w, float* y, int M, int N, int K,
                        cudaStream_t stream, const CostHardware& hw, CudaArena* scratch);
bool mxfp4_native_enabled();
bool mxfp4_native_supported();
size_t mxfp4_native_weight_bytes(int N, int K);
void pack_mxfp4_native_weights(const void* weight, void* packed, int N, int K, cudaStream_t stream);
// Rounds activations to MXFP4 before MMA. Returns false on unsupported configurations.
bool try_mxfp4_native_q8_1(const void* x, const void* weight, float* out, int M, int N, int K,
                          CudaArena& scratch, cudaStream_t stream, const void* prepacked = nullptr);
bool nvfp4_native_supported();
bool try_nvfp4_native_f32(const float* x, const float* norm_w, const void* w, DType w_dtype, float* y,
                          int M, int N, int K, float eps, CudaArena& scratch, cudaStream_t stream);
void codec_mmq_q8_1(const void* x, const void* weight, DType dtype, float* out,
                     int M, int N, int K, cudaStream_t stream, const CostHardware& hw = {},
                     Q8Layout layout = Q8Layout::LegacyAoS);
void codec_dequant_tile_f16(const void* weight, DType dtype, uint16_t* out,
                             int first_row, int rows, int cols, cudaStream_t stream, float weight_scale = 1.f);

// Fused Pre-Norm (RMSNorm) + Linear GEMV/GEMM
void fused_rmsnorm_linear_f32(const float* x, const float* norm_w, const float* weight,
                              float* y, int M, int N, int K, float eps, cudaStream_t stream);
void fused_rmsnorm_linear_f16(const float* x, const float* norm_w, const uint16_t* weight_f16,
                              float* y, int M, int N, int K, float eps, cudaStream_t stream);
void fused_rmsnorm_linear_bf16(const float* x, const float* norm_w, const uint16_t* weight_bf16,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream);
void fused_rmsnorm_linear_q8_0(const float* x, const float* norm_w, const void* weight_q8,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream);
void fused_rmsnorm_linear_q4_0(const float* x, const float* norm_w, const void* weight_q4,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream);
void fused_rmsnorm_linear_q4_1(const float* x, const float* norm_w, const void* weight_q4_1,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream);
void fused_rmsnorm_linear_q4_k(const float* x, const float* norm_w, const void* weight_q4_k,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream);
void fused_rmsnorm_linear_q6_k(const float* x, const float* norm_w, const void* weight_q6_k,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream);
void fused_rmsnorm_linear_q4_a(const float* x, const float* norm_w, const void* weight_q4_a,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream);
void fused_rmsnorm_linear_q8_a(const float* x, const float* norm_w, const void* weight_q8_a,
                               float* y, int M, int N, int K, float eps, cudaStream_t stream);

// Fused W4/Q8 Dequantize-GEMV/GEMM
void fused_gemv_q8_0(const float* x, const void* w_q8, float* y,
                     int M, int N, int K, cudaStream_t stream);
void fused_gemv_q4_0(const float* x, const void* w_q4, float* y,
                     int M, int N, int K, cudaStream_t stream);
void linear_repacked_k_f32(const float* x, const void* w, DType dtype, float* y,
                           int M, int N, int K, cudaStream_t stream);
void linear_q2_k_f32(const float* x, const void* w, float* y,
                     int M, int N, int K, cudaStream_t stream, bool allow_wmma = true);
void fused_gemv_q4_1(const float* x, const void* w_q4_1, float* y,
                     int M, int N, int K, cudaStream_t stream);
void fused_gemv_q4_k(const float* x, const void* w_q4_k, float* y,
                     int M, int N, int K, cudaStream_t stream);
void fused_gemv_q5_k(const float* x, const void* w, float* y, int M, int N, int K, cudaStream_t stream);
void fused_gemv_q6_k(const float* x, const void* w_q6_k, float* y,
                     int M, int N, int K, cudaStream_t stream);
void fused_gemv_q4_a(const float* x, const void* w_q4_a, float* y,
                     int M, int N, int K, cudaStream_t stream);
void fused_gemv_q8_a(const float* x, const void* w_q8_a, float* y,
                     int M, int N, int K, cudaStream_t stream);
void hc_up_pre_gated_mean_q8_a(const float* lo_silu, const float* xn, const void* w_up, float* out,
                               int M, int H, int hc, int K, cudaStream_t stream);

// Prefill cuBLAS FP16 Tensor Core helpers (M >= 16)
void dequantize_to_f16(const void* w, DType dt, uint16_t* out_f16, int N, int K, cudaStream_t stream);
void pack_bf16_gemm_pair(const float* x, const uint16_t* w, uint16_t* x_pair, uint16_t* w_pair,
                         int M, int N, int K, cudaStream_t stream);
void pack_gated_bf16_gemm_pair(const float* x, const uint16_t* w, uint16_t* x_pair, uint16_t* w_pair,
                               int M, int N, int K, const float* input, int stride, int offset, cudaStream_t stream);
void rmsnorm_or_copy_to_f16(const float* x, const float* norm_w, uint16_t* out_f16,
                            int M, int K, float eps, cudaStream_t stream);
void cublas_linear_f16_f32(cublasHandle_t handle, const uint16_t* x_f16, const uint16_t* w_f16,
                           float* y, int M, int N, int K, int output_stride = 0, float alpha = 1.f);

// Sparse MoE router & expert matmul kernels
void moe_topk_router_f32(const float* logits, int* topk_idx, float* topk_weight,
                        int num_experts, int top_k, bool norm_topk, cudaStream_t stream,
                        const float* selection_bias = nullptr, bool sigmoid = false, float scale = 1.0f,
                        int groups = 1, int groups_used = 1, int rows = 1);

struct MoeExpertOptions {
    float swiglu_limit = 0.0f;
    float swiglu_alpha = 1.0f;
    float swiglu_up_bias = 0.0f;
    bool scale_input = false;
    const float* gate_up_bias = nullptr;  // [E, 2 * inter]
    const float* down_bias = nullptr;     // [E, hidden]

    bool active() const {
        return swiglu_limit > 0.0f || swiglu_alpha != 1.0f || swiglu_up_bias != 0.0f ||
               scale_input || gate_up_bias != nullptr || down_bias != nullptr;
    }
};

void moe_indexed_swiglu_gemv(
    const float* x, const int* topk_idx, const void* gate_w, DType gate_type,
    const void* up_w, DType up_type, const void* down_w, DType down_type,
    const float* topk_weight, float* out, float* scratch_inter,
    int hidden, int inter, int top_k, int resident, cudaStream_t stream, int first_expert = 0, bool geglu = false,
    const float* gate_scale = nullptr, const float* up_scale = nullptr, const int32_t* expert_to_slot = nullptr,
    int rows = 1, CudaArena* arena = nullptr, MoeExpertOptions expert_opts = {});
bool moe_grouped_mmq_fits(const CudaArena& arena, int rows, int hidden, int inter, int top_k, int slots);
bool moe_grouped_mmq_f32(const float* x, const int32_t* ids, const float* route_weights,
                          const int32_t* expert_to_slot, const Tensor& gate, const Tensor& up,
                          const Tensor& down, float* output, int rows, int hidden, int inter,
                          int top_k, int experts, bool geglu, CudaArena& arena, cudaStream_t stream,
                          int first_slot = 0);

}  // namespace fusionrt::cuda_ops
