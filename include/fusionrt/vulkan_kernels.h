#pragma once

#include "fusionrt/vulkan_backend.h"
#include <vector>

namespace fusionrt::vk_ops {

inline constexpr int dot_activation_block = 32;
inline constexpr int dot_activation_words = 17;

struct PushQuantMatmul { int M, N, K, dtype; };
struct PushPackQkv {
    enum : int { query_bias = 1, key_bias = 2, value_bias = 4, shared_value = 8 };
    int query_width, kv_width, flags;
};
struct PushRopeKvBatch {
    int M, num_q_heads, num_kv_heads, head_dim, rot_dim, start_pos, kv_dtype, flags;
    float theta, eps;
};
struct PushFaPrefill {
    int M, num_q_heads, num_kv_heads, head_dim, start_pos, kv_len, kv_dtype, window, causal;
    float scale;
};
// ID 0 is the head dimension in native F16 kernels. The decoded variants
// use its high bits for the KV policy, keeping one specialization/cache key.
inline constexpr uint32_t fa_prefill_specialization(uint32_t head_dim, DType type) {
    return head_dim | (type == DType::F16 ? 0u : static_cast<uint32_t>(type) << 16u);
}

inline constexpr bool fa_prefill_tensor_fits_shared(const VkDeviceInfo& info, uint32_t head_dim, DType type) {
    return type == DType::F16 ||
        32u * head_dim * sizeof(uint16_t) + info.tensor_reserved_shared_bytes <= info.shared_mem_bytes;
}

struct PushFaDecode {
    int num_q_heads, num_kv_heads, head_dim, kv_len, kv_dtype, window;
    float scale;
};

struct PushRmsNorm { int rows, cols; float eps; };
struct PushGemm { int M, N, K; };
struct PushFusedNormGemv { int M, N, K; float eps; };
struct PushRopeKv { int num_q_heads, num_kv_heads, head_dim, rot_dim, pos; float theta, eps; int flags; };
struct PushGqaDecode { int num_q_heads, num_kv_heads, head_dim, kv_len; float scale; };
struct PushSwiglu { int rows, inter_dim; };
struct PushGdnStep { int num_k_heads, num_v_heads, dk, dv; float eps, q_scale; int has_conv_bias, tiled_value_heads; };
// Wave B V2 shader push constants (std430 scalars, four bytes each).
struct PushGdnChunk {
    static constexpr int tiled_conv = 16;
    static constexpr int conv_tile_rows = 16;
    int mode, M, num_k_heads, num_v_heads, dk, dv, kernel_size, flags;
    float eps, q_scale;
};
struct PushMla {
    int mode, M, num_q_heads, kv_lora_rank, qk_rope_head_dim, start_pos, window, cache_dtype, flags;
    float scale, theta, rope_amplitude, eps;
};
struct PushHadamard {
    int mode, M, N, block_size, flags, head_dim, key_heads;
    float eps;
};
struct PushMoeQuant {
    int mode, M, H, I, num_experts, top_k, flags, num_groups, groups_used;
    int gate_dtype, up_dtype, down_dtype, resident, first_expert;
    uint32_t gate_offset, up_offset, down_offset;
    float route_scale;
};
struct PushMoeGroupBin {
    int M, top_k, num_experts, resident, mapped, block_m;
};
struct PushMoeGroupQ4k {
    int mode, M, K, N, top_k, flags;
    uint32_t up_offset;
    int resident;
};
struct PushMoeGroupCoopmat {
    int mode, M, K, N, top_k, flags, gate_dtype, up_dtype, down_dtype;
    uint32_t up_offset;
    int resident;
};
struct PushMoeGroupCombine {
    int M, H, num_experts, top_k, resident, flags;
};
struct PushGemma {
    int mode = 0, M = 0, N = 0, num_q_heads = 0, num_kv_heads = 0, head_dim = 0;
    int rot_dim = 0, start_pos = 0, kv_dtype = 0, flags = 0;
    float theta = 0, eps = 0, scale_a = 0, scale_b = 0, cap = 0;
};
struct PushVision {
    int mode, M, C, width, height, heads, merge, flags;
    float eps, theta;
};
static_assert(sizeof(PushGdnChunk) == 40 && sizeof(PushMla) == 52 && sizeof(PushHadamard) == 32 &&
              sizeof(PushMoeQuant) == 72 && sizeof(PushGemma) == 60 && sizeof(PushVision) == 40);

struct PushResidual { int n; };
struct PushEmbed { int M, hidden, dtype, token_id; };
struct PushMoeTopk { int num_experts, top_k, norm_topk; float scale; };
struct PushMoeSwiglu { int hidden, inter, top_k, mode; };

double gemv_vec4(VkContext& ctx, const Tensor& x, const Tensor& w, Tensor& y, int M, int N, int K);
double linear_auto(VkContext& ctx, const Tensor& x, const Tensor& w, Tensor& y, int M, int N, int K);
double gemm_auto(VkContext& ctx, const Tensor& a, const Tensor& b, Tensor& c, int M, int N, int K, bool use_coopmat_if_avail = true);
double rmsnorm(VkContext& ctx, const Tensor& x, const Tensor& w, Tensor& y, int rows, int cols, float eps);
double fused_rmsnorm_gemv(VkContext& ctx, const Tensor& x, const Tensor& norm_w, const Tensor& w, Tensor& y, int M, int N, int K, float eps);

// Choose a small-M GEMV or a tiled prefill kernel for the native weight format.
void append_linear_dispatch(std::vector<VkBatchDispatch>& ops,
                            const Tensor& x, const Tensor& w, Tensor& y,
                            int M, int N, int K,
                            std::vector<std::vector<uint8_t>>& push_storage,
                            const VkContext* ctx = nullptr);

// Scratch is shared by every N tile. A zero width/count denotes an ineligible shape.
int q4k_int8_input_width(const VkContext& ctx, int loaded_width, int rows);
int64_t q4k_int8_input_words(int rows, int extent);
bool can_use_q4k_int8_prefill(const VkContext& ctx, const Tensor& weight, int rows, int width, int extent);
inline bool prefer_q4k_int8_prefill(const VkContext& ctx, const Tensor& weight, int rows, int width, int extent) {
    return ctx.force_q4k_int8_prefill() && can_use_q4k_int8_prefill(ctx, weight, rows, width, extent);
}
void append_q4k_int8_prefill(std::vector<VkBatchDispatch>& ops, const VkContext& ctx, const Tensor& x,
                            const Tensor& weight, const Tensor& y, const Tensor& workspace,
                            int rows, int width, int extent,
                            std::vector<std::vector<uint8_t>>& push_storage);

constexpr bool tensor_panel_format(DType type) {
    return type == DType::Q4_0 || type == DType::Q4_K || type == DType::Q5_K || type == DType::Q6_K;
}
int tensor_panel_input_width(const VkContext& ctx, int loaded_width, int rows);
bool can_use_tensor_panel(const VkContext& ctx, const Tensor& weight, int rows, int width, int extent);
bool can_pack_swiglu_for_tensor_panel(const VkContext& ctx, const Tensor& weight,
                                     int rows, int width, int extent, int input_width);
void append_tensor_panel(std::vector<VkBatchDispatch>& ops, const Tensor& x, const Tensor& weight,
                         const Tensor& y, int rows, int width, int extent,
                         std::vector<std::vector<uint8_t>>& push_storage);
uint32_t tensor_panel_stream_elements(const VkContext& ctx, const Tensor& weight,
                                      int rows, int width, int extent, int input_width);
void append_tensor_panel_stream(std::vector<VkBatchDispatch>& ops, const Tensor& x,
                                const Tensor& weight, const Tensor& y, const Tensor& partial,
                                int rows, int width, int extent, std::vector<std::vector<uint8_t>>& push_storage);

bool can_fuse_tensor_glu(const VkContext& ctx, const Tensor& weight, int rows, int width, int extent,
                         int prefill_input_width = 0);
void append_tensor_glu(std::vector<VkBatchDispatch>& ops, const Tensor& x, const Tensor& weight,
                       const Tensor& y, int rows, int width, int extent, bool geglu,
                       std::vector<std::vector<uint8_t>>& push_storage, const VkContext* ctx = nullptr);
bool can_fuse_decode_glu(const VkContext& ctx, const Tensor& weight, int rows, int width, int extent);
void append_decode_glu(std::vector<VkBatchDispatch>& ops, const VkContext& ctx, const Tensor& x, const Tensor& weight,
                       const Tensor& y, int width, int extent, bool geglu,
                       std::vector<std::vector<uint8_t>>& push_storage);

// Fuse F32 vec4 decode for M=1. Verification shares weights after RMSNorm.
void append_rmsnorm_linear_dispatch(std::vector<VkBatchDispatch>& ops,
                                    const Tensor& x, const Tensor& norm_w, const Tensor& w,
                                    Tensor& x_norm_scratch, Tensor& y,
                                    int M, int N, int K, float eps,
                                    std::vector<std::vector<uint8_t>>& push_storage,
                                    const VkContext* ctx = nullptr);

std::vector<VkBatchDispatch> build_dense_layer_dispatches(
    const Tensor& x_in,
    const Tensor& attn_norm_w, const Tensor& qkv_w, const Tensor& q_norm_w, const Tensor& k_norm_w,
    const Tensor& o_w, const Tensor& mlp_norm_w, const Tensor& gate_up_w, const Tensor& down_w,
    Tensor& qkv_buf, Tensor& q_buf, Tensor& k_buf, Tensor& v_buf,
    Tensor& k_cache, Tensor& v_cache, Tensor& attn_out, Tensor& o_buf,
    Tensor& gate_up_buf, Tensor& swiglu_buf, Tensor& down_buf, Tensor& x_out,
    int hidden, int num_q_heads, int num_kv_heads, int head_dim, int rot_dim, int inter,
    int pos, int kv_len, float theta, float eps, bool qk_norm, bool neox,
    std::vector<std::vector<uint8_t>>& push_storage);

double gated_deltanet_step(
    VkContext& ctx,
    const Tensor& qkv_proj, const Tensor& z, const Tensor& a, const Tensor& b,
    const Tensor& conv_w, const Tensor& conv_bias, const Tensor& A_log, const Tensor& dt_bias,
    const Tensor& norm_w, Tensor& conv_state, Tensor& ssm_state, Tensor& out,
    int num_k_heads, int num_v_heads, int dk, int dv, float eps, float q_scale, bool has_conv_bias);

}  // namespace fusionrt::vk_ops
