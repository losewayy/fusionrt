#include "fusionrt/vulkan_kernels.h"
#include "vulkan_tensor_matrix.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace fusionrt::vk_ops {

namespace {

template <typename T>
const void* store_push(std::vector<std::vector<uint8_t>>& storage, const T& val) {
    storage.emplace_back(sizeof(T));
    std::memcpy(storage.back().data(), &val, sizeof(T));
    return storage.back().data();
}

bool kblock_format(DType dtype) {
    return dtype == DType::Q4_K || dtype == DType::Q5_K || dtype == DType::Q6_K;
}

bool wide_kblock(const VkContext& ctx, uint32_t blocks, uint32_t groups) {
    return blocks >= 8 && groups <= ctx.info().tensor_matmul_sms * 32u;
}

bool wide_q4(const VkContext& ctx, uint32_t blocks, uint32_t groups) {
    // Fill four subgroups along K and keep the expanded output grid bounded.
    const auto& info = ctx.info();
    return blocks >= 128u / 4u && groups <= info.max_compute_groups_x && groups <= info.tensor_matmul_sms * 128u;
}

constexpr int q4k_int8_tile = 32;
constexpr int q4k_int8_block_words = 10; // Eight INT8x4 words, INT32 sum, FP32 scale.
constexpr uint64_t q4k_int8_max_workspace = 32u << 20;

}  // namespace

bool can_use_q4k_int8_prefill(const VkContext& ctx, const Tensor& w, int rows, int width, int extent) {
    if (w.dtype != DType::Q4_K || !w.vk_buffer || w.ndim != 2 || w.shape[0] != width || w.shape[1] != extent ||
        width < q4k_int8_tile || extent <= 0 || extent % dtype_block_size(DType::Q4_K) ||
        q4k_int8_input_width(ctx, extent, rows) != extent) return false;
    const auto& info = ctx.info();
    const auto range = info.max_storage_buffer_range;
    return (uint64_t{static_cast<unsigned>(width)} + q4k_int8_tile - 1) / q4k_int8_tile <= info.max_compute_groups_x &&
           static_cast<uint64_t>(rows) * width <= range / sizeof(float) &&
           w.is_contiguous() && w.nbytes() <= range && w.vk_offset % info.min_storage_offset_align == 0;
}

int q4k_int8_input_width(const VkContext& ctx, int loaded_width, int rows) {
    if (loaded_width <= 0 || rows < 16 || rows > 8192 || !ctx.supports_int8_coopmat() ||
        !ctx.info().has_subgroup_arithmetic) return 0;
    const auto range = ctx.info().max_storage_buffer_range;
    const auto bytes = std::min<uint64_t>(range, q4k_int8_max_workspace);
    const auto max_width = std::min(bytes / (sizeof(uint32_t) * q4k_int8_block_words) * q4k_int8_tile,
                                    uint64_t{range} / sizeof(float)) / rows;
    const auto block = dtype_block_size(DType::Q4_K);
    return static_cast<int>(std::min<uint64_t>(loaded_width, max_width) / block * block);
}

int64_t q4k_int8_input_words(int rows, int extent) {
    return int64_t{rows} * (extent / q4k_int8_tile) * q4k_int8_block_words;
}

void append_q4k_int8_prefill(std::vector<VkBatchDispatch>& ops, const VkContext& ctx, const Tensor& x,
                            const Tensor& weight, const Tensor& y, const Tensor& workspace,
                            int rows, int width, int extent, std::vector<std::vector<uint8_t>>& push_storage) {
    const auto words = q4k_int8_input_words(rows, extent);
    const auto& info = ctx.info();
    const auto valid = [&info](const Tensor& tensor, DType dtype, int64_t elements) {
        return tensor.vk_buffer && tensor.dtype == dtype && tensor.is_contiguous() && tensor.numel() >= elements &&
               tensor.nbytes() <= info.max_storage_buffer_range &&
               tensor.vk_offset % info.min_storage_offset_align == 0;
    };
    if (!can_use_q4k_int8_prefill(ctx, weight, rows, width, extent) ||
        !valid(x, DType::F32, int64_t{rows} * extent) || !valid(y, DType::F32, int64_t{rows} * width) ||
        workspace.ndim != 1 || !valid(workspace, DType::I32, words))
        throw std::invalid_argument("Invalid Q4_K INT8 Vulkan prefill shape or workspace");

    const auto blocks = static_cast<uint32_t>(words / q4k_int8_block_words);
    const auto groups = (blocks + 1u) / 2u;
    const auto gx = std::min(groups, info.max_compute_groups_x);
    const auto packed = workspace.slice_dim0(0, words);
    const auto view = [rows](const Tensor& tensor, int cols) {
        return tensor.view({tensor.numel()}).slice_dim0(0, int64_t{rows} * cols).view({rows, cols});
    };
    ops.push_back({"matmul/pack_q4k_int8_activation.spv", gx, (groups + gx - 1u) / gx, 1,
                   {view(x, extent), packed}, store_push(push_storage, blocks), sizeof(blocks)});
    ops.back().compute_class = "fp32";

    const PushQuantMatmul push{rows, width, extent, static_cast<int>(weight.dtype)};
    ops.push_back({"matmul/gemm_q4k_int8_prefill.spv", static_cast<uint32_t>((int64_t{width} + q4k_int8_tile - 1) / q4k_int8_tile),
                   static_cast<uint32_t>((rows + q4k_int8_tile - 1) / q4k_int8_tile), 1,
                   {packed, weight, view(y, width)}, store_push(push_storage, push), sizeof(push)});
    ops.back().compute_class = "int8";
}

double gemv_vec4(VkContext& ctx, const Tensor& x, const Tensor& w, Tensor& y, int M, int N, int K) {
    PushGemm pc{M, N, K};
    VkBatchDispatch d;
    d.shader_name = "gemv_vec4.comp";
    d.gx = static_cast<uint32_t>(N);
    d.gy = 1;
    d.gz = 1;
    d.buffers = {x, w, y};
    d.push_data = &pc;
    d.push_size = sizeof(pc);
    return ctx.dispatch_single(d, true);
}

void append_linear_dispatch(std::vector<VkBatchDispatch>& ops,
                            const Tensor& x, const Tensor& w, Tensor& y,
                            int M, int N, int K,
                            std::vector<std::vector<uint8_t>>& push_storage, const VkContext* ctx) {
    if (M == 0 || N == 0) return;
    const uint32_t max_groups_x = ctx ? ctx->info().max_compute_groups_x : 65535;
    const auto n = static_cast<uint32_t>(N);
    const auto m = static_cast<uint32_t>(M);
    const bool packed = w.dtype == DType::BF16 || w.dtype == DType::F8_E4M3 || w.dtype == DType::F8_E5M2;
    const bool vector_device = ctx && ctx->info().has_subgroup_arithmetic && ctx->subgroup_size() >= 16;
    const bool packed_vec4 = packed && M <= 8 && K % 4 == 0 && n <= max_groups_x && vector_device;
    if ((M <= 8 && w.dtype == DType::F32) || packed_vec4) {
        const bool vec4 = packed_vec4 || (M == 1 && K % 4 == 0 && n <= max_groups_x && vector_device);
        const bool subgroup_rows = M == 1 && vec4 && K <= 512 && ctx && ctx->subgroup_size() == 32 && ctx->info().can_require_subgroup32 &&
                                   ctx->info().has_subgroup_arithmetic;
        const PushGemm push{M, N, K};
        const auto groups = subgroup_rows ? (n + 3) / 4 : vec4 ? n : (n + 15) / 16;
        const char* shader = packed_vec4 ? (w.dtype == DType::BF16 ? "gemv_vec4_bf16.spv" :
            w.dtype == DType::F8_E4M3 ? "gemv_vec4_fp8_e4m3.spv" : "gemv_vec4_fp8_e5m2.spv") :
            vec4 ? "gemv_vec4.comp" : "gemm_tiled.comp";
        ops.push_back({shader, groups, 1, 1,
                       {x, w, y}, store_push(push_storage, push), sizeof(push)});
        if (subgroup_rows) ops.back().specialization = 1;
        ops.back().compute_class = vec4 ? "bandwidth" : "fp32";
        return;
    }

    const PushQuantMatmul push{M, N, K, static_cast<int>(w.dtype)};
    if (M <= 8) {
        const char* shader = is_weight_codec_dtype(w.dtype)
            ? "matmul/gemv_weight_codec.spv" : "matmul/gemv_quant_k.spv";
        // The profile's row race uses Q4_0 at M=1. Verification must share
        // packed weights across tokens regardless of that decode preference.
        if (M == 1 && w.dtype == DType::Q4_0 && n <= max_groups_x && ctx &&
            ctx->device_profile().preferred_vk_gemv_rows == 1) {
            ops.push_back({shader, n, 1, 1, {x, w, y}, store_push(push_storage, push), sizeof(push)});
            ops.back().compute_class = "bandwidth";
            return;
        }
        const bool kblock = kblock_format(w.dtype);
        const bool kblock_rows = ctx && ctx->info().has_tensor_matmul && ctx->info().has_16bit_storage;
        const bool subgroup = M == 1 && ctx && ctx->subgroup_size() == 32 && ctx->info().can_require_subgroup32 &&
            ctx->info().has_subgroup_arithmetic && K > 0 &&
            (w.dtype == DType::Q4_0 || w.dtype == DType::Q8_0 ||
             (kblock && (w.dtype != DType::Q5_K || kblock_rows) &&
              (n + 1u) / 2u <= max_groups_x)) &&
            K % dtype_block_size(w.dtype) == 0;
        if (subgroup && kblock_rows && kblock) {
            const auto groups = (n + 1u) / 2u;
            const auto blocks = static_cast<uint32_t>(K) / static_cast<uint32_t>(dtype_block_size(w.dtype));
            const bool wide = wide_kblock(*ctx, blocks, groups);
            shader = wide ? "matmul/gemv_kblock_wide.spv" : "matmul/gemv_kblock.spv";
            ops.push_back({shader, groups, 1, 1, {x, w, y}, store_push(push_storage, push), sizeof(push)});
            ops.back().specialization = static_cast<uint32_t>(w.dtype);
            ops.back().compute_class = "bandwidth";
            return;
        }
        const bool classic16 = subgroup && w.dtype == DType::Q4_0 && ctx->info().has_16bit_storage;
        const bool wide_classic = classic16 && wide_q4(*ctx, static_cast<uint32_t>(K) / 32u, (n + 1u) / 2u);
        if (classic16) shader = wide_classic ? "matmul/gemv_quant_k_storage16_wide.spv"
                                            : "matmul/gemv_quant_k_storage16.spv";
        const uint32_t rows_per_group = subgroup && (w.dtype != DType::Q4_0 || wide_classic) ? 2 : 4;
        ops.push_back({shader, (n + rows_per_group - 1) / rows_per_group, 1, 1,
                       {x, w, y}, store_push(push_storage, push), sizeof(push)});
        ops.back().specialization = (static_cast<uint32_t>(w.dtype) + 1) * 8 + m - 1;
        if (subgroup) *ops.back().specialization |= detail::gemv_subgroup_flag;
        ops.back().compute_class = m == 1 ? "bandwidth" : "fp32";
    } else {
        if (ctx && ctx->info().has_bf16_tensor_matmul && w.dtype == DType::BF16 && M >= 16 && K % 32 == 0) {
            constexpr auto tile = detail::tensor_matmul_tile;
            ops.push_back({"matmul/gemm_tensor_quant_bf16.spv", (n + tile - 1) / tile, (m + tile - 1) / tile, 1,
                           {x, w, y}, store_push(push_storage, push), sizeof(push)});
            ops.back().compute_class = "bf16";
            return;
        }
        if (ctx && ctx->info().has_tensor_matmul && M >= 16 && detail::tensor_matmul_format(w.dtype)) {
            const auto sms = ctx->info().tensor_matmul_sms;
            const auto wide_m = detail::tensor_matmul_wide_m;
            const auto wide_n = detail::tensor_matmul_wide_n;
            // Widen only when full tiles still fill the device.
            const bool wide = ctx->info().has_wide_tensor_matmul && sms && K % 64 == 0 &&
                              m % wide_m == 0 && n % wide_n == 0 &&
                              uint64_t{m / wide_m} * (n / wide_n) >= sms;
            const auto tm = wide ? wide_m : detail::tensor_matmul_tile;
            const auto tn = wide ? wide_n : detail::tensor_matmul_tile;
            const bool aligned = m % tm == 0 && n % tn == 0 && K % (wide ? 64 : 32) == 0;
            const bool fp16_acc = wide ? ctx->info().has_wide_tensor_fp16_acc : ctx->info().has_tensor_fp16_acc;
            std::string shader = "matmul/gemm_tensor_quant";
            shader += wide ? "_wide" : aligned ? "_aligned" : "";
            shader += fp16_acc ? "_checked_fp16.spv" : ".spv";
            ops.push_back({std::move(shader), (n + tn - 1) / tn, (m + tm - 1) / tm, 1,
                           {x, w, y}, store_push(push_storage, push), sizeof(push)});
            ops.back().specialization = static_cast<uint32_t>(w.dtype) |
                (static_cast<uint32_t>(dtype_type_size(w.dtype)) << 8u);
            ops.back().compute_class = "fp16";
            return;
        }
        const bool coop = ctx && ctx->supports_coopmat() && ctx->info().has_16bit_storage &&
                          M >= std::max(16, ctx->device_profile().mmq_crossover_m);
        constexpr uint32_t int8_tile = 32;
        // The INT8 path pays a scale epilogue each K32. It wins for a single token tile,
        // while longer prompts benefit from the pipelined FP16 CoopMat path.
        if (ctx && ctx->supports_int8_coopmat() && m <= int8_tile &&
            M >= std::max(16, ctx->device_profile().mmq_crossover_m) && ctx->info().has_subgroup_arithmetic &&
            x.vk_offset % 16 == 0 && K % 32 == 0 &&
            (w.dtype == DType::Q8_0 || w.dtype == DType::Q8_K)) {
            ops.push_back({"matmul/gemm_coopmat_int8.spv", (n + int8_tile - 1) / int8_tile, 1, 1,
                           {x, w, y}, store_push(push_storage, push), sizeof(push)});
            ops.back().specialization = static_cast<uint32_t>(w.dtype);
            ops.back().compute_class = "int8";
            return;
        }
        // Two token tiles share the same unpacked K-block weights. The wide
        // variant reserves 20 KiB of tiles plus the common 4 KiB codec grid.
        const bool wide = coop && m % 64 == 0 && ctx->info().shared_mem_bytes >= 24 * 1024 &&
                          (w.dtype == DType::Q4_K || w.dtype == DType::Q6_K);
        const uint32_t tile_m = wide ? 64 : 32;
        const char* shader = coop ? "matmul/gemm_coopmat_quant.spv" : "matmul/gemm_quant_prefill.spv";
        ops.push_back({shader, (n + 31) / 32, (m + tile_m - 1) / tile_m, 1, {x, w, y},
                       store_push(push_storage, push), sizeof(push)});
        ops.back().compute_class = coop ? "fp16" : "fp32";
        if (!coop || w.dtype != DType::F16 || (K % 16 == 0 && N % 16 == 0))
            ops.back().specialization = static_cast<uint32_t>(w.dtype) | (wide ? 0x100u : 0u);
    }
}

static uint32_t tensor_panel_rows(DType type) {
    return type == DType::Q4_0 ? detail::tensor_matmul_wide_m / 2 : detail::tensor_matmul_wide_m;
}

int tensor_panel_input_width(const VkContext& ctx, int loaded_width, int rows) {
    const auto& info = ctx.info();
    const auto tile = tensor_panel_rows(DType::Q4_0);
    if (loaded_width <= 0 || !info.has_tensor_matmul || !info.has_wide_tensor_matmul || !info.has_wide_tensor_fp16_acc ||
        rows < static_cast<int>(tile) || rows % tile != 0) return 0;
    const auto max_width = info.max_storage_buffer_range / (sizeof(uint16_t) * uint64_t{static_cast<uint32_t>(rows)});
    return static_cast<int>(std::min<uint64_t>(static_cast<uint32_t>(loaded_width), max_width));
}

bool can_use_tensor_panel(const VkContext& ctx, const Tensor& weight, int rows, int width, int extent) {
    const auto& info = ctx.info();
    if (prefer_q4k_int8_prefill(ctx, weight, rows, width, extent) || !tensor_panel_format(weight.dtype) ||
        !weight.vk_buffer || weight.vk_offset % 16 != 0 || width <= 0 || extent <= 0 ||
        extent % 256 != 0 || tensor_panel_input_width(ctx, extent, rows) < extent ||
        rows % tensor_panel_rows(weight.dtype) != 0 ||
        width % detail::tensor_matmul_wide_n != 0) return false;
    const auto gx = static_cast<uint32_t>(width) / detail::tensor_matmul_wide_n;
    const auto gy = static_cast<uint32_t>(rows) / tensor_panel_rows(weight.dtype);
    return gx <= info.max_compute_groups_x && gy <= 65535 && 2u * uint64_t{gx} * gy >= info.tensor_matmul_sms;
}

bool can_pack_swiglu_for_tensor_panel(const VkContext& ctx, const Tensor& weight,
                                     int rows, int width, int extent, int input_width) {
    if (input_width < extent || weight.hadamard_block || !can_use_tensor_panel(ctx, weight, rows, width, extent))
        return false;
    const auto tiles = uint64_t{static_cast<uint32_t>(width) / detail::tensor_matmul_wide_n} *
                       (static_cast<uint32_t>(rows) / tensor_panel_rows(weight.dtype));
    // Use fused packing when all down-projection tiles fit in one wave.
    return tiles <= ctx.info().tensor_matmul_sms;
}

uint32_t tensor_panel_stream_elements(const VkContext& ctx, const Tensor& weight,
                                      int rows, int width, int extent, int input_width) {
    const auto& info = ctx.info();
    const auto groups = info.tensor_matmul_sms;
    if (!groups || weight.hadamard_block || weight.dtype == DType::Q4_0 || extent < 4096 ||
        input_width < extent || !can_use_tensor_panel(ctx, weight, rows, width, extent)) return 0;
    const auto tile_m = detail::tensor_matmul_wide_m;
    const auto tile_n = detail::tensor_matmul_wide_n;
    const auto tiles = uint64_t{static_cast<uint32_t>(rows) / tile_m} * (static_cast<uint32_t>(width) / tile_n);
    const auto scheduled = ((tiles + groups - 1) / groups) * groups;
    const auto elements = uint64_t{groups} * tile_m * tile_n;
    if (tiles * 4 >= scheduled * 3 || tiles > info.max_compute_groups_x ||
        tiles * (static_cast<uint32_t>(extent) / 256u) > UINT32_MAX ||
        elements > info.max_storage_buffer_range / sizeof(float)) return 0;
    return static_cast<uint32_t>(elements);
}

void append_tensor_panel(std::vector<VkBatchDispatch>& ops, const Tensor& x, const Tensor& weight,
                         const Tensor& y, int rows, int width, int extent,
                         std::vector<std::vector<uint8_t>>& push_storage) {
    const PushQuantMatmul push{rows, width, extent, static_cast<int>(weight.dtype)};
    const char* shader = "matmul/gemm_tensor_panel.spv";
    switch (weight.dtype) {
        case DType::Q4_0: shader = "matmul/gemm_tensor_panel_classic.spv"; break;
        case DType::Q5_K: shader = "matmul/gemm_tensor_panel_q5.spv"; break;
        case DType::Q6_K: shader = "matmul/gemm_tensor_panel_q6.spv"; break;
        default: break;
    }
    ops.push_back({shader, static_cast<uint32_t>(width) / detail::tensor_matmul_wide_n,
                   static_cast<uint32_t>(rows) / tensor_panel_rows(weight.dtype), 1,
                   {x, weight, y}, store_push(push_storage, push), sizeof(push)});
    ops.back().compute_class = "fp16";
}

void append_tensor_panel_stream(std::vector<VkBatchDispatch>& ops, const Tensor& x,
                                const Tensor& weight, const Tensor& y, const Tensor& partial,
                                int rows, int width, int extent, std::vector<std::vector<uint8_t>>& push_storage) {
    struct StreamShape { PushQuantMatmul shape; uint32_t groups; };
    const auto tile_m = detail::tensor_matmul_wide_m, tile_n = detail::tensor_matmul_wide_n;
    const auto groups = static_cast<uint32_t>(partial.numel() / (tile_m * tile_n));
    const auto tiles = (static_cast<uint32_t>(rows) / tile_m) * (static_cast<uint32_t>(width) / tile_n);
    const StreamShape push{{rows, width, extent, static_cast<int>(weight.dtype)}, groups};
    const char* shader = weight.dtype == DType::Q5_K ? "matmul/gemm_tensor_panel_q5_stream.spv" :
                         weight.dtype == DType::Q6_K ? "matmul/gemm_tensor_panel_q6_stream.spv" :
                         "matmul/gemm_tensor_panel_stream.spv";
    const auto data = store_push(push_storage, push);
    ops.push_back({shader, groups, 1, 1, {x, weight, y, partial}, data, sizeof(push)});
    ops.back().compute_class = "fp16";
    ops.push_back({"matmul/panel_stream_fixup.spv", tiles, 1, 1, {partial, y}, data, sizeof(push)});
    ops.back().compute_class = "fp32";
}

bool can_fuse_tensor_glu(const VkContext& ctx, const Tensor& weight, int rows, int width, int extent,
                         int prefill_input_width) {
    const auto& info = ctx.info();
    if (!info.has_tensor_matmul || !info.tensor_matmul_sms || !weight.vk_buffer || weight.hadamard_block ||
        (weight.dtype != DType::Q4_0 && weight.dtype != DType::Q4_K) || rows <= 0 || width <= 0 || extent <= 0 ||
        weight.ndim != 2 || weight.shape[0] != int64_t{2} * width || weight.shape[1] != extent ||
        rows % detail::tensor_glu_m != 0 || width % detail::tensor_glu_n != 0 ||
        extent % 64 != 0 || extent % dtype_block_size(weight.dtype) != 0) return false;
    if (width <= INT32_MAX / 2 && prefer_q4k_int8_prefill(ctx, weight, rows, 2 * width, extent)) return false;
    if (prefill_input_width >= extent && width <= INT32_MAX / 2 &&
        can_use_tensor_panel(ctx, weight, rows, 2 * width, extent)) return false;
    const auto gx = static_cast<uint32_t>(width) / detail::tensor_glu_n;
    const auto gy = static_cast<uint32_t>(rows) / detail::tensor_glu_m;
    return gx <= 65535 && gy <= 65535 && uint64_t{gx} * gy >= info.tensor_matmul_sms;
}

void append_tensor_glu(std::vector<VkBatchDispatch>& ops, const Tensor& x, const Tensor& weight,
                       const Tensor& y, int rows, int width, int extent, bool geglu,
                       std::vector<std::vector<uint8_t>>& push_storage, const VkContext* ctx) {
    const PushQuantMatmul push{rows, width, extent, static_cast<int>(weight.dtype)};
    const char* shader = ctx && ctx->info().has_tensor_fp16_acc ? "matmul/gemm_tensor_quant_glu_checked_fp16.spv"
                                                             : "matmul/gemm_tensor_quant_glu.spv";
    ops.push_back({shader, static_cast<uint32_t>(width) / detail::tensor_glu_n,
                   static_cast<uint32_t>(rows) / detail::tensor_glu_m, 1, {x, weight, y},
                   store_push(push_storage, push), sizeof(push)});
    ops.back().specialization = static_cast<uint32_t>(weight.dtype) |
        (static_cast<uint32_t>(dtype_type_size(weight.dtype)) << 8u) | (geglu ? 0x80000000u : 0u);
    ops.back().compute_class = "fp16";
}

bool can_fuse_decode_glu(const VkContext& ctx, const Tensor& weight, int rows, int width, int extent) {
    const auto& info = ctx.info();
    return rows == 1 && weight.vk_buffer && !weight.hadamard_block && weight.ndim == 2 &&
        weight.shape[0] == int64_t{2} * width && weight.shape[1] == extent &&
        (weight.dtype == DType::Q4_0 || kblock_format(weight.dtype)) &&
        extent > 0 && extent % dtype_block_size(weight.dtype) == 0 && width > 0 &&
        static_cast<uint32_t>(width) <= info.max_compute_groups_x && ctx.subgroup_size() == 32 &&
        info.has_subgroup_arithmetic && info.can_require_subgroup32 && info.has_tensor_matmul && info.has_16bit_storage;
}

void append_decode_glu(std::vector<VkBatchDispatch>& ops, const VkContext& ctx, const Tensor& x, const Tensor& weight,
                       const Tensor& y, int width, int extent, bool geglu,
                       std::vector<std::vector<uint8_t>>& push_storage) {
    const auto n = static_cast<uint32_t>(width);
    const auto type = static_cast<uint32_t>(weight.dtype);
    const bool classic = weight.dtype == DType::Q4_0;
    const auto blocks = static_cast<uint32_t>(extent) / static_cast<uint32_t>(dtype_block_size(weight.dtype));
    const bool wide_classic = classic && wide_q4(ctx, blocks, n);
    const bool wide = !classic && wide_kblock(ctx, blocks, n);
    const char* shader = wide_classic ? "matmul/gemv_quant_k_storage16_wide_glu.spv" :
                         classic ? "matmul/gemv_quant_k_storage16_glu.spv" :
                         wide ? "matmul/gemv_kblock_glu_wide.spv" : "matmul/gemv_kblock_glu.spv";
    const PushQuantMatmul push{1, width, extent, static_cast<int>(weight.dtype)};
    ops.push_back({shader, classic && !wide_classic ? (n + 1u) / 2u : n, 1, 1,
                   {x, weight, y}, store_push(push_storage, push), sizeof(push)});
    ops.back().specialization = classic ? ((type + 1u) * 8u) | detail::gemv_subgroup_flag | (geglu ? detail::gemv_geglu_flag : 0u)
                                       : type | (geglu ? 256u : 0u);
    ops.back().compute_class = "bandwidth";
}

void append_rmsnorm_linear_dispatch(std::vector<VkBatchDispatch>& ops,
                                    const Tensor& x, const Tensor& norm_w, const Tensor& w,
                                    Tensor& x_norm_scratch, Tensor& y,
                                    int M, int N, int K, float eps,
                                    std::vector<std::vector<uint8_t>>& push_storage, const VkContext* ctx) {
    if (M == 0 || N == 0) return;
    if (w.dtype == DType::F32 && M == 1 && (K % 4) == 0) {
        PushFusedNormGemv pc{M, N, K, eps};
        ops.push_back({"fused_rmsnorm_gemv_vec4.comp",
                       static_cast<uint32_t>(N), 1, 1,
                       {x, norm_w, w, y},
                       store_push(push_storage, pc), sizeof(pc)});
        ops.back().compute_class = "bandwidth";
    } else {
        PushRmsNorm npc{M, K, eps};
        ops.push_back({"rmsnorm.comp",
                       static_cast<uint32_t>(M), 1, 1,
                       {x, norm_w, x_norm_scratch},
                       store_push(push_storage, npc), sizeof(npc)});
        ops.back().compute_class = "fp32";
        append_linear_dispatch(ops, x_norm_scratch, w, y, M, N, K, push_storage, ctx);
    }
}

double linear_auto(VkContext& ctx, const Tensor& x, const Tensor& w, Tensor& y, int M, int N, int K) {
    std::vector<VkBatchDispatch> ops;
    std::vector<std::vector<uint8_t>> push_storage;
    append_linear_dispatch(ops, x, w, y, M, N, K, push_storage, &ctx);
    return ctx.dispatch_batched(ops, true);
}

double gemm_auto(VkContext& ctx, const Tensor& a, const Tensor& b, Tensor& c, int M, int N, int K, bool use_coopmat_if_avail) {
    PushGemm pc{M, N, K};
    VkBatchDispatch d;
    if (use_coopmat_if_avail && ctx.supports_coopmat() && ctx.info().coop_mat.fp16_in_fp32_acc &&
        a.dtype == DType::F16 && b.dtype == DType::F16 &&
        (M % 16 == 0) && (N % 16 == 0) && (K % 16 == 0)) {
        d.shader_name = "gemm_coopmat.comp";
        d.gx = static_cast<uint32_t>(N / 16);
        d.gy = static_cast<uint32_t>(M / 16);
    } else {
        d.shader_name = "gemm_tiled.comp";
        d.gx = static_cast<uint32_t>((N + 15) / 16);
        d.gy = static_cast<uint32_t>((M + 15) / 16);
    }
    d.gz = 1;
    d.buffers = {a, b, c};
    d.push_data = &pc;
    d.push_size = sizeof(pc);
    return ctx.dispatch_single(d, true);
}

double rmsnorm(VkContext& ctx, const Tensor& x, const Tensor& w, Tensor& y, int rows, int cols, float eps) {
    PushRmsNorm pc{rows, cols, eps};
    VkBatchDispatch d;
    d.shader_name = "rmsnorm.comp";
    d.gx = static_cast<uint32_t>(rows);
    d.gy = 1;
    d.gz = 1;
    d.buffers = {x, w, y};
    d.push_data = &pc;
    d.push_size = sizeof(pc);
    return ctx.dispatch_single(d, true);
}

double fused_rmsnorm_gemv(VkContext& ctx, const Tensor& x, const Tensor& norm_w, const Tensor& w, Tensor& y, int M, int N, int K, float eps) {
    PushFusedNormGemv pc{M, N, K, eps};
    VkBatchDispatch d;
    d.shader_name = "fused_rmsnorm_gemv_vec4.comp";
    d.gx = static_cast<uint32_t>(N);
    d.gy = 1;
    d.gz = 1;
    d.buffers = {x, norm_w, w, y};
    d.push_data = &pc;
    d.push_size = sizeof(pc);
    return ctx.dispatch_single(d, true);
}

std::vector<VkBatchDispatch> build_dense_layer_dispatches(
    const Tensor& x_in,
    const Tensor& attn_norm_w, const Tensor& qkv_w, const Tensor& q_norm_w, const Tensor& k_norm_w,
    const Tensor& o_w, const Tensor& mlp_norm_w, const Tensor& gate_up_w, const Tensor& down_w,
    Tensor& qkv_buf, Tensor& q_buf, Tensor& k_buf, Tensor& v_buf,
    Tensor& k_cache, Tensor& v_cache, Tensor& attn_out, Tensor& o_buf,
    Tensor& gate_up_buf, Tensor& swiglu_buf, Tensor& down_buf, Tensor& x_out,
    int hidden, int num_q_heads, int num_kv_heads, int head_dim, int rot_dim, int inter,
    int pos, int kv_len, float theta, float eps, bool qk_norm, bool neox,
    std::vector<std::vector<uint8_t>>& push_storage)
{
    std::vector<VkBatchDispatch> ops;
    int q_dim = num_q_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;
    int qkv_dim = q_dim + 2 * kv_dim;
    (void)qkv_buf;

    // 1. Fused Pre-Norm + QKV GEMV writing directly into q_buf, k_buf, v_buf
    {
        struct PushFusedQkv { int q_dim, kv_dim, K; float eps; } pc{q_dim, kv_dim, hidden, eps};
        ops.push_back({"fused_rmsnorm_qkv_vec4.comp",
                       static_cast<uint32_t>(qkv_dim), 1, 1,
                       {x_in, attn_norm_w, qkv_w, q_buf, k_buf, v_buf},
                       store_push(push_storage, pc), sizeof(pc)});
    }

    // 2. Fused Q/K Norm + RoPE + KV Cache Append
    {
        int flags = (qk_norm ? 1 : 0) | (neox ? 2 : 0);
        PushRopeKv pc{num_q_heads, num_kv_heads, head_dim, rot_dim, pos, theta, eps, flags};
        ops.push_back({"rope_kv_append.comp",
                       static_cast<uint32_t>(num_q_heads + num_kv_heads), 1, 1,
                       {q_buf, k_buf, v_buf, q_norm_w, k_norm_w, k_cache, v_cache},
                       store_push(push_storage, pc), sizeof(pc)});
    }

    // 3. GQA Decode
    {
        float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        PushGqaDecode pc{num_q_heads, num_kv_heads, head_dim, kv_len, scale};
        ops.push_back({"gqa_decode.comp",
                       static_cast<uint32_t>(num_q_heads), 1, 1,
                       {q_buf, k_cache, v_cache, attn_out},
                       store_push(push_storage, pc), sizeof(pc)});
    }

    // 4. O Proj
    append_linear_dispatch(ops, attn_out, o_w, o_buf, 1, hidden, q_dim, push_storage);

    // 5. Residual 1: x_out = x_in + o_buf
    {
        PushResidual pc{hidden};
        ops.push_back({"add_residual.comp",
                       static_cast<uint32_t>((hidden + 255) / 256), 1, 1,
                       {x_in, o_buf, x_out},
                       store_push(push_storage, pc), sizeof(pc)});
    }

    // 6. Fused MLP Pre-Norm + Gate/Up GEMV
    {
        PushFusedNormGemv pc{1, 2 * inter, hidden, eps};
        ops.push_back({"fused_rmsnorm_gemv_vec4.comp",
                       static_cast<uint32_t>(2 * inter), 1, 1,
                       {x_out, mlp_norm_w, gate_up_w, gate_up_buf},
                       store_push(push_storage, pc), sizeof(pc)});
    }

    // 7. SwiGLU
    {
        PushSwiglu pc{1, inter};
        ops.push_back({"swiglu.comp",
                       static_cast<uint32_t>((inter + 255) / 256), 1, 1,
                       {gate_up_buf, swiglu_buf},
                       store_push(push_storage, pc), sizeof(pc)});
    }

    // 8. Down Proj
    append_linear_dispatch(ops, swiglu_buf, down_w, down_buf, 1, hidden, inter, push_storage);

    // 9. Residual 2: x_out = x_out + down_buf
    {
        PushResidual pc{hidden};
        ops.push_back({"add_residual.comp",
                       static_cast<uint32_t>((hidden + 255) / 256), 1, 1,
                       {x_out, down_buf, x_out},
                       store_push(push_storage, pc), sizeof(pc)});
    }

    return ops;
}

double gated_deltanet_step(
    VkContext& ctx,
    const Tensor& qkv_proj, const Tensor& z, const Tensor& a, const Tensor& b,
    const Tensor& conv_w, const Tensor& conv_bias, const Tensor& A_log, const Tensor& dt_bias,
    const Tensor& norm_w, Tensor& conv_state, Tensor& ssm_state, Tensor& out,
    int num_k_heads, int num_v_heads, int dk, int dv, float eps, float q_scale, bool has_conv_bias)
{
    PushGdnStep pc{num_k_heads, num_v_heads, dk, dv, eps, q_scale, has_conv_bias ? 1 : 0, 0};
    VkBatchDispatch d;
    d.shader_name = "gated_deltanet_step.comp";
    d.gx = static_cast<uint32_t>(num_k_heads);
    d.gy = 1;
    d.gz = 1;
    d.buffers = {qkv_proj, z, a, b, conv_w, conv_bias, A_log, dt_bias, norm_w, conv_state, ssm_state, out};
    d.push_data = &pc;
    d.push_size = sizeof(pc);
    return ctx.dispatch_single(d, true);
}

}  // namespace fusionrt::vk_ops

namespace fusionrt {

double VkContext::dispatch_single(const VkBatchDispatch& d, bool measure_timestamp) {
    return dispatch_batched({d}, measure_timestamp);
}

double VkContext::dispatch_batched(const std::vector<VkBatchDispatch>& dispatches, bool measure_timestamp) {
    return dispatch_cached(dispatches, measure_timestamp);
}

double VkContext::dispatch_unbatched(const std::vector<VkBatchDispatch>& dispatches, bool measure_timestamp) {
    double total_ms = 0.0;
    for (const auto& d : dispatches) {
        total_ms += dispatch_batched({d}, measure_timestamp);
    }
    return total_ms;
}

}  // namespace fusionrt
