#include "fusionrt/vulkan_dispatch.h"
#include "vulkan_session.h"
#include "vulkan_weights.h"

#include "fusionrt/vulkan_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <numeric>

namespace fusionrt {
namespace {

template <typename Push>
void append(VulkanDispatch::Batch& batch, const char* shader, uint32_t groups,
            std::initializer_list<Tensor> buffers, const Push& push, uint32_t rows = 1, uint32_t depth = 1) {
    auto& storage = batch.push.emplace_back(sizeof(push));
    std::memcpy(storage.data(), &push, sizeof(push));
    batch.ops.push_back({shader, groups, rows, depth, buffers, storage.data(), sizeof(push)});
    for (auto& tensor : batch.ops.back().buffers)
        if (!tensor.vk_buffer) tensor = batch.dummy;
}

template <typename Push>
void append_kv(VulkanDispatch::Batch& batch, const char* shader, const char* paged, uint32_t groups,
               std::initializer_list<Tensor> buffers, const Push& push, uint32_t rows = 1) {
    const bool use_pages = batch.page_table.vk_buffer != 0;
    append(batch, use_pages ? paged : shader, groups, buffers, push, rows);
    if (use_pages) batch.ops.back().buffers.push_back(batch.page_table);
}

uint32_t element_groups(int elements) {
    return static_cast<uint32_t>((elements + 255) / 256);
}

void append_residual(VulkanDispatch::Batch& batch, const Tensor& input, const Tensor& update, const Tensor& output, int width) {
    append(batch, "add_residual.comp", element_groups(width), {input, update, output}, vk_ops::PushResidual{width});
}

uint32_t vector_groups(int rows, int width) {
    return static_cast<uint32_t>((static_cast<int64_t>(rows) * width + 63) / 64);
}

void append_gemma(VulkanDispatch::Batch& batch, const Tensor& a, const Tensor& b, const Tensor& output,
                  const vk_ops::PushGemma& push, uint32_t groups) {
    constexpr uint32_t max_groups = 65535;
    if (push.mode != 1) groups = (groups + 3) / 4;
    append(batch, "epilogue/gemma4_ops.spv", std::min(groups, max_groups), {a, b, {}, output, {}, {}, {}, {}}, push,
           std::max(1u, (groups + max_groups - 1) / max_groups));
}

Tensor hadamard_sign_buffer(const VulkanDispatch::Batch& batch, const Tensor& weight) {
    if (!batch.hadamard_signs) return {};
    const auto it = batch.hadamard_signs->find(weight.vk_offset);
    return it == batch.hadamard_signs->end() ? Tensor{} : it->second;
}

bool packed_dot_candidate(const VulkanDispatch::Batch& batch, const Tensor& weight, int rows, int extent) {
    return batch.dot_input.vk_buffer && weight.dtype == DType::PTQ1_0 &&
           int64_t{rows} * (extent / vk_ops::dot_activation_block) * vk_ops::dot_activation_words <= batch.dot_input.shape[0];
}

const Tensor* find_ptq_planes(const VulkanDispatch::Batch& batch, const Tensor& weight) {
    if (weight.dtype != DType::PTQ1_0 || !batch.ptq_planes) return nullptr;
    const auto it = batch.ptq_planes->find(weight.vk_offset);
    return it == batch.ptq_planes->end() ? nullptr : &it->second;
}

bool tensor_panel_candidate(const VulkanDispatch::Batch& batch, const Tensor& weight, int rows, int width, int extent) {
    return batch.prefill_input.vk_buffer && int64_t{rows} * extent <= batch.prefill_input.shape[0] &&
           vk_ops::can_use_tensor_panel(batch.ctx, weight, rows, width, extent);
}

void append_prepared_panel(VulkanDispatch::Batch& batch, const Tensor& input, const Tensor& weight,
                           const Tensor& output, int rows, int width, int extent, const Tensor& partial) {
    if (partial.vk_buffer)
        vk_ops::append_tensor_panel_stream(batch.ops, input, weight, output, partial, rows, width, extent, batch.push);
    else
        vk_ops::append_tensor_panel(batch.ops, input, weight, output, rows, width, extent, batch.push);
}

void append_matrix(VulkanDispatch::Batch& batch, const Tensor& input, const Tensor& weight, Tensor& output,
                   int rows, int width, int extent, bool reuse_packed = false, const Tensor& partial = {}) {
    if (rows == 0 || width == 0) return;
    if (input.dtype == DType::F32 && output.dtype == DType::F32 &&
        vk_ops::prefer_q4k_int8_prefill(batch.ctx, weight, rows, width, extent)) {
        vk_ops::append_q4k_int8_prefill(batch.ops, batch.ctx, input, weight, output, batch.q4k_int8_input,
                                      rows, width, extent, batch.push);
        return;
    }
    if (input.dtype == DType::F32 && tensor_panel_candidate(batch, weight, rows, width, extent)) {
        const auto elements = int64_t{rows} * extent;
        const auto prepared = batch.prefill_input.slice_dim0(0, elements);
        const auto pairs = static_cast<uint32_t>(elements / 2);
        const auto groups = (pairs + 255u) / 256u;
        const auto gx = std::min(groups, batch.ctx.info().max_compute_groups_x);
        append(batch, "matmul/pack_fp16.spv", gx, {input, prepared}, pairs, (groups + gx - 1u) / gx);
        batch.ops.back().compute_class = "bandwidth";
        append_prepared_panel(batch, prepared, weight, output, rows, width, extent, partial);
        return;
    }
    const auto* planes = find_ptq_planes(batch, weight);
    if (!packed_dot_candidate(batch, weight, rows, extent)) {
        if (planes) {
            const bool cooperative = batch.ctx.supports_coopmat() && batch.ctx.info().has_16bit_storage &&
                batch.ctx.subgroup_size() == 32 && rows >= std::max(16, batch.ctx.device_profile().mmq_crossover_m);
            const auto* shader = cooperative ? "matmul/gemm_coopmat_quant_ptq_planes.spv" :
                                               "matmul/gemm_quant_prefill_ptq_planes.spv";
            append(batch, shader, (static_cast<uint32_t>(width) + 31) / 32, {input, *planes, output},
                   vk_ops::PushQuantMatmul{rows, width, extent, static_cast<int>(weight.dtype)},
                   (static_cast<uint32_t>(rows) + 31) / 32);
            batch.ops.back().specialization = static_cast<uint32_t>(weight.dtype);
            batch.ops.back().compute_class = cooperative ? "fp16" : "fp32";
            return;
        }
        vk_ops::append_linear_dispatch(batch.ops, input, weight, output, rows, width, extent, batch.push, &batch.ctx);
        return;
    }
    const auto blocks = static_cast<uint32_t>(int64_t{rows} * extent / vk_ops::dot_activation_block);
    const auto packed = batch.dot_input.slice_dim0(0, int64_t{blocks} * vk_ops::dot_activation_words);
    const auto group_grid = [](uint32_t count) {
        const auto groups = (count + 1) / 2;
        constexpr uint32_t max_x = 65535;
        return std::pair{std::min(groups, max_x), (groups + max_x - 1) / max_x};
    };
    if (!reuse_packed) {
        const auto [pack_x, pack_y] = group_grid(blocks);
        append(batch, "matmul/pack_dot_activation.spv", pack_x, {input, packed}, blocks, pack_y);
        batch.ops.back().compute_class = "fp32";
    }
    const uint32_t output_rows = rows == 1 ? 4u : rows <= 4 ? 2u : 1u;
    const auto [dot_x, dot_y] = group_grid((static_cast<uint32_t>(width) + output_rows - 1u) / output_rows);
    append(batch, planes ? "matmul/gemv_codec_dot_ptq_planes.spv" : "matmul/gemv_codec_dot.spv",
           dot_x, {packed, planes ? *planes : weight, output},
           vk_ops::PushQuantMatmul{rows, width, extent, static_cast<int>(weight.dtype)}, dot_y);
    batch.ops.back().specialization = static_cast<uint32_t>(weight.dtype) * 16u + rows;
    batch.ops.back().compute_class = "int8";
}

void append_norm_linear(VulkanDispatch::Batch& batch, const Tensor& input, const Tensor& norm,
                        const Tensor& weight, Tensor& normalized, Tensor& output,
                        int rows, int width, int extent, float eps) {
    if (weight.hadamard_block) {
        if (weight.hadamard_key_heads) {
            VulkanDispatch::append_norm(batch, input, norm, normalized, rows, extent, eps);
            VulkanDispatch::append_linear(batch, normalized, weight, output, rows, width, extent);
            return;
        }
        const auto signs = hadamard_sign_buffer(batch, weight);
        const vk_ops::PushHadamard push{1, rows, extent, weight.hadamard_block, signs.vk_buffer ? 1 : 0, 0, 0, eps};
        append(batch, "epilogue/hadamard_fwht.spv", 1, {input, batch.rotated, norm, signs}, push, rows);
        append_matrix(batch, batch.rotated, weight, output, rows, width, extent);
    } else if (input.dtype == DType::F32 && tensor_panel_candidate(batch, weight, rows, width, extent)) {
        const auto prepared = batch.prefill_input.slice_dim0(0, int64_t{rows} * extent);
        append(batch, "rmsnorm_fp16.spv", rows, {input, norm, prepared}, vk_ops::PushRmsNorm{rows, extent, eps});
        batch.ops.back().compute_class = "fp32";
        vk_ops::append_tensor_panel(batch.ops, prepared, weight, output, rows, width, extent, batch.push);
    } else if (vk_ops::prefer_q4k_int8_prefill(batch.ctx, weight, rows, width, extent) ||
               packed_dot_candidate(batch, weight, rows, extent) || find_ptq_planes(batch, weight)) {
        VulkanDispatch::append_norm(batch, input, norm, normalized, rows, extent, eps);
        append_matrix(batch, normalized, weight, output, rows, width, extent);
    } else {
        vk_ops::append_rmsnorm_linear_dispatch(batch.ops, input, norm, weight, normalized, output,
                                               rows, width, extent, eps, batch.push, &batch.ctx);
    }
}

// Copy a column range between dense row-major matrices without descriptor sub-offsets.
void append_columns(VulkanDispatch::Batch& batch, const Tensor& source, const Tensor& target,
                    int rows, int width, int src_stride, int dst_stride, int src_col, int dst_col) {
    std::vector<VkBufferCopy> copies;
    copies.reserve(rows);
    for (int row = 0; row < rows; ++row) {
        const VkDeviceSize src = static_cast<VkDeviceSize>(row) * src_stride + src_col;
        const VkDeviceSize dst = static_cast<VkDeviceSize>(row) * dst_stride + dst_col;
        copies.push_back({src * sizeof(float), dst * sizeof(float), static_cast<VkDeviceSize>(width) * sizeof(float)});
    }
    VulkanDispatch::append_copy(batch, source, target, std::move(copies));
}

void append_pack_rows(VulkanDispatch::Batch& batch, const Tensor& input, const Tensor& packed,
                      int rows, int width, int packed_width, int packed_offset) {
    append_columns(batch, input, packed, rows, width, width, packed_width, 0, packed_offset);
}

void append_bias(VulkanDispatch::Batch& batch, const Tensor& bias, Tensor& projection, const Tensor& scratch,
                 int rows, int width) {
    if (!bias.vk_buffer) return;
    if (rows == 1) {
        append_residual(batch, projection, bias, projection, width);
        return;
    }

    const auto bytes = static_cast<VkDeviceSize>(width) * sizeof(float);
    std::vector<VkBufferCopy> copies;
    copies.reserve(rows);
    for (int row = 0; row < rows; ++row) copies.push_back({0, row * bytes, bytes});
    VulkanDispatch::append_copy(batch, bias, scratch, std::move(copies));
    append_residual(batch, projection, scratch, projection, rows * width);
}

}  // namespace

void VulkanDispatch::append_copy(Batch& batch, const Tensor& source, const Tensor& target,
                                 std::vector<VkBufferCopy> regions) {
    batch.ops.push_back({"copy", 0, 0, 0, {source, target}, nullptr, 0, std::move(regions)});
    batch.ops.back().compute_class = "bandwidth";
}

void VulkanDispatch::append_store_token_row(Batch& batch, const Tensor& source, const Tensor& target, int width) {
    append_kv(batch, "epilogue/store_token_row.spv", "epilogue/store_token_row_paged.spv", element_groups(width),
              {source, batch.decode_args, target}, width);
    batch.ops.back().compute_class = "bandwidth";
}

void VulkanDispatch::append_argmax(Batch& batch, const Tensor& logits, const Tensor& ids, int rows, int vocab) {
    append(batch, "epilogue/argmax.spv", rows, {logits, ids}, vocab);
}

void VulkanDispatch::append_embedding(Batch& batch, const Tensor& embeddings, const Tensor& token,
                                      const Tensor& output, int hidden, int rows, int token_id) {
    append(batch, "embed_lookup.comp", element_groups(rows * hidden), {embeddings, token, output},
           vk_ops::PushEmbed{rows, hidden, static_cast<int>(embeddings.dtype), token_id});
    batch.ops.back().compute_class = "bandwidth";
}

void VulkanDispatch::append_norm(Batch& batch, const Tensor& input, const Tensor& weight,
                                 const Tensor& output, int rows, int width, float eps) {
    append(batch, "rmsnorm.comp", rows, {input, weight, output}, vk_ops::PushRmsNorm{rows, width, eps});
}

void VulkanDispatch::append_gemma_norm(Batch& batch, const Tensor& input, const Tensor& weight,
                                       const Tensor& output, int rows, int width, float eps, bool add_one) {
    vk_ops::PushGemma push{1, rows, width};
    push.flags = weight.vk_buffer ? (add_one ? 1 : 0) : 2;
    push.eps = eps;
    append_gemma(batch, input, weight, output, push, rows);
}

void VulkanDispatch::append_scale_add(Batch& batch, const Tensor& a, const Tensor& b, const Tensor& output,
                                      int rows, int width, float scale_a, float scale_b) {
    vk_ops::PushGemma push{3, rows, width};
    push.scale_a = scale_a;
    push.scale_b = scale_b;
    append_gemma(batch, a, b, output, push, vector_groups(rows, width));
}

void VulkanDispatch::append_geglu(Batch& batch, const Tensor& gate, const Tensor& up,
                                  const Tensor& output, int rows, int width, int up_column) {
    vk_ops::PushGemma push{0, rows, width};
    push.flags = up.vk_buffer ? 0 : 1;
    if (up.vk_buffer && up.shape[1] != width) {
        push.num_q_heads = static_cast<int>(up.shape[1]);
        push.num_kv_heads = up_column;
    }
    append_gemma(batch, gate, up, output, push, vector_groups(rows, width));
}

void VulkanDispatch::append_hadamard(Batch& batch, const Tensor& weight, const Tensor& input,
                                     const Tensor& output, int rows, int width, bool inverse) {
    if (!weight.hadamard_block) return;
    const auto signs = hadamard_sign_buffer(batch, weight);
    const vk_ops::PushHadamard push{0, rows, width, weight.hadamard_block,
                                    (signs.vk_buffer ? 1 : 0) | (inverse ? 2 : 0),
                                    weight.hadamard_head_dim, weight.hadamard_key_heads, 0.0f};
    append(batch, "epilogue/hadamard_fwht.spv", width / push.block_size, {input, output, {}, signs}, push, rows);
}

void VulkanDispatch::append_linear(Batch& batch, const Tensor& input, const Tensor& weights,
                                   Tensor& output, int rows, int width, int extent) {
    const Tensor& x = weights.hadamard_block ? batch.rotated : input;
    append_hadamard(batch, weights, input, x, rows, extent, false);
    append_matrix(batch, x, weights, output, rows, width, extent);
}

void VulkanDispatch::append_mtp_input(Batch& batch, const VulkanMtpWeights& weights, MtpScratch& scratch,
                                     const Tensor& embedding, Tensor& output, int rows, int hidden,
                                     int pos, bool chained, float eps, const VulkanSessionManager& sessions) {
    const auto stride = static_cast<VkDeviceSize>(hidden) * sizeof(float);
    const auto pack = [&](const Tensor& source, int column) {
        if (rows == 1) append_copy(batch, source, scratch.concat, {{0, column ? stride : 0, stride}});
        else append_pack_rows(batch, source, scratch.concat, rows, hidden, 2 * hidden, column);
    };
    append_norm(batch, embedding, weights.embedding_norm, scratch.normalized, rows, hidden, eps);
    pack(scratch.normalized, 0);
    const int first = pos == 0 ? 1 : 0;
    if (first < rows) {
        const auto& source = chained ? weights.draft_hidden : weights.trunk_hidden;
        if (chained) {
            append_copy(batch, source, scratch.seed, {{0, first * stride, (rows - first) * stride}});
        } else {
            auto regions = sessions.page_regions(std::max(0, pos - 1), rows - first, stride, false);
            for (auto& region : regions) region.dstOffset += first * stride;
            append_copy(batch, source, scratch.seed, std::move(regions));
        }
        append_norm(batch, scratch.seed, weights.hidden_norm, scratch.normalized, rows, hidden, eps);
        pack(scratch.normalized, hidden);
    } else {
        pack(scratch.seed, hidden);
    }
    append_linear(batch, scratch.concat, weights.projection, output, rows, hidden, 2 * hidden);
    if (weights.projection_scale != 1.f)
        append_scale_add(batch, output, {}, output, rows, hidden, weights.projection_scale, 0.f);
}

void VulkanDispatch::append_dense(Batch& batch, const VulkanDenseWeights& layer, const VulkanDenseKv& kv,
                                  DenseScratch& scratch, const Tensor& input, const Tensor& output,
                                  int hidden, int pos, int rows, std::span<const AttentionSpan> image_spans,
                                  bool verify, bool cache_only) {
    const auto& cfg = layer.cfg;
    const int nq = cfg.num_attention_heads, nkv = cfg.num_key_value_heads, hd = cfg.head_dim;
    const int q_dim = nq * hd, kv_dim = nkv * hd, qkv_dim = q_dim + 2 * kv_dim;
    const int rot_dim = cfg.rotary_dims();
    const bool separate_qkv = !layer.qkv_proj_fused.vk_buffer;
    const int append_heads = layer.kv_source >= 0 ? 0 : nkv;
    const bool shared_value = separate_qkv && append_heads && !layer.v_proj.vk_buffer;

    if (!separate_qkv) {
        append_norm_linear(batch, input, layer.attn_norm_w, layer.qkv_proj_fused,
                           scratch.normalized, scratch.qkv, rows, qkv_dim, hidden, cfg.rms_norm_eps);
    } else {
        const Tensor* attn_in = &input;
        if (layer.attn_norm_w.vk_buffer) {
            append(batch, "rmsnorm.comp", rows, {input, layer.attn_norm_w, scratch.normalized},
                   vk_ops::PushRmsNorm{rows, hidden, cfg.rms_norm_eps});
            attn_in = &scratch.normalized;
        }
        const int q_width = cfg.gated_q_attn ? 2 * q_dim : q_dim;
        const auto align = batch.ctx.info().min_storage_offset_align;
        // A one-row projection can write into the packed QKV row directly.
        const bool direct = rows == 1 && append_heads &&
                            q_dim * sizeof(float) % align == 0 && (q_dim + kv_dim) * sizeof(float) % align == 0;
        const auto packed = [&](int first, int count) {
            return scratch.qkv.view({qkv_dim}).slice_dim0(first, count).view({1, count});
        };
        auto query = direct ? packed(0, q_dim) : append_heads ? scratch.query : scratch.qkv;
        auto key = direct ? packed(q_dim, kv_dim) : scratch.key;
        auto value = direct ? packed(q_dim + kv_dim, kv_dim) : scratch.value;
        auto& q = cfg.gated_q_attn ? scratch.query_full : query;
        append_linear(batch, *attn_in, layer.q_proj, q, rows, q_width, hidden);
        if (append_heads) {
            append_linear(batch, *attn_in, layer.k_proj, key, rows, kv_dim, hidden);
            if (layer.v_proj.vk_buffer)
                append_linear(batch, *attn_in, layer.v_proj, value, rows, kv_dim, hidden);
        }
        const bool pack = append_heads && !direct;
        if (!pack || cfg.gated_q_attn || layer.full_qk_norm) {
            append_bias(batch, layer.q_bias, q, scratch.bias, rows, q_width);
        }
        if (cfg.gated_q_attn) {
            const int push[] = {rows * q_dim, hd};
            append(batch, "split_query_gate.comp", element_groups(rows * q_dim),
                   {q, query, scratch.query_gate}, push);
        }
        if (layer.full_qk_norm && layer.q_norm_w.vk_buffer && layer.k_norm_w.vk_buffer) {
            if (pack) append_bias(batch, layer.k_bias, key, scratch.bias, rows, kv_dim);
            append_norm(batch, query, layer.q_norm_w, query, rows, q_dim, cfg.rms_norm_eps);
            if (append_heads) append_norm(batch, key, layer.k_norm_w, key, rows, kv_dim, cfg.rms_norm_eps);
        }
        if (pack) {
            const Tensor query_bias = (cfg.gated_q_attn || layer.full_qk_norm) ? Tensor{} : layer.q_bias;
            const Tensor key_bias = layer.full_qk_norm ? Tensor{} : layer.k_bias;
            const int pack_flags = (query_bias.vk_buffer ? vk_ops::PushPackQkv::query_bias : 0) |
                (key_bias.vk_buffer ? vk_ops::PushPackQkv::key_bias : 0) |
                (layer.v_bias.vk_buffer ? vk_ops::PushPackQkv::value_bias : 0) |
                (shared_value ? vk_ops::PushPackQkv::shared_value : 0);
            append(batch, "epilogue/pack_qkv.spv", element_groups(qkv_dim),
                   {query, key, value, query_bias, key_bias, layer.v_bias, scratch.qkv},
                   vk_ops::PushPackQkv{q_dim, kv_dim, pack_flags}, rows);
            batch.ops.back().compute_class = "bandwidth";
        } else {
            append_bias(batch, layer.k_bias, key, scratch.bias, rows, kv_dim);
            append_bias(batch, layer.v_bias, value, scratch.bias, rows, kv_dim);
        }
    }

    const int flags = (cfg.qk_norm ? 1 : 0) | (cfg.rope_neox ? 2 : 0) | (shared_value ? 128 : 0);
    const int kv_type = static_cast<int>(kv.dtype);
    const bool replay_step = batch.decode_args.vk_buffer != 0;
    const int position = replay_step ? -1 : pos;
    if (layer.v_norm || layer.rope_factors.vk_buffer) {
        const vk_ops::PushGemma push{4, rows, 0, nq, append_heads, hd, rot_dim, position, kv_type,
            flags | (layer.rope_factors.vk_buffer ? 4 : 0) | (layer.v_norm ? 16 : 0),
            cfg.rope_theta, cfg.rms_norm_eps};
        append_kv(batch, "epilogue/gemma4_ops.spv", "epilogue/gemma4_ops_paged.spv", nq + append_heads,
               {scratch.qkv, layer.q_norm_w, layer.k_norm_w, scratch.query, kv.key, kv.value, layer.rope_factors,
                batch.decode_args},
               push, rows);
    } else {
        append_kv(batch, "sequence/rope_kv_append_batch.spv", "sequence/rope_kv_append_batch_paged.spv", nq + nkv,
               {scratch.qkv, layer.q_norm_w, layer.k_norm_w, scratch.query, kv.key, kv.value, {}, batch.decode_args},
               vk_ops::PushRopeKvBatch{rows, nq, nkv, hd, rot_dim, position, kv_type, flags, cfg.rope_theta, cfg.rms_norm_eps}, rows);
    }
    if (cache_only) return;
    const float scale = layer.attention_scale > 0.0f ? layer.attention_scale : 1.0f / std::sqrt(static_cast<float>(hd));
    const int window = layer.sliding_window;
    if (rows == 1 || verify) {
        const bool fp8 = kv.dtype == DType::F8_E4M3;
        const bool packed = (fp8 ? hd % 4 == 0 : kv.dtype == DType::BF16 && hd % 2 == 0) &&
            batch.ctx.info().can_require_subgroup32 && batch.ctx.info().has_subgroup_arithmetic;
        // Use decode's reduction for each verification row, while batching projections and KV writes.
        for (int row = 0; row < rows; ++row) {
            auto query = scratch.query.slice_dim0(row, 1);
            auto result = scratch.attention.slice_dim0(row, 1);
            const auto offset = query.vk_offset - scratch.query.vk_offset;
            const auto bytes = query.nbytes();
            const bool aligned = query.vk_offset % batch.ctx.info().min_storage_offset_align == 0;
            if (!aligned) {
                query = scratch.image_query;
                result = scratch.image_attention;
                append_copy(batch, scratch.query, query, {{offset, 0, bytes}});
            }
            append_kv(batch, packed ? "sequence/flash_attention_decode_packed.spv" : "sequence/flash_attention_decode.spv",
                      packed ? "sequence/flash_attention_decode_packed_paged.spv" : "sequence/flash_attention_decode_paged.spv",
                      nq, {query, kv.key, kv.value, result, batch.decode_args},
                      vk_ops::PushFaDecode{nq, nkv, hd, replay_step ? -1 : pos + row + 1, kv_type, window, scale});
            if (packed) batch.ops.back().specialization = fp8 ? 1u : 0u;
            batch.ops.back().compute_class = "fp32";
            if (!aligned) append_copy(batch, result, scratch.attention, {{0, offset, bytes}});
        }
    } else {
        const auto attention = [&](int begin, int end, int kv_len, int swin, bool causal) {
            if (begin == end) return;
            auto query = scratch.query.slice_dim0(begin, end - begin);
            auto result = scratch.attention.slice_dim0(begin, end - begin);
            const auto offset = query.vk_offset - scratch.query.vk_offset;
            const auto bytes = query.nbytes();
            const bool aligned = query.vk_offset % batch.ctx.info().min_storage_offset_align == 0;
            if (!aligned) {
                query = scratch.image_query.slice_dim0(0, end - begin);
                result = scratch.image_attention.slice_dim0(0, end - begin);
                append_copy(batch, scratch.query, query, {{offset, 0, bytes}});
            }
            const auto& info = batch.ctx.info();
            const bool tiled_kv = is_kv_dtype(kv.dtype) && (!kv_is_block_quantized(kv.dtype) || hd % 32 == 0);
            const bool tensor = tiled_kv && info.has_tensor_matmul && hd % 32 == 0 && end - begin >= 32 &&
                vk_ops::fa_prefill_tensor_fits_shared(info, hd, kv.dtype);
            // The portable KHR path holds one 16-row output tile in subgroup
            // registers. Retain the bandwidth-tiled kernel for wider heads.
            const bool khr = !tensor && tiled_kv && batch.ctx.supports_coopmat() &&
                info.has_16bit_storage && hd % 16 == 0 && hd <= 192 && end - begin >= 16;
            const bool subgroup = tiled_kv && hd % 64 == 0 &&
                info.can_require_subgroup32 && info.has_subgroup_arithmetic;
            struct Tiling {
                const char* native;
                const char* native_paged;
                const char* decoded;
                const char* decoded_paged;
                int rows;
            };
            static constexpr Tiling tiled[] = {
                {"sequence/flash_attention_prefill_tensor.spv", "sequence/flash_attention_prefill_tensor_paged.spv",
                 "sequence/flash_attention_prefill_tensor_decoded.spv", "sequence/flash_attention_prefill_tensor_decoded_paged.spv", 32},
                {"sequence/flash_attention_prefill_khr.spv", "sequence/flash_attention_prefill_khr_paged.spv",
                 "sequence/flash_attention_prefill_khr_decoded.spv", "sequence/flash_attention_prefill_khr_decoded_paged.spv", 16},
                {"sequence/flash_attention_prefill_f16.spv", "sequence/flash_attention_prefill_f16_paged.spv",
                 "sequence/flash_attention_prefill_f16_decoded.spv", "sequence/flash_attention_prefill_f16_decoded_paged.spv", 4},
            };
            const auto* tiling = tensor ? &tiled[0] : khr ? &tiled[1] : subgroup ? &tiled[2] : nullptr;
            const bool native = kv.dtype == DType::F16;
            const char* shader = !tiling ? "sequence/flash_attention_prefill.spv" : native ? tiling->native : tiling->decoded;
            const char* paged = !tiling ? "sequence/flash_attention_prefill_paged.spv" : native ? tiling->native_paged : tiling->decoded_paged;
            const int tile = tiling ? tiling->rows : 1;
            append_kv(batch, shader, paged, nq, {query, kv.key, kv.value, result},
                      vk_ops::PushFaPrefill{end - begin, nq, nkv, hd, pos + begin, kv_len, kv_type, swin, causal, scale},
                      (end - begin + tile - 1) / tile);
            batch.ops.back().compute_class = tensor || khr ? "fp16" : "fp32";
            if (tiling) batch.ops.back().specialization = vk_ops::fa_prefill_specialization(hd, kv.dtype);
            if (!aligned) append_copy(batch, result, scratch.attention, {{0, offset, bytes}});
        };
        int begin = 0;
        for (const auto& span : image_spans) {
            attention(begin, span.begin, pos + span.begin, window, true);
            const int span_len = span.end - span.begin;
            const int first_end = window > 0 ? span.begin + std::min(span_len, window) : span.end;
            attention(span.begin, first_end, pos + span.end, window, false);
            // Clamp the lower SWA bound to the image's start, just as CUDA does.
            for (int row = first_end; row < span.end; ++row)
                attention(row, row + 1, pos + span.end, row - span.begin + 1, false);
            begin = span.end;
        }
        attention(begin, rows, pos + rows, window, true);
    }
    if (cfg.gated_q_attn) {
        const int push[] = {rows * q_dim, 0};
        append(batch, "sigmoid_gate.comp", element_groups(rows * q_dim), {scratch.attention, scratch.query_gate}, push);
    }
    append_linear(batch, scratch.attention, layer.o_proj, scratch.projected, rows, hidden, q_dim);
    if (layer.attn_post_norm.vk_buffer) {
        vk_ops::PushGemma push{1, rows, hidden};
        push.flags = 8;
        push.eps = cfg.rms_norm_eps;
        append(batch, "epilogue/gemma4_ops.spv", rows,
               {scratch.projected, layer.attn_post_norm, input, output, {}, {}, {}, {}}, push);
    } else {
        append_residual(batch, input, scratch.projected, output, rows * hidden);
    }
}

void VulkanDispatch::append_mla(Batch& batch, const VulkanDenseWeights& layer, const VulkanDenseKv& kv,
                                MlaScratch& s, const Tensor& input, const Tensor& output,
                                int hidden, int pos, int rows) {
    const auto& d = layer.cfg;
    const auto& m = d.mla;
    const int heads = d.num_attention_heads, rank = m.latent_rank, rope = m.rope_dims;
    const int nope = d.head_dim - rope, dv = m.value_dim;
    append_norm(batch, input, layer.attn_norm_w, s.normalized, rows, hidden, d.rms_norm_eps);
    if (m.query_rank) {
        append_linear(batch, s.normalized, layer.mla_q_a, s.q_low, rows, m.query_rank, hidden);
        append_norm(batch, s.q_low, layer.mla_q_a_norm, s.q_low, rows, m.query_rank, d.rms_norm_eps);
    }
    append_linear(batch, m.query_rank ? s.q_low : s.normalized, layer.q_proj, s.q,
                  rows, heads * d.head_dim, m.query_rank ? m.query_rank : hidden);
    append_linear(batch, s.normalized, layer.mla_kv_a, s.kv, rows, rank + rope, hidden);
    append_columns(batch, s.q, s.q_pe, rows * heads, rope, d.head_dim, rope, nope, 0);
    // Pack each head temporarily for Q_nope * W_UK and restore token-major order.
    for (int head = 0; head < heads; ++head) {
        append_columns(batch, s.q, s.head_input, rows, nope, heads * d.head_dim, nope, head * d.head_dim, 0);
        append_linear(batch, s.head_input, layer.mla_k_b[head], s.head_output, rows, rank, nope);
        append_pack_rows(batch, s.head_output, s.q_absorbed, rows, rank, heads * rank, head * rank);
    }
    // The KV-A projection is packed. Extract its positional part for split RoPE.
    append_columns(batch, s.kv, s.head_input, rows, rope, rank + rope, rope, rank, 0);
    const auto scale = m.attention_scale > 0.0f ? m.attention_scale : 1.f / std::sqrt(static_cast<float>(d.head_dim));
    vk_ops::PushMla push{2, rows, heads, rank, rope, pos, layer.sliding_window, static_cast<int>(kv.latent.dtype),
                         layer.rope_factors.vk_buffer ? 4 : 0, scale, d.rope_theta, m.rope_amplitude, d.rms_norm_eps};
    append(batch, "sequence/mla_absorb_and_cache.spv", heads + 1,
           {s.q_pe, s.head_input, {}, {}, layer.rope_factors, {}}, push, rows);
    append_pack_rows(batch, s.head_input, s.kv, rows, rope, rank + rope, rank);
    push.mode = 0;
    push.flags = 1 | 8;
    append_kv(batch, "sequence/mla_absorb_and_cache.spv", "sequence/mla_absorb_and_cache_paged.spv", rows,
              {s.kv, {}, kv.latent, {}, {}, layer.mla_kv_a_norm}, push);
    push.mode = 1;
    push.flags = 0;
    append_kv(batch, "sequence/mla_absorb_and_cache.spv", "sequence/mla_absorb_and_cache_paged.spv", heads,
              {s.q_absorbed, s.q_pe, kv.latent, s.latent, {}, {}}, push, rows);
    for (int head = 0; head < heads; ++head) {
        append_columns(batch, s.latent, s.head_input, rows, rank, heads * rank, rank, head * rank, 0);
        append_linear(batch, s.head_input, layer.mla_v_b[head], s.head_output, rows, dv, rank);
        append_pack_rows(batch, s.head_output, s.value, rows, dv, heads * dv, head * dv);
    }
    append_linear(batch, s.value, layer.o_proj, s.projected, rows, hidden, heads * dv);
    append_residual(batch, input, s.projected, output, rows * hidden);
}

bool VulkanDispatch::use_gdn_chunks(const VkContext& ctx, int rows, int key_dim, int value_dim) {
    return rows >= 64 && key_dim == 128 && value_dim == 128 && ctx.info().has_tensor_gdn;
}

void VulkanDispatch::append_gdn(Batch& batch, const VulkanGdnWeights& layer, const VulkanGdnState& state,
                                GdnScratch& scratch, const Tensor& input, const Tensor& output, int hidden, int rows,
                                const VulkanGdnCheckpoint* checkpoint) {
    const auto& cfg = layer.cfg;
    const int nk = cfg.num_k_heads, nv = cfg.num_v_heads, dk = cfg.head_k_dim, dv = cfg.head_v_dim;
    const int v_dim = nv * dv, conv_dim = 2 * nk * dk + v_dim;
    append_norm(batch, input, layer.attn_norm_w, scratch.normalized, rows, hidden, cfg.rms_norm_eps);
    append_linear(batch, scratch.normalized, layer.qkv_proj, scratch.qkv, rows, conv_dim, hidden);
    append_linear(batch, scratch.normalized, layer.z_proj, scratch.z, rows, v_dim, hidden);
    append_linear(batch, scratch.normalized, layer.a_proj, scratch.a, rows, nv, hidden);
    append_linear(batch, scratch.normalized, layer.b_proj, scratch.b, rows, nv, hidden);
    vk_ops::PushGdnChunk push{0, rows, nk, nv, dk, dv, cfg.conv_kernel_size,
                              (layer.conv_bias.vk_buffer ? 1 : 0) | (cfg.tiled_value_heads ? 2 : 0) | (checkpoint ? 8 : 0),
                              cfg.rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(dk))};
    const bool tiled = scratch.convolved.vk_buffer != 0;
    const auto& convolved = tiled ? scratch.convolved : scratch.qkv;
    constexpr int conv_rows = vk_ops::PushGdnChunk::conv_tile_rows;
    if (tiled) push.flags |= vk_ops::PushGdnChunk::tiled_conv;
    const std::initializer_list<Tensor> buffers{
        scratch.qkv, scratch.z, scratch.a, scratch.b, layer.conv_w, layer.conv_bias, layer.A_log,
        layer.dt_bias, layer.norm_w, state.conv, state.ssm, scratch.recurrent, convolved,
        checkpoint ? checkpoint->conv : Tensor{}, checkpoint ? checkpoint->ssm : Tensor{}};
    append(batch, "sequence/gdn_chunk_and_step.spv", vector_groups(1, conv_dim), buffers, push,
           tiled ? (rows + conv_rows - 1) / conv_rows : 1);
    batch.ops.back().compute_class = "fp32";
    if (!checkpoint && use_gdn_chunks(batch.ctx, rows, dk, dv)) {
        const std::initializer_list<Tensor> normalize{convolved, scratch.z, layer.norm_w, scratch.recurrent};
        append(batch, "sequence/gdn_normalize.spv", (nk + 3) / 4, normalize, push, rows);
        batch.ops.back().compute_class = "fp32";
        push.mode = 1;
        append(batch, "sequence/gdn_chunk_bf16.spv", 4,
               {convolved, scratch.a, scratch.b, state.ssm, scratch.recurrent, layer.A_log, layer.dt_bias},
               push, 1, nv);
        batch.ops.back().compute_class = "bf16";
        append(batch, "sequence/gdn_normalize.spv", (nv + 3) / 4, normalize, push, rows);
        batch.ops.back().compute_class = "fp32";
    } else {
        push.mode = 1;
        append(batch, "sequence/gdn_chunk_and_step.spv", nv, buffers, push);
        batch.ops.back().compute_class = "fp32";
        if (rows > 1 && dk == 128 && dv == 128 && batch.ctx.info().has_subgroup_arithmetic)
            batch.ops.back().specialization = 128;
    }
    append_linear(batch, scratch.recurrent, layer.o_proj, scratch.projected, rows, hidden, v_dim);
    append_residual(batch, input, scratch.projected, output, rows * hidden);
}

void VulkanDispatch::append_ffn(Batch& batch, const Tensor& norm, const Tensor& gate_up, const Tensor& gate,
                                const Tensor& up, const Tensor& down, Tensor& normalized, FfnScratch& scratch,
                                const Tensor& activation,
                                int hidden, int inter, int rows, float eps, bool geglu) {
    const auto append_down = [&] {
        if (scratch.partial.vk_buffer)
            append_matrix(batch, scratch.activated, down, scratch.down, rows, hidden, inter, false, scratch.partial);
        else
            append_linear(batch, scratch.activated, down, scratch.down, rows, hidden, inter);
    };
    const Tensor& ffn_in = norm.vk_buffer ? normalized : activation;
    if (vk_ops::can_fuse_decode_glu(batch.ctx, gate_up, rows, inter, hidden)) {
        if (norm.vk_buffer) append_norm(batch, activation, norm, normalized, rows, hidden, eps);
        vk_ops::append_decode_glu(batch.ops, batch.ctx, ffn_in, gate_up, scratch.activated, inter, hidden,
                                  geglu, batch.push);
        append_down();
        return;
    }
    const int prefill_width = rows > 0 && batch.prefill_input.vk_buffer
        ? static_cast<int>(batch.prefill_input.shape[0] / rows) : 0;
    if (vk_ops::can_fuse_tensor_glu(batch.ctx, gate_up, rows, inter, hidden, prefill_width)) {
        if (norm.vk_buffer) append_norm(batch, activation, norm, normalized, rows, hidden, eps);
        vk_ops::append_tensor_glu(batch.ops, ffn_in, gate_up, scratch.activated, rows, inter, hidden, geglu,
                                  batch.push, &batch.ctx);
        append_down();
        return;
    }
    if (gate_up.vk_buffer) {
        if (norm.vk_buffer) {
            append_norm_linear(batch, activation, norm, gate_up, normalized, scratch.gate_up,
                               rows, 2 * inter, hidden, eps);
        } else {
            append_linear(batch, activation, gate_up, scratch.gate_up, rows, 2 * inter, hidden);
        }
    } else {
        if (norm.vk_buffer) append_norm(batch, activation, norm, normalized, rows, hidden, eps);
        append_linear(batch, ffn_in, gate, scratch.gate, rows, inter, hidden);
        append_linear(batch, ffn_in, up, scratch.up, rows, inter, hidden);
        if (!geglu) {
            append_pack_rows(batch, scratch.gate, scratch.gate_up, rows, inter, 2 * inter, 0);
            append_pack_rows(batch, scratch.up, scratch.gate_up, rows, inter, 2 * inter, inter);
        }
    }
    if (!geglu && gate_up.vk_buffer && vk_ops::can_pack_swiglu_for_tensor_panel(batch.ctx, down, rows, hidden, inter, prefill_width)) {
        const auto elements = int64_t{rows} * inter;
        const auto packed = batch.prefill_input.slice_dim0(0, elements);
        const auto groups = static_cast<uint32_t>((elements / 2 + 255) / 256);
        const auto gx = std::min(groups, batch.ctx.info().max_compute_groups_x);
        append(batch, "swiglu_fp16.spv", gx, {scratch.gate_up, packed}, vk_ops::PushSwiglu{rows, inter},
               (groups + gx - 1u) / gx);
        batch.ops.back().compute_class = "fp32";
        append_prepared_panel(batch, packed, down, scratch.down, rows, hidden, inter, scratch.partial);
        return;
    }
    if (geglu) {
        if (gate_up.vk_buffer) append_geglu(batch, scratch.gate_up, {}, scratch.activated, rows, inter);
        else append_geglu(batch, scratch.gate, scratch.up, scratch.activated, rows, inter);
    }
    else append(batch, "swiglu.comp", element_groups(rows * inter), {scratch.gate_up, scratch.activated},
                vk_ops::PushSwiglu{rows, inter});
    append_down();
}

void VulkanDispatch::append_finish_ffn(Batch& batch, const Tensor& activation, const Tensor& update,
                                      const Tensor& post_norm, int hidden, int rows, float eps, float scale) {
    if (post_norm.vk_buffer) {
        struct Params { int rows, columns; float epsilon, scale; };
        append(batch, "rmsnorm_residual.comp", rows, {update, post_norm, activation, activation},
               Params{rows, hidden, eps, scale});
        batch.ops.back().compute_class = "fp32";
    } else if (scale == 1.f) {
        append_residual(batch, activation, update, activation, rows * hidden);
    } else {
        append_scale_add(batch, activation, update, activation, rows, hidden, scale, scale);
    }
}

void VulkanDispatch::append_moe(Batch& batch, const VulkanMoeWeights& layer, MoeScratch& scratch,
                                const Tensor& input, const Tensor& output, int hidden, int rows) {
    append_moe_route(batch, layer, scratch, input, hidden, rows);
    append_moe_experts(batch, layer, scratch, input, output, hidden, rows);
}

void VulkanDispatch::append_moe_route(Batch& batch, const VulkanMoeWeights& layer, MoeScratch& scratch,
                                      const Tensor& input, int hidden, int rows) {
    const auto& cfg = layer.cfg;
    const int experts = cfg.num_experts, top_k = cfg.top_k, inter = cfg.intermediate_size;
    const bool geglu = layer.router_scale.vk_buffer != 0;
    append_norm(batch, input, layer.norm_w, scratch.normalized, rows, hidden, cfg.rms_norm_eps);
    if (geglu) append_norm(batch, input, layer.router_scale, scratch.router_input, rows, hidden, cfg.rms_norm_eps);
    append_linear(batch, geglu ? scratch.router_input : scratch.normalized, layer.router_w,
                  scratch.router_logits, rows, experts, hidden);
    vk_ops::PushMoeQuant push{0, rows, hidden, inter, experts, top_k,
        (cfg.sigmoid_router ? 1 : 0) | (layer.router_bias.vk_buffer ? 2 : 0) |
        (cfg.norm_topk_prob ? 4 : 0) | (layer.down_scale.vk_buffer ? 8 : 0),
        cfg.expert_groups, cfg.expert_groups_used, static_cast<int>(layer.gpu_gate_up_w.dtype),
        static_cast<int>(layer.up_dtype), static_cast<int>(layer.gpu_down_w.dtype), experts, 0, 0,
        layer.up_offset, 0, cfg.expert_weights_scale};
    append(batch, "epilogue/moe_quant_ops.spv", rows,
           {scratch.router_logits, scratch.indices, scratch.weights, layer.router_bias, {}, {}, {}, {}, layer.down_scale}, push);
}

namespace {

struct MoeGroupSelection {
    bool grouped = false;
    bool int8_gate = false;
    bool int8_down = false;
    int max_tiles = 0;
    int packed_words = 0;
};

MoeGroupSelection select_moe_group(const VkContext& ctx, const VulkanMoeWeights& layer, int hidden, int rows) {
    MoeGroupSelection sel;
    const auto& cfg = layer.cfg;
    const int crossover = std::max(16, ctx.device_profile().mmq_crossover_m);
    if (rows < crossover || cfg.gpu_resident_experts <= 0 || cfg.gpu_resident_experts > 1024 ||
        hidden <= 0 || cfg.intermediate_size <= 0 || cfg.top_k <= 0)
        return sel;
    const int64_t routes = int64_t{rows} * cfg.top_k;
    if (routes > 65535) return sel;
    const bool int8_ok = ctx.supports_int8_coopmat() && ctx.info().has_subgroup_arithmetic;
    const bool fp16_ok = ctx.supports_coopmat() && ctx.info().has_subgroup_arithmetic;
    const bool sep = layer.up_offset != 0;
    const bool int8_gate = int8_ok && hidden % 32 == 0 && layer.gpu_gate_up_w.dtype == DType::Q4_K &&
        (!sep || layer.up_dtype == DType::Q4_K);
    const bool fp16_gate = fp16_ok &&
        hidden % dtype_block_size(layer.gpu_gate_up_w.dtype) == 0 &&
        (!sep || hidden % dtype_block_size(layer.up_dtype) == 0);
    const bool int8_down = int8_ok && cfg.intermediate_size % 32 == 0 && layer.gpu_down_w.dtype == DType::Q4_K;
    const bool fp16_down = fp16_ok && cfg.intermediate_size % dtype_block_size(layer.gpu_down_w.dtype) == 0;
    if (!(int8_gate || fp16_gate) || !(int8_down || fp16_down)) return sel;

    sel.grouped = true;
    sel.int8_gate = int8_gate;
    sel.int8_down = int8_down;
    sel.max_tiles = static_cast<int>(std::min<int64_t>(routes, cfg.gpu_resident_experts + routes / 16));
    const int64_t g_blocks = int8_gate ? int64_t{rows} * (hidden / 32) : 0;
    const int64_t d_blocks = int8_down ? routes * (cfg.intermediate_size / 32) : 0;
    sel.packed_words = static_cast<int>(std::max(g_blocks, d_blocks) * 10);
    return sel;
}

}  // namespace

bool VulkanDispatch::can_group_moe_prefill(const VkContext& ctx, const VulkanMoeWeights& layer, int hidden, int rows,
                                           int* packed_words, int* max_tiles) {
    const auto sel = select_moe_group(ctx, layer, hidden, rows);
    if (packed_words) *packed_words = sel.packed_words;
    if (max_tiles) *max_tiles = sel.max_tiles;
    return sel.grouped;
}

void VulkanDispatch::append_moe_experts(Batch& batch, const VulkanMoeWeights& layer, MoeScratch& scratch,
                                        const Tensor& input, const Tensor& output, int hidden, int rows) {
    const auto& cfg = layer.cfg;
    const int inter = cfg.intermediate_size, top_k = cfg.top_k;
    const bool geglu = layer.router_scale.vk_buffer != 0;
    const int mapped = layer.slot_map.vk_buffer ? 1 : 0;
    const auto sel = select_moe_group(batch.ctx, layer, hidden, rows);
    const bool use_grouped = sel.grouped && scratch.group_sorted_routes.vk_buffer &&
        scratch.group_tiles.vk_buffer && scratch.group_counters.vk_buffer && scratch.group_down.vk_buffer &&
        (!(sel.int8_gate || sel.int8_down) || scratch.group_packed.vk_buffer != 0);

    auto append_shared_expert = [&] {
        if (!cfg.has_shared_expert) return;
        const int shared = cfg.shared_intermediate_size;
        append_linear(batch, scratch.normalized, layer.shared_gate_up_w, scratch.shared_gate_up, rows, 2 * shared, hidden);
        append(batch, "swiglu.comp", element_groups(rows * shared), {scratch.shared_gate_up, scratch.shared_activated},
               vk_ops::PushSwiglu{rows, shared});
        append_linear(batch, scratch.shared_activated, layer.shared_down_w, scratch.shared_down, rows, hidden, shared);
        if (layer.shared_gate_w.vk_buffer) {
            append_linear(batch, scratch.normalized, layer.shared_gate_w, scratch.shared_gate, rows, 1, hidden);
            const auto stride = static_cast<VkDeviceSize>(hidden) * sizeof(float);
            const int gate_push[] = {hidden, 1};
            for (int row = 0; row < rows; ++row) {
                const auto offset = row * stride;
                auto down = scratch.shared_down.slice_dim0(row, 1);
                const bool aligned = down.vk_offset % batch.ctx.info().min_storage_offset_align == 0;
                if (!aligned) {
                    append_copy(batch, scratch.shared_down, scratch.gated_row, {{offset, 0, stride}});
                    down = scratch.gated_row;
                }
                append_copy(batch, scratch.shared_gate, scratch.gate_scalar,
                            {{row * sizeof(float), 0, sizeof(float)}});
                append(batch, "sigmoid_gate.comp", element_groups(hidden), {down, scratch.gate_scalar}, gate_push);
                if (!aligned) append_copy(batch, down, scratch.shared_down, {{0, offset, stride}});
            }
        }
    };

    if (use_grouped) {
        const vk_ops::PushMoeGroupBin bin_push{rows, top_k, cfg.num_experts, cfg.gpu_resident_experts, mapped, 16};
        append(batch, "epilogue/moe_group_bin.spv", 1,
               {scratch.indices, layer.slot_map, scratch.group_sorted_routes, scratch.group_tiles, scratch.group_counters},
               bin_push);

        const int gate_flags = (layer.up_offset ? 2 : 0) | (geglu ? 4 : 0) |
            (layer.gate_scale.vk_buffer ? 8 : 0) | (layer.up_scale.vk_buffer ? 16 : 0);
        const auto append_pack_q4k = [&](const Tensor& src, int pack_rows, int pack_k) {
            const uint32_t blocks = static_cast<uint32_t>(pack_rows) * static_cast<uint32_t>(pack_k / 32);
            const uint32_t groups = (blocks + 1u) / 2u;
            const uint32_t gx = std::min(groups, 65535u);
            append(batch, "matmul/pack_q4k_int8_activation.spv", gx,
                   {src, scratch.group_packed}, blocks, (groups + gx - 1u) / gx);
            batch.ops.back().compute_class = "fp32";
        };
        if (sel.int8_gate) {
            append_pack_q4k(scratch.normalized, rows, hidden);
            const vk_ops::PushMoeGroupQ4k push{1, rows, hidden, inter, top_k, gate_flags,
                                               layer.up_offset, cfg.gpu_resident_experts};
            append(batch, "epilogue/moe_grouped_q4k_int8.spv", (inter + 31) / 32,
                   {scratch.group_packed, layer.gate_region, scratch.group_sorted_routes, scratch.group_tiles,
                    scratch.group_counters, scratch.intermediate, layer.gate_scale, layer.up_scale},
                   push, sel.max_tiles);
            batch.ops.back().compute_class = "int8";
        } else {
            const vk_ops::PushMoeGroupCoopmat push{1, rows, hidden, inter, top_k, gate_flags,
                static_cast<int>(layer.gpu_gate_up_w.dtype), static_cast<int>(layer.up_dtype),
                static_cast<int>(layer.gpu_down_w.dtype), layer.up_offset, cfg.gpu_resident_experts};
            append(batch, "epilogue/moe_grouped_coopmat.spv", (inter + 31) / 32,
                   {scratch.normalized, layer.gate_region, scratch.group_sorted_routes, scratch.group_tiles,
                    scratch.group_counters, scratch.intermediate, layer.gate_scale, layer.up_scale},
                   push, sel.max_tiles);
            batch.ops.back().compute_class = "fp16";
        }

        append_shared_expert();

        if (sel.int8_down) {
            append_pack_q4k(scratch.intermediate, rows * top_k, inter);
            const vk_ops::PushMoeGroupQ4k push{2, rows, inter, hidden, top_k, 0, 0u, cfg.gpu_resident_experts};
            append(batch, "epilogue/moe_grouped_q4k_int8.spv", (hidden + 63) / 64,
                   {scratch.group_packed, layer.gpu_down_w, scratch.group_sorted_routes, scratch.group_tiles,
                    scratch.group_counters, scratch.group_down, {}, {}},
                   push, sel.max_tiles);
            batch.ops.back().compute_class = "int8";
        } else {
            const vk_ops::PushMoeGroupCoopmat push{2, rows, inter, hidden, top_k, 0,
                static_cast<int>(layer.gpu_gate_up_w.dtype), static_cast<int>(layer.up_dtype),
                static_cast<int>(layer.gpu_down_w.dtype), 0u, cfg.gpu_resident_experts};
            append(batch, "epilogue/moe_grouped_coopmat.spv", (hidden + 63) / 64,
                   {scratch.intermediate, layer.gpu_down_w, scratch.group_sorted_routes, scratch.group_tiles,
                    scratch.group_counters, scratch.group_down, {}, {}},
                   push, sel.max_tiles);
            batch.ops.back().compute_class = "fp16";
        }

        const int combine_flags = mapped | (geglu ? 0 : 2) | (cfg.has_shared_expert ? 4 : 0);
        const vk_ops::PushMoeGroupCombine combine_push{rows, hidden, cfg.num_experts, top_k,
                                                       cfg.gpu_resident_experts, combine_flags};
        append(batch, "epilogue/moe_group_combine.spv", (hidden + 255) / 256,
               {input, scratch.indices, scratch.weights, layer.slot_map, scratch.group_down, output, scratch.shared_down},
               combine_push, rows);
        return;
    }

    vk_ops::PushMoeQuant push{1, rows, hidden, inter, cfg.num_experts, top_k,
        mapped | (layer.up_offset ? 2 : 0) | (geglu ? 4 : 0) |
        (layer.gate_scale.vk_buffer ? 8 : 0) | (layer.up_scale.vk_buffer ? 16 : 0),
        0, 0, static_cast<int>(layer.gpu_gate_up_w.dtype), static_cast<int>(layer.up_dtype),
        static_cast<int>(layer.gpu_down_w.dtype), cfg.gpu_resident_experts, 0, 0, layer.up_offset, 0, 1.f};
    if (push.resident)
        append(batch, "epilogue/moe_quant_ops.spv", inter,
               {scratch.normalized, scratch.indices, {}, layer.gate_scale, layer.slot_map, layer.gate_region,
                scratch.intermediate, {}, layer.up_scale}, push, top_k, rows);
    append_shared_expert();
    push.mode = 2;
    push.flags = mapped | (geglu ? 0 : 2) | (cfg.has_shared_expert ? 4 : 0);
    append(batch, "epilogue/moe_quant_ops.spv", hidden,
           {{}, scratch.indices, scratch.weights, input, layer.slot_map, layer.gpu_down_w, scratch.intermediate, output,
            scratch.shared_down}, push, rows);
}

int VulkanDispatch::head_chunk_width(const VkContext& ctx, const Tensor& head, int vocab) {
    const auto stride = row_nbytes(head.dtype, head.shape[1]);
    const auto& device = ctx.info();
    const auto range = device.max_storage_buffer_range & ~uint32_t{3};
    const auto limit = std::min<uint64_t>(device.max_compute_groups_x, range / stride);
    if (static_cast<uint64_t>(vocab) <= limit) return vocab;
    const auto align = device.min_storage_offset_align;
    const auto quantum = align / std::gcd(align, static_cast<uint64_t>(stride));
    if (quantum > limit) throw std::invalid_argument("Vulkan vocabulary head cannot be split into aligned ranges");
    return static_cast<int>((limit / quantum) * quantum);
}

void VulkanDispatch::append_head(Batch& batch, const Tensor& norm, const Tensor& head, Tensor& normalized,
                                 Tensor& logits, const Tensor& input, int hidden, int vocab, float eps, float softcap,
                                 int rows, Tensor chunk) {
    if (!chunk.vk_buffer) {
        if (norm.vk_buffer) append_norm_linear(batch, input, norm, head, normalized, logits, rows, vocab, hidden, eps);
        else append_linear(batch, input, head, logits, rows, vocab, hidden);
    } else {
        if (norm.vk_buffer) append_norm(batch, input, norm, normalized, rows, hidden, eps);
        const auto& head_input = norm.vk_buffer ? normalized : input;
        const auto& x = head.hadamard_block ? batch.rotated : head_input;
        append_hadamard(batch, head, head_input, x, rows, hidden, false);
        const int capacity = static_cast<int>(chunk.shape[1]);
        for (int first = 0; first < vocab; first += capacity) {
            const int width = std::min(capacity, vocab - first);
            const auto weights = head.slice_dim0(first, width);
            append_matrix(batch, x, weights, chunk, rows, width, hidden, first != 0);
            append_columns(batch, chunk, logits, rows, width, width, vocab, 0, first);
        }
    }
    if (softcap > 0.f) {
        vk_ops::PushGemma push{2, rows, vocab};
        push.cap = softcap;
        append_gemma(batch, logits, {}, logits, push, vector_groups(rows, vocab));
    }
}

}  // namespace fusionrt
