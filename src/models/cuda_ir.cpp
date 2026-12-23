#include "cuda_ir.h"
#include "fusionrt/cost_model.h"
#include "fusionrt/cuda_ext_kernels.h"
#include "../cuda/epilogue/elementwise_ops.h"
#include "../cuda/epilogue/loop_ops.h"
#include "../cuda/sequence/block_diffusion.h"
#include "../cuda/sequence/flash_attention.h"
#include "../cuda/sequence/gdn_output.h"
#include "cuda_trace.h"
#include "cuda_profile.h"
#include "../core/moe_route_trace.h"
#include "fusionrt/weight_codec.h"

#ifdef FUSIONRT_ENABLE_CUDA

#include <algorithm>
#include <cstdlib>

namespace fusionrt {

namespace {
constexpr int kPrefillCarrySlots = 8;

int mla_head_groups(const DenseGQAConfig& cfg) {
    // The shared latent tile serves four query heads per CTA.
    return cfg.mla.latent_width() <= 1024 ? (cfg.num_attention_heads + 3) / 4 : cfg.num_attention_heads;
}
}  // namespace

int mla_attention_splits(const CostHardware& hw, const DenseGQAConfig& cfg, int rows, int visible) {
    const int blocks = rows * mla_head_groups(cfg);
    if (blocks >= hw.sm_count && hw.sm_count > 0) return 1;
    const int limit = std::min(32u, std::bit_floor(static_cast<unsigned>(visible / kKvPageTokens)));
    return select_decode_splits(hw, visible, blocks, limit);
}

namespace {

bool wide_gated_mmq_enabled() {
    const char* setting = std::getenv("FUSIONRT_WIDE_GATED_MMQ");
    return setting && setting[0] == '1' && setting[1] == '\0';
}

bool fuse_gqa_projection_bias(const IRNode& node, const CudaDenseGQALayer& layer,
                              const std::vector<int>& last_use, int ni, bool use_fused) {
    if (!use_fused) return false;
    const bool kv = layer.kv_source_layer < 0;
    const bool value = kv && node.inputs.size() == 3;
    const bool bias = (!node.attention.gated && layer.q_bias.data) ||
                      (kv && layer.k_bias.data) || (value && layer.v_bias.data);
    if (!bias) return false;
    if (!node.attention.gated && last_use[node.inputs[0]] != ni) return false;
    if (kv && last_use[node.inputs[1]] != ni) return false;
    return !value || last_use[node.inputs[2]] == ni;
}

bool mmq_weight_ready(const Tensor* weight, int rows, int cols) {
    if (!weight) return false;
    const auto alignment = cost_detail::mmq_weight_alignment(weight->dtype);
    return weight->data && rows > 0 && cols > 0 && alignment &&
           weight->ndim == 2 && weight->shape[0] == rows && weight->shape[1] == cols &&
           weight->is_contiguous() && cols % dtype_block_size(weight->dtype) == 0 &&
           reinterpret_cast<uintptr_t>(weight->ptr()) % alignment == 0;
}

const IRNode* gated_mmq_consumer(const MiniGraph& g, const std::vector<int>& last_use, int ni, int end,
                                 const CudaIRSegment* segment) {
    const auto& node = g.nodes[ni];
    if ((node.op != OpKind::LINEAR && node.op != OpKind::FUSED_RMSNORM_LINEAR &&
         node.op != OpKind::FUSED_ADD_RMSNORM_LINEAR) ||
        node.secondary_weight || node.output_scale != 1.0f || node.out == g.nextn_hidden ||
        (segment && node.out == segment->boundary_value)) return nullptr;

    int next = ni + 1;
    while (next < end && !g.nodes[next].alive) ++next;
    // In a topologically ordered graph, the first live node after the producer
    // must be its only reader when it also owns the last use.
    if (next == end || last_use[node.out] != next) return nullptr;
    const auto& down = g.nodes[next];
    if (down.weight_stage != node.weight_stage ||
        (down.op != OpKind::SWIGLU_Q8_LINEAR && down.op != OpKind::GEGLU_Q8_LINEAR) ||
        down.inputs.size() != 1 || down.inputs[0] != node.out || down.output_logits ||
        down.secondary_weight || down.output_scale != 1.0f) return nullptr;

    const int inter = down.input_cols, k = node.input_cols;
    // The gated kernel and prefill_mmq use the same weight formats.
    if (inter <= 0 || inter % 32 != 0 || node.output_cols != 2LL * inter || k <= 0 || k % 256 != 0 ||
        !mmq_weight_ready(node.weight, node.output_cols, k) ||
        !mmq_weight_ready(down.weight, down.output_cols, inter)) return nullptr;
    return &down;
}

}  // namespace
void prepare_cuda_ir_capture(const MiniGraph& graph, CudaContext& ctx, int rows, bool use_fused, bool verify) {
    if (rows <= 1 || rows < ctx.mmq_crossover_m()) return;
    const bool wide_gated = use_fused && !verify && !graph.block_preview && rows >= 256 && wide_gated_mmq_enabled();
    for (const auto& node : graph.nodes) {
        if (!node.alive || (node.output_logits && !verify)) continue;
        if (node.weight && prefill_mmq(node.weight->dtype))
            cuda_ops::prepare_mmq_capture(node.weight->dtype, use_fused && rows >= 64, wide_gated);
        if (node.secondary_weight && prefill_mmq(node.secondary_weight->dtype))
            cuda_ops::prepare_mmq_capture(node.secondary_weight->dtype, false, false);
    }
}

template<bool Observe>
void execute_ir_graph_cuda(
    const MiniGraph& g, CudaIRWorkspace& ws, CudaContext& ctx,
    const Tensor& x_input, const Tensor& token_ids, Tensor& logits_buf,
    int M, int pos_host, int start_pos,
    const int* pos_dev, const int* kv_len_dev,
    const std::vector<CudaDenseGQALayer>& dense_layers,
    const std::vector<CudaGatedDeltaNetLayer>& gdn_layers,
    const std::vector<CudaKvView>& kv_states, const std::vector<CudaGdnState>& gdn_states,
    const std::vector<CudaSparseMoELayer>& moe_layers,
    bool use_fused, OpTrace* op_trace, CudaOpTimer* timer,
    LayerTrace* layer_trace, bool compute_logits, bool all_logits,
    const CudaIRSegment* segment, float* nextn_out, GdnReplay* replay, const int* image_bounds,
    CudaIRVision vision, const CudaIRDecodeBatch* decode_batch, bool verify_decode_math) {
    if (decode_batch && (M < 2 || !all_logits || pos_dev || kv_len_dev || segment || replay ||
        !gdn_layers.empty() || decode_batch->layers.size() != dense_layers.size() || g.block_preview))
        throw std::invalid_argument("Invalid independent CUDA decode IR invocation");
    // Separate arithmetic from position semantics: same-sequence verification
    // can use decode packing while still attending to its preceding batch rows.
    const bool decode_math = decode_batch || verify_decode_math;
    const bool verify = all_logits && !g.block_preview && !decode_batch;
    if (verify_decode_math && (!verify || !pos_dev || !kv_len_dev || !gdn_layers.empty() || !moe_layers.empty()))
        throw std::invalid_argument("Scalar-equivalent verification requires a positioned dense decode span");
    const bool wide_gated = use_fused && !all_logits && !g.block_preview && M > 1 && wide_gated_mmq_enabled();
    const auto valid_id = [&](int id) { return id >= 0 && static_cast<size_t>(id) < g.values.size(); };
    if (M <= 0 || !x_input.data || x_input.backend != Backend::CUDA ||
        x_input.dtype != DType::F32 || !x_input.is_contiguous() ||
        x_input.numel() < int64_t{M} * g.hidden_size ||
        ws.plan_graph != &g || ws.bufs.size() != g.values.size() || ws.last_use.size() != g.values.size())
        throw std::invalid_argument("Invalid CUDA IR input or workspace");
    if (segment && (segment->first < 0 || segment->end < segment->first ||
                    static_cast<size_t>(segment->end) > g.nodes.size() || !valid_id(segment->input_value) ||
                    g.values[segment->input_value].cols != g.hidden_size ||
                    (segment->first == 0 ? segment->input_value != g.input_value :
                     !ws.can_split(segment->first, segment->input_value))))
        throw std::invalid_argument("Invalid CUDA IR segment");
    ws.ensure_loop_route_pins(moe_layers, M);
    auto& scratch = ctx.scratch_arena();
    auto restore = scratch.scoped_rewind();
    int H = g.hidden_size;
    const int first_node = segment ? segment->first : 0;
    const auto* tail = !Observe && !segment && !all_logits && !nextn_out && !replay && !pos_dev && !kv_len_dev &&
        !image_bounds && !vision.positions && !vision.rope_offset && vision.spans.empty() && ws.prefill_tail
        ? &*ws.prefill_tail : nullptr;
    const int num_nodes = segment ? segment->end
        : (tail && !compute_logits ? tail->first_node : static_cast<int>(g.nodes.size()));
    ws.prefill_rows_pruned |= tail && !compute_logits;
    const auto& last_use = ws.last_use;

    size_t boundary_bytes = 0;
    if (segment && segment->boundary) {
        const int id = segment->boundary_value;
        if (id < 0 || static_cast<size_t>(id) >= g.values.size() ||
            (segment->end < static_cast<int>(g.nodes.size()) && !ws.can_split(segment->end, id)))
            throw std::invalid_argument("Invalid CUDA IR prefix boundary value");
        boundary_bytes = static_cast<size_t>(M) * g.values[id].cols * sizeof(float);
        const auto& dest = *segment->boundary;
        if (!dest.data || dest.dtype != DType::F32 || dest.backend != Backend::CUDA ||
            !dest.is_contiguous() || dest.nbytes() < boundary_bytes)
            throw std::invalid_argument("Invalid CUDA IR prefix boundary buffer");
    }

    std::optional<CudaTraceObserver> observer;
    if constexpr (Observe) observer.emplace(ctx, g, timer, op_trace);
    int max_shared_dsa_topk = 0;
    for (const auto& dl : dense_layers) {
        if (dl.dsa.shared && dl.dsa.topk > max_shared_dsa_topk) max_shared_dsa_topk = dl.dsa.topk;
    }
    Tensor dsa_shared_topk;
    if (max_shared_dsa_topk > 0) {
        dsa_shared_topk = cuda_scratch(ctx, {M, max_shared_dsa_topk}, DType::I32);
    }
    Tensor ple;
    if (const auto* embedding = g.gemma_inputs.token_embeddings) {
        const int width = static_cast<int>(g.gemma_inputs.norm->shape[0]);
        const int cols = static_cast<int>(embedding->shape[1]);
        const auto count = int64_t{M} * cols;
        if (count > INT_MAX - 255 || !token_ids.data || token_ids.dtype != DType::I32 ||
            token_ids.backend != Backend::CUDA || !token_ids.is_contiguous() || token_ids.numel() < M)
            throw std::invalid_argument("Invalid CUDA PLE input or launch size");
        const int elements = static_cast<int>(count);
        CudaNodeObservation* prep = nullptr;
        if constexpr (Observe) prep = observer->begin(g.nodes.size());
        ple = cuda_scratch(ctx, {M, cols});
        auto ple_scratch = scratch.scoped_rewind();
        auto projected = cuda_scratch(ctx, {M, cols});
        if (!use_fused || verify || decode_math || !try_dense_ple_prefill(ctx, x_input.ptr<float>(), *g.gemma_inputs.projection,
                projected.ptr<float>(), M, cols, H, prep ? &prep->linear : nullptr))
            dispatch_linear(ctx, x_input.ptr<float>(), *g.gemma_inputs.projection, projected.ptr<float>(),
                M, cols, H, use_fused, verify, prep ? &prep->linear : nullptr, decode_math);
        cuda_ops::embed_lookup_f32(embedding->ptr(), embedding->dtype, token_ids.ptr<int32_t>(),
                                  ple.ptr<float>(), M, cols, static_cast<int>(embedding->shape[0]), ctx.stream());
        // Absorb the 1/sqrt(H) projection scale into the RMSNorm epsilon.
        cuda_ops::rmsnorm_mix_f32(projected.ptr<float>(), g.gemma_inputs.norm->ptr<float>(), ple.ptr<float>(),
            elements / width, width, g.gemma_input_eps * H, std::sqrt(static_cast<float>(width)),
            0.7071067811865475f, ctx.stream());
        if constexpr (Observe) observer->end_ple();
    }

    std::array<Tensor, kPrefillCarrySlots> carry_bufs;
    std::array<int, kPrefillCarrySlots> carry_busy_until;
    carry_busy_until.fill(-1);
    for (int s = 0; s < kPrefillCarrySlots; ++s) {
        carry_bufs[s] = cuda_scratch(ctx, {M, H});
    }
    auto layer_reset_mark = ctx.scratch_arena().mark();
    int non_carry_busy_until = -1;
    int prefused_add = -1;

    auto& bufs = ws.bufs;
    std::fill(bufs.begin(), bufs.end(), Tensor{});
    bufs[segment ? segment->input_value : g.input_value] =
        Tensor::make_contiguous({M, H}, DType::F32, Backend::CUDA, x_input.ptr());
    auto& pa = prof_acc();
    CudaWeightStaging::Pass staging(ws.weights ? &ws.weights->weight_staging() : nullptr, ctx.stream());
    const auto next_stage = [&](int from, int current) {
        for (int i = from; i < num_nodes; ++i) {
            const auto& next = g.nodes[i];
            if (next.alive && next.weight_stage >= 0 && next.weight_stage != current) return next.weight_stage;
        }
        return -1;
    };
    if (staging.overlaps()) staging.prefetch(next_stage(first_node, -1));
    int staged_layer = -1;
    bool compacted = false;
    for (int ni = first_node; ni < num_nodes; ++ni) {
        if (tail && ws.compact_prefill_last && M > 1 && ni == tail->first_node) {
            const auto& input = bufs[tail->hidden];
            if (input.data && input.dtype == DType::F32 && input.is_contiguous() &&
                input.ndim == 2 && input.shape[0] == M && input.shape[1] == H) {
                const int row = M - 1;
                const auto hidden = carry_bufs[0].slice_dim0(0, 1);
                // The only live activation is the residual; even if it owns
                // slot 0, the source row and destination row are disjoint.
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(hidden.ptr(), input.slice_dim0(row, 1).ptr(),
                    hidden.nbytes(), cudaMemcpyDeviceToDevice, ctx.stream()));
                scratch.reset(layer_reset_mark);
                carry_busy_until.fill(-1);
                carry_busy_until[0] = last_use[tail->hidden];
                non_carry_busy_until = -1;
                std::fill(bufs.begin(), bufs.end(), Tensor{});
                bufs[tail->hidden] = hidden;
                if (ple.data) ple = ple.slice_dim0(row, 1);
                pos_host += row;
                start_pos += row;
                M = 1;
                compacted = true;
                ws.prefill_rows_pruned = true;
            }
        }
        const IRNode& node = g.nodes[ni];
        if (!node.alive) continue;
        const bool stage_changed = node.weight_stage != staged_layer;
        if (stage_changed) {
            staging.enter(node.weight_stage);
            staged_layer = node.weight_stage;
        }
        if (ni > non_carry_busy_until) {
            ctx.scratch_arena().reset(layer_reset_mark);
            non_carry_busy_until = -1;
        }
        const bool is_lm_head = node.output_logits;
        if (is_lm_head && !compute_logits && node.residual_out < 0) continue;
        const bool tail_logits = is_lm_head && compute_logits && !all_logits;
        const int rows = tail_logits ? 1 : M;

        auto get_out_buf = [&](int vid, int cols, int r_cnt) -> Tensor& {
            if (vid == g.output_value && is_lm_head) {
                if (!logits_buf.data || logits_buf.backend != Backend::CUDA || logits_buf.dtype != DType::F32 ||
                    !logits_buf.is_contiguous() || logits_buf.numel() < int64_t{r_cnt} * cols)
                    throw std::invalid_argument("Invalid CUDA IR logits buffer");
                bufs[vid] = logits_buf;
                return bufs[vid];
            }
            if (bufs[vid].data != nullptr) return bufs[vid];
            if (cols == H && r_cnt == M && !is_lm_head) {
                for (int s = 0; s < kPrefillCarrySlots; ++s) {
                    if (carry_busy_until[s] < ni) {
                        carry_busy_until[s] = std::max(ni, last_use[vid]);
                        bufs[vid] = compacted ? carry_bufs[s].slice_dim0(0, 1) : carry_bufs[s];
                        return bufs[vid];
                    }
                }
            }
            bufs[vid] = cuda_scratch(ctx, {r_cnt, cols});
            non_carry_busy_until = std::max(non_carry_busy_until, last_use[vid]);
            return bufs[vid];
        };

        auto row_ptr = [&](int vid, bool tail_only) -> const float* {
            const Tensor& t = bufs[vid];
            if (!tail_only || M <= 1) return t.ptr<float>();
            const auto bytes = static_cast<size_t>(M - 1) * row_nbytes(t.dtype, g.values[vid].cols);
            return reinterpret_cast<const float*>(t.ptr<const uint8_t>() + bytes);
        };

        CudaNodeObservation* observed = nullptr;
        if constexpr (Observe) {
            if (ni != prefused_add) observed = observer->begin(ni);
        }
        auto* linear = observed ? &observed->linear : nullptr;
        const cuda_jit::DecodeKernel* primary_jit = nullptr;
        const cuda_jit::DecodeKernel* secondary_jit = nullptr;
#ifdef FUSIONRT_HAS_NVRTC
        if (ws.decode_jit && M == 1 && !verify && !decode_math && use_fused) {
            primary_jit = &(*ws.decode_jit)[ni][0];
            secondary_jit = &(*ws.decode_jit)[ni][1];
        }
#endif
        auto run_gated_mmq = [&] {
            if (!use_fused || decode_math || is_lm_head || rows <= 1 || rows < ctx.mmq_crossover_m()) return false;
            const auto* down = gated_mmq_consumer(g, last_use, ni, num_nodes, segment);
            if (!down || (down->input_cols > 512 && !wide_gated)) return false;
            const auto& input = bufs[node.inputs[0]];
            const bool packed = node.op == OpKind::LINEAR && input.dtype == DType::Q8_1;
            if (!input.data || (packed ? reinterpret_cast<uintptr_t>(input.ptr()) % alignof(BlockQ8_1) != 0
                                       : input.dtype != DType::F32)) return false;

            const bool add = node.op == OpKind::FUSED_ADD_RMSNORM_LINEAR;
            float* residual = add && node.residual_out >= 0
                ? get_out_buf(node.residual_out, node.input_cols, rows).template ptr<float>() : nullptr;
            const int inter = down->input_cols;
            bufs[node.out] = scratch.alloc_tensor({rows, inter}, DType::Q8_1);
            non_carry_busy_until = std::max(non_carry_busy_until, last_use[node.out]);
            const auto mark = scratch.mark();
            const void* q8 = input.ptr();
            if (!packed) {
                void* quantized = scratch.alloc(static_cast<size_t>(rows) * row_nbytes(DType::Q8_1, node.input_cols));
                const float* b = add ? bufs[node.inputs[1]].ptr<float>() : nullptr;
                const float* norm = node.op == OpKind::LINEAR ? nullptr : node.norm_weight->ptr<float>();
                cuda_ops::quantize_x_q8_1(input.ptr<float>(), b, norm, residual, quantized,
                                          rows, node.input_cols, node.norm_eps, ctx.stream());
                q8 = quantized;
            }
            const bool geglu = down->op == OpKind::GEGLU_Q8_LINEAR;
            if constexpr (Observe) CudaLinearObservation::record(linear, CudaLinearExecution::Int8Tensor);
            cuda_ops::mmq_gated_q8_1(q8, node.weight->ptr(), node.weight->dtype, bufs[node.out].ptr(),
                                    rows, inter, node.input_cols, geglu, ctx.stream());
            scratch.reset(mark);
            return true;
        };

        switch (node.op) {
            case OpKind::RMSNORM:
            case OpKind::FUSED_ADD_RMSNORM: {
                const bool add = node.op == OpKind::FUSED_ADD_RMSNORM;
                const float* a = bufs[node.inputs[0]].ptr<float>();
                const float* b = add ? bufs[node.inputs[1]].ptr<float>() : nullptr;
                float* res = add ? get_out_buf(node.residual_out, node.input_cols, rows).template ptr<float>() : nullptr;
                const float* weight = node.norm_weight->ptr<float>();
                if (!add && use_fused && !layer_trace && !is_lm_head &&
                    !node.share_quantized_activation && node.out != g.nextn_hidden &&
                    ni + 1 < num_nodes && last_use[node.out] == ni + 1) {
                    const auto& next = g.nodes[ni + 1];
                    if (next.alive && next.weight_stage == node.weight_stage &&
                        next.op == OpKind::ADD_RESIDUAL && next.inputs[1] == node.out &&
                        next.inputs[0] != node.out && next.output_cols == node.input_cols) {
                        const auto& residual = bufs[next.inputs[0]];
                        if (residual.data && residual.dtype == DType::F32) {
                            auto* out = get_out_buf(next.out, next.output_cols, rows).template ptr<float>();
                            cuda_ops::rmsnorm_add_residual_f32(a, weight, residual.ptr<float>(), out,
                                rows, next.output_cols, node.norm_eps, next.output_scale, ctx.stream());
                            prefused_add = ni + 1;
                            break;
                        }
                    }
                }
                const bool allow_shared_q8 = node.share_quantized_activation &&
                    (ctx.info().sm_major >= 8 || rows >= ctx.mmq_crossover_m()) &&
                    (rows == 1 || decode_math || rows <= 8 || rows >= ctx.mmq_crossover_m());
                if (allow_shared_q8) {
                    bufs[node.out] = ctx.scratch_arena().alloc_tensor({rows, node.input_cols}, DType::Q8_1);
                    non_carry_busy_until = std::max(non_carry_busy_until, last_use[node.out]);
                    const auto quantize = (verify || decode_math) ? cuda_ops::quantize_decode_rows_q8_1 : cuda_ops::quantize_x_q8_1;
                    quantize(a, b, weight, res, bufs[node.out].ptr(), rows, node.input_cols, node.norm_eps, ctx.stream());
                } else {
                    float* out = get_out_buf(node.out, node.output_cols, rows).template ptr<float>();
                    if (add) cuda_ops::add_rmsnorm_f32(a, b, weight, res, out, rows, node.input_cols,
                                                       node.norm_eps, ctx.stream());
                    else cuda_ops::rmsnorm_f32(a, weight, out, rows, node.input_cols, node.norm_eps, ctx.stream());
                }
                break;
            }
            case OpKind::SHARED_Q8_PROJECTIONS:
            case OpKind::LINEAR: {
                if (node.op == OpKind::LINEAR && run_gated_mmq()) break;
                Tensor& out_t = get_out_buf(node.out, node.output_cols, rows);
                const float* in_p = row_ptr(node.inputs[0], tail_logits);
                auto fn = [&]() {
                    const bool packed = bufs[node.inputs[0]].dtype == DType::Q8_1;
                    auto project = [&](const Tensor& w, float* out, int cols, const cuda_jit::DecodeKernel* jit) {
                        if (!packed) {
                            if (use_fused && !verify && !decode_math && node.ple_projection &&
                                try_dense_ple_prefill(ctx, in_p, w, out, rows, cols, node.input_cols, linear)) return;
                            // Keep the SIMT/F32-activation fallback for BF16 PLE,
                            // including the rows used by greedy verification.
                            if (node.ple_projection && w.dtype == DType::BF16) {
                                if constexpr (Observe) CudaLinearObservation::record(linear, CudaLinearExecution::Fp32Simt);
                                for (int r = 0; r < rows; ++r)
                                    cuda_ops::linear_w_bf16_f32(in_p + static_cast<size_t>(r) * node.input_cols,
                                        w.ptr<uint16_t>(), out + static_cast<size_t>(r) * cols,
                                        1, cols, node.input_cols, ctx.stream());
                            } else if (pos_dev && rows > 1 && w.dtype == DType::F32) {
                                for (int r = 0; r < rows; ++r)
                                    dispatch_linear(ctx, in_p + static_cast<size_t>(r) * node.input_cols, w,
                                        out + static_cast<size_t>(r) * cols, 1, cols, node.input_cols, use_fused, true, linear);
                            } else {
                                dispatch_linear(ctx, in_p, w, out, rows, cols, node.input_cols, use_fused, verify, linear,
                                                decode_math, jit);
                            }
                        } else if ((rows == 1 || decode_math || (rows <= 8 && rows < ctx.mmq_crossover_m())) &&
                                   (decode_gemv(w.dtype) || ctx.info().sm_major >= 8 || has_weight_codec_int8(w.dtype))) {
#ifdef FUSIONRT_HAS_NVRTC
                            if (jit && jit->spec.op == cuda_jit::DecodeOp::gemv &&
                                try_decode_jit(ctx, jit, {in_p, w.ptr(), out}, linear)) return;
#endif
                            dispatch_q8_1_decode_rows(ctx, in_p, w, out, rows, cols, node.input_cols, linear);
                        } else if (prefill_mmq(w.dtype)) {
                            if constexpr (Observe) CudaLinearObservation::record(linear, CudaLinearExecution::Int8Tensor);
                            cuda_ops::mmq_tuned_q8_1(in_p, w.ptr(), w.dtype, out, rows, cols, node.input_cols,
                                                    ctx.stream(), ctx.cost_hardware(), verify ? nullptr : &scratch);
                        } else {
                            if constexpr (Observe) CudaLinearObservation::record(linear, CudaLinearExecution::Int8Tensor);
                            cuda_ops::codec_mmq_q8_1(in_p, w.ptr(), w.dtype, out, rows, cols, node.input_cols,
                                                    ctx.stream(), ctx.cost_hardware());
                        }
                    };
                    const Tensor& w = *node.weight;
                    if (node.secondary_weight) {
                        const Tensor& other = *node.secondary_weight;
                        const int cols = static_cast<int>(other.shape[0]);
                        auto* extra = get_out_buf(node.secondary_out, cols, rows).template ptr<float>();
#ifdef FUSIONRT_HAS_NVRTC
                        if (packed && primary_jit && primary_jit->spec.op == cuda_jit::DecodeOp::pair &&
                            try_decode_jit(ctx, primary_jit, {in_p, w.ptr(), out_t.ptr<float>(),
                                nullptr, nullptr, nullptr, 0, other.ptr(), extra}, linear)) return;
#endif
                        if (packed && cuda_ops::project_q4_a_and_q8_a(in_p, w.ptr(), other.ptr(), out_t.ptr<float>(),
                                extra, rows, node.output_cols, cols, node.input_cols, ctx.stream(),
                                ctx.preferred_gemv_geometry())) {
                            if constexpr (Observe) CudaLinearObservation::record(linear, rows == 1 ? CudaLinearExecution::Dp4a : CudaLinearExecution::Int8Tensor);
                            return;
                        }
                        project(other, extra, cols, secondary_jit);
                    }
                    project(w, out_t.ptr<float>(), node.output_cols, primary_jit);
                    if (node.bias && node.bias->data) {
                        cuda_ops::add_bias_f32(out_t.ptr<float>(), node.bias->ptr<float>(), rows,
                                               node.output_cols, node.output_cols, ctx.stream());
                    }
                };
                if (pa.enabled && is_lm_head && M > 1) pa.lm_ms += time_cuda_fn(ctx.stream(), fn);
                else fn();
                break;
            }
            case OpKind::FUSED_RMSNORM_LINEAR: {
                if (run_gated_mmq()) break;
                Tensor& out_t = get_out_buf(node.out, node.output_cols, rows);
                const float* in_p = row_ptr(node.inputs[0], tail_logits);
                auto fn = [&]() {
                    dispatch_rmsnorm_linear(ctx, in_p, *node.norm_weight, *node.weight, out_t.ptr<float>(),
                                            rows, node.output_cols, node.input_cols, node.norm_eps,
                                            use_fused, verify, linear, decode_math, primary_jit);
                };
                if (pa.enabled && is_lm_head && M > 1) pa.lm_ms += time_cuda_fn(ctx.stream(), fn);
                else fn();
                break;
            }
            case OpKind::FUSED_RMSNORM_RESIDUAL: {
                Tensor& out = get_out_buf(node.out, node.output_cols, rows);
                cuda_ops::rmsnorm_residual_f32(bufs[node.inputs[1]].ptr<float>(), node.norm_weight->ptr<float>(),
                    bufs[node.inputs[0]].ptr<float>(), out.ptr<float>(), rows, node.output_cols,
                    node.norm_eps, node.output_scale, ctx.stream());
                break;
            }
            case OpKind::ADD_RESIDUAL: {
                if (ni == prefused_add) break;
                Tensor& out_t = get_out_buf(node.out, node.output_cols, rows);
                const int count = rows * node.output_cols;
                cuda_ops::add_residual_f32(bufs[node.inputs[0]].ptr<float>(), bufs[node.inputs[1]].ptr<float>(),
                                           out_t.ptr<float>(), count, ctx.stream());
                if (node.output_scale != 1.0f) cuda_ops::scale_f32(out_t.ptr<float>(), count, node.output_scale, ctx.stream());
                break;
            }
            case OpKind::FUSED_ADD_RMSNORM_LINEAR: {
                if (run_gated_mmq()) break;
                if (is_lm_head && !compute_logits) {
                    Tensor& residual = get_out_buf(node.residual_out, node.input_cols, M);
                    cuda_ops::add_residual_f32(bufs[node.inputs[0]].ptr<float>(), bufs[node.inputs[1]].ptr<float>(),
                                              residual.ptr<float>(), M * node.input_cols, ctx.stream());
                    break;
                }
                Tensor& out_t = get_out_buf(node.out, node.output_cols, rows);
                float* res_upd_p = nullptr;
                if (node.residual_out >= 0 && !is_lm_head) {
                    Tensor& r_t = get_out_buf(node.residual_out, node.input_cols, rows);
                    res_upd_p = r_t.ptr<float>();
                }
                const float* a_p = row_ptr(node.inputs[0], tail_logits);
                const float* b_p = row_ptr(node.inputs[1], tail_logits);
                auto fn = [&]() {
                    dispatch_add_rmsnorm_linear(ctx, a_p, b_p, *node.norm_weight, *node.weight, res_upd_p,
                                                out_t.ptr<float>(), rows, node.output_cols, node.input_cols, node.norm_eps,
                                                use_fused, verify, linear, decode_math, primary_jit);
                };
                if (pa.enabled && is_lm_head && M > 1) pa.lm_ms += time_cuda_fn(ctx.stream(), fn);
                else fn();
                break;
            }
            case OpKind::MLA_ATTN_BLOCK: {
                if (decode_batch)
                    throw std::invalid_argument("Batched multi-slot decode is unsupported for MLA layers");
                const auto index = static_cast<size_t>(node.layer_index);
                const auto kv_idx = node.state_slot >= 0 ? static_cast<size_t>(node.state_slot) : index;
                if (index >= dense_layers.size() || kv_idx >= kv_states.size())
                    throw std::invalid_argument("Invalid CUDA MLA layer index");
                const auto& layer = dense_layers[index];
                const auto& d = layer.cfg;
                const int heads = d.num_attention_heads;
                const auto& mla = d.mla;
                const auto& state = kv_states[kv_idx];
                if (heads != node.attention.query_heads || d.head_dim != node.attention.head_dim ||
                    mla.latent_rank <= 0 || g.values[node.inputs[1]].cols != mla.latent_width() ||
                    int64_t{heads} * mla.value_dim != node.output_cols || !state.pages || !state.latent ||
                    state.elements != int64_t{kKvPageTokens} * mla.latent_width())
                    throw std::invalid_argument("Invalid CUDA MLA activation or cache geometry");
                auto& output = get_out_buf(node.out, node.output_cols, rows);
                const auto mark = scratch.mark();
                auto query = cuda_scratch(ctx, {rows, heads, mla.latent_width()});
                auto latent = cuda_scratch(ctx, {rows, heads, mla.latent_rank});
                if (layer.dsa.active() || layer.dsa.shared) {
                    const int topk = layer.dsa.topk;
                    int32_t* topk_ptr = nullptr;
                    if (layer.dsa.active()) {
                        if (node.inputs.size() < 5 || !ws.dsa_keys || kv_idx >= ws.dsa_keys->size() ||
                            !(*ws.dsa_keys)[kv_idx].data)
                            throw std::invalid_argument("Invalid CUDA DSA indexer inputs or key cache");
                        const int score_stride = pos_dev ? d.max_seq_len : (start_pos + rows);
                        Tensor local_topk;
                        if (dsa_shared_topk.data && topk <= max_shared_dsa_topk) {
                            topk_ptr = dsa_shared_topk.ptr<int32_t>();
                        } else {
                            local_topk = cuda_scratch(ctx, {rows, topk}, DType::I32);
                            topk_ptr = local_topk.ptr<int32_t>();
                        }
                        // q_rot and score_buf are the only live allocations before rewind.
                        // Account for arena alignment instead of reserving half the scratch.
                        int tile_rows = rows;
                        if (!pos_dev) {
                            const auto first = detail::checked_align_up(scratch.used(), CudaArena::default_alignment);
                            const auto available = scratch.capacity() - std::min(first, scratch.capacity());
                            const auto query_bytes = static_cast<size_t>(layer.dsa.n_heads) * layer.dsa.head_dim * sizeof(float);
                            const auto score_bytes = static_cast<size_t>(score_stride) * sizeof(float);
                            auto fit = std::min<size_t>(rows, available / (query_bytes + score_bytes));
                            while (fit && detail::checked_align_up(fit * query_bytes, CudaArena::default_alignment)
                                              > available - fit * score_bytes) --fit;
                            tile_rows = std::max(1, static_cast<int>(fit));
                        }
                        const auto dsa_mark = scratch.mark();
                        auto q_rot = cuda_scratch(ctx, {tile_rows, layer.dsa.n_heads, layer.dsa.head_dim});
                        auto score_buf = cuda_scratch(ctx, {tile_rows, score_stride});
                        const int q_stride_dsa = layer.dsa.n_heads * layer.dsa.head_dim;
                        const int k_stride_dsa = layer.dsa.head_dim;
                        const int w_stride_dsa = layer.dsa.n_heads;
                        for (int r0 = 0; r0 < rows; r0 += tile_rows) {
                            const int chunk = std::min(tile_rows, rows - r0);
                            cuda_ops::dsa_indexer_topk_f32(
                                bufs[node.inputs[2]].ptr<float>() + static_cast<int64_t>(r0) * q_stride_dsa,
                                bufs[node.inputs[3]].ptr<float>() + static_cast<int64_t>(r0) * k_stride_dsa,
                                layer.dsa.k_norm_w.ptr<float>(),
                                layer.dsa.k_norm_b.data ? layer.dsa.k_norm_b.ptr<float>() : nullptr,
                                bufs[node.inputs[4]].ptr<float>() + static_cast<int64_t>(r0) * w_stride_dsa,
                                layer.rope_factors.ptr<float>(),
                                q_rot.ptr<float>(), (*ws.dsa_keys)[kv_idx].ptr<float>(),
                                score_buf.ptr<float>(), topk_ptr + static_cast<int64_t>(r0) * topk,
                                chunk, layer.dsa.n_heads, layer.dsa.head_dim, layer.dsa.rope_dims, topk,
                                score_stride, start_pos + r0, pos_dev, node.norm_eps, mla.rope_amplitude,
                                layer.dsa.rope_neox, ctx.stream());
                        }
                        scratch.reset(dsa_mark);
                    } else {
                        if (!dsa_shared_topk.data)
                            throw std::invalid_argument("Shared DSA layer missing prior indexer top-k indices");
                        topk_ptr = dsa_shared_topk.ptr<int32_t>();
                    }
                    cuda_ops::mla_attention_dsa_f32(
                        bufs[node.inputs[0]].ptr<float>(), bufs[node.inputs[1]].ptr<float>(),
                        layer.mla_kv_a_norm.ptr<float>(), layer.mla_k_b, layer.mla_v_b, layer.rope_factors.ptr<float>(),
                        topk_ptr, topk,
                        query.ptr<float>(), latent.ptr<float>(), output.template ptr<float>(), kv_states[kv_idx],
                        rows, heads, d.head_dim, start_pos, pos_dev, d.rms_norm_eps, mla.attention_scale,
                        mla.rope_amplitude, ctx.stream());
                    scratch.reset(mark);
                    if (observed) observed->mla_splits = 1;
                    break;
                }
                int splits = use_fused ? mla_attention_splits(ctx.cost_hardware(), d, rows, start_pos + rows) : 1;
                const size_t available = scratch.capacity() - scratch.used();
                const size_t padding = (256 - scratch.used() % 256) % 256;
                auto split_bytes = [&] {
                    return cuda_ops::mla_attention_splitk_workspace_bytes(rows, heads, mla.latent_rank, splits);
                };
                while (splits > 1 && split_bytes() + padding > available) splits /= 2;
                const size_t bytes = split_bytes();
                auto* partial = bytes ? static_cast<float*>(scratch.alloc(bytes)) : nullptr;
                cuda_ops::mla_attention_splitk_f32(bufs[node.inputs[0]].ptr<float>(), bufs[node.inputs[1]].ptr<float>(),
                    layer.mla_kv_a_norm.ptr<float>(), layer.mla_k_b, layer.mla_v_b, layer.rope_factors.ptr<float>(),
                    query.ptr<float>(), latent.ptr<float>(), output.template ptr<float>(), kv_states[kv_idx],
                    rows, heads, d.head_dim, start_pos, pos_dev, d.rms_norm_eps, mla.attention_scale,
                    mla.rope_amplitude, splits, partial, ctx.stream());
                scratch.reset(mark);
                if (observed) observed->mla_splits = splits;
                break;
            }
            case OpKind::GQA_ATTN_BLOCK: {
                auto run_gqa = [&]() {
                    const auto index = static_cast<size_t>(node.layer_index);
                    if (index >= dense_layers.size()) throw std::invalid_argument("Invalid CUDA GQA layer index");
                    const auto& L = dense_layers[index];
                    const auto& cfg = node.attention;
                    const bool shared = L.kv_source_layer >= 0;
                    const auto cache = node.state_slot >= 0
                        ? static_cast<size_t>(node.state_slot)
                        : (shared ? static_cast<size_t>(L.kv_source_layer) : index);
                    if (cache >= kv_states.size() || shared != (node.inputs.size() == 1))
                        throw std::invalid_argument("Invalid CUDA GQA inputs or KV state");
                    const auto& state = kv_states[cache];
                    const int nq = cfg.query_heads, nkv = cfg.kv_heads, hd = cfg.head_dim;
                    if (nq != L.cfg.num_attention_heads || nkv != L.cfg.num_key_value_heads ||
                        hd != L.cfg.head_dim || !state.pages || state.latent ||
                        state.elements != int64_t{kKvPageTokens} * nkv * hd)
                        throw std::invalid_argument("Invalid CUDA GQA activation or cache geometry");
                    const int q_dim = nq * hd, q_proj_dim = cfg.gated ? 2 * q_dim : q_dim;
                    const int kv_dim = nkv * hd;
                    float* q_full_p = bufs[node.inputs[0]].ptr<float>() + node.input_offsets[0];
                    const bool has_value = node.inputs.size() == 3;
                    float* k_p = shared ? nullptr : bufs[node.inputs[1]].ptr<float>() + node.input_offsets[1];
                    float* v_p = has_value ? bufs[node.inputs[2]].ptr<float>() + node.input_offsets[2] : nullptr;
                    int q_stride = g.values[node.inputs[0]].cols;
                    const int k_stride = shared ? 0 : g.values[node.inputs[1]].cols;
                    const int v_stride = has_value ? g.values[node.inputs[2]].cols : 0;
                    const int project_kv_heads = shared ? 0 : nkv;
                    const bool fuse_bias = fuse_gqa_projection_bias(node, L, last_use, ni, use_fused);
                    if (observed) observed->gqa.fused_bias = fuse_bias;
                    const auto* q_bias = L.q_bias.ptr<float>();
                    const auto* k_bias = k_p ? L.k_bias.ptr<float>() : nullptr;
                    const auto* v_bias = v_p ? L.v_bias.ptr<float>() : nullptr;
                    if (q_bias && (cfg.gated || !fuse_bias))
                        cuda_ops::add_bias_f32(q_full_p, q_bias, rows, q_proj_dim, q_stride, ctx.stream());
                    if (!fuse_bias && k_bias)
                        cuda_ops::add_bias_f32(k_p, k_bias, rows, kv_dim, k_stride, ctx.stream());
                    if (!fuse_bias && v_bias)
                        cuda_ops::add_bias_f32(v_p, v_bias, rows, kv_dim, v_stride, ctx.stream());

                    float* q_p = q_full_p;
                    float* gate_p = nullptr;
                    if (node.attention.gated) {
                        Tensor qb = cuda_scratch(ctx, {rows, q_dim});
                        Tensor gb = cuda_scratch(ctx, {rows, q_dim});
                        q_p = qb.ptr<float>();
                        gate_p = gb.ptr<float>();
                        cuda_ops::split_q_gate_f32(q_full_p, q_p, gate_p, rows, nq, hd, ctx.stream(), q_stride);
                        q_stride = q_dim;
                    }
                    const auto* next = ni + 1 < num_nodes ? &g.nodes[ni + 1] : nullptr;
                    const bool next_q8 = next && next->alive && next->op == OpKind::LINEAR &&
                        next->inputs[0] == node.out && last_use[node.out] == ni + 1 &&
                        (decode_gemv(next->weight->dtype) ||
                         (ctx.info().sm_major >= 8 && supports_ir_q8_1_weight(next->weight)));
                    const bool quantize_output = !compacted && !g.block_preview && use_fused &&
                        (rows == 1 || decode_math || (pos_dev && rows <= 8 && rows < ctx.mmq_crossover_m())) &&
                        hd % 32 == 0 && hd <= 256 && next_q8;
                    if (quantize_output) {
                        bufs[node.out] = cuda_scratch(ctx, {rows, q_dim}, DType::Q8_1);
                        non_carry_busy_until = std::max(non_carry_busy_until, last_use[node.out]);
                    }
                    Tensor& attn_out = quantize_output ? bufs[node.out] : get_out_buf(node.out, q_dim, rows);
                    const float scale = L.attention_scale > 0.0f ? L.attention_scale : 1.0f / std::sqrt(static_cast<float>(hd));
                    const float* qnw = cfg.query_norm ? cfg.query_norm->ptr<float>() : nullptr;
                    const float* knw = cfg.key_norm ? cfg.key_norm->ptr<float>() : nullptr;
                    const float* rotary = cfg.rotary_factors ? cfg.rotary_factors->ptr<float>() : nullptr;
                    const auto& sections = L.cfg.mrope_sections;
                    const cuda_ops::CudaMultimodalRope mrope{vision.positions, vision.rope_offset,
                        sections[0], sections[1], sections[2]};
                    const auto* decode = decode_batch ? &decode_batch->layers[index] : nullptr;
                    if (fuse_bias) {
                        cuda_ops::fused_bias_qk_norm_rope_kv_append_f32(q_p, k_p, v_p, qnw, knw,
                            cfg.gated ? nullptr : q_bias, k_bias, v_bias, false, nullptr, nullptr,
                            rows, nq, project_kv_heads, hd, cfg.rotary_dims, start_pos, pos_dev,
                            cfg.rope_theta, node.norm_eps, cfg.rope_neox, ctx.stream(),
                            q_stride, k_stride, v_stride, rotary, state.dtype, state, L.v_norm, mrope,
                            decode ? decode->rows : nullptr);
                    } else {
                        cuda_ops::batched_qk_norm_rope_kv_append_f32(q_p, k_p, v_p, qnw, knw,
                            nullptr, nullptr, rows, nq, project_kv_heads, hd, cfg.rotary_dims, start_pos,
                            cfg.max_context, cfg.rope_theta, node.norm_eps, cfg.rope_neox, ctx.stream(),
                            q_stride, k_stride, v_stride, rotary, state.dtype, state, L.v_norm, pos_dev, mrope,
                            decode ? decode->rows : nullptr);
                    }
                    if (L.irope_attn_scale != 0.0f && L.irope_floor_scale > 0.0f) {
                        cuda_ops::scale_query_irope_f32(q_p, rows, q_dim, q_stride, start_pos, pos_dev,
                                                        L.irope_attn_scale, L.irope_floor_scale, ctx.stream());
                    }
                    const float* sinks_p = L.attn_sinks.data ? L.attn_sinks.ptr<float>() : nullptr;
                    const auto window_visible = [&](int length) {
                        if (L.sliding_window > 0) return std::min(length, L.sliding_window);
                        if (L.sliding_window < 0) {
                            const int chunk = -L.sliding_window;
                            return length > 0 ? ((length - 1) % chunk) + 1 : 0;
                        }
                        return length;
                    };
                    auto record_gqa = [&]([[maybe_unused]] const char* execution,
                                          [[maybe_unused]] const char* compute_class = "fp32") {
                        if (observed) {
                            observed->gqa.execution = execution;
                            observed->gqa.compute_class = compute_class;
                        }
                    };
                    auto record_splits = [&](cuda_ops::GqaDecodeLaunch launch, bool quantized) {
                        if (!observed) return;
                        if (launch.splits > 1 || quantized)
                            observed->gqa.add_partials(nq, hd, launch.splits, launch.populated_splits);
                        if (rows == 1 && launch.grouped) {
                            record_gqa(quantized ? "cuda_gqa_grouped_decode_q8_1" : "cuda_gqa_grouped_decode");
                            if (launch.keys_per_tile == 32 && !quantized) record_gqa("cuda_gqa_paged_t32_decode");
                        }
                    };
                    if (decode) {
                        record_gqa("cuda_gqa_independent_decode_batch");
                        Tensor part_out = cuda_scratch(ctx, {rows, nq, decode->max_splits, hd});
                        Tensor part_ml = cuda_scratch(ctx, {rows, nq, decode->max_splits, 2});
                        cuda_ops::gqa_splitk_decode_f32(q_p, nullptr, nullptr, attn_out.ptr<float>(),
                            part_out.ptr<float>(), part_ml.ptr<float>(), nq, nkv, hd, nullptr,
                            decode_batch->max_length, cfg.max_context, scale, decode->max_splits,
                            ctx.stream(), true, state.dtype,
                            quantize_output ? attn_out.ptr<BlockQ8_1>() : nullptr, gate_p, state, L.sliding_window,
                            {decode->rows, rows, q_stride}, sinks_p);
                    } else if (g.block_preview) {
                        record_gqa("cuda_gqa_prefix_and_block");
                        cuda_ops::gqa_prefill_causal_f32(q_p, nullptr, nullptr, attn_out.ptr<float>(),
                            rows, nq, nkv, hd, start_pos, cfg.max_context, scale, ctx.stream(),
                            q_stride, state.dtype, state, 0, false, nullptr, sinks_p);
                    } else if (rows == 1 && !compacted) {
                        record_gqa(quantize_output ? "cuda_gqa_decode_q8_1" : "cuda_gqa_decode");
                        const int visible = window_visible(pos_host + 1);
                        const int splits = cuda_ops::gqa_decode_split_capacity(ctx.cost_hardware(), visible,
                            nq, nkv, hd, state.dtype, kMaxDecodeSplits);
                        Tensor part_out = cuda_scratch(ctx, {nq, splits, hd});
                        Tensor part_ml = cuda_scratch(ctx, {nq, splits, 2});
                        // Use the same reduction order for eager and captured decode.
                        const auto launch = cuda_ops::gqa_splitk_decode_f32(
                            q_p, nullptr, nullptr,
                            attn_out.ptr<float>(), part_out.ptr<float>(), part_ml.ptr<float>(),
                            nq, nkv, hd, kv_len_dev, pos_host + 1, cfg.max_context,
                            scale, splits, ctx.stream(), true, state.dtype,
                            quantize_output ? attn_out.ptr<BlockQ8_1>() : nullptr, gate_p, state, L.sliding_window,
                            {}, sinks_p);
                        record_splits(launch, quantize_output);
                    } else {
                        if (pos_dev) {
                            record_gqa(quantize_output ? "cuda_gqa_verify_decode_q8_1" : "cuda_gqa_verify_decode");
                            // Verification uses the decode reduction across all rows in one L2-shared
                            // batched launch whenever scratch holds the split partials.
                            const auto mark = ctx.scratch_arena().mark();
                            const int max_len = start_pos + rows;
                            const int max_visible = window_visible(max_len);
                            const int batch_splits = cuda_ops::gqa_decode_split_capacity(ctx.cost_hardware(), max_visible,
                                nq, nkv, hd, state.dtype, kMaxDecodeSplits);
                            const size_t batch_need = static_cast<size_t>(rows) * nq * batch_splits * (hd + 2) * sizeof(float) + 4096;
                            if (rows >= 2 && !state.latent &&
                                ctx.scratch_arena().used() + batch_need <= ctx.scratch_arena().capacity()) {
                                auto part_out = cuda_scratch(ctx, {rows, nq, batch_splits, hd});
                                auto part_ml = cuda_scratch(ctx, {rows, nq, batch_splits, 2});
                                const auto launch = cuda_ops::gqa_splitk_decode_f32(
                                    q_p, nullptr, nullptr, quantize_output ? nullptr : attn_out.ptr<float>(),
                                    part_out.ptr<float>(), part_ml.ptr<float>(), nq, nkv, hd, kv_len_dev,
                                    max_len, cfg.max_context, scale, batch_splits, ctx.stream(), true, state.dtype,
                                    quantize_output ? attn_out.ptr<BlockQ8_1>() : nullptr, gate_p, state,
                                    L.sliding_window, {nullptr, rows, q_stride}, sinks_p);
                                record_splits(launch, quantize_output);
                                ctx.scratch_arena().reset(mark);
                            } else {
                                for (int i = 0; i < rows; ++i) {
                                    const int length = start_pos + i + 1;
                                    const int visible = window_visible(length);
                                    const int splits = cuda_ops::gqa_decode_split_capacity(ctx.cost_hardware(), visible,
                                        nq, nkv, hd, state.dtype, kMaxDecodeSplits);
                                    auto part_out = cuda_scratch(ctx, {nq, splits, hd});
                                    auto part_ml = cuda_scratch(ctx, {nq, splits, 2});
                                    const auto launch = cuda_ops::gqa_splitk_decode_f32(q_p + static_cast<size_t>(i) * q_stride,
                                        nullptr, nullptr, quantize_output ? nullptr : attn_out.ptr<float>() + static_cast<size_t>(i) * q_dim,
                                        part_out.ptr<float>(), part_ml.ptr<float>(), nq, nkv, hd, kv_len_dev + i,
                                        start_pos + i + 1, cfg.max_context, scale, splits, ctx.stream(), true, state.dtype,
                                        quantize_output ? attn_out.ptr<BlockQ8_1>() + static_cast<size_t>(i) * (q_dim / 32) : nullptr,
                                        gate_p ? gate_p + static_cast<size_t>(i) * q_dim : nullptr,
                                        state, L.sliding_window, {}, sinks_p);
                                    record_splits(launch, quantize_output);
                                    ctx.scratch_arena().reset(mark);
                                }
                            }
                        } else if (!sinks_p && L.sliding_window >= 0 &&
                                   (hd == 64 || hd == 128 || hd == 256 || hd == 512) &&
                                   (state.dtype == DType::F16 || state.dtype == DType::Q8_0 ||
                                    state.dtype == DType::K8V4 || state.dtype == DType::K4V4 ||
                                    state.dtype == DType::NVFP4 || state.dtype == DType::TQ3 ||
                                    state.dtype == DType::BF16 || state.dtype == DType::F8_E4M3 ||
                                    (hd != 512 && !image_bounds && state.dtype == DType::F32 && start_pos + rows >= 512))) {
                            const int splits = hd == 512 && state.dtype == DType::F16
                                ? cuda_ops::try_gqa_prefill_hd512_f16_split(ctx, q_p, q_stride, state,
                                    attn_out.ptr<float>(), rows, nq, nkv, start_pos, scale, L.sliding_window, image_bounds)
                                : 0;
                            if (splits > 0) {
                                record_gqa("cuda_gqa_prefill_hd512_f16_split", "fp16");
                                if (observed) {
                                    observed->gqa.add_partials(rows * nq, hd, splits, splits);
                                    observed->gqa.repeated_queries += int64_t{rows - 1} * (splits - 1);
                                    observed->gqa.merge_splits += int64_t{rows - 1} * splits;
                                }
                            } else {
                                if (cuda_ops::use_fp32_f16_prefill(state.dtype, start_pos, rows, image_bounds)) {
                                    record_gqa(image_bounds ? "cuda_gqa_prefill_streamed_image_mask" : "cuda_gqa_prefill_streamed", "fp32");
                                } else {
                                    record_gqa(image_bounds ? "cuda_gqa_prefill_online_image_mask" : "cuda_gqa_prefill_online", "fp16");
                                }
                                cuda_ops::gqa_prefill_online_f32(q_p, q_stride, state, attn_out.ptr<float>(),
                                    rows, nq, nkv, hd, start_pos, scale, ctx.stream(), L.sliding_window, image_bounds);
                            }
                        } else {
                            record_gqa(image_bounds ? "cuda_gqa_prefill_image_mask" : "cuda_gqa_prefill_causal");
                            cuda_ops::gqa_prefill_causal_f32(q_p, nullptr, nullptr, attn_out.ptr<float>(),
                                rows, nq, nkv, hd, start_pos, cfg.max_context, scale, ctx.stream(),
                                q_stride, state.dtype, state, L.sliding_window, true, image_bounds, sinks_p);
                        }
                    }
                    if (node.attention.gated && !quantize_output) {
                        cuda_ops::apply_sigmoid_gate_f32(attn_out.ptr<float>(), gate_p, rows * q_dim, ctx.stream());
                    }
                };
                if (pa.enabled && M > 1) pa.attn_ms += time_cuda_fn(ctx.stream(), run_gqa);
                else run_gqa();
                break;
            }
            case OpKind::GDN_PREVIEW_BLOCK: {
                const auto index = static_cast<size_t>(node.layer_index);
                const auto& L = gdn_layers.at(index);
                const auto gdn_idx = node.state_slot >= 0 ? static_cast<size_t>(node.state_slot) : index;
                const auto& state = gdn_states.at(gdn_idx);
                const auto& cfg = node.recurrent;
                const int nk = cfg.key_heads, nv = cfg.value_heads, dk = cfg.key_dim, dv = cfg.value_dim;
                const Tensor conv = cuda_scratch(ctx, {rows, 2 * nk * dk + nv * dv});
                Tensor& out = get_out_buf(node.out, nv * dv, rows);
                const int qkv = node.inputs[0], z = node.inputs[1];
                const auto& w = L.preview;
                cuda_ops::gdn_preview_f32(bufs[qkv].ptr<float>() + node.input_offsets[0], g.values[qkv].cols,
                    bufs[z].ptr<float>() + node.input_offsets[1], g.values[z].cols, L.conv_w.ptr<float>(),
                    L.conv_bias.ptr<float>(), w.right_conv.ptr<float>(), L.norm_w.ptr<float>(),
                    state.convolution.ptr<float>(), state.recurrence.ptr<float>(), w.logit_scale.ptr<float>(),
                    w.history_bias.ptr<float>(), w.history_length.ptr<float>(), conv.ptr<float>(), out.ptr<float>(),
                    rows, start_pos, nk, nv, dk, dv, node.norm_eps, cfg.tiled_value_heads, ctx.stream());
                break;
            }
            case OpKind::GDN_RECURRENT_BLOCK: {
                auto run_gdn = [&]() {
                    const auto index = static_cast<size_t>(node.layer_index);
                    const auto gdn_idx = node.state_slot >= 0 ? static_cast<size_t>(node.state_slot) : index;
                    if (index >= gdn_layers.size() || gdn_idx >= gdn_states.size() ||
                        (replay && gdn_idx >= replay->layer_count()))
                        throw std::invalid_argument("Invalid CUDA recurrent layer index");
                    const auto& L = gdn_layers[index];
                    const auto& cfg = node.recurrent;
                    const auto& state = gdn_states[gdn_idx];
                    const int nk = cfg.key_heads, nv = cfg.value_heads, dk = cfg.key_dim, dv = cfg.value_dim;
                    const int conv_dim = 2 * nk * dk + nv * dv;
                    const int v_dim = nv * dv;
                    const float q_scale = 1.0f / std::sqrt(static_cast<float>(dk));
                    const bool bf16_state = state.recurrence.dtype == DType::BF16;
                    const float* qkv_p = bufs[node.inputs[0]].ptr<float>() + node.input_offsets[0];
                    const float* z_p = bufs[node.inputs[1]].ptr<float>() + node.input_offsets[1];
                    const float* a_p = bufs[node.inputs[2]].ptr<float>() + node.input_offsets[2];
                    const float* b_p = bufs[node.inputs[3]].ptr<float>() + node.input_offsets[3];
                    const auto* next = ni + 1 < num_nodes ? &g.nodes[ni + 1] : nullptr;
                    const bool next_q8 = next && next->alive && next->op == OpKind::LINEAR &&
                        next->inputs[0] == node.out && last_use[node.out] == ni + 1 &&
                        (decode_gemv(next->weight->dtype) ||
                         (ctx.info().sm_major >= 8 && supports_ir_q8_1_weight(next->weight)));
                    const bool quantize_gdn = !cfg.channel_decay && !(replay && rows > 1) && use_fused &&
                        ((rows == 1 && dv >= 64 && (dk == 64 || dk == 128)) ||
                         (rows >= ctx.mmq_crossover_m() && supports_cuda_mmq_prefill(next ? next->weight->dtype : DType::F32))) &&
                        cuda_ops::gdn_can_pack_output(rows, dk, dv, bf16_state) && next_q8;
                    if (quantize_gdn) {
                        bufs[node.out] = cuda_scratch(ctx, {rows, v_dim}, DType::Q8_1);
                        non_carry_busy_until = std::max(non_carry_busy_until, last_use[node.out]);
                    }
                    Tensor& gdn_out = quantize_gdn ? bufs[node.out] : get_out_buf(node.out, v_dim, rows);
                    if (cfg.channel_decay) {
                        if (replay && rows > 1)
                            throw std::invalid_argument("KDA channel-decay recurrence does not support read-only GDN replay");
                        cuda_ops::kda_forward_f32(
                            qkv_p, g.values[node.inputs[0]].cols,
                            z_p, g.values[node.inputs[1]].cols,
                            a_p, g.values[node.inputs[2]].cols,
                            b_p, g.values[node.inputs[3]].cols,
                            L.conv_w.ptr<float>(), L.conv_bias.ptr<float>(),
                            L.A_log.ptr<float>(), L.dt_bias.ptr<float>(), L.norm_w.ptr<float>(),
                            state.convolution.ptr<float>(), state.recurrence.ptr<float>(),
                            gdn_out.ptr<float>(), rows, nv, dk, node.norm_eps, bf16_state, ctx.stream());
                    } else if (replay && rows > 1) {
                        const std::array<int, 4> strides{g.values[node.inputs[0]].cols, g.values[node.inputs[1]].cols,
                            g.values[node.inputs[2]].cols, g.values[node.inputs[3]].cols};
                        // Read-only verify: S0 stays intact; the accepted prefix is folded later.
                        replay->record(ctx, gdn_idx, L, state, rows, {qkv_p, z_p, a_p, b_p}, strides,
                                       gdn_out.ptr<float>(), node.norm_eps);
                    } else if (rows == 1) {
                        if (use_fused) {
                            float* scratch = nullptr;
                            if (dv >= 64 && (dk == 64 || dk == 128)) {
                                scratch = cuda_scratch(ctx, {conv_dim + v_dim + 2 * nv}).ptr<float>();
                            }
                            if (quantize_gdn) {
                                cuda_ops::GdnOutput gdn_y;
                                gdn_y.q8_1 = gdn_out.ptr<BlockQ8_1>();
                                cuda_ops::fused_gated_deltanet_step(
                                    qkv_p, z_p, a_p, b_p,
                                    L.conv_w.ptr<float>(), L.conv_bias.ptr<float>(), L.A_log.ptr<float>(), L.dt_bias.ptr<float>(),
                                    L.norm_w.ptr<float>(), state.convolution.ptr<float>(), state.recurrence.ptr<float>(),
                                    gdn_y, nk, nv, dk, dv, node.norm_eps, q_scale, ctx.stream(), scratch,
                                    cfg.tiled_value_heads, L.cfg.conv_kernel_size, bf16_state, L.cfg.sigmoid_output_gate);
                            } else {
                                cuda_ops::fused_gated_deltanet_step_f32(
                                    qkv_p, z_p, a_p, b_p,
                                    L.conv_w.ptr<float>(), L.conv_bias.ptr<float>(), L.A_log.ptr<float>(), L.dt_bias.ptr<float>(),
                                    L.norm_w.ptr<float>(), state.convolution.ptr<float>(), state.recurrence.ptr<float>(),
                                    gdn_out.ptr<float>(), nk, nv, dk, dv, node.norm_eps, q_scale, ctx.stream(), scratch,
                                    cfg.tiled_value_heads, L.cfg.conv_kernel_size, bf16_state, L.cfg.sigmoid_output_gate);
                            }
                        } else {
                            Tensor sqkv = cuda_scratch(ctx, {conv_dim});
                            Tensor sy = cuda_scratch(ctx, {v_dim});
                            cuda_ops::unfused_gated_deltanet_step_f32(
                                qkv_p, z_p, a_p, b_p,
                                L.conv_w.ptr<float>(), L.conv_bias.ptr<float>(), L.A_log.ptr<float>(), L.dt_bias.ptr<float>(),
                                L.norm_w.ptr<float>(), state.convolution.ptr<float>(), state.recurrence.ptr<float>(),
                                gdn_out.ptr<float>(), sqkv.ptr<float>(), sy.ptr<float>(),
                                nk, nv, dk, dv, node.norm_eps, q_scale, ctx.stream(), cfg.tiled_value_heads, L.cfg.conv_kernel_size,
                                bf16_state, L.cfg.sigmoid_output_gate);
                        }
                    } else {
                        int s_qkv = g.values[node.inputs[0]].cols;
                        int s_z = g.values[node.inputs[1]].cols;
                        int s_a = g.values[node.inputs[2]].cols;
                        int s_b = g.values[node.inputs[3]].cols;
                        Tensor gdn_ws = cuda_scratch(ctx, {static_cast<int64_t>(
                            cuda_ops::gated_deltanet_prefill_scratch_floats(rows, nk, nv, dk, dv))});
                        cuda_ops::GdnOutput gdn_y;
                        if (quantize_gdn) gdn_y.q8_1 = gdn_out.ptr<BlockQ8_1>();
                        else gdn_y.f32 = gdn_out.ptr<float>();
                        const int tile = cuda_ops::fused_gated_deltanet_prefill(
                            qkv_p, s_qkv, z_p, s_z, a_p, s_a, b_p, s_b,
                            L.conv_w.ptr<float>(), L.conv_bias.ptr<float>(), L.A_log.ptr<float>(), L.dt_bias.ptr<float>(),
                            L.norm_w.ptr<float>(), state.convolution.ptr<float>(), state.recurrence.ptr<float>(),
                            gdn_y, rows, nk, nv, dk, dv, node.norm_eps, q_scale, ctx.stream(),
                            gdn_ws.ptr<float>(), gdn_ws.numel(), cfg.tiled_value_heads, L.cfg.conv_kernel_size,
                            ctx.cost_hardware().sm_count, bf16_state, L.cfg.sigmoid_output_gate);
                        if (observed) observed->gdn_state_tile = tile;
                    }
                };
                if (pa.enabled && M > 1) pa.gdn_ms += time_cuda_fn(ctx.stream(), run_gdn);
                else run_gdn();
                break;
            }
            case OpKind::GEMMA_PLE_PROJECT: {
                const int width = node.input_cols, cols = node.output_cols, offset = node.layer_index * width;
                const int stride = static_cast<int>(ple.shape[1]);
                const auto gate = bufs[node.inputs[0]].ptr<float>();
                const auto& w = *node.weight;
                auto* out = get_out_buf(node.out, cols, rows).template ptr<float>();
                if (use_fused && !verify && !decode_math && try_dense_ple_prefill(ctx, gate, w, out, rows, cols, width, linear,
                    {ple.ptr<float>(), stride, offset})) break;
                auto rewind = scratch.scoped_rewind();
                if (use_fused && !verify && !decode_math && rows > 1 && rows <= 65535 && rows >= ctx.mmq_crossover_m() &&
                    width % 32 == 0 && prefill_mmq(w.dtype)) {
                    auto q8 = scratch.alloc_tensor({rows, width}, DType::Q8_1);
                    cuda_ops::gemma_ple_gate_q8_1(gate, ple.ptr<float>(), q8.ptr(), rows, width, stride, offset, ctx.stream());
                    cuda_ops::mmq_tuned_q8_1(q8.ptr(), w.ptr(), w.dtype, out, rows, cols, width, ctx.stream(),
                                             ctx.cost_hardware(), &scratch);
                    if constexpr (Observe) CudaLinearObservation::record(linear, CudaLinearExecution::Int8Tensor);
                    break;
                }
                auto activated = cuda_scratch(ctx, {rows, width});
                const auto* input = activated.ptr<float>();
                cuda_ops::gemma_ple_gate_f32(gate, ple.ptr<float>(), activated.ptr<float>(), rows, width, stride, offset, ctx.stream());
                if (use_fused && !verify && !decode_math && try_dense_ple_prefill(ctx, input, w, out, rows, cols, width, linear)) break;
                if (w.dtype == DType::BF16) {
                    if constexpr (Observe) CudaLinearObservation::record(linear, CudaLinearExecution::Fp32Simt);
                    for (int r = 0; r < rows; ++r)
                        cuda_ops::linear_w_bf16_f32(input + static_cast<size_t>(r) * width, w.ptr<uint16_t>(),
                                                   out + static_cast<size_t>(r) * cols, 1, cols, width, ctx.stream());
                } else if (pos_dev && rows > 1 && w.dtype == DType::F32) {
                    for (int r = 0; r < rows; ++r)
                        dispatch_linear(ctx, input + static_cast<size_t>(r) * width, w,
                                        out + static_cast<size_t>(r) * cols, 1, cols, width, use_fused, true, linear);
                } else {
                    dispatch_linear(ctx, input, w, out, rows, cols, width, use_fused, verify, linear, decode_math);
                }
                break;
            }
            case OpKind::GEGLU_INTERLEAVED:
            case OpKind::SWIGLU_INTERLEAVED: {
                Tensor& out_t = get_out_buf(node.out, node.output_cols, rows);
                const float* gate = bufs[node.inputs[0]].ptr<float>();
                const bool geglu = node.op == OpKind::GEGLU_INTERLEAVED;
                if (node.inputs.size() == 1) {
                    (geglu ? cuda_ops::geglu_interleaved_f32 : cuda_ops::swiglu_interleaved_f32)(gate, out_t.ptr<float>(), rows, node.output_cols, ctx.stream());
                } else {
                    (geglu ? cuda_ops::geglu_f32 : cuda_ops::swiglu_f32)(gate, bufs[node.inputs[1]].ptr<float>(), out_t.ptr<float>(),
                                        rows * node.output_cols, ctx.stream());
                }
                break;
            }
            case OpKind::GEGLU_Q8_LINEAR:
            case OpKind::SWIGLU_Q8_LINEAR: {
                const bool geglu = node.op == OpKind::GEGLU_Q8_LINEAR;
                const auto quantize = geglu ? cuda_ops::geglu_interleaved_q8_1 : cuda_ops::swiglu_interleaved_q8_1;
                const auto& input = bufs[node.inputs[0]];
                const float* gate_up = input.ptr<float>();
                float* out = get_out_buf(node.out, node.output_cols, rows).template ptr<float>();
#ifdef FUSIONRT_HAS_NVRTC
                if (input.dtype == DType::F32 && try_decode_jit(ctx, primary_jit,
                    {gate_up, node.weight->ptr(), out}, linear)) break;
#endif
                auto& arena = ctx.scratch_arena();
                auto scratch_mark = arena.mark();
                if (node.weight->dtype == DType::PTQ1_0) {
                    const auto& w = *node.weight;
                    if ((rows == 1 || decode_math) && use_fused && !verify && ctx.info().sm_major >= 8 && w.hadamard_block == 1024) {
                        auto* packed = arena.alloc(cuda_ops::ptq_decode_activation_bytes(node.input_cols));
                        bool launched = true;
                        for (int row = 0; row < rows; ++row) {
                            if (!cuda_ops::try_gated_pack_ptq_decode(gate_up + static_cast<size_t>(row) * 2 * node.input_cols,
                                w.hadamard_signs, packed, node.input_cols, w.hadamard_block, w.hadamard_head_dim,
                                w.hadamard_key_heads, geglu, ctx.stream())) {
                                launched = false;
                                break;
                            }
                            cuda_ops::ptq_gemv_soa(packed, w.ptr(), out + static_cast<size_t>(row) * node.output_cols,
                                                 node.output_cols, node.input_cols, ctx.stream());
                        }
                        if (launched) {
                            if constexpr (Observe) if (linear) {
                                linear->fused_rotation = true;
                                CudaLinearObservation::record(linear, CudaLinearExecution::Dp4a);
                            }
                            arena.reset(scratch_mark);
                            break;
                        }
                    }
                    Tensor act = cuda_scratch(ctx, {rows, node.input_cols});
                    (geglu ? cuda_ops::geglu_interleaved_f32 : cuda_ops::swiglu_interleaved_f32)(gate_up, act.ptr<float>(), rows, node.input_cols, ctx.stream());
                    dispatch_linear(ctx, act.ptr<float>(), w, out, rows, node.output_cols, node.input_cols,
                                    use_fused, verify, linear, decode_math);
                } else if ((rows == 1 || decode_math || (rows <= 8 && rows < ctx.mmq_crossover_m())) &&
                           (decode_gemv(node.weight->dtype) || ctx.info().sm_major >= 8 ||
                            has_weight_codec_int8(node.weight->dtype))) {
                    void* q8 = arena.alloc(static_cast<size_t>(rows) * row_nbytes(DType::Q8_1, node.input_cols));
                    quantize(gate_up, q8, rows, node.input_cols, ctx.stream());
                    dispatch_q8_1_decode_rows(ctx, q8, *node.weight, out, rows, node.output_cols, node.input_cols, linear);
                } else if (rows >= ctx.mmq_crossover_m() && supports_cuda_mmq_prefill(node.weight->dtype)) {
                    if constexpr (Observe) CudaLinearObservation::record(linear, CudaLinearExecution::Int8Tensor);
                    const void* q8 = input.ptr();
                    if (input.dtype != DType::Q8_1) {
                        void* quantized = arena.alloc(static_cast<size_t>(rows) * row_nbytes(DType::Q8_1, node.input_cols));
                        quantize(gate_up, quantized, rows, node.input_cols, ctx.stream());
                        q8 = quantized;
                    }
                    if (prefill_mmq(node.weight->dtype))
                        cuda_ops::mmq_tuned_q8_1(q8, node.weight->ptr(), node.weight->dtype, out, rows, node.output_cols,
                            node.input_cols, ctx.stream(), ctx.cost_hardware(), verify ? nullptr : &arena);
                    else
                        cuda_ops::codec_mmq_q8_1(q8, node.weight->ptr(), node.weight->dtype, out, rows, node.output_cols,
                            node.input_cols, ctx.stream(), ctx.cost_hardware());
                } else {
                    Tensor act = cuda_scratch(ctx, {rows, node.input_cols});
                    (geglu ? cuda_ops::geglu_interleaved_f32 : cuda_ops::swiglu_interleaved_f32)(gate_up, act.ptr<float>(), rows, node.input_cols, ctx.stream());
                    dispatch_linear(ctx, act.ptr<float>(), *node.weight, out, rows, node.output_cols, node.input_cols, use_fused, verify, linear);
                }
                arena.reset(scratch_mark);
                break;
            }
            case OpKind::MOE_FFN_BLOCK: {
                if (static_cast<size_t>(node.layer_index) >= moe_layers.size() ||
                    moe_layers[node.layer_index].cfg.hidden_size != node.output_cols)
                    throw std::invalid_argument("Invalid CUDA MoE layer index");
                Tensor& out_t = get_out_buf(node.out, node.output_cols, rows);
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(out_t.ptr(), bufs[node.inputs[0]].ptr(),
                                                    static_cast<size_t>(rows) * node.output_cols * sizeof(float),
                                                    cudaMemcpyDeviceToDevice, ctx.stream()));
                Tensor x_v = (rows == 1) ? out_t.view({node.output_cols}) : out_t;
                const auto& L = moe_layers[static_cast<size_t>(node.layer_index)];
                const bool trace_routes = ctx.moe_route_trace && ctx.moe_route_trace->enabled_for(&moe_layers);
                const int index = trace_routes || (rows == 1 && !(segment && segment->boundary)) ? node.layer_index : -1;
                MoeRoutePin route_pin;
                const MoeRoutePin* route_pin_ptr = nullptr;
                if (node.route_pin_slot >= 0) {
                    const size_t pin_slot = static_cast<size_t>(node.route_pin_slot);
                    if (pin_slot >= ws.loop_route_pins.size() || !ws.loop_route_pins[pin_slot].data ||
                        ws.loop_route_pins[pin_slot].shape[0] < rows ||
                        ws.loop_route_pins[pin_slot].shape[1] < L.cfg.top_k) {
                        throw std::runtime_error("Loop route pin buffer missing or undersized");
                    }
                    route_pin.ids = ws.loop_route_pins[pin_slot].ptr<int32_t>();
                    route_pin.write = node.route_pin_write;
                    route_pin_ptr = &route_pin;
                }
                L.forward_prefill_cuda(ctx, x_v, rows, use_fused, index, trace_routes ? start_pos : -1,
                    !verify, observed ? &observed->moe : nullptr, segment && segment->device_moe_routing,
                    g.moe_coreset_top_p, segment ? segment->moe_tile : nullptr, route_pin_ptr);
                break;
            }
            case OpKind::LOOP_AFFINE_BLEND: {
                if (node.inputs.size() != 2 || !valid_id(node.inputs[0]) || !valid_id(node.inputs[1]))
                    throw std::invalid_argument("Invalid LOOP_AFFINE_BLEND inputs");
                Tensor& out_t = get_out_buf(node.out, node.output_cols, rows);
                cuda_ops::affine_blend_rmsmatch_f32(
                    bufs[node.inputs[0]].ptr<float>(),
                    bufs[node.inputs[1]].ptr<float>(),
                    out_t.ptr<float>(),
                    rows, node.output_cols, node.blend_lambda, node.blend_eps, ctx.stream());
                break;
            }
        }
        // Start the next copy after queuing this layer's first consumer.
        if (stage_changed && staged_layer >= 0 && staging.overlaps())
            staging.prefetch(next_stage(ni + 1, staged_layer));
        if (node.deepstack_index >= 0) {
            for (const auto& span : vision.spans) {
                if (static_cast<size_t>(node.deepstack_index) >= span.deepstack.size()) continue;
                const auto& features = span.deepstack[node.deepstack_index];
                const int first = std::max(span.start, vision.chunk_begin);
                const int end = std::min(span.start + static_cast<int>(features.shape[0]), vision.chunk_begin + rows);
                if (end <= first) continue;
                const auto* src = features.ptr<float>() + static_cast<size_t>(first - span.start) * H;
                auto* dst = bufs[node.out].ptr<float>() + static_cast<size_t>(first - vision.chunk_begin) * H;
                cuda_ops::add_residual_f32(src, dst, dst, (end - first) * H, ctx.stream());
            }
        }
        if (nextn_out && node.out == g.nextn_hidden) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(nextn_out, bufs[node.out].ptr(),
                                                static_cast<size_t>(M) * H * sizeof(float),
                                                cudaMemcpyDeviceToDevice, ctx.stream()));
        }
        if (is_lm_head && compute_logits && g.logit_multiplier != 1.0f)
            cuda_ops::scale_f32(logits_buf.ptr<float>(), rows * node.output_cols, g.logit_multiplier, ctx.stream());
        if (is_lm_head && compute_logits && g.final_logit_softcapping > 0.0f) {
            cuda_ops::softcap_f32(logits_buf.ptr<float>(), rows * node.output_cols, g.final_logit_softcapping, ctx.stream());
        }
        if constexpr (Observe) {
            if (ni != prefused_add) observer->end(ni, node, bufs);
            if (layer_trace) {
                int value = node.residual_out >= 0 ? node.residual_out : node.out;
                const std::string& name = g.values[value].name;
                if (name.starts_with("L") &&
                    (name.ends_with("_h2") || name.ends_with("_h2_upd") || name.ends_with("_moe_out"))) {
                    const size_t layer = std::stoul(name.substr(1, name.find('_') - 1));
                    if (layer_trace->outputs.size() <= layer) layer_trace->outputs.resize(layer + 1);
                    auto& output = layer_trace->outputs[layer];
                    output.resize(H);
                    auto read = [&](float* dst, int id) {
                        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst, row_ptr(id, true), H * sizeof(float),
                                                            cudaMemcpyDeviceToHost, ctx.stream()));
                    };
                    if (is_lm_head && compute_logits) {
                        // The final fused head materializes only logits.
                        std::vector<float> residual(H);
                        read(output.data(), node.inputs[0]);
                        read(residual.data(), node.inputs[1]);
                        ctx.synchronize();
                        for (int j = 0; j < H; ++j) output[j] += residual[j];
                    } else {
                        read(output.data(), value);
                        ctx.synchronize();
                    }
                }
            }
        }
    }
    staging.finish();
    if constexpr (Observe) {
        observer->collect(first_node, num_nodes, M, pos_host, start_pos, compute_logits, all_logits,
                          pos_dev ? nullptr : image_bounds, dense_layers, kv_states, moe_layers);
    }
    if (segment && segment->boundary) {
        const auto& output = bufs[segment->boundary_value];
        if (!output.data || output.dtype != DType::F32 ||
            output.nbytes() != boundary_bytes)
            throw std::runtime_error("CUDA IR prefix did not produce the boundary activation");
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(segment->boundary->ptr(), output.ptr(), output.nbytes(),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
    }
}

template void execute_ir_graph_cuda<false>(
    const MiniGraph& g, CudaIRWorkspace& ws, CudaContext& ctx,
    const Tensor& x_input, const Tensor& token_ids, Tensor& logits_buf,
    int M, int pos_host, int start_pos,
    const int* pos_dev, const int* kv_len_dev,
    const std::vector<CudaDenseGQALayer>& dense_layers,
    const std::vector<CudaGatedDeltaNetLayer>& gdn_layers,
    const std::vector<CudaKvView>& kv_states, const std::vector<CudaGdnState>& gdn_states,
    const std::vector<CudaSparseMoELayer>& moe_layers,
    bool use_fused, OpTrace* op_trace, CudaOpTimer* timer,
    LayerTrace* layer_trace, bool compute_logits, bool all_logits,
    const CudaIRSegment* segment, float* nextn_out, GdnReplay* replay, const int* image_bounds, CudaIRVision vision,
    const CudaIRDecodeBatch* decode_batch, bool verify_decode_math);
template void execute_ir_graph_cuda<true>(
    const MiniGraph& g, CudaIRWorkspace& ws, CudaContext& ctx,
    const Tensor& x_input, const Tensor& token_ids, Tensor& logits_buf,
    int M, int pos_host, int start_pos,
    const int* pos_dev, const int* kv_len_dev,
    const std::vector<CudaDenseGQALayer>& dense_layers,
    const std::vector<CudaGatedDeltaNetLayer>& gdn_layers,
    const std::vector<CudaKvView>& kv_states, const std::vector<CudaGdnState>& gdn_states,
    const std::vector<CudaSparseMoELayer>& moe_layers,
    bool use_fused, OpTrace* op_trace, CudaOpTimer* timer,
    LayerTrace* layer_trace, bool compute_logits, bool all_logits,
    const CudaIRSegment* segment, float* nextn_out, GdnReplay* replay, const int* image_bounds, CudaIRVision vision,
    const CudaIRDecodeBatch* decode_batch, bool verify_decode_math);

}  // namespace fusionrt
#endif
