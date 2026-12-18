#include "adaptive_draft.h"
#include "cuda_executor.h"
#include "../cuda/qwen4_prefill_policy.h"
#include "draft_provider.h"
#include "cuda_moe_pool.h"
#include "cuda_prompt_group.h"
#include "cuda_prompt_tail.h"
#include "cuda_moe_prefetch.h"
#include "cuda_shared_expert_prefill.h"
#include "multimodal_positions.h"
#include "cuda_ir.h"
#include "cuda_layer_prefill.h"
#include "cuda_trunk_policy.h"
#include "gdn_replay_records.h"
#include "cuda_profile.h"
#include "cuda_memory_budget.h"
#include "../cuda/sequence/flash_attention.h"
#include "../core/moe_residency.h"
#include "../core/moe_route_trace.h"
#include "../core/spec_cost.h"
#include "fusionrt/sampler.h"

#ifdef FUSIONRT_ENABLE_CUDA

#include "cuda_prompt_suffix.h"
#include "cuda_prefill_progress.h"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <unordered_map>
#include <unordered_set>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <string_view>

namespace fusionrt {

namespace {

void apply_device_tuning(CudaContext& ctx) {
    const auto& profile = ctx.device_profile();
    const auto gemv = select_cuda_gemv(profile);
    ctx.set_preferred_gemv_geometry({gemv.warps, gemv.rows_per_warp});
    ctx.set_mmq_crossover_m(gemv.mmq_crossover_m);
}

constexpr int kPrefillCarrySlots = 8;
int decode_split_bucket(const CudaContext& ctx, const DenseGQAConfig& cfg, int rows, int visible, bool use_fused) {
    if (cfg.mla.latent_rank > 0)
        return use_fused ? mla_attention_splits(ctx.cost_hardware(), cfg, rows, visible) : 1;
    // Different layers can have different launch shapes. Key by the common
    // context bucket, not one representative layer's capacity, and keep the
    // long paged F16 T32 boundary separate. Layer shapes/windows are invariant.
    const int length_bucket = ctx.cost_hardware().sm_count > 0
        ? static_cast<int>(std::bit_width(decode_split_context_bucket(visible))) - 1
        : select_decode_splits({}, visible, 1, kMaxDecodeSplits) - 1;
    return length_bucket + (visible >= kDecodeSplitBucketTokens ? kMaxDecodeSplits : 0);
}

}  // namespace

static void decode_argmax(CudaContext& ctx, const Tensor& logits, Tensor& token, int vocab_size,
                          int* graph_pos = nullptr, int* graph_kv_len = nullptr) {
    auto& arena = ctx.scratch_arena();
    auto mark = arena.mark();
    void* scratch = vocab_size >= 32768 ? arena.alloc(cuda_ops::kArgmaxScratchBytes) : nullptr;
    cuda_ops::argmax_f32(logits.ptr<float>(), vocab_size, token.ptr<int32_t>(), ctx.stream(),
                         scratch, graph_pos, graph_kv_len, static_cast<int>(token.shape[0] - 1));
    arena.reset(mark);
}

static bool all_experts_resident(const std::vector<CudaSparseMoELayer>& layers) {
    return std::all_of(layers.begin(), layers.end(), [](const auto& layer) {
        return layer.cfg.gpu_resident_experts == layer.cfg.num_experts;
    });
}

static bool moe_layer_graph_eligible(CudaContext* ctx, const CudaSparseMoELayer& layer) {
    if (layer.cfg.gpu_resident_experts == layer.cfg.num_experts) return true;
    auto* pool = layer.global_pool.get();
    if (!pool || layer.pool_layer_index < 0 || pool->prefill_active) return false;
    if (layer.cfg.top_k > cuda_ops::kMoeAsyncMaxK) return false;
    if (!ctx) return pool->l1_slots > 0 && pool->d_slot_map.data != nullptr;
    return ctx->cpu_moe_q8() && !ctx->moe_route_trace && pool->ensure_async_ring(*ctx);
}

static bool all_experts_graph_eligible(CudaContext* ctx, const std::vector<CudaSparseMoELayer>& layers) {
    return std::all_of(layers.begin(), layers.end(), [&](const auto& layer) {
        return moe_layer_graph_eligible(ctx, layer);
    });
}

static auto resident_graph_prefix(const MiniGraph& graph, const std::vector<CudaSparseMoELayer>& layers,
                                  CudaIRWorkspace* ws = nullptr) {
    return find_cuda_graph_prefix(graph, [&](const IRNode& node) {
        if (static_cast<size_t>(node.layer_index) >= layers.size() ||
            layers[node.layer_index].cfg.hidden_size != node.output_cols)
            throw std::invalid_argument("Invalid CUDA MoE graph layer");
        const auto& cfg = layers[node.layer_index].cfg;
        return cfg.gpu_resident_experts == cfg.num_experts;
    }, [&](int cut, int boundary) {
        return ws ? ws->can_split(cut, boundary) : cuda_ir_can_split(graph, cut, boundary);
    });
}

bool CudaModelWeights::recommended_cuda_graph() const {
    if (CudaTrunkPolicy::from(config()).is_layered()) return recommend_cuda_graph_ && !streams_weights();
    return recommend_cuda_graph_ && (!streams_weights() || resident_graph_prefix(fused_ir(), moe_layers()).has_value());
}

static void embed_tokens(CudaContext& ctx, const Tensor& table, const Tensor& ids, Tensor& hidden,
                         int rows, int width, float scale, int* invalid_token = nullptr) {
    cuda_ops::embed_lookup_f32(table.ptr(), table.dtype, ids.ptr<int32_t>(), hidden.ptr<float>(),
                               rows, width, static_cast<int>(table.shape[0]), ctx.stream(), invalid_token);
    if (table.hadamard_block) {
        cuda_ops::blockwise_hadamard_f32(hidden.ptr<float>(), table.hadamard_signs, hidden.ptr<float>(),
                                         rows, width, table.hadamard_block, ctx.stream(), true);
    }
    if (scale != 1.0f) cuda_ops::scale_f32(hidden.ptr<float>(), rows * width, scale, ctx.stream());
}

static bool run_forward_token_step_cuda(
    CudaContext& ctx, const HybridModelConfig& cfg,
    const Tensor& tok_embeddings, const MiniGraph& ir, CudaIRWorkspace& ws,
    Tensor& hidden_buf, Tensor& logits_buf, Tensor& tok_id_dev, Tensor& pos_dev, Tensor& kv_len_dev, int* invalid_token,
    const std::vector<CudaDenseGQALayer>& dense_layers,
    const std::vector<CudaGatedDeltaNetLayer>& gdn_layers,
    const std::vector<CudaKvView>& kv_states, const std::vector<CudaGdnState>& gdn_states,
    const std::vector<CudaSparseMoELayer>& moe_layers,
    const CudaSessionManager& sessions, bool& capture_failed,
    CudaGraphExec& decode_graph, bool& graph_captured, bool& graph_fused_flag, bool& graph_has_argmax,
    int& graph_split_bucket, int& graph_prefix_cut,
    int pos, bool use_fused, bool use_graph, bool with_argmax, bool first_step = true,
    OpTrace* trace = nullptr, CudaOpTimer* timer = nullptr, int rope_offset = 0, int kv_end = 0) {
    const CudaIRVision vision{nullptr, rope_offset, {}, 0};
    ws.dsa_keys = &sessions.dsa_keys();
    int H = static_cast<int>(hidden_buf.shape[0]);

    auto run_body = [&](bool graph_mode) {
        embed_tokens(ctx, tok_embeddings, tok_id_dev, hidden_buf, 1, H, cfg.embed_scale, invalid_token);
        int* p_dev = graph_mode ? pos_dev.ptr<int>() : nullptr;
        int* kl_dev = graph_mode ? kv_len_dev.ptr<int>() : nullptr;
        if (timer) {
            execute_ir_graph_cuda<true>(ir, ws, ctx, hidden_buf, tok_id_dev, logits_buf, 1, pos, pos, p_dev, kl_dev,
                                        dense_layers, gdn_layers, kv_states, gdn_states, moe_layers, use_fused, trace, timer,
                                        nullptr, true, false, nullptr, nullptr, nullptr, nullptr, vision);
        } else {
            execute_ir_graph_cuda(ir, ws, ctx, hidden_buf, tok_id_dev, logits_buf, 1, pos, pos, p_dev, kl_dev,
                                  dense_layers, gdn_layers, kv_states, gdn_states, moe_layers, use_fused,
                                  nullptr, nullptr, nullptr, true, false, nullptr, nullptr, nullptr, nullptr, vision);
        }
        if (with_argmax) {
            decode_argmax(ctx, logits_buf, tok_id_dev, cfg.vocab_size, p_dev, kl_dev);
        }
    };

    const auto capture = [&](const auto& body) {
        try {
            sessions.require_cuda_graph_headroom(ctx, decode_graph, pos, kv_end);
            decode_graph.capture(ctx.stream(), body);
            return true;
        } catch (const std::runtime_error& error) {
#ifdef FUSIONRT_HAS_NVRTC
            cuda_jit::require_jit_stream_healthy(ctx.stream(), "CUDA decode graph capture");
            if (dynamic_cast<const cuda_jit::JitCaptureRejected*>(&error)) ws.decode_jit = nullptr;
#endif
            decode_graph.reset();
            graph_captured = false;
            capture_failed = true;
            std::clog << "CUDA Graph capture failed, using eager: " << error.what() << '\n';
            run_body(false);
            return false;
        }
    };

    use_graph &= !capture_failed;
    const bool all_resident = all_experts_resident(moe_layers);
    const bool async_graph = !all_resident && !timer && !trace && all_experts_graph_eligible(&ctx, moe_layers);
    if (use_graph && !(ws.weights && ws.weights->streams_weights()) && (all_resident || async_graph)) {
        // The generation graph advances both counters after it writes the next token.
        if (first_step || !with_argmax || !graph_captured || graph_prefix_cut != 0) {
            int kv_len = pos + 1;
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(pos_dev.ptr(), &pos, sizeof(int), cudaMemcpyHostToDevice, ctx.stream()));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(kv_len_dev.ptr(), &kv_len, sizeof(int), cudaMemcpyHostToDevice, ctx.stream()));
        }
        const int bucket = decode_split_bucket(ctx, cfg.dense, 1, pos + 1, use_fused);
        const bool recapture = !graph_captured || graph_fused_flag != use_fused || graph_has_argmax != with_argmax ||
            graph_split_bucket != bucket || graph_prefix_cut != 0;
        if (recapture) {
            if (!capture([&] { run_body(true); })) return false;
            graph_captured = true;
            graph_fused_flag = use_fused;
            graph_has_argmax = with_argmax;
            graph_split_bucket = bucket;
            graph_prefix_cut = 0;
        }
        if (async_graph && ws.weights) {
            for (const auto& p : ws.weights->moe_pools()) {
                if (p) p->begin_async_step(ctx, ctx.stream());
            }
        }
        decode_graph.launch(ctx.stream());
        // Replays skip the host MoE dispatch, so account their fully resident
        // routes here (the capture body already counted the first step).
        if (!recapture && all_resident && ctx.moe_route_counters) {
            for (const auto& node : ir.nodes) {
                if (!node.alive || node.op != OpKind::MOE_FFN_BLOCK) continue;
                const int k = moe_layers[node.layer_index].cfg.top_k;
                ctx.moe_route_counters->total += k;
                ctx.moe_route_counters->vram += k;
            }
        }
        return true;
    }
    if (use_graph && !timer) {
        if (const auto prefix = resident_graph_prefix(ir, moe_layers, &ws)) {
            const auto [cut, boundary] = *prefix;
            const int kv_len = pos + 1;
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(pos_dev.ptr(), &pos, sizeof(pos), cudaMemcpyHostToDevice, ctx.stream()));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(kv_len_dev.ptr(), &kv_len, sizeof(kv_len), cudaMemcpyHostToDevice, ctx.stream()));
            const int bucket = decode_split_bucket(ctx, cfg.dense, 1, kv_len, use_fused);
            const bool recapture = !graph_captured || graph_fused_flag != use_fused || graph_has_argmax != with_argmax ||
                graph_split_bucket != bucket || graph_prefix_cut != cut;
            if (recapture) {
                const CudaIRSegment captured{0, cut, ir.input_value, boundary, &hidden_buf};
                if (!capture([&] {
                    embed_tokens(ctx, tok_embeddings, tok_id_dev, hidden_buf, 1, H, cfg.embed_scale, invalid_token);
                    execute_ir_graph_cuda(ir, ws, ctx, hidden_buf, tok_id_dev, logits_buf, 1, pos, pos,
                        pos_dev.ptr<int>(), kv_len_dev.ptr<int>(), dense_layers, gdn_layers, kv_states, gdn_states,
                        moe_layers, use_fused, nullptr, nullptr, nullptr, false, false, &captured, nullptr, nullptr, nullptr, vision);
                })) return false;
                graph_captured = true;
                graph_fused_flag = use_fused;
                graph_has_argmax = with_argmax;
                graph_split_bucket = bucket;
                graph_prefix_cut = cut;
            }
            if (!recapture && ctx.moe_route_counters) {
                for (int i = 0; i < cut; ++i) {
                    const auto& node = ir.nodes[i];
                    if (!node.alive || node.op != OpKind::MOE_FFN_BLOCK) continue;
                    const int k = moe_layers[node.layer_index].cfg.top_k;
                    ctx.moe_route_counters->total += k;
                    ctx.moe_route_counters->vram += k;
                }
            }
            if (ctx.moe_timing) {
                for (int i = 0; i < cut; ++i) {
                    const auto& node = ir.nodes[i];
                    if (node.alive && node.op == OpKind::MOE_FFN_BLOCK)
                        ctx.moe_timing->layer(node.layer_index).hot += moe_layers[node.layer_index].cfg.top_k;
                }
            }
            decode_graph.launch(ctx.stream());
            const CudaIRSegment eager{cut, static_cast<int>(ir.nodes.size()), boundary};
            execute_ir_graph_cuda(ir, ws, ctx, hidden_buf, tok_id_dev, logits_buf, 1, pos, pos, nullptr, nullptr,
                dense_layers, gdn_layers, kv_states, gdn_states, moe_layers, use_fused,
                nullptr, nullptr, nullptr, true, false, &eager, nullptr, nullptr, nullptr, vision);
            if (with_argmax) decode_argmax(ctx, logits_buf, tok_id_dev, cfg.vocab_size);
            return true;
        }
    }
    run_body(false);
    return false;
}

int CudaExecutor::prefill_batch_limit(CudaContext& ctx, bool verify) const {
    return prefill_workspace(ctx, verify, ctx.prefill_batch()).rows;
}

CudaExecutor::PrefillWorkspace CudaExecutor::prefill_workspace(CudaContext& ctx, bool verify,
                                                              int row_limit, size_t resident_bytes) const {
    const auto& d = weights_.config().dense;
    const auto& g = weights_.config().gdn;
    const int q = d.num_attention_heads * d.head_dim;
    const int kv = d.num_key_value_heads * d.head_dim;
    int64_t dense_extra = std::max<int64_t>(3LL * d.intermediate_size, 4LL * q + 2LL * kv);
    if (d.mla.latent_rank > 0) {
        const int64_t heads = d.num_attention_heads;
        dense_extra = std::max<int64_t>(dense_extra, q + d.mla.latent_width() + 2LL * d.mla.query_rank +
            heads * (d.mla.latent_width() + d.mla.latent_rank + d.mla.value_dim));
    }
    if (weights_.config().model_architecture == "gemma4") {
        for (const auto& layer : weights_.dense_layers()) {
            const auto& a = layer.cfg;
            dense_extra = std::max({dense_extra, int64_t{3} * a.intermediate_size,
                (int64_t{4} * a.num_attention_heads + int64_t{2} * a.num_key_value_heads) * a.head_dim});
        }
    }
    const auto& arena = ctx.scratch_arena();
    const size_t space = arena.capacity() - arena.used();
    if (resident_bytes > space) return {1, 0};
    const size_t available = space - resident_bytes;
    int rows = std::min(row_limit, d.max_seq_len);
    const auto trunk = CudaTrunkPolicy::from(weights_.config());
    const bool layered = trunk.is_layered();
    for (; rows > 1; rows /= 2) {
        const size_t layer_rows = static_cast<size_t>(rows);
        const auto physical = cuda_prefill_rows(layer_rows, layered && !verify);
        const size_t sub_rows = physical.attention;
        const size_t dense = dense_extra * sub_rows;
        size_t recurrent = 0;
        if (!weights_.gdn_layers().empty()) {
            const int recurrent_cols = 2 * g.num_k_heads * g.head_k_dim + 3 * g.num_v_heads * g.head_v_dim +
                                       2 * g.num_v_heads;
            recurrent = std::max(3 * g.intermediate_size * sub_rows, recurrent_cols * sub_rows +
                cuda_ops::gated_deltanet_prefill_scratch_floats(static_cast<int>(sub_rows), g.num_k_heads, g.num_v_heads,
                                                              g.head_k_dim, g.head_v_dim));
        }
        const size_t ple_w = weights_.has_per_layer_embeddings() ?
            static_cast<size_t>(weights_.per_layer_embedding_width()) :
            static_cast<size_t>(weights_.layered_ple_width());
        size_t live = 0;
        constexpr size_t moe_grouped_floor = size_t{56} << 20;
        if (layered) {
            const auto residual_streams = static_cast<size_t>(trunk.layered_residual_streams);
            const size_t trunk_scratch = ((physical.hidden_copies + residual_streams) * d.hidden_size +
                ple_w + residual_streams) * layer_rows + static_cast<size_t>(d.hidden_size) * sub_rows;
            const size_t moe_layer = (2 * static_cast<size_t>(d.hidden_size) + weights_.config().moe.num_experts +
                3 * weights_.config().moe.top_k + 3 * weights_.config().moe.shared_intermediate_size) *
                physical.experts;
            // Layer embeddings keep key_raw, key, query and value together.
            const size_t ple = ple_w ? (3 * residual_streams + 1) * d.hidden_size * sub_rows : 0;
            const size_t sub_layer = std::max({dense, recurrent, ple});
            live = (trunk_scratch + std::max(sub_layer, moe_layer + moe_grouped_floor / sizeof(float))) * sizeof(float);
        } else {
            const size_t moe = weights_.moe_layers().empty() ? 0 :
                (4 * static_cast<size_t>(d.hidden_size) + weights_.config().moe.num_experts + 2 * weights_.config().moe.top_k +
                 3 * weights_.config().moe.shared_intermediate_size) * layer_rows +
                static_cast<size_t>(weights_.config().moe.top_k) * weights_.config().moe.intermediate_size;
            const auto layer = std::max({dense, recurrent, moe});
            const size_t ple = ple_w * layer_rows;
            live = std::max((kPrefillCarrySlots + 2) * d.hidden_size * layer_rows + layer + ple,
                            d.hidden_size * layer_rows + 3 * ple) * sizeof(float);
        }
        const size_t verify_logits = verify ? layer_rows * weights_.config().vocab_size * sizeof(float) : 0;
        const size_t nextn_cols = layered
            ? static_cast<size_t>(trunk.layered_residual_streams) * d.hidden_size
            : static_cast<size_t>(d.hidden_size);
        const size_t nextn = capture_mtp_hidden_
            ? ((layered && !verify) ? size_t{1} : (layer_rows + 1)) * nextn_cols * sizeof(float)
            : 0;
        const size_t required = live + verify_logits + nextn + 64 * 1024;
        if (required <= available) {
            // The QSA/HC trunk planner already counted room for grouped kernels.
            return {rows, available - required + (layered ? moe_grouped_floor : 0)};
        }
    }
    return {rows, 0};
}

void CudaExecutor::validate_input_embeddings(std::span<const InputEmbedding> spans, size_t tokens) const {
    const auto& cfg = weights_.config();
    const auto width = weights_.embeddings().shape[1];
    size_t end = 0;
    for (const auto& span : spans) {
        const auto& t = span.rows;
        if (span.start < 0 || static_cast<size_t>(span.start) < end || static_cast<size_t>(span.start) >= tokens ||
            t.ndim != 2 || t.shape[1] != width || t.shape[0] <= 0 ||
            static_cast<uint64_t>(t.shape[0]) > tokens - span.start ||
            t.dtype != DType::F32 || t.backend != Backend::CUDA || !t.data || !t.is_contiguous()) {
            throw std::invalid_argument("Invalid CUDA input embedding range or shape");
        }
        if (span.grid_width || span.grid_height || !span.deepstack.empty()) {
            const auto& sections = cfg.dense.mrope_sections;
            if (span.grid_width <= 0 || span.grid_height <= 0 ||
                int64_t{span.grid_width} * span.grid_height != t.shape[0] ||
                (!sections[0] && !sections[1] && !sections[2]) ||
                span.deepstack.size() != static_cast<size_t>(cfg.deepstack_layers))
                throw std::invalid_argument("Image grid or DeepStack does not match the text model");
            for (const auto& feature : span.deepstack) {
                if (feature.ndim != 2 || feature.shape[0] != t.shape[0] || feature.shape[1] != width ||
                    feature.dtype != DType::F32 || feature.backend != Backend::CUDA || !feature.data || !feature.is_contiguous())
                    throw std::invalid_argument("Invalid CUDA DeepStack embedding shape");
            }
        }
        end = static_cast<size_t>(span.start) + static_cast<size_t>(t.shape[0]);
    }
}

std::vector<CudaPrefixImage> CudaExecutor::prefix_images(CudaContext& ctx,
                                                       std::span<const InputEmbedding> spans) const {
    std::vector<CudaPrefixImage> keys;
    keys.reserve(spans.size());
    for (const auto& span : spans) {
        // Hash projected content, not placeholder IDs or CUDA addresses. DeepStack
        // inputs affect the trunk independently of the initial image rows.
        uint64_t hash = UINT64_C(14695981039346656037);
        const auto mix = [&](const Tensor& t) {
            const auto host = ctx.download(t);
            for (const auto byte : host.bytes()) hash = (hash ^ byte) * UINT64_C(1099511628211);
        };
        mix(span.rows);
        for (const auto& t : span.deepstack) mix(t);
        keys.push_back({span.start, span.start + static_cast<int>(span.rows.shape[0]),
                        span.grid_width, span.grid_height, span.bidirectional, hash});
    }
    return keys;
}

struct CudaExecutor::PrefillReplay {
    std::vector<std::unique_ptr<CudaGraphExec>> chunks;
    uint64_t residency = 0;
    int capacity = 0;
    bool enabled = true;
    bool replayed = false;
};

namespace {

struct PrefillRowPrune {
    std::optional<CudaPrefillTail> tail;
    bool compact_last = false;
};

PrefillRowPrune prefill_row_prune(CudaContext& ctx, const CudaModelWeights& weights,
                                 const MiniGraph& ir, bool capture_mtp_hidden) {
    if (capture_mtp_hidden || weights.has_native_mtp() || ctx.moe_route_trace || prof_acc().enabled) return {};
    const auto* setting = std::getenv("FUSIONRT_PREFILL_ROW_PRUNE");
    const std::string_view mode = setting ? setting : "last";
    if (mode != "skip" && mode != "last") return {};
    cudaStreamCaptureStatus status;
    FUSIONRT_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &status));
    if (status != cudaStreamCaptureStatusNone) return {};
    return {plan_cuda_prefill_tail(ir, weights.dense_layers()), mode == "last"};
}

void replace_image_embeddings(CudaContext& ctx, const Tensor& dest, int begin, int rows, int width,
                              std::span<const InputEmbedding> spans) {
    for (const auto& span : spans) {
        const int first = std::max(span.start, begin);
        const int end = std::min(span.start + static_cast<int>(span.rows.shape[0]), begin + rows);
        if (end <= first) continue;
        const auto* src = span.rows.ptr<float>() + static_cast<size_t>(first - span.start) * width;
        auto* dst = dest.ptr<float>() + static_cast<size_t>(first - begin) * width;
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst, src, static_cast<size_t>(end - first) * width * sizeof(float),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
    }
}

}  // namespace

namespace {
constexpr int kWindowPrefillRows = kMoePrefillLayerTileRows;

bool ranked_prompt_ready(const CudaModelWeights& weights) {
    const auto& pools = weights.moe_pools();
    return !pools.empty() && std::ranges::all_of(pools, [](const auto& pool) {
        return pool && pool->preserve_ranks && pool->async_ring && pool->async_ring->device_ranks();
    });
}
}  // namespace

void CudaExecutor::execute_prefill_chunks(CudaContext& ctx, const int32_t* token_ids, int count,
                                         int start_pos, bool use_fused, LayerTrace* layer_trace,
                                         OpTrace* op_trace, bool compute_logits, bool save_prefix_checkpoints,
                                         std::span<const InputEmbedding> inputs_embeds,
                                         const std::atomic_bool* cancel, PrefillReplay* replay, bool allow_row_prune,
                                         int prefix_anchor_tokens, bool* rows_pruned, int rope_offset,
                                         DraftProvider* draft, CudaPrefillProgress* progress) {
    const auto device = ctx.activate();
    if (cancel && cancel->load(std::memory_order_relaxed)) throw CudaPrefillCancelled{};
    apply_device_tuning(ctx);
    const int H = static_cast<int>(weights_.embeddings().shape[1]);
    auto& arena = ctx.scratch_arena();
    auto restore = arena.scoped_rewind();

    ensure_kv(ctx, start_pos, start_pos + count);
    // Multimodal positions live for the entire sweep, even if individual
    // image rows are processed in several physical batches.
    const auto positions = image_rope_positions(start_pos, count, inputs_embeds, rope_offset);
    const auto eager = prefill_workspace(ctx, false, ctx.prefill_batch(), positions.size() * sizeof(positions.front()));
    int capacity = std::min(count, eager.rows);
    const bool gemma_images = !inputs_embeds.empty() && weights_.config().model_architecture == "gemma4";
    if (gemma_images) for (const auto& span : inputs_embeds) {
        if (span.bidirectional && span.rows.shape[0] > capacity)
            throw std::invalid_argument("Gemma 4 image span exceeds the available prefill batch");
    }
    Tensor bounds;
    std::vector<int> image_bounds;
    if (gemma_images && std::any_of(inputs_embeds.begin(), inputs_embeds.end(), [](const auto& span) {
        return span.bidirectional;
    })) {
        bounds = cuda_scratch(ctx, {capacity, 2}, DType::I32);
        image_bounds.resize(static_cast<size_t>(capacity) * 2);
    }
    Tensor rope_positions;
    if (!positions.empty()) {
        rope_positions = cuda_scratch(ctx, {count, 4}, DType::I32);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(rope_positions.ptr(), positions.data(), rope_positions.nbytes(),
                                           cudaMemcpyHostToDevice, ctx.stream()));
    }
    const auto trunk = CudaTrunkPolicy::from(weights_.config());
    const bool layered = trunk.is_layered();
    const int nextn_cols = trunk.draft_seed_columns(H);
    const auto& ir = use_fused ? weights_.fused_ir() : weights_.raw_ir();
    CudaIRWorkspace ws(ir, &weights_);
    ws.dsa_keys = &sessions_.dsa_keys();
    if (!layered && allow_row_prune && compute_logits && !layer_trace && !op_trace && !replay && inputs_embeds.empty() && !rope_offset) {
        const auto prune = prefill_row_prune(ctx, weights_, ir, capture_mtp_hidden_);
        ws.prefill_tail = prune.tail;
        ws.compact_prefill_last = prune.compact_last;
    }
    const auto prefix = !layered && replay && replay->enabled && inputs_embeds.empty() && !rope_offset
        ? resident_graph_prefix(ir, weights_.moe_layers(), &ws) : std::nullopt;
    if (replay) replay->replayed = false;
    if (prefix) {
        const auto residency = sessions_.expert_residency_generation();
        if (replay->capacity != capacity || replay->residency != residency) {
            replay->chunks.clear();
            replay->capacity = capacity;
            replay->residency = residency;
        }
        replay->chunks.resize(1 + (count - 1) / capacity);
    }
    std::unique_ptr<CudaOpTimer> timer;
    if (op_trace) timer = std::make_unique<CudaOpTimer>(ir.nodes.size());
    auto& pa = prof_acc();

    const int end = start_pos + count;
    const auto& pools = weights_.moe_pools();
    CudaExpertPrefillPhase prefill_pool_guard(ctx, pools);
    std::unique_ptr<CudaPromptSuffix> prompt_suffix;
    CudaArena::BorrowedScope borrowed_scratch_scope;
    // A cached system prompt can leave one dense image sweep. Unlike a short
    // text suffix, these rows cannot use the ranked text-only replay path.
    const int minimum = cuda_mmq_prefill_min_rows(ctx);
    const int tail_window_min = std::max(minimum, kWindowPrefillRows / 2);
    const bool image_window = layered && !inputs_embeds.empty() && count >= tail_window_min;
    // Prefer GPU shared-window streaming once multi-pass CPU group sweeps (or
    // a PCIe link faster than host DRAM) beat staying inside one CudaPromptGroup pass.
    const int group_width = CudaPromptGroup::width(H);
    const double cpu_bw = std::max(1.0, ctx.cost_hardware().cpu_q4_gemv_gbps);
    const double pcie_bw = std::max(1.0, ctx.cost_hardware().pcie_h2d_gbps);
    const int cpu_passes = group_width > 0 ? (1 + (count - 1) / group_width) : 2;
    const bool shared_text_window = inputs_embeds.empty() && !rope_offset &&
        (!layered || (cpu_passes > 1) || (pcie_bw > cpu_bw)) && count >= minimum &&
        !pools.empty() && std::ranges::all_of(pools, [](const auto& p) { return p && p->readonly_cache; });
    const bool allow_prefill_windows = (count >= kWindowPrefillRows || image_window || shared_text_window) &&
        !ctx.moe_route_trace && (!cancel || !cancel->load(std::memory_order_relaxed));
    const bool ranked_chunks = layered && use_fused && !allow_prefill_windows && !sizing_workspace_ &&
        !ctx.moe_route_trace && !replay && inputs_embeds.empty() && !rope_offset && !layer_trace && !op_trace &&
        ranked_prompt_ready(weights_);
    const bool group_prompt = ranked_chunks && !capture_mtp_hidden_ && !pa.enabled &&
        capacity >= 2 * CudaPromptGroup::tile && (!draft || draft->window_size() >= count) &&
        CudaPromptGroup::supported(ctx, weights_);
    PromptReadAhead read_ahead;
    const bool prefetch_short_prompt = group_prompt ||
        (!allow_prefill_windows && !sizing_workspace_ && !ctx.moe_route_trace && !replay && !weights_.moe_pools().empty());
    if (prefetch_short_prompt && start_pos == 0 && count >= CudaPromptGroup::base_rows)
        read_ahead.start(weights_);
    if (ranked_chunks)
        capacity = std::min(capacity, group_prompt ? CudaPromptGroup::width(H) : qwen4_prefill::kMixedRows);
    std::span<const CudaSparseMoELayer> ordered_layers;
    if (allow_prefill_windows && use_fused && !prefix && !ws.prefill_tail) {
        // The eager graph must visit the complete routed layer sequence once
        // per chunk. A graph segment or reordered graph cannot borrow it.
        const auto& routed = weights_.moe_layers();
        size_t seen = 0;
        if (layered) {
            if (!weights_.has_native_mtp()) ordered_layers = routed;
        } else {
            const bool ordered_ir = std::ranges::all_of(ir.nodes, [&](const auto& node) {
                return !node.alive || node.op != OpKind::MOE_FFN_BLOCK || node.layer_index == static_cast<int>(seen++);
            }) && seen > 0 && seen <= routed.size();
            if (ordered_ir) ordered_layers = std::span(routed).first(seen);
        }
    }
    // Keep the nearest page boundaries and space earlier ones further apart, plus any pinned prefix anchor.
    // When elastic PCIe streaming is active, avoid splitting the tail into 4 extra chunks that each re-stream L2.
    constexpr std::array full_page_offsets{15, 7, 3, 1, 0};
    const bool lean_checkpoints = !weights_.moe_pools().empty() && (inputs_embeds.empty() || image_window);
    size_t next_checkpoint = lean_checkpoints ? (full_page_offsets.size() - 2) : 0;
    const auto safe_boundary = [&](int pos) {
        for (const auto& span : inputs_embeds) {
            const int first = start_pos + span.start;
            if (pos <= first) break;
            if (pos < first + span.rows.shape[0]) return first;
        }
        return pos;
    };
    if (safe_boundary(prefix_anchor_tokens) != prefix_anchor_tokens) prefix_anchor_tokens = 0;
    const int last_page_boundary = ((end - 1) / kKvPageTokens) * kKvPageTokens;
    // If the last image ends in the final page, keep one checkpoint that still
    // covers it when chat replay changes the prompt's trailing text/template.
    const int image_end = inputs_embeds.empty() ? 0 :
        start_pos + inputs_embeds.back().start + static_cast<int>(inputs_embeds.back().rows.shape[0]);
    const auto checkpoint_after = [&](int position, size_t& cursor) {
        if (!save_prefix_checkpoints) return end;
        int extra = end;
        if (prefix_anchor_tokens > position) extra = std::min(extra, prefix_anchor_tokens);
        if (image_end > position && image_end > last_page_boundary) extra = std::min(extra, image_end);
        while (cursor < full_page_offsets.size()) {
            const int boundary = safe_boundary(last_page_boundary - full_page_offsets[cursor] * kKvPageTokens);
            // In lean MoE offload mode, skip splits on short prompts (< 512 tokens), near-tail
            // page splits (< 512 tokens from end), and redundant splits before an explicit prefix
            // anchor so we never multiply full-table PCIe sweeps or CPU cold-expert scans.
            if (boundary <= position ||
                (lean_checkpoints && (count < 512 || (end - boundary) < 512 || extra < end))) {
                ++cursor;
                continue;
            }
            if (extra < boundary) return extra;
            // In lean mode keep just one near-tail checkpoint (offset 1 or 0) so we do not
            // split the tail into multiple chunks while still covering history rewrites.
            cursor = lean_checkpoints ? full_page_offsets.size() : (cursor + 1);
            return boundary;
        }
        return extra;
    };
    const auto rows_before = [&](int begin, int boundary, int limit) {
        const int position = start_pos + begin;
        int rows = std::min(limit, std::min(end, boundary) - position);
        if (bounds.data) for (const auto& span : inputs_embeds) {
            if (!span.bidirectional || span.start < begin || span.start >= begin + rows) continue;
            const int span_end = span.start + static_cast<int>(span.rows.shape[0]);
            if (span_end > begin + rows) rows = span.start == begin ? span_end - begin : span.start - begin;
        }
        return rows;
    };
    int checkpoint = checkpoint_after(start_pos, next_checkpoint);
    const auto grouped_rows_fit = [&](int limit, int layer_tile) {
        size_t cursor = next_checkpoint;
        int boundary = checkpoint;
        for (int begin = 0; begin < count;) {
            if (!layer_tile && begin > 0 && count - begin < tail_window_min) break;
            const int rows = rows_before(begin, boundary, limit);
            int tile = rows;
            if (layer_tile) tile = std::min(rows, layer_tile);
            else if (layered && rows > kMoePrefillUntiledRows) tile = kMoePrefillLayerTileRows;
            if (tile < minimum || (rows % tile && rows % tile < minimum)) return false;
            begin += rows;
            if (start_pos + begin == boundary && boundary < end) boundary = checkpoint_after(boundary, cursor);
        }
        return true;
    };

    std::vector<CudaIRSegment> layer_plan;
    int layer_tile = 0;
    bool pool_entered = false;
    const int logical_rows = std::min({count, ctx.prefill_batch(), weights_.config().dense.max_seq_len});
    // A ranked sweep also needs grouped projection and residual storage. The
    // eager row limit alone can fit the input while the live tensors overflow.
    if (layered && !ordered_layers.empty() &&
        (count > capacity || (ranked_prompt_ready(weights_) && !sizing_workspace_)) && !capture_mtp_hidden_ &&
        !layer_trace && !op_trace && !rope_offset && !replay &&
        (inputs_embeds.empty() || (image_window && !gemma_images && image_end == end))) {
        // Borrow a contiguous slice of the MoE L1 tail as transient prefill scratch so long prompts
        // execute in a single cold-expert sweep instead of streaming cold weights once per 4K chunk.
        const int max_single_rows = std::min({count, weights_.config().dense.max_seq_len, 24576});
        const int baseline_rows = (count <= max_single_rows) ? count : ((count + 1) / 2 <= max_single_rows ? (count + 1) / 2 : max_single_rows);
        // A wider sweep changes only the storage lifetime across layers. Keep
        // the exact 1024-row trunk tiles and all checkpoint boundaries. If the
        // GPU pool cannot lend enough consecutive slots, retry the original plan.
        const bool has_mmq_moe = std::ranges::any_of(weights_.moe_layers(), [](const auto& ml) {
            return ml.gpu_gate_up_w.data != nullptr && !cuda_ops::native_fp4_moe(ml.gpu_gate_up_w.dtype);
        });
        const auto try_sweep_impl = [&](int target_rows, bool include_qsa_dequant, bool include_moe_chunk) {
            const auto& d = weights_.config().dense;
            const auto& g = weights_.config().gdn;
            const auto physical = cuda_prefill_rows(static_cast<size_t>(target_rows), true);
            const size_t sub_rows = physical.attention;
            const size_t residual_streams = static_cast<size_t>(trunk.layered_residual_streams);
            const size_t ple_w = weights_.has_per_layer_embeddings()
                ? static_cast<size_t>(weights_.per_layer_embedding_width())
                : static_cast<size_t>(weights_.layered_ple_width());
            const size_t res_hc_bytes = detail::checked_align_up(
                residual_streams * static_cast<size_t>(d.hidden_size) * static_cast<size_t>(target_rows) * sizeof(float),
                size_t{256});
            const size_t carry_bytes =
                (physical.hidden_copies * d.hidden_size + ple_w + residual_streams + 1) *
                static_cast<size_t>(target_rows) * sizeof(float);
            const size_t draft_rows = draft
                ? static_cast<size_t>(std::min(target_rows, draft->window_size() > 0 ? draft->window_size() : target_rows))
                : 0;
            const size_t draft_bytes = draft_rows * 6 * static_cast<size_t>(d.hidden_size) * sizeof(float);
            const int64_t q_w = int64_t{d.num_attention_heads} * d.head_dim;
            const int64_t kv_w = int64_t{d.num_key_value_heads} * d.head_dim;
            // Gated QSA attention keeps q_full (2*q_w), q_split, gate_split, attn_raw,
            // k/v and indexer Q live simultaneously during packed-cell QSA execution.
            const int64_t attn_live = weights_.config().qwen4exp.enabled()
                ? 6LL * q_w + 2LL * kv_w : 4LL * q_w + 2LL * kv_w;
            const size_t dense_sub = static_cast<size_t>(std::max<int64_t>(3LL * d.intermediate_size, attn_live)) * sub_rows;
            size_t rec_sub = 0;
            if (!weights_.gdn_layers().empty()) {
                const int rec_cols = 2 * g.num_k_heads * g.head_k_dim + 3 * g.num_v_heads * g.head_v_dim + 2 * g.num_v_heads;
                rec_sub = std::max(3 * static_cast<size_t>(g.intermediate_size) * sub_rows,
                    static_cast<size_t>(rec_cols) * sub_rows +
                    cuda_ops::gated_deltanet_prefill_scratch_floats(static_cast<int>(sub_rows), g.num_k_heads, g.num_v_heads,
                                                                  g.head_k_dim, g.head_v_dim));
            }
            constexpr size_t kBorrowedGroupedFloor = size_t{88} << 20;
            const size_t moe_sub = (2 * static_cast<size_t>(d.hidden_size) + weights_.config().moe.num_experts +
                3 * weights_.config().moe.top_k + 3 * weights_.config().moe.shared_intermediate_size) * physical.experts;
            // Non-FP4 grouped MMQ (reserve_moe_window_chunk) achieves peak throughput
            // with full down_columns (128) and wave-tiled full-width gate/up passes.
            size_t moe_chunk_bytes = 0;
            if (include_moe_chunk && has_mmq_moe && target_rows > static_cast<int>(sub_rows) &&
                weights_.config().moe.top_k > 0 && weights_.config().moe.intermediate_size > 0 &&
                (d.hidden_size % 32 == 0) && (weights_.config().moe.intermediate_size % 32 == 0)) {
                const size_t routes = static_cast<size_t>(target_rows) * static_cast<size_t>(weights_.config().moe.top_k);
                const size_t act_q8 = routes * row_nbytes(DType::Q8_1, weights_.config().moe.intermediate_size);
                const size_t meta = routes * (sizeof(int32_t) * 2 + sizeof(float)) + (4ULL << 20);
                const size_t keep = sub_rows * static_cast<size_t>(d.hidden_size) * 2 * sizeof(float) + 512;
                const size_t down_ws = std::min(static_cast<size_t>(d.hidden_size), size_t{128}) *
                                       routes * sizeof(float);
                moe_chunk_bytes = act_q8 + meta + keep + down_ws;
            }
            const size_t qsa_f16_headroom = include_qsa_dequant
                ? qwen4_prefill::qsa_dequant_scratch_bytes(
                      weights_.config().qwen4exp.enabled(), weights_.config().qwen4exp.qsa_top_k,
                      ctx.kv_dtype(), start_pos + count,
                      d.num_attention_heads, d.num_key_value_heads, d.head_dim)
                : 0;
            const size_t sub_bytes =
                static_cast<size_t>(d.hidden_size) * sub_rows * sizeof(float) +
                std::max({dense_sub * sizeof(float) + qsa_f16_headroom,
                          rec_sub * sizeof(float),
                          moe_sub * sizeof(float) + kBorrowedGroupedFloor,
                          moe_chunk_bytes});
            const size_t need_scratch = detail::checked_align_up(carry_bytes + draft_bytes + sub_bytes + (16ULL << 20), size_t{256});
            const int saved_checkpoint = checkpoint;
            const size_t saved_next_cp = next_checkpoint;
            if (lean_checkpoints && count <= target_rows) {
                checkpoint = single_sweep_checkpoint(start_pos, end, prefix_anchor_tokens, save_prefix_checkpoints);
                next_checkpoint = full_page_offsets.size();
            }
            const bool rows_ok = grouped_rows_fit(target_rows, 0);
            if (rows_ok && prefill_pool_guard.enter(count, true, ordered_layers, kBorrowedGroupedFloor, true,
                                                    need_scratch, res_hc_bytes, target_rows <= kMoePrefillUntiledRows) &&
                prefill_pool_guard.borrowed_scratch() != nullptr) {
                // Only the final unreserved tile after an explicit checkpoint
                // can share this sweep. Leave the live logits row untouched.
                const int suffix_rows = end - checkpoint;
                if (target_rows == count && start_pos == 0 && use_fused && !compute_logits && !sizing_workspace_ &&
                    !pa.enabled && !qwen4_prefill::enabled() && save_prefix_checkpoints &&
                    checkpoint == prefix_anchor_tokens && checkpoint > kMoePrefillUntiledRows &&
                    suffix_rows >= std::max(qwen4_prefill::kCheckpointRows, minimum) &&
                    suffix_rows <= CudaPromptSuffix::max_rows &&
                    prefill_pool_guard.borrowed_aux_scratch() &&
                    (draft ? draft->window_size() > suffix_rows : !capture_mtp_hidden_))
                    prompt_suffix = CudaPromptSuffix::prepare(ctx, weights_, sessions_,
                        {token_ids + checkpoint, static_cast<size_t>(suffix_rows)}, draft != nullptr);
                borrowed_scratch_scope.attach(ctx.scratch_arena(), prefill_pool_guard.borrowed_scratch(),
                                              prefill_pool_guard.borrowed_scratch_bytes());
                capacity = target_rows;
                pool_entered = true;
                std::clog << "MoE single-sweep prefill: logical_rows=" << capacity
                          << " borrowed_scratch_mib=" << (prefill_pool_guard.borrowed_scratch_bytes() >> 20)
                          << " borrowed_aux_mib=" << (prefill_pool_guard.borrowed_aux_scratch_bytes() >> 20) << '\n';
            } else {
                checkpoint = saved_checkpoint;
                next_checkpoint = saved_next_cp;
            }
            return pool_entered;
        };
        const auto try_sweep = [&](int target_rows) { return try_sweep_impl(target_rows, true, true); };
        if (weights_.config().qwen4exp.enabled() && ctx.kv_dtype() != DType::F32 &&
            (checkpoint == end || (lean_checkpoints && start_pos == 0)) &&
            (prefix_anchor_tokens <= start_pos || prefix_anchor_tokens >= end)) {
            const int suffix = !draft ? 0 : draft->window_size() > 0 ? draft->window_size() : -1;
            qwen4_prefill::try_wider_sweep(count, baseline_rows, kMoePrefillUbatchMax,
                kMoePrefillLayerTileRows, kMoePrefillUntiledRows, suffix, try_sweep);
        }
        if (!pool_entered) try_sweep(baseline_rows);
        // At extreme context lengths (512K-1M) or tight VRAM, drop optional flat QSA
        // dequant headroom and single-pass MMQ chunk workspace before shrinking sweep rows.
        if (!pool_entered) try_sweep_impl(baseline_rows, false, true);
        if (!pool_entered) try_sweep_impl(baseline_rows, false, false);
        if (!pool_entered && baseline_rows > capacity) {
            constexpr int tile = kMoePrefillLayerTileRows;
            int target = ((baseline_rows - 1) / tile) * tile;
            while (target > capacity && !pool_entered) {
                if (try_sweep(target) || try_sweep_impl(target, false, true) ||
                    try_sweep_impl(target, false, false)) break;
                const int step = std::max(tile, ((target / 4) / tile) * tile);
                target -= step;
            }
        }
    }
    if (!pool_entered && !layered && !ordered_layers.empty() && std::max(count, logical_rows) > capacity &&
        !capture_mtp_hidden_ && !layer_trace && !op_trace && inputs_embeds.empty() && !rope_offset) {
        layer_plan = plan_cuda_layer_prefill(ws);
        if (!layer_plan.empty()) {
            const int target_tile = std::min(eager.rows, kMoePrefillLayerTileRows);
            const int wide_cap = std::min({count, weights_.config().dense.max_seq_len, 32768});
            if (wide_cap > logical_rows && target_tile >= minimum) {
                constexpr size_t kBorrowedGroupedFloor = size_t{88} << 20;
                const auto try_layer_sweep = [&](int target_rows) {
                    const size_t need_scratch = cuda_layer_prefill_scratch_bytes(
                        weights_, target_rows, target_tile, kBorrowedGroupedFloor);
                    const int saved_cp = checkpoint;
                    const size_t saved_next_cp = next_checkpoint;
                    if (lean_checkpoints && count <= target_rows) {
                        checkpoint = single_sweep_checkpoint(start_pos, end, prefix_anchor_tokens, save_prefix_checkpoints);
                        next_checkpoint = full_page_offsets.size();
                    }
                    if (grouped_rows_fit(target_rows, target_tile) &&
                        prefill_pool_guard.enter(count, true, ordered_layers, kBorrowedGroupedFloor, true,
                                                 need_scratch, 0, false) &&
                        prefill_pool_guard.borrowed_scratch() != nullptr) {
                        borrowed_scratch_scope.attach(ctx.scratch_arena(), prefill_pool_guard.borrowed_scratch(),
                                                      prefill_pool_guard.borrowed_scratch_bytes());
                        capacity = target_rows;
                        layer_tile = target_tile;
                        pool_entered = true;
                        std::clog << "MoE layer-major single-sweep prefill: logical_rows=" << capacity
                                  << " tile_rows=" << layer_tile
                                  << " borrowed_scratch_mib=" << (prefill_pool_guard.borrowed_scratch_bytes() >> 20)
                                  << '\n';
                        return true;
                    }
                    checkpoint = saved_cp;
                    next_checkpoint = saved_next_cp;
                    return false;
                };
                const int passes = (count + wide_cap - 1) / wide_cap;
                const int balanced = static_cast<int>(
                    ((static_cast<int64_t>(count) + passes - 1) / passes + target_tile - 1) /
                    target_tile * target_tile);
                int target = count <= wide_cap ? count : std::min(wide_cap, balanced);
                while (target > logical_rows && !pool_entered) {
                    if (try_layer_sweep(target)) break;
                    const int step = std::max(target_tile, ((target / 4) / target_tile) * target_tile);
                    target = ((target - step) / target_tile) * target_tile;
                }
            }
            if (!pool_entered && logical_rows > capacity) {
                // Hold one logical residual and its IDs; the ordinary IR work buffers
                // are budgeted for a physical tile and reused across the whole graph.
                const size_t frame_bytes = static_cast<size_t>(logical_rows) * (H * sizeof(float) + sizeof(int32_t)) + 512;
                const auto tiled = prefill_workspace(ctx, false, target_tile, frame_bytes);
                if (grouped_rows_fit(logical_rows, tiled.rows) &&
                    prefill_pool_guard.enter(count, true, ordered_layers, tiled.grouped_bytes, true, 0, 0, false)) {
                    capacity = logical_rows;
                    layer_tile = tiled.rows;
                    pool_entered = true;
                    std::clog << "MoE layer-major prefill: logical_rows=" << capacity << " tile_rows=" << layer_tile << '\n';
                }
            }
        }
    }
    Tensor ids = cuda_scratch(ctx, {capacity}, DType::I32);
    Tensor hidden = cuda_scratch(ctx, {capacity, H});
    const auto nextn_rows = capture_mtp_hidden_ ? cuda_scratch(ctx, {capacity + 1, nextn_cols}) : Tensor{};
    if (!pool_entered) {
        // A borrowed tail cannot use the original resident map for a short
        // GEMV tile; preserve the ordinary per-pool path for such requests.
        if (!ordered_layers.empty() && !grouped_rows_fit(capacity, 0)) ordered_layers = {};
        prefill_pool_guard.enter(count, allow_prefill_windows, ordered_layers, eager.grouped_bytes,
                                 /*require_shared=*/count < kWindowPrefillRows, 0, 0,
                                 !(layered && capacity > kMoePrefillUntiledRows));
    }
    bool route_tail = false;
    for (int begin = 0; begin < count;) {
        if (cancel && cancel->load(std::memory_order_relaxed)) throw CudaPrefillCancelled{};
        const int position = start_pos + begin;
        const int available = rows_before(begin, checkpoint, capacity);
        const int rows = group_prompt ? CudaPromptGroup::chunk_rows(available) : available;
        const int* image_mask = nullptr;
        if (bounds.data) {
            std::fill_n(image_bounds.begin(), 2 * rows, -1);
            for (const auto& span : inputs_embeds) {
                if (!span.bidirectional || span.start < begin || span.start >= begin + rows) continue;
                const int span_end = span.start + static_cast<int>(span.rows.shape[0]);
                for (int row = span.start - begin; row < span_end - begin; ++row) {
                    image_bounds[2 * row] = start_pos + span.start;
                    image_bounds[2 * row + 1] = start_pos + span_end;
                }
                image_mask = bounds.ptr<int>();
            }
            if (image_mask) FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(bounds.ptr(), image_bounds.data(),
                static_cast<size_t>(2 * rows) * sizeof(int), cudaMemcpyHostToDevice, ctx.stream()));
        }
        const bool last = begin + rows == count;
        if (!layer_tile && !borrowed_scratch_scope && begin > 0 && count - begin < tail_window_min) {
            prefill_pool_guard.finish();
        } else {
            const int next_begin = begin + rows;
            const bool has_next_windowed = next_begin < count &&
                (layer_tile || static_cast<bool>(borrowed_scratch_scope) || (count - next_begin) >= tail_window_min);
            // An explicit prefix checkpoint can leave a few rows in the borrowed
            // arena. Keep the grouped kernels, but do not stream every expert again.
            const bool next_route_tail = borrowed_scratch_scope && has_next_windowed &&
                position + rows == prefix_anchor_tokens && count - next_begin <= CudaPromptSuffix::max_rows;
            if (!route_tail || !last) prefill_pool_guard.begin_chunk(has_next_windowed && !next_route_tail);
            route_tail = next_route_tail;
        }
        const CudaMoePrefillSample sample(weights_.moe_prefetch(), ctx.stream());
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(ids.ptr(), token_ids + begin, rows * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, ctx.stream()));
        const std::span<const int32_t> host_tokens(token_ids + begin, static_cast<size_t>(rows));
        if (!weights_.upload_token_rows(ctx, host_tokens, hidden.ptr<float>(), weights_.config().embed_scale))
            embed_tokens(ctx, weights_.embeddings(), ids, hidden, rows, H, weights_.config().embed_scale);
        replace_image_embeddings(ctx, hidden, begin, rows, H, inputs_embeds);
        const CudaIRVision vision{rope_positions.data ? rope_positions.ptr<int32_t>() + 4 * begin : nullptr,
                                 rope_offset, inputs_embeds, begin};
        if (pa.enabled) pa.reset();
        auto* nextn = nextn_rows.data ? nextn_rows.ptr<float>() + nextn_cols : nullptr;
        if (layered) {
            auto draft_obs_rewind = ctx.scratch_arena().scoped_rewind();
            const int draft_window = draft ? draft->window_size() : 0;
            const bool need_draft_chunk = draft && (draft_window <= 0 || position + rows > end - draft_window);
            std::optional<CudaPromptGroup> group;
            if (group_prompt && rows > CudaPromptGroup::tile) group.emplace(ctx, weights_, rows, cancel);
            std::optional<DraftObservation> observation;
            if (need_draft_chunk)
                observation = group ? group->observe(ctx, *draft, position) : draft->observe(ctx, position, rows);
            float* trunk_res_hc = nextn ? nextn : static_cast<float*>(prefill_pool_guard.borrowed_aux_scratch());
            if (prompt_suffix && ((draft && !observation) || group || position != 0 || rows != checkpoint ||
                                  !prompt_suffix->bind(ctx, weights_, observation ? &*observation : nullptr)))
                prompt_suffix.reset();
            execute_layered_trunk(ctx, weights_, sessions_,
                hidden, host_tokens, work_.logits, rows, position, use_fused,
                last && compute_logits, false, false, trunk_res_hc, nullptr, nullptr, last ? layer_trace : nullptr,
                false, /*reuse_embedding_scratch=*/true, nullptr, nullptr, 0,
                vision.positions, vision.rope_offset, observation ? &*observation : nullptr, group ? &*group : nullptr,
                prompt_suffix.get(), rows >= kWindowPrefillRows || !inputs_embeds.empty() ? progress : nullptr);
            if (draft) {
                if (group && observation) group->commit(ctx, *draft, position, *observation, host_tokens);
                else if (need_draft_chunk) draft->commit(ctx, position, rows, host_tokens);
                else draft->skip_prefill(position, rows, host_tokens);
            }
            if (group) group->publish();
        } else if (layer_tile) {
            execute_cuda_layer_prefill(ctx, ws, sessions_, layer_plan, hidden, ids, work_.logits,
                position, rows, layer_tile, last && compute_logits, cancel, progress);
        } else if (layer_trace || op_trace) {
            execute_ir_graph_cuda<true>(ir, ws, ctx, hidden, ids, work_.logits, rows, position, position,
                nullptr, nullptr, weights_.dense_layers(), weights_.gdn_layers(), sessions_.kv(), sessions_.gdn(),
                weights_.moe_layers(), use_fused, op_trace, timer.get(), last ? layer_trace : nullptr,
                last && compute_logits, false, nullptr, nextn, nullptr, image_mask, vision);
        } else {
            std::optional<CudaIRSegment> suffix;
            if (prefix && replay->enabled) {
                const auto [cut, boundary] = *prefix;
                auto& exec = replay->chunks[begin / capacity];
                try {
                    if (!exec) {
                        auto captured = std::make_unique<CudaGraphExec>();
                        const CudaIRSegment segment{0, cut, ir.input_value, boundary, &hidden, true};
                        sessions_.require_cuda_graph_headroom(ctx, *captured);
                        prepare_cuda_ir_capture(ir, ctx, rows, use_fused, false);
                        captured->capture(ctx.stream(), [&] {
                            execute_ir_graph_cuda(ir, ws, ctx, hidden, ids, work_.logits, rows, position, position,
                                nullptr, nullptr, weights_.dense_layers(), weights_.gdn_layers(), sessions_.kv(),
                                sessions_.gdn(), weights_.moe_layers(), use_fused, nullptr, nullptr, nullptr,
                                false, false, &segment);
                        });
                        exec = std::move(captured);
                    }
                } catch (const std::runtime_error& error) {
                    replay->enabled = false;
                    std::clog << "CUDA prefill prefix capture failed, using eager: " << error.what() << '\n';
                }
                if (exec) {
                    exec->launch(ctx.stream());
                    replay->replayed = true;
                    suffix.emplace(cut, static_cast<int>(ir.nodes.size()), boundary);
                }
            }
            execute_ir_graph_cuda(ir, ws, ctx, hidden, ids, work_.logits, rows, position, position,
                nullptr, nullptr, weights_.dense_layers(), weights_.gdn_layers(), sessions_.kv(), sessions_.gdn(),
                weights_.moe_layers(), use_fused, nullptr, nullptr, nullptr, last && compute_logits, false,
                suffix ? &*suffix : nullptr, nextn, nullptr, image_mask, vision);
        }
        if (nextn) {
            // The previous trunk row seeds the first token of this chunk.
            auto* seeds = nextn_rows.ptr<float>();
            if (position > 0) FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(seeds, mtp_seed_.ptr(), mtp_seed_.nbytes(),
                                                               cudaMemcpyDeviceToDevice, ctx.stream()));
            if (layered) {
                append_layered_draft_kv(ctx, weights_, sessions_,
                    ids, position == 0 ? nextn : seeds, position, rows, position == 0, use_fused, host_tokens);
            } else {
                append_mtp_kv_rows(ctx, ids, position == 0 ? nextn : seeds, position, rows, use_fused, vision);
            }
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(mtp_seed_.ptr(), seeds + static_cast<size_t>(rows) * nextn_cols, mtp_seed_.nbytes(),
                                                cudaMemcpyDeviceToDevice, ctx.stream()));
            sessions_.set_mtp_kv_valid_len(position + rows);
        }
        if (cancel) {
            ctx.synchronize();
            if (cancel->load(std::memory_order_relaxed)) throw CudaPrefillCancelled{};
        }
        // Consume the routed rows and publish completed slot changes before
        // reusing the same ring for another short chunk.
        if (ranked_chunks && !last) weights_.finish_moe_async_step(ctx, !cancel);
        begin += rows;
        if (position + rows == checkpoint && checkpoint < end) {
            save_prefix_checkpoint(ctx, checkpoint, nullptr, checkpoint == prefix_anchor_tokens);
            if (prompt_suffix) {
                // The anchor snapshot owns the original state. Advance live
                // tensors only now; never swap their addresses under a graph.
                prompt_suffix->publish(ctx, sessions_, draft, checkpoint);
                begin += static_cast<int>(prompt_suffix->tokens.size());
                if (cancel) {
                    ctx.synchronize();
                    if (cancel->load(std::memory_order_relaxed)) throw CudaPrefillCancelled{};
                }
            }
            checkpoint = checkpoint_after(checkpoint, next_checkpoint);
        }
        if (progress) progress->complete(start_pos + begin - position);
        if (pa.enabled) {
            std::cerr << "[PROF prefill M=" << rows << " ubatch=" << rows << " pos=" << position << "] x16=" << pa.x16_ms << "ms w16=" << pa.w16_ms
                      << "ms cublas=" << pa.cublas_ms << "ms (calls=" << pa.calls_cublas
                      << ") total_gqa=" << pa.attn_ms << "ms total_gdn=" << pa.gdn_ms
                      << "ms lm=" << pa.lm_ms << "ms\n";
        }
    }
    borrowed_scratch_scope.release();
    prefill_pool_guard.finish();
    if (rows_pruned) *rows_pruned = ws.prefill_rows_pruned;
}

bool CudaExecutor::preview_block(CudaContext& ctx, std::span<const int32_t> tokens, int prefix,
                                 bool fused, std::span<float> logits, CudaGraphExec* graph) {
    const auto& cfg = weights_.config();
    const int rows = static_cast<int>(tokens.size()), width = cfg.dense.hidden_size, vocab = cfg.vocab_size;
    auto scratch = ctx.scratch_arena().scoped_rewind();
    const auto ids = cuda_scratch(ctx, {rows}, DType::I32);
    auto hidden = cuda_scratch(ctx, {rows, width});
    auto batch_logits = cuda_scratch(ctx, {rows, vocab});
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(ids.ptr(), tokens.data(), ids.nbytes(), cudaMemcpyHostToDevice, ctx.stream()));
    const auto& ir = weights_.preview_ir(fused);
    const auto& moe = weights_.moe_layers();
    CudaIRWorkspace ws(ir, &weights_);
    ws.dsa_keys = &sessions_.dsa_keys();
    const auto run = [&](const CudaIRSegment* segment, bool compute_logits) {
        if (!segment || segment->first == 0)
            embed_tokens(ctx, weights_.embeddings(), ids, hidden, rows, width, cfg.embed_scale);
        execute_ir_graph_cuda(ir, ws, ctx, hidden, ids, batch_logits, rows, prefix, prefix, nullptr, nullptr,
            weights_.dense_layers(), weights_.gdn_layers(), sessions_.kv(), sessions_.gdn(), moe,
            fused, nullptr, nullptr, nullptr, compute_logits, true, segment);
    };
    bool replayed = false;
    if (graph && !prof_acc().enabled) {
        const bool full = !weights_.streams_weights() && all_experts_resident(moe);
        const auto split = full ? std::nullopt : resident_graph_prefix(ir, moe, &ws);
        if (full || split) {
            try {
                if (!graph->valid()) {
                    sessions_.require_cuda_graph_headroom(ctx, *graph);
                    prepare_cuda_ir_capture(ir, ctx, rows, fused, true);
                    graph->capture(ctx.stream(), [&] {
                        if (split) {
                            const auto [cut, boundary] = *split;
                            const CudaIRSegment segment{0, cut, ir.input_value, boundary, &hidden};
                            run(&segment, false);
                        } else run(nullptr, true);
                    });
                }
            } catch (const std::runtime_error& error) {
                std::clog << "CUDA Graph capture failed, using eager block preview: " << error.what() << '\n';
            }
            if (graph->valid()) {
                graph->launch(ctx.stream());
                replayed = true;
                if (split) {
                    const auto [cut, boundary] = *split;
                    const CudaIRSegment suffix{cut, static_cast<int>(ir.nodes.size()), boundary};
                    run(&suffix, true);
                }
            }
        }
    }
    if (!replayed) run(nullptr, true);
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(logits.data(), batch_logits.ptr(), batch_logits.nbytes(),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    return replayed;
}

std::vector<float> CudaExecutor::prefill_cuda_impl(CudaContext& ctx, const int32_t* token_ids, int count,
                                                 int start_pos, bool use_fused, LayerTrace* layer_trace,
                                                 OpTrace* op_trace, bool save_prefix_checkpoints,
                                                 std::span<const InputEmbedding> inputs_embeds,
                                                 const std::atomic_bool* cancel, bool allow_row_prune,
                                                 int prefix_anchor_tokens, int rope_offset, DraftProvider* draft, CudaPrefillProgress* progress) {
    validate_token_ids({token_ids, static_cast<size_t>(count)}, start_pos, weights_.config().vocab_size);
    // A later image cannot affect a causal text prefix. Keep that prefix on
    // the same layer-major sweep as text-only prompts, then rebase every image
    // onto the suffix. This also keeps the reusable system checkpoint exact.
    std::optional<ImagePrefillSuffix> media;
    if (!inputs_embeds.empty() && !rope_offset && !layer_trace && !op_trace && use_fused &&
        !capture_mtp_hidden_ && !ctx.moe_route_trace && !weights_.moe_pools().empty() &&
        CudaTrunkPolicy::from(weights_.config()).is_layered()) {
        const int anchor = save_prefix_checkpoints && prefix_anchor_tokens > start_pos
            ? prefix_anchor_tokens - start_pos : 0;
        const auto plan = image_prefill_plan(inputs_embeds, count, anchor, kWindowPrefillRows, kKvPageTokens);
        const auto consume = [&](int rows, std::span<const InputEmbedding> images) {
            execute_prefill_chunks(ctx, token_ids, rows, start_pos, use_fused, nullptr, nullptr, false,
                                   save_prefix_checkpoints, images, cancel, nullptr, false, prefix_anchor_tokens,
                                   nullptr, rope_offset, draft, progress);
            weights_.finish_moe_async_step(ctx, true);
            token_ids += rows;
            start_pos += rows;
            count -= rows;
            rope_offset += image_rope_offset(images);
            if (save_prefix_checkpoints)
                save_prefix_checkpoint(ctx, start_pos, nullptr, start_pos == prefix_anchor_tokens);
        };
        if (plan.text) {
            consume(plan.text, {});
            media.emplace(inputs_embeds, plan.text);
            inputs_embeds = media->spans;
        }
        // The final text tokens need logits, but do not justify another
        // complete sweep of the expert bank. Retain a checkpoint after the
        // image and return the borrowed scratch before handling the tail.
        if (plan.media) {
            consume(plan.media, inputs_embeds);
            inputs_embeds = {};
        }
    }
    // Once a windowed prompt reaches a checkpoint, replay its unaligned
    // tail like live decode, including when no disk archive is configured.
    const bool canonical = weights_.config().qwen4exp.enabled() && ctx.kv_dtype() != DType::F32 &&
        use_fused && !layer_trace && !op_trace && inputs_embeds.empty() && !rope_offset &&
        (qwen4_prefill::enabled() || (!ctx.moe_route_trace &&
         static_cast<int64_t>(start_pos) + count >= kWindowPrefillRows && ranked_prompt_ready(weights_)));
    const int bulk = canonical ? qwen4_prefill::aligned_prefix(start_pos, count) : count;
    // Every prompt row is already known. The same batched replay can
    // advance the target with or without an attached draft model.
    // Aligned DFlash2 context and K/V projections are uploaded as Q8_A.
    // On other shapes, avoid the four-row BF16 -> FP16 cuBLAS crossover.
    const int width = weights_.config().dense.hidden_size % 256 == 0 ? qwen4_prefill::kMixedRows : 3;
    // Keep the initial prompt's last row on the original live path.
    const bool first_tail = start_pos == 0 && bulk >= kWindowPrefillRows && width == qwen4_prefill::kMixedRows;
    const bool try_tail = canonical && count - bulk >= 3 &&
        (first_tail || (start_pos > 0 && count < kWindowPrefillRows)) &&
        !qwen4_prefill::enabled() && !sizing_workspace_ && !capture_mtp_hidden_ &&
        !prof_acc().enabled && ctx.cpu_moe_q8() && ctx.prefill_batch() >= width &&
        (draft ? (draft->window_size() >= width && draft->proposal_capacity() >= qwen4_prefill::kMixedRows - 1) :
            width == qwen4_prefill::kMixedRows);
    auto known_prefix = [&](int pos, std::span<const int32_t> input, bool terminal) {
        const auto device = ctx.activate();
        if (!CudaPromptGroup::supported(ctx, weights_)) return false;
        if (cancel && cancel->load(std::memory_order_relaxed)) throw CudaPrefillCancelled{};
        apply_device_tuning(ctx);
        const int n = static_cast<int>(input.size());
        if (sam_verify_batch_limit(ctx, n) < n) return false;
        const int H = static_cast<int>(weights_.embeddings().shape[1]);
        ensure_kv(ctx, pos, pos + n);
        append_verified_prompt(ctx, weights_, sessions_, draft, work_.logits, pos, input, [&](Tensor& hidden) {
            if (weights_.upload_token_rows(ctx, input, hidden.ptr<float>(), weights_.config().embed_scale)) return;
            Tensor ids = cuda_scratch(ctx, {n}, DType::I32);
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(ids.ptr(), input.data(), input.size_bytes(),
                                                cudaMemcpyHostToDevice, ctx.stream()));
            embed_tokens(ctx, weights_.embeddings(), ids, hidden, n, H, weights_.config().embed_scale);
        }, terminal);
        if (cancel) {
            ctx.synchronize();
            if (cancel->load(std::memory_order_relaxed)) throw CudaPrefillCancelled{};
        }
        return true;
    };
    for (int done = 0; done < count; ) {
        const int pos = start_pos + done;
        const int n = qwen4_prefill::replay_rows(count - done, width,
            save_prefix_checkpoints ? prefix_anchor_tokens - pos : 0);
        // Fold the last known token into a continuation only if there
        // is space in this replay and no checkpoint separates the two.
        int rows = done < bulk ? bulk : 1;
        bool folded = false;
        if (try_tail && done >= bulk && n >= 2) {
            const bool terminal = start_pos > 0 && width == qwen4_prefill::kMixedRows &&
                n < width && n + 1 == count - done &&
                !(save_prefix_checkpoints && prefix_anchor_tokens == pos + n);
            const auto* input = token_ids + done;
            if (terminal && known_prefix(pos, {input, static_cast<size_t>(n + 1)}, true)) {
                rows = n + 1;
                folded = true;
            } else if (known_prefix(pos, {input, static_cast<size_t>(n)}, false)) {
                rows = n;
                folded = true;
            }
        }
        const bool last = done + rows == count;
        if (!folded)
            execute_prefill_chunks(ctx, token_ids + done, rows, pos, use_fused, layer_trace, op_trace, last,
                                   save_prefix_checkpoints, inputs_embeds, cancel, nullptr, allow_row_prune,
                                   prefix_anchor_tokens, nullptr, rope_offset, draft, progress);
        else if (progress) progress->complete(rows);
        done += rows;
        if (!last) {
            if (!folded) weights_.finish_moe_async_step(ctx, true);
            if (save_prefix_checkpoints && start_pos + done == prefix_anchor_tokens)
                save_prefix_checkpoint(ctx, prefix_anchor_tokens, nullptr, true);
        }
    }
    HostTensor logits = ctx.download(work_.logits);
    return {logits.data<float>(), logits.data<float>() + weights_.config().vocab_size};
}

void CudaExecutor::save_prefix_checkpoint(CudaContext& ctx, int tokens, const Tensor* logits, bool pinned,
                                          bool canonical_prompt) {
    const auto hidden = capture_mtp_hidden_ ? mtp_seed_ : Tensor{};
    sessions_.save_cuda_checkpoint(ctx, tokens, logits, hidden, pinned, canonical_prompt);
}

std::vector<float> CudaExecutor::prefill_cached(CudaContext& ctx, const std::vector<int32_t>& prompt,
                                               bool fused, int* prefilled_tokens, LayerTrace* trace,
                                               OpTrace* op_trace, const std::atomic_bool* cancel,
                                               int prefix_anchor_tokens, std::span<const InputEmbedding> embeds,
                                               std::span<const CudaPrefixImage> images, DraftProvider* draft, CudaPrefillProgress* progress) {
    if (cancel && cancel->load(std::memory_order_relaxed)) throw CudaPrefillCancelled{};
    const int length = static_cast<int>(prompt.size());
    int safe_prefix = 0;
    try {
        using Output = CudaSessionManager::PrefixOutput;
        auto [prefix, checkpoint_pages] = sessions_.prepare_prefix(ctx, prompt, fused,
            trace || op_trace ? Output::recompute_logits : Output::cached_logits,
            work_.logits, capture_mtp_hidden_ ? &mtp_seed_ : nullptr, false, images);
        safe_prefix = prefix;
        if (prefix > 0 && capture_mtp_hidden_) {
            try {
                ensure_kv(ctx, prefix, length);
            } catch (const KvVramExhausted&) {
                sessions_.reset_kv_and_state(ctx);
                prefix = 0;
                safe_prefix = 0;
            }
        }
        if (progress) progress->start(prefix);
        if (draft) (void)draft->rewind_to(std::span<const int32_t>(prompt).first(static_cast<size_t>(prefix)), images);
        if (checkpoint_pages && prefix_anchor_tokens > 0 && prefix_anchor_tokens < length &&
            prefix == prefix_anchor_tokens && !sessions_.pin_checkpoint(prefix_anchor_tokens)) {
            save_prefix_checkpoint(ctx, prefix_anchor_tokens, nullptr, true);
        }
        std::vector<float> logits;
        if (prefix == length) {
            if (!capture_mtp_hidden_) ensure_kv(ctx, length, length);
            auto saved_logits = ctx.download(work_.logits);
            logits.assign(saved_logits.data<float>(), saved_logits.data<float>() + weights_.config().vocab_size);
        } else {
            const bool measure_prefill = capture_mtp_hidden_ && prefix == 0;
            const auto start = measure_prefill ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const ImagePrefillSuffix suffix(embeds, prefix);
            logits = prefill_cuda_impl(ctx, prompt.data() + prefix, length - prefix, prefix, fused,
                                       trace, op_trace, checkpoint_pages, suffix.spans, cancel, !draft,
                                       prefix_anchor_tokens, suffix.rope_offset, draft, progress);
            if (measure_prefill) sessions_.observe_prefix_prefill(length, std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count());
            const bool canonical = weights_.config().qwen4exp.enabled() &&
                qwen4_prefill::enabled() && embeds.empty() && fused && length - prefix >= 2 &&
                qwen4_prefill::aligned_checkpoint(length) &&
                (prefix == 0 || sessions_.is_canonical_prompt_checkpoint(prefix));
            save_prefix_checkpoint(ctx, length, &work_.logits, false, canonical);
        }
        sessions_.retain_tokens(prompt, fused, images);
        if (prefilled_tokens) *prefilled_tokens = length - prefix;
        return logits;
    } catch (const CudaPrefillCancelled&) {
        const int rollback_limit = sessions_.gdn().empty() ? safe_prefix : length;
        sessions_.rollback_to_prefix(ctx, prompt, rollback_limit, fused, images);
        throw;
    } catch (...) {
        sessions_.clear_cuda_history();
        throw;
    }
}

int CudaExecutor::prefill_draft_cached(CudaContext& ctx, const std::vector<int32_t>& prompt, bool fused,
                                       const std::atomic_bool* cancel) {
    if (cancel && cancel->load(std::memory_order_relaxed)) throw CudaPrefillCancelled{};
    const auto [prefix, checkpoints] =
        sessions_.prepare_prefix(ctx, prompt, fused, CudaSessionManager::PrefixOutput::state_only);
    const int length = static_cast<int>(prompt.size());
    if (prefix == length) ensure_kv(ctx, length, length);
    else {
        execute_prefill_chunks(ctx, prompt.data() + prefix, length - prefix, prefix, fused, nullptr, nullptr,
                               false, checkpoints, {}, cancel);
        save_prefix_checkpoint(ctx, length, nullptr);
    }
    return prefix;
}

// Persistent cross-request speculative CUDA Graph cache with VRAM-aware LRU eviction.
// Every captured device address (inputs, outputs, KV page tables, GDN states, replay
// records, weights, scratch arena offset) and execution mode is hashed into
// `CudaSpecGraphKey::layout_hash`; any address/mode change automatically recaptures,
// `invalidate_capture()` clears all, and tight-VRAM models cap active verify graphs
// so unused widths never push driver memory over the WDDM cliff.
struct CudaExecutor::PersistentSpecGraphs {
    std::array<CudaSpecGraphEntry, 9> verify;
    std::array<uint64_t, 9> verify_last_use{};
    uint64_t tick = 0;
    CudaSpecGraphEntry mtp_draft;

    void touch_verify(int rows) noexcept {
        if (rows >= 0 && rows < 9) verify_last_use[static_cast<size_t>(rows)] = ++tick;
    }

    void trim_verify_before_capture(int keep_rows) {
        size_t free_bytes = 0, total_bytes = 0;
        (void)cudaMemGetInfo(&free_bytes, &total_bytes);
        // Tight-VRAM models (<1 GiB free) keep the 4 hottest verify widths resident
        // (e.g. M=2..5) so unused extreme widths never push driver memory over WDDM;
        // roomy models keep up to 6.
        const int max_resident = (free_bytes > 0 && free_bytes < (size_t{1024} << 20)) ? 4 : 6;
        int resident = 0;
        for (int i = 0; i < 9; ++i) {
            if (i != keep_rows && verify[static_cast<size_t>(i)].graph.valid()) ++resident;
        }
        while (resident >= max_resident) {
            int victim = -1;
            uint64_t oldest = std::numeric_limits<uint64_t>::max();
            for (int i = 0; i < 9; ++i) {
                if (i == keep_rows || !verify[static_cast<size_t>(i)].graph.valid()) continue;
                if (verify_last_use[static_cast<size_t>(i)] < oldest) {
                    oldest = verify_last_use[static_cast<size_t>(i)];
                    victim = i;
                }
            }
            if (victim < 0) break;
            verify[static_cast<size_t>(victim)].graph.reset();
            verify[static_cast<size_t>(victim)].failed_key.reset();
            verify_last_use[static_cast<size_t>(victim)] = 0;
            --resident;
        }
    }
};

CudaExecutor::PersistentSpecGraphs& CudaExecutor::ensure_spec_graphs() {
    if (!spec_graphs_) spec_graphs_ = std::make_shared<PersistentSpecGraphs>();
    return *spec_graphs_;
}

void CudaExecutor::reset_spec_graphs() {
    if (!spec_graphs_) return;
    for (auto& g : spec_graphs_->verify) {
        g.graph.reset();
        g.failed_key.reset();
    }
    spec_graphs_->verify_last_use.fill(0);
    spec_graphs_->mtp_draft.graph.reset();
    spec_graphs_->mtp_draft.failed_key.reset();
}

static inline void mix_graph_hash(uint64_t& h, uint64_t v) noexcept {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
}

static inline void mix_graph_ptr(uint64_t& h, const void* p) noexcept {
    mix_graph_hash(h, reinterpret_cast<uintptr_t>(p));
}

struct CudaExecutor::Verify {
    std::optional<GdnReplay> replay;
    CudaTrunkReplayPtr layered_replay;
    Tensor mtp_rows;
    bool enabled = false;
    bool draft_graph_enabled = false;
    bool native_mtp = false;
    bool sam_target = false;
    int batch_limit = 0;
    int rope_offset = 0;
    int kv_end = 0;
    CudaSpecGraphFallback fallback;
};

bool launch_cuda_spec_graph(cudaStream_t stream, CudaSpecGraphEntry& entry, CudaSpecGraphKey key,
                            uint64_t residency_generation, bool eligible, const std::function<void()>& body,
                            const std::function<void()>& prepare, CudaSpecGraphFallback* fallback,
                            bool* freshly_captured) {
    if (freshly_captured) *freshly_captured = false;
    if (entry.residency_generation != residency_generation) {
        entry.graph.reset();
        entry.residency_generation = residency_generation;
        entry.failed_key.reset();
    }
    if (!eligible) return false;
    if (!entry.graph.valid() || entry.key != key) {
        if ((fallback && fallback->headroom_denied) || entry.failed_key == key) return false;
        try {
            if (prepare) prepare();
            entry.graph.capture(stream, body);
            entry.key = key;
            if (freshly_captured) *freshly_captured = true;
#ifdef FUSIONRT_HAS_NVRTC
        } catch (const cuda_jit::JitDeviceError&) {
            throw;
#endif
        } catch (const std::exception& e) {
            entry.failed_key = key;
            if (fallback && dynamic_cast<const CudaGraphHeadroomError*>(&e)) fallback->headroom_denied = true;
            if (!fallback || !std::exchange(fallback->warned, true))
                std::clog << "Speculative CUDA Graph capture failed, using eager: " << e.what() << '\n';
            return false;
        }
    }
    entry.graph.launch(stream);
    return true;
}

struct CudaExecutor::VerifyHostStaging {
    static constexpr int kMaxRows = MtpDepthController::max_depth + 1;
    std::unique_ptr<void, decltype(&cuda_host_free)> block{nullptr, cuda_host_free};
    int32_t* ids = nullptr;
    int32_t* positions = nullptr;
    int32_t* argmax = nullptr;
    int32_t* repeat = nullptr;
    float* topk_vals = nullptr;
    int32_t* topk_ids = nullptr;

    void init(CudaContext& ctx) {
        if (block) return;
        const auto device = ctx.activate();
        const size_t topk_elems = static_cast<size_t>(kMaxRows) * cuda_ops::kTopKMax;
        const size_t bytes =
            (16 + 16 + 16 + cuda_ops::kTopKMaxRepeatWindow + topk_elems) * sizeof(int32_t) +
            topk_elems * sizeof(float);
        void* raw = nullptr;
        if (cudaHostAlloc(&raw, bytes, cudaHostAllocDefault) != cudaSuccess) return;
        block.reset(raw);
        auto* p32 = static_cast<int32_t*>(raw);
        ids = p32; p32 += 16;
        positions = p32; p32 += 16;
        argmax = p32; p32 += 16;
        repeat = p32; p32 += cuda_ops::kTopKMaxRepeatWindow;
        topk_ids = p32; p32 += topk_elems;
        topk_vals = reinterpret_cast<float*>(p32);
    }
};

CudaExecutor::VerifyHostStaging& CudaExecutor::ensure_verify_staging(CudaContext& ctx) {
    if (!verify_staging_) verify_staging_ = std::make_shared<VerifyHostStaging>();
    verify_staging_->init(ctx);
    return *verify_staging_;
}

bool CudaExecutor::verify_cuda(CudaContext& ctx, const std::vector<int32_t>& input, int pos, bool use_fused,
                               std::vector<float>& logits, std::vector<int32_t>& argmax, bool greedy,
                                bool retain_last_logits, Verify* capture, const Tensor* caller_logits, DraftProvider* draft,
                                bool adaptive_draft, const VerifyTopK* topk, bool* freshly_captured) {
    if (freshly_captured) *freshly_captured = false;
    const int rows = static_cast<int>(input.size());
    if (input.empty() || (capture && (input.size() > static_cast<size_t>(capture->batch_limit) ||
        capture->batch_limit > MtpDepthController::max_depth + 1 || (capture->sam_target && rows < 2))))
        throw std::invalid_argument("Invalid CUDA speculative verification width");
    const auto device = ctx.activate();
    auto& arena = ctx.scratch_arena();
    auto restore = arena.scoped_rewind();
    auto& staging = ensure_verify_staging(ctx);
    const bool use_pinned = staging.block != nullptr && rows <= VerifyHostStaging::kMaxRows;
    const int vocab = weights_.config().vocab_size;
    validate_token_ids(input, pos, vocab);
    const int H = static_cast<int>(weights_.embeddings().shape[1]);
    ensure_kv(ctx, pos, pos + rows);
    Tensor ids = cuda_scratch(ctx, {rows}, DType::I32);
    Tensor hidden = cuda_scratch(ctx, {rows, H});
    Tensor batch_logits = caller_logits ? *caller_logits : allocate_verify_logits(ctx, rows);
    Tensor positions;
    const bool layered = CudaTrunkPolicy::from(weights_.config()).is_layered();
    const bool verify_decode_math = capture && capture->sam_target && !layered && use_fused &&
        weights_.moe_layers().empty() && can_decode_batch();
    float* nextn = capture && capture->native_mtp ? capture->mtp_rows.slice_dim0(1, rows).ptr<float>() : nullptr;
    std::array<int, 9> base{};
    if (capture && (capture->native_mtp || capture->enabled || verify_decode_math)) {
        positions = cuda_scratch(ctx, {rows + 1}, DType::I32);
        if (capture->mtp_rows.data) nextn = capture->mtp_rows.slice_dim0(1, rows).ptr<float>();
        int* pos_src = use_pinned ? staging.positions : base.data();
        std::iota(pos_src, pos_src + rows + 1, pos);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(positions.ptr(), pos_src, positions.nbytes(),
                                            cudaMemcpyHostToDevice, ctx.stream()));
    }
    const int32_t* ids_src = input.data();
    if (use_pinned) {
        std::memcpy(staging.ids, input.data(), static_cast<size_t>(rows) * sizeof(int32_t));
        ids_src = staging.ids;
    }
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(ids.ptr(), ids_src, rows * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, ctx.stream()));
    const auto& ir = use_fused ? weights_.fused_ir() : weights_.raw_ir();
    CudaIRWorkspace ws(ir, &weights_);
    ws.dsa_keys = &sessions_.dsa_keys();
    // Keep the target's Q8 activation path for short verification batches while
    // letting M=2..8 stay on gemv_batched_q8_1 instead of heavy 16-row MMQ tiles.
    struct RestoreCrossover {
        CudaContext& ctx;
        int rows;
        ~RestoreCrossover() { ctx.set_mmq_crossover_m(rows); }
    } crossover{ctx, ctx.mmq_crossover_m()};
    // Keep M=2..8 speculative verification on batched DP4A GEMV across both
    // layered MoE and dense IR models instead of padded 16-row MMQ tiles.
    const bool short_verify = rows >= 2 && rows <= 8;
    ctx.set_mmq_crossover_m(short_verify ? 9 : std::min(ctx.mmq_crossover_m(), 9));
    const auto body_mark = arena.mark();
    const auto body = [&] {
        if (!weights_.upload_token_rows(ctx, input, hidden.ptr<float>(), weights_.config().embed_scale))
            embed_tokens(ctx, weights_.embeddings(), ids, hidden, rows, H, weights_.config().embed_scale);
        auto* position = positions.ptr<int>();
        const CudaIRVision vision{nullptr, capture ? capture->rope_offset : 0, {}, 0};
        if (layered) {
            // An anchor-only round always commits its one input. Advance the
            // live state as in Decode; there is no verification prefix to fold.
            const bool record_prefix = rows > 1;
            const bool verify_graph_pos = ((!draft && rows >= 2 && rows <= 8) || rows == 8 ||
                                           (adaptive_draft && AdaptiveDraft::bucket(rows))) &&
                                          capture && capture->enabled && !capture->rope_offset && position != nullptr;
            const auto observation = draft ? std::optional(draft->observe(ctx, pos, rows)) : std::nullopt;
            execute_layered_trunk(ctx, weights_, sessions_,
                hidden, input, batch_logits, rows, pos, use_fused, true, true, record_prefix,
                nextn, record_prefix && capture && capture->replay ? &*capture->replay : nullptr,
                record_prefix && capture ? capture->layered_replay.get() : nullptr,
                nullptr, capture && capture->enabled && !(capture && capture->rope_offset), false,
                verify_graph_pos ? position : nullptr,
                verify_graph_pos ? (position + rows) : nullptr,
                capture && (capture->sam_target || draft) ? capture->kv_end : 0,
                nullptr, capture ? capture->rope_offset : 0, observation ? &*observation : nullptr);
        } else {
            execute_ir_graph_cuda(ir, ws, ctx, hidden, ids, batch_logits, rows, pos, pos,
                position, position ? position + 1 : nullptr, weights_.dense_layers(), weights_.gdn_layers(), sessions_.kv(),
                sessions_.gdn(), weights_.moe_layers(), use_fused, nullptr, nullptr, nullptr, true, true, nullptr,
                nextn, capture && capture->replay ? &*capture->replay : nullptr, nullptr, vision, nullptr, verify_decode_math);
        }
        if (greedy) for (int row = 0; row < rows; ++row) {
            Tensor row_logits = batch_logits.slice_dim0(row, 1);
            Tensor row_id = ids.slice_dim0(row, 1);
            decode_argmax(ctx, row_logits, row_id, vocab);
        }
    };
    bool used_graph = false;
    if (layered) {
        const bool was_ready = capture && capture->enabled && !capture->rope_offset && rows <= 8 &&
            layered_trunk_graph_ready(sessions_, rows);
        body();
        if (capture && capture->enabled && !capture->rope_offset && rows <= 8) {
            used_graph = layered_trunk_graph_ready(sessions_, rows);
            if (freshly_captured) *freshly_captured = used_graph && !was_ready;
        }
    } else if (capture && capture->enabled) {
        const auto& cfg = weights_.config().dense;
        uint64_t bucket = 0;
        if (cfg.mla.latent_rank > 0) {
            bucket = decode_split_bucket(ctx, cfg, rows, pos + rows, use_fused);
        } else {
            for (int i = 0; i < rows; ++i)
                bucket = bucket * (2 * kMaxDecodeSplits) + decode_split_bucket(ctx, cfg, 1, pos + i + 1, use_fused);
        }
        const bool all_resident = all_experts_resident(weights_.moe_layers());
        const bool async_graph = !all_resident && rows <= cuda_ops::kMoeAsyncMaxM &&
            all_experts_graph_eligible(&ctx, weights_.moe_layers());
        const bool full = can_use_cuda_graph() && (all_resident || async_graph);
        const auto split = full ? std::nullopt : resident_graph_prefix(ir, weights_.moe_layers(), &ws);
        const auto graph_body = [&] {
            if (!split) { body(); return; }
            const auto [cut, boundary] = *split;
            embed_tokens(ctx, weights_.embeddings(), ids, hidden, rows, H, weights_.config().embed_scale);
            auto* position = positions.ptr<int>();
            const CudaIRSegment prefix{0, cut, ir.input_value, boundary, &hidden};
            const CudaIRVision vision{nullptr, capture->rope_offset, {}, 0};
            execute_ir_graph_cuda(ir, ws, ctx, hidden, ids, batch_logits, rows, pos, pos,
                position, position + 1, weights_.dense_layers(), weights_.gdn_layers(), sessions_.kv(),
                sessions_.gdn(), weights_.moe_layers(), use_fused, nullptr, nullptr, nullptr, false, true, &prefix,
                nullptr, capture->replay ? &*capture->replay : nullptr, nullptr, vision);
        };
        if (full && async_graph) {
            for (const auto& p : weights_.moe_pools()) {
                if (p) p->begin_async_step(ctx, ctx.stream());
            }
        }
        uint64_t layout_hash = 0xcbf29ce484222325ull;
        mix_graph_ptr(layout_hash, ids.ptr());
        mix_graph_ptr(layout_hash, hidden.ptr());
        mix_graph_ptr(layout_hash, batch_logits.ptr());
        mix_graph_ptr(layout_hash, positions.ptr());
        mix_graph_ptr(layout_hash, nextn);
        mix_graph_hash(layout_hash, static_cast<uint64_t>(arena.used()));
        mix_graph_hash(layout_hash, (greedy ? 1ull : 0ull) | (verify_decode_math ? 2ull : 0ull) |
                                    (static_cast<uint64_t>(capture->rope_offset) << 4));
        mix_graph_ptr(layout_hash, weights_.embeddings().ptr());
        mix_graph_ptr(layout_hash, weights_.lm_head().ptr());
        mix_graph_hash(layout_hash, sessions_.kv().size());
        for (const auto& kv : sessions_.kv()) {
            mix_graph_ptr(layout_hash, kv.pages);
            mix_graph_hash(layout_hash, static_cast<uint64_t>(kv.dtype));
        }
        mix_graph_hash(layout_hash, sessions_.gdn().size());
        for (const auto& g : sessions_.gdn()) {
            mix_graph_ptr(layout_hash, g.convolution.ptr());
            mix_graph_ptr(layout_hash, g.recurrence.ptr());
        }
        if (capture->replay) {
            mix_graph_ptr(layout_hash, capture->replay->commit.ptr());
            mix_graph_hash(layout_hash, capture->replay->layers.size());
            if (!capture->replay->layers.empty()) {
                mix_graph_ptr(layout_hash, capture->replay->layers.front().khat.ptr());
                mix_graph_ptr(layout_hash, capture->replay->layers.back().conv_record.ptr());
            }
        }
        if (!sessions_.dsa_keys().empty()) {
            mix_graph_hash(layout_hash, sessions_.dsa_keys().size());
            mix_graph_ptr(layout_hash, sessions_.dsa_keys().front().ptr());
            mix_graph_ptr(layout_hash, sessions_.dsa_keys().back().ptr());
        }
        auto& spec_cache = ensure_spec_graphs();
        auto& graph_entry = spec_cache.verify[rows];
        used_graph = launch_cuda_spec_graph(ctx.stream(), graph_entry,
            {bucket, use_fused, split ? split->first : 0, layout_hash},
            sessions_.expert_residency_generation(), full || split.has_value(), graph_body,
            [&] {
                spec_cache.trim_verify_before_capture(rows);
                sessions_.require_cuda_graph_headroom(ctx, graph_entry.graph, pos, capture->kv_end);
                if (!verify_decode_math) prepare_cuda_ir_capture(ir, ctx, rows, use_fused, true);
            }, &capture->fallback, freshly_captured);
        if (used_graph) spec_cache.touch_verify(rows);
        if (used_graph && split) {
            // The streamed tail runs eagerly with all W rows per layer upload.
            const auto [cut, boundary] = *split;
            const CudaIRSegment suffix{cut, static_cast<int>(ir.nodes.size()), boundary};
            const CudaIRVision vision{nullptr, capture->rope_offset, {}, 0};
            execute_ir_graph_cuda(ir, ws, ctx, hidden, ids, batch_logits, rows, pos, pos,
                nullptr, nullptr, weights_.dense_layers(), weights_.gdn_layers(), sessions_.kv(),
                sessions_.gdn(), weights_.moe_layers(), use_fused, nullptr, nullptr, nullptr, true, true, &suffix,
                 nextn, capture->replay ? &*capture->replay : nullptr, nullptr, vision);
            if (greedy) for (int row = 0; row < rows; ++row) {
                Tensor row_logits = batch_logits.slice_dim0(row, 1);
                Tensor row_id = ids.slice_dim0(row, 1);
                decode_argmax(ctx, row_logits, row_id, vocab);
            }
        }
    }
    if (!layered && !used_graph) {
        arena.reset(body_mark);
        body();
    }
    if (retain_last_logits) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(work_.logits.ptr(), batch_logits.slice_dim0(rows - 1, 1).ptr(),
                                            vocab * sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    if (greedy) {
        argmax.resize(rows);
        int32_t* dst = use_pinned ? staging.argmax : argmax.data();
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst, ids.ptr(), rows * sizeof(int32_t),
                                            cudaMemcpyDeviceToHost, ctx.stream()));
        ctx.synchronize();
        if (use_pinned) std::memcpy(argmax.data(), staging.argmax, static_cast<size_t>(rows) * sizeof(int32_t));
    } else if (topk && topk->k > 0 && topk->k <= cuda_ops::kTopKMax && topk->values && topk->indices) {
        const int k = std::min(vocab, topk->k);
        const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(k);
        auto topk_rewind = arena.scoped_rewind();
        auto* out_vals = static_cast<float*>(arena.alloc(total * sizeof(float)));
        auto* out_ids = static_cast<int32_t*>(arena.alloc(total * sizeof(int32_t)));
        void* scratch = vocab > 4096 ? arena.alloc(cuda_ops::topk_batch_scratch_bytes(rows, k)) : nullptr;
        const int32_t* extra_seen = (rows > 1 && (topk->presence_penalty != 0.0f || topk->repeat_penalty > 1.0f))
            ? (ids.ptr<int32_t>() + 1) : nullptr;
        int32_t* dev_repeat = nullptr;
        int repeat_hist_len = 0;
        const int repeat_win = topk->repeat_penalty > 1.0f ? std::min(topk->repeat_last_n, cuda_ops::kTopKMaxRepeatWindow) : 0;
        if (repeat_win > 0 && !topk->repeat_history.empty()) {
            repeat_hist_len = static_cast<int>(std::min(topk->repeat_history.size(), static_cast<size_t>(repeat_win)));
            const auto tail = topk->repeat_history.last(static_cast<size_t>(repeat_hist_len));
            dev_repeat = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(repeat_hist_len) * sizeof(int32_t)));
            const int32_t* rep_src = tail.data();
            if (use_pinned) {
                std::memcpy(staging.repeat, tail.data(), static_cast<size_t>(repeat_hist_len) * sizeof(int32_t));
                rep_src = staging.repeat;
            }
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dev_repeat, rep_src,
                                                static_cast<size_t>(repeat_hist_len) * sizeof(int32_t),
                                                cudaMemcpyHostToDevice, ctx.stream()));
        }
        cuda_ops::topk_batch_f32(batch_logits.ptr<float>(), rows, vocab, k, out_vals, out_ids,
                                 ctx.stream(), scratch, topk->presence_mask, topk->presence_penalty, extra_seen,
                                 -1, nullptr, dev_repeat, repeat_hist_len, repeat_win, topk->repeat_penalty);
        topk->values->resize(total);
        topk->indices->resize(total);
        float* val_dst = use_pinned ? staging.topk_vals : topk->values->data();
        int32_t* id_dst = use_pinned ? staging.topk_ids : topk->indices->data();
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(val_dst, out_vals, total * sizeof(float),
                                            cudaMemcpyDeviceToHost, ctx.stream()));
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(id_dst, out_ids, total * sizeof(int32_t),
                                            cudaMemcpyDeviceToHost, ctx.stream()));
        ctx.synchronize();
        if (use_pinned) {
            std::memcpy(topk->values->data(), staging.topk_vals, total * sizeof(float));
            std::memcpy(topk->indices->data(), staging.topk_ids, total * sizeof(int32_t));
        }
    } else {
        logits.resize(static_cast<size_t>(rows) * vocab);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(logits.data(), batch_logits.ptr(), logits.size() * sizeof(float),
                                            cudaMemcpyDeviceToHost, ctx.stream()));
        ctx.synchronize();
    }
    weights_.finish_moe_async_step(ctx, false);
    return used_graph;
}

int CudaExecutor::sam_verify_batch_limit(CudaContext& ctx, int cap) const {
    const auto& cfg = weights_.config();
    const auto aligned = [](size_t bytes) { return (bytes + 255) & ~size_t{255}; };
    for (int rows = std::min({cap, ctx.prefill_batch(), MtpDepthController::max_depth + 1}); rows > 1; --rows) {
        const auto bytes = [&](size_t columns) { return aligned(rows * columns * sizeof(float)); };
        size_t records = 0;
        if (!weights_.gdn_layers().empty()) records += aligned(sizeof(int32_t));
        for (const auto& layer : weights_.gdn_layers()) {
            const auto& g = layer.cfg;
            const size_t keys = g.num_k_heads * g.head_k_dim;
            const size_t values = g.num_v_heads * g.head_v_dim;
            records += bytes(keys) + bytes(values) + bytes(g.num_v_heads) + bytes(2 * keys + values);
        }
        const auto& q4 = cfg.qwen4exp;
        if (CudaTrunkPolicy::from(cfg).is_layered()) {
            if (q4.has_ple() && q4.ple_conv_kernel > 1)
                records += bytes(q4.residual_streams * cfg.dense.hidden_size);
            records += weights_.qwen4exp().qsa_layer_count * bytes(q4.indexer_key_length);
        }
        if (prefill_workspace(ctx, true, rows, records).rows == rows) return rows;
    }
    return 1;
}

Tensor CudaExecutor::allocate_verify_logits(CudaContext& ctx, int rows) const {
    return cuda_scratch(ctx, {rows, weights_.config().vocab_size});
}

void CudaExecutor::retain_verified_logits(CudaContext& ctx, const Tensor& rows, int kept_rows) {
    if (!kept_rows) return;
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(work_.logits.ptr(), rows.slice_dim0(kept_rows - 1, 1).ptr(),
                                        work_.logits.nbytes(), cudaMemcpyDeviceToDevice, ctx.stream()));
}

CudaExecutor::Request<CudaExecutor::Verify> CudaExecutor::begin_verify(
    CudaContext& ctx, bool native_mtp, bool use_graph, int batch_limit, int rope_offset, int kv_end,
    bool sam_target, bool record_draft_features) {
    if ((native_mtp || sam_target || record_draft_features) &&
        (batch_limit < 1 || batch_limit > MtpDepthController::max_depth + 1))
        throw std::invalid_argument("Invalid CUDA speculative batch limit");
    Request<Verify> verify(new Verify, [](Verify* p) { delete p; });
    const auto trunk = CudaTrunkPolicy::from(weights_.config());
    const bool layered = trunk.is_layered();
    verify->rope_offset = rope_offset;
    verify->kv_end = kv_end;
    verify->native_mtp = native_mtp;
    verify->sam_target = sam_target;
    verify->batch_limit = batch_limit;
    verify->enabled = (native_mtp || sam_target || (layered && record_draft_features)) && use_graph && !prof_acc().enabled &&
        (layered || can_use_cuda_graph() || has_graph_prefix(true) || has_graph_prefix(false));
    // The MTP draft layer is never weight-staged, so its graph is independent of trunk streaming.
    verify->draft_graph_enabled = native_mtp && use_graph && !prof_acc().enabled;
    if (native_mtp) {
        const int seed_cols = trunk.draft_seed_columns(weights_.config().dense.hidden_size);
        verify->mtp_rows = cuda_scratch(ctx, {batch_limit + 1, seed_cols});
    }
    if (native_mtp || sam_target || (record_draft_features && batch_limit > 1)) {
        if (!weights_.gdn_layers().empty() && !weights_.config().gdn.channel_decay)
            verify->replay.emplace(ctx, weights_.gdn_layers(), batch_limit);
        if (layered && !weights_.config().deepseek_v4.enabled())
            verify->layered_replay = make_layered_trunk_replay(ctx, weights_, batch_limit);
    }
    return verify;
}

bool CudaExecutor::replay_records_active(const Verify& verify) const {
    return verify.replay.has_value() || verify.layered_replay != nullptr;
}

void CudaExecutor::fold_verified_recurrence(CudaContext& ctx, const Verify& verify, int columns) {
    if (verify.replay) verify.replay->fold(ctx, weights_.gdn_layers(), sessions_.gdn(), columns);
    if (verify.layered_replay) fold_layered_trunk_replay(ctx, weights_, sessions_, *verify.layered_replay, columns);
}

bool CudaExecutor::can_use_cuda_graph() const {
    return !CudaTrunkPolicy::from(weights_.config()).is_layered() && weights_.embeddings().data != nullptr &&
        !weights_.streams_weights() && all_experts_graph_eligible(nullptr, weights_.moe_layers());
}

bool CudaExecutor::has_graph_prefix(bool fused) const {
    return !CudaTrunkPolicy::from(weights_.config()).is_layered() && weights_.embeddings().data != nullptr &&
        resident_graph_prefix(weights_.ir(fused), weights_.moe_layers()).has_value();
}

bool CudaExecutor::supports_split_cuda_graph() const {
    return CudaTrunkPolicy::from(weights_.config()).is_layered() && !weights_.streams_weights();
}

void CudaExecutor::ensure_kv(CudaContext& ctx, int first_write, int tokens) {
    sessions_.ensure_cuda_kv(ctx, first_write, tokens);
}

void CudaExecutor::reset_decode_batch_workspace() {
    decode_batch_.reset();
#ifdef FUSIONRT_HAS_NVRTC
    if (megakernel_) megakernel_->release_workspace();
#endif
}

#ifdef FUSIONRT_HAS_NVRTC
void CudaExecutor::discard_decode_jit() {
    decode_jit_.clear();
    if (megakernel_) megakernel_->release_workspace();
    megakernel_.reset();
}
#endif

void CudaExecutor::allocate_workspace(CudaArena& arena, int H, int vocab, int context) {
    reset_decode_batch_workspace();
    work_.hidden = arena.alloc_tensor({H}, DType::F32, "hidden_buf");
    work_.logits = arena.alloc_tensor({vocab}, DType::F32, "logits_buf");
    work_.token_ids = arena.alloc_tensor({1 + static_cast<int64_t>(context)}, DType::I32, "tok_id_dev");
    work_.position = arena.alloc_tensor({1}, DType::I32, "pos_dev");
    work_.kv_length = arena.alloc_tensor({1}, DType::I32, "kv_len_dev");
    work_.invalid_token = arena.alloc_tensor({1}, DType::I32, "invalid_token");
}

struct CudaExecutor::Decode {
    const MiniGraph& ir;
    CudaIRWorkspace ws;
    std::unique_ptr<CudaOpTimer> timer;
    OpTrace* trace;
    bool fused;
    int rope_offset;
    int kv_end;
    bool capture_failed = false;
#ifdef FUSIONRT_HAS_NVRTC
    bool use_megakernel = false;
    int megakernel_next_position = -1;
#endif
    Decode(const MiniGraph& graph, const CudaModelWeights& weights, OpTrace* t, bool f, int offset, int end)
        : ir(graph), ws(graph, &weights), trace(t), fused(f), rope_offset(offset), kv_end(end) {}
};

CudaExecutor::Request<CudaExecutor::Decode> CudaExecutor::begin_decode(bool fused, OpTrace* trace, bool allocate_timer,
                                                                       int rope_offset, int kv_end, bool allow_megakernel) {
    Request<Decode> request(new Decode(weights_.ir(fused), weights_, trace, fused, rope_offset, kv_end), [](Decode* p) { delete p; });
#ifdef FUSIONRT_HAS_NVRTC
    if (fused && !decode_jit_.empty()) request->ws.decode_jit = &decode_jit_;
    request->use_megakernel = allow_megakernel && fused && !trace && !rope_offset;
#else
    (void)allow_megakernel;
#endif
    if (trace && allocate_timer) request->timer = std::make_unique<CudaOpTimer>(request->ir.nodes.size());
    return request;
}

bool CudaExecutor::decode(CudaContext& ctx, Decode& r, int pos, bool graph, bool argmax, bool first_step,
                          const int32_t* token, bool ensure, bool* wrote_history) {
    const auto device = ctx.activate();
    if (ensure) ensure_kv(ctx, pos, pos + 1);
    if (token) set_token(ctx, token);
    if (wrote_history) *wrote_history = false;
#ifdef FUSIONRT_HAS_NVRTC
    if (r.use_megakernel && megakernel_ && !prof_acc().enabled && !decode_step_prof().enabled && !ctx.moe_route_trace &&
        !capture_mtp_hidden_ && megakernel_->bind(ctx, sessions_)) {
        if (first_step || token || !argmax || r.megakernel_next_position != pos) {
            const int length = pos + 1;
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(work_.position.ptr(), &pos, sizeof(pos), cudaMemcpyHostToDevice, ctx.stream()));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(work_.kv_length.ptr(), &length, sizeof(length), cudaMemcpyHostToDevice, ctx.stream()));
        }
        const auto args = megakernel_->step(work_.hidden.ptr<float>(), work_.logits.ptr<float>(), work_.token_ids.ptr<int>(),
            work_.position.ptr<int>(), work_.kv_length.ptr<int>(), work_.invalid_token.ptr<int>(),
            static_cast<int>(work_.token_ids.shape[0] - 1), argmax);
        const auto result = megakernel_->decode(ctx, sessions_, args, pos, r.kv_end, graph);
        if (result != CudaMegakernel::DecodeResult::rejected) {
            r.megakernel_next_position = argmax ? pos + 1 : -1;
            if (wrote_history) *wrote_history = argmax;
            return result == CudaMegakernel::DecodeResult::graph;
        }
        // Nothing from the rejected step was submitted. Force the ordinary
        // graph to initialize its position and preserve the input token.
        r.use_megakernel = false;
        first_step = true;
    }
    if (r.megakernel_next_position >= 0) {
        first_step = true;
        r.megakernel_next_position = -1;
    }
    const auto generation = decode_jit_.generation->load(std::memory_order_acquire);
    if (work_.graph_jit_generation != generation) {
        work_.graph_captured = false;
        work_.graph_jit_generation = generation;
    }
#endif
    if (work_.graph_rope_offset != r.rope_offset) {
        work_.graph_captured = false;
        work_.graph_rope_offset = r.rope_offset;
    }
    const auto residency_gen = sessions_.expert_residency_generation();
    if (work_.graph_residency_generation != residency_gen) {
        work_.graph_captured = false;
        work_.graph_residency_generation = residency_gen;
    }
    const MoeDecodeScope moe_decode(&ctx);
    if (CudaTrunkPolicy::from(weights_.config()).is_layered()) {
        auto& dp = decode_step_prof();
        dp.begin_step_if_enabled();
        const auto step_t0 = dp.active ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (dp.active) {
            if (!dp.ev_step_start) FUSIONRT_CUDA_CHECK(cudaEventCreate(&dp.ev_step_start));
            if (!dp.ev_embed_done) FUSIONRT_CUDA_CHECK(cudaEventCreate(&dp.ev_embed_done));
            FUSIONRT_CUDA_CHECK(cudaEventRecord(dp.ev_step_start, ctx.stream()));
        }
        int32_t host_tok = token ? *token : last_host_token_;
        if (host_tok < 0 && (weights_.config().qwen4exp.has_ple() || weights_.config().deepseek_v4.enabled() || !weights_.embeddings().data)) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(&host_tok, work_.token_ids.ptr(), sizeof(int32_t),
                                                cudaMemcpyDeviceToHost, ctx.stream()));
            ctx.synchronize();
        }
        const int H = static_cast<int>(work_.hidden.shape[0]);
        if (!weights_.upload_token_rows(ctx, {&host_tok, 1}, work_.hidden.ptr<float>(), weights_.config().embed_scale))
            embed_tokens(ctx, weights_.embeddings(), work_.token_ids, work_.hidden, 1, H,
                         weights_.config().embed_scale, work_.invalid_token.ptr<int>());
        if (dp.active) FUSIONRT_CUDA_CHECK(cudaEventRecord(dp.ev_embed_done, ctx.stream()));
        const bool use_layered_graph = graph && r.trace == nullptr && r.rope_offset == 0;
        if (use_layered_graph) {
            const int kv_len = pos + 1;
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(work_.position.ptr(), &pos, sizeof(pos), cudaMemcpyHostToDevice, ctx.stream()));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(work_.kv_length.ptr(), &kv_len, sizeof(kv_len), cudaMemcpyHostToDevice, ctx.stream()));
        }
        execute_layered_trunk(ctx, weights_, sessions_,
            work_.hidden, {&host_tok, 1}, work_.logits, 1, pos, r.fused, true, false,
            false, nullptr, nullptr, nullptr, nullptr, use_layered_graph, false,
            use_layered_graph ? work_.position.ptr<int>() : nullptr,
            use_layered_graph ? work_.kv_length.ptr<int>() : nullptr, 0,
            nullptr, r.rope_offset);
        if (argmax) {
            const auto arg_t0 = dp.active ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (dp.active) {
                if (!dp.ev_argmax_a) FUSIONRT_CUDA_CHECK(cudaEventCreate(&dp.ev_argmax_a));
                if (!dp.ev_argmax_b) FUSIONRT_CUDA_CHECK(cudaEventCreate(&dp.ev_argmax_b));
                dp.has_argmax = true;
                FUSIONRT_CUDA_CHECK(cudaEventRecord(dp.ev_argmax_a, ctx.stream()));
            }
            decode_argmax(ctx, work_.logits, work_.token_ids, weights_.config().vocab_size);
            // A greedy proposer can feed this device token straight into
            // another step. PLE and mmap embeddings need its new ID.
            last_host_token_ = -1;
            if (dp.active) {
                FUSIONRT_CUDA_CHECK(cudaEventRecord(dp.ev_argmax_b, ctx.stream()));
                FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
                weights_.finish_moe_async_step(ctx, false);
                dp.argmax_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - arg_t0).count();
            }
        }
        if (dp.active) {
            if (!argmax) {
                FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
                weights_.finish_moe_async_step(ctx, false);
            }
            dp.step_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - step_t0).count();
            dp.finish_step_and_print(ctx.stream(), "decode");
        }
        return use_layered_graph && layered_trunk_graph_ready(sessions_, 1);
    }
    const bool used_graph = run_forward_token_step_cuda(ctx, weights_.config(), weights_.embeddings(), r.ir, r.ws,
        work_.hidden, work_.logits, work_.token_ids, work_.position, work_.kv_length, work_.invalid_token.ptr<int>(),
        weights_.dense_layers(), weights_.gdn_layers(), sessions_.kv(), sessions_.gdn(), weights_.moe_layers(),
        sessions_, r.capture_failed, work_.decode_graph, work_.graph_captured, work_.graph_fused, work_.graph_has_argmax,
        work_.graph_split_bucket, work_.graph_prefix_cut, pos, r.fused, graph, argmax, first_step,
        r.trace, r.timer.get(), r.rope_offset, r.kv_end);
    if (wrote_history) *wrote_history = used_graph && argmax && work_.graph_prefix_cut == 0;
    return used_graph;
}

struct CudaExecutor::DecodeBatchWorkspace {
    DecodeBatchWorkspace(const MiniGraph& graph, const CudaModelWeights& weights) : ir(graph, &weights) {}
    CudaIRWorkspace ir;
    std::array<int32_t, kMaxFusedDecodeRows> tokens;
    std::vector<cuda_ops::CudaPagedDecodeRow> bindings;
    std::vector<CudaIRDecodeLayer> layers;
};

bool CudaExecutor::can_decode_batch() const {
    const auto& dense = weights_.dense_layers();
    return !dense.empty() && weights_.gdn_layers().empty() && !capture_mtp_hidden_ &&
        !weights_.ir(true).block_preview && std::none_of(dense.begin(), dense.end(), [](const auto& layer) {
            return layer.cfg.mla.latent_rank > 0 || layer.irope_attn_scale != 0.0f;
        });
}

Tensor CudaExecutor::decode_batch(CudaContext& ctx, std::span<const DecodeBatchRow> input) {
    const int rows = static_cast<int>(input.size());
    if (input.size() < 2 || input.size() > kMaxFusedDecodeRows || !can_decode_batch() || ctx.moe_route_trace)
        throw std::invalid_argument("Unsupported independent CUDA decode batch");
    const auto& cfg = weights_.config();
    int max_length = 0;
    for (int m = 0; m < rows; ++m) {
        const auto& row = input[m];
        if (!sessions_.is_leased(row.slot) || row.position < 0 || row.position >= cfg.dense.max_seq_len ||
            row.token < 0 || row.token >= cfg.vocab_size ||
            std::any_of(input.begin(), input.begin() + m, [&](const auto& earlier) { return earlier.slot == row.slot; }))
            throw std::invalid_argument("Invalid slot, position or token in CUDA decode batch");
        max_length = std::max(max_length, row.position + 1);
    }

    const auto& graph = weights_.ir(true);
    if (!decode_batch_) decode_batch_ = std::make_shared<DecodeBatchWorkspace>(graph, weights_);
    auto& batch = *decode_batch_;
    const auto& dense = weights_.dense_layers();
    batch.bindings.resize(dense.size() * rows);
    batch.layers.assign(dense.size(), {});

    auto logits = cuda_scratch(ctx, {rows, cfg.vocab_size});
    auto rewind = ctx.scratch_arena().scoped_rewind();
    auto ids = cuda_scratch(ctx, {rows}, DType::I32);
    auto hidden = cuda_scratch(ctx, {rows, cfg.dense.hidden_size});
    const size_t binding_bytes = batch.bindings.size() * sizeof(cuda_ops::CudaPagedDecodeRow);
    auto* device_bindings = static_cast<cuda_ops::CudaPagedDecodeRow*>(ctx.scratch_arena().alloc(binding_bytes));

    const std::vector<CudaKvView>* geometry = nullptr;
    for (int m = 0; m < rows; ++m) {
        const auto& row = input[m];
        sessions_.select_slot(row.slot);
        ensure_kv(ctx, row.position, row.position + 1); // Publish/CoW the destination before appending.
        const auto& kv = sessions_.kv();
        if (!geometry) geometry = &kv;
        batch.tokens[m] = row.token;
        for (size_t l = 0; l < dense.size(); ++l) {
            const auto& layer = dense[l];
            const auto& c = layer.cfg;
            const auto& cache = kv[layer.kv_source_layer < 0 ? l : static_cast<size_t>(layer.kv_source_layer)];
            const int length = row.position + 1;
            const int visible = layer.sliding_window > 0
                ? std::min(length, layer.sliding_window)
                : (layer.sliding_window < 0 && length > 0 ? (((length - 1) % (-layer.sliding_window)) + 1) : length);
            const int capacity = cuda_ops::gqa_decode_split_capacity(ctx.cost_hardware(), visible,
                c.num_attention_heads, c.num_key_value_heads, c.head_dim, cache.dtype, kMaxDecodeSplits);
            const int splits = cuda_ops::gqa_paged_decode_row_splits(c.num_attention_heads, c.num_key_value_heads,
                c.head_dim, length, capacity, cache, layer.sliding_window);
            batch.bindings[l * rows + m] = {cache.pages, row.position, row.position + 1, splits};
            batch.layers[l].rows = device_bindings + l * rows;
            batch.layers[l].max_splits = std::max(batch.layers[l].max_splits, splits);
        }
    }
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(ids.ptr(), batch.tokens.data(), rows * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, ctx.stream()));
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(device_bindings, batch.bindings.data(), binding_bytes,
                                       cudaMemcpyHostToDevice, ctx.stream()));
    if (!weights_.upload_token_rows(ctx, {batch.tokens.data(), static_cast<size_t>(rows)},
                                    hidden.ptr<float>(), cfg.embed_scale))
        embed_tokens(ctx, weights_.embeddings(), ids, hidden, rows, cfg.dense.hidden_size, cfg.embed_scale);
    const CudaIRDecodeBatch independent{batch.layers, max_length};
    execute_ir_graph_cuda(graph, batch.ir, ctx, hidden, ids, logits, rows, max_length - 1, 0, nullptr, nullptr,
        dense, weights_.gdn_layers(), *geometry, sessions_.gdn(), weights_.moe_layers(), true, nullptr, nullptr,
        nullptr, true, true, nullptr, nullptr, nullptr, nullptr, {}, &independent);
    FUSIONRT_CUDA_CHECK(cudaPeekAtLastError());
    return logits;
}

void CudaExecutor::set_token(CudaContext& ctx, const int32_t* token) {
    last_host_token_ = *token;
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(work_.token_ids.ptr(), token, sizeof(int32_t),
                                       cudaMemcpyHostToDevice, ctx.stream()));
}

void CudaExecutor::clear_invalid_token(CudaContext& ctx) {
    FUSIONRT_CUDA_CHECK(cudaMemsetAsync(work_.invalid_token.ptr(), 0, sizeof(int), ctx.stream()));
}

void CudaExecutor::download_token_history(CudaContext& ctx, int offset, std::span<int32_t> tokens,
                                             bool check_invalid) {
    int invalid = 0;
    if (check_invalid) FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(&invalid, work_.invalid_token.ptr(), sizeof(invalid),
                                                           cudaMemcpyDeviceToHost, ctx.stream()));
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(tokens.data(), work_.token_ids.ptr<int32_t>() + offset, tokens.size_bytes(),
                                       cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    weights_.finish_moe_async_step(ctx, false);
    if (invalid) throw std::runtime_error("Sampling found no selectable logits");
}

void CudaExecutor::store_token_history(CudaContext& ctx, int offset) {
    auto* ids = work_.token_ids.ptr<int32_t>();
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(ids + offset, ids, sizeof(int32_t), cudaMemcpyDeviceToDevice, ctx.stream()));
}

int32_t CudaExecutor::download_argmax(CudaContext& ctx) {
    int32_t tok = 0;
    download_token_history(ctx, 0, {&tok, 1});
    if (tok < 0) throw std::runtime_error("Sampling found no selectable logits");
    last_host_token_ = tok;
    return tok;
}

int32_t CudaExecutor::sample_gpu(CudaContext& ctx) {
    decode_argmax(ctx, work_.logits, work_.token_ids, weights_.config().vocab_size);
    return download_argmax(ctx);
}

void CudaExecutor::enqueue_argmax(CudaContext& ctx, const Tensor& row, Tensor& id) {
    decode_argmax(ctx, row, id, weights_.config().vocab_size);
}

void CudaExecutor::enqueue_topk_row(CudaContext& ctx, const Tensor& row, int k, float* d_vals, int32_t* d_ids,
                                    void* scratch, const uint8_t* presence_mask, float presence_penalty) {
    const int vocab_size = weights_.config().vocab_size;
    cuda_ops::topk_batch_f32(row.ptr<float>(), 1, vocab_size, std::min(vocab_size, k), d_vals, d_ids,
                             ctx.stream(), scratch, presence_mask, presence_penalty, nullptr);
}

bool CudaExecutor::try_sample_json_topk_gpu(CudaContext& ctx, const SamplingParams& params, std::mt19937_64& rng,
                                            const JsonConstraint& json, const JsonGrammarState& grammar,
                                            int remaining_tokens, int32_t& out_token, const Tensor* row,
                                            const uint8_t* presence_mask) {
    const int vocab_size = weights_.config().vocab_size;
    const bool is_greedy = params.temperature <= 0.0f;
    if (params.repeat_penalty != 1.0f) return false;
    if (!is_greedy && (params.top_k <= 0 || params.top_k > cuda_ops::kTopKMax)) return false;
    const int needed = is_greedy ? 1 : std::min(vocab_size, params.top_k);
    const int probe_k = std::min({vocab_size, cuda_ops::kTopKMax, std::max(64, needed * 2)});
    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();
    auto* out_values = static_cast<float*>(arena.alloc(static_cast<size_t>(probe_k) * sizeof(float)));
    auto* out_indices = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(probe_k) * sizeof(int32_t)));
    void* scratch = vocab_size > 4096 ? arena.alloc(cuda_ops::topk_batch_scratch_bytes(1, probe_k)) : nullptr;
    cuda_ops::topk_batch_f32((row ? *row : work_.logits).ptr<float>(), 1, vocab_size, probe_k,
                             out_values, out_indices, ctx.stream(), scratch,
                             presence_mask, params.presence_penalty, nullptr);
    std::array<float, cuda_ops::kTopKMax> scores{};
    std::array<int32_t, cuda_ops::kTopKMax> ids{};
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(scores.data(), out_values, static_cast<size_t>(probe_k) * sizeof(float),
                                       cudaMemcpyDeviceToHost, ctx.stream()));
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(ids.data(), out_indices, static_cast<size_t>(probe_k) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    weights_.finish_moe_async_step(ctx, false);
    std::vector<float> valid_scores;
    std::vector<int32_t> valid_ids;
    if (!json.filter_topk({scores.data(), static_cast<size_t>(probe_k)},
                          {ids.data(), static_cast<size_t>(probe_k)},
                          grammar, remaining_tokens, needed, valid_scores, valid_ids)) {
        return false;
    }
    out_token = is_greedy ? valid_ids.front()
                          : Sampler::sample_topk(valid_scores, valid_ids, params, rng);
    return true;
}

int32_t CudaExecutor::sample_topk_gpu(CudaContext& ctx, const SamplingParams& params, std::mt19937_64& rng,
                                    const Tensor* row, const uint8_t* presence_mask,
                                    std::span<const int32_t> repeat_history) {
    const int vocab_size = weights_.config().vocab_size;
    const int k = params.temperature <= 0.0f ? 1 : std::min(vocab_size, params.top_k);
    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();
    auto& staging = ensure_verify_staging(ctx);
    const bool use_pinned = staging.block != nullptr;
    auto* out_values = static_cast<float*>(arena.alloc(static_cast<size_t>(k) * sizeof(float)));
    auto* out_indices = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(k) * sizeof(int32_t)));
    void* scratch = vocab_size > 4096 ? arena.alloc(cuda_ops::topk_batch_scratch_bytes(1, k)) : nullptr;
    int32_t* dev_repeat = nullptr;
    int repeat_hist_len = 0;
    const int repeat_win = params.repeat_penalty > 1.0f ? std::min(params.repeat_last_n, cuda_ops::kTopKMaxRepeatWindow) : 0;
    if (repeat_win > 0 && !repeat_history.empty()) {
        repeat_hist_len = static_cast<int>(std::min(repeat_history.size(), static_cast<size_t>(repeat_win)));
        const auto tail = repeat_history.last(static_cast<size_t>(repeat_hist_len));
        dev_repeat = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(repeat_hist_len) * sizeof(int32_t)));
        const int32_t* rep_src = tail.data();
        if (use_pinned) {
            std::memcpy(staging.repeat, tail.data(), static_cast<size_t>(repeat_hist_len) * sizeof(int32_t));
            rep_src = staging.repeat;
        }
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dev_repeat, rep_src,
                                            static_cast<size_t>(repeat_hist_len) * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, ctx.stream()));
    }
    cuda_ops::topk_batch_f32((row ? *row : work_.logits).ptr<float>(), 1, vocab_size, k, out_values, out_indices,
                             ctx.stream(), scratch, presence_mask, params.presence_penalty, nullptr, -1, nullptr,
                             dev_repeat, repeat_hist_len, repeat_win, params.repeat_penalty);
    std::array<float, cuda_ops::kTopKMax> scores{};
    std::array<int32_t, cuda_ops::kTopKMax> ids{};
    float* val_dst = use_pinned ? staging.topk_vals : scores.data();
    int32_t* id_dst = use_pinned ? staging.topk_ids : ids.data();
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(val_dst, out_values, static_cast<size_t>(k) * sizeof(float),
                                       cudaMemcpyDeviceToHost, ctx.stream()));
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(id_dst, out_indices, static_cast<size_t>(k) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    weights_.finish_moe_async_step(ctx, false);
    if (params.temperature <= 0.0f) return id_dst[0];
    return Sampler::sample_topk({val_dst, static_cast<size_t>(k)}, {id_dst, static_cast<size_t>(k)},
                                params, rng);
}

CudaExecutor::TopKDistributionSample CudaExecutor::sample_topk_distribution_gpu(
    CudaContext& ctx, const SamplingParams& params, std::mt19937_64& rng,
    const Tensor* row, const uint8_t* presence_mask,
    std::span<const int32_t> repeat_history, float draft_temp_scale) {
    const int vocab_size = weights_.config().vocab_size;
    const int k = params.temperature <= 0.0f ? 1 : std::min(vocab_size, params.top_k);
    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();
    auto& staging = ensure_verify_staging(ctx);
    const bool use_pinned = staging.block != nullptr;
    auto* out_values = static_cast<float*>(arena.alloc(static_cast<size_t>(k) * sizeof(float)));
    auto* out_indices = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(k) * sizeof(int32_t)));
    void* scratch = vocab_size > 4096 ? arena.alloc(cuda_ops::topk_batch_scratch_bytes(1, k)) : nullptr;
    int32_t* dev_repeat = nullptr;
    int repeat_hist_len = 0;
    const int repeat_win = params.repeat_penalty > 1.0f ? std::min(params.repeat_last_n, cuda_ops::kTopKMaxRepeatWindow) : 0;
    if (repeat_win > 0 && !repeat_history.empty()) {
        repeat_hist_len = static_cast<int>(std::min(repeat_history.size(), static_cast<size_t>(repeat_win)));
        const auto tail = repeat_history.last(static_cast<size_t>(repeat_hist_len));
        dev_repeat = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(repeat_hist_len) * sizeof(int32_t)));
        const int32_t* rep_src = tail.data();
        if (use_pinned) {
            std::memcpy(staging.repeat, tail.data(), static_cast<size_t>(repeat_hist_len) * sizeof(int32_t));
            rep_src = staging.repeat;
        }
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dev_repeat, rep_src,
                                            static_cast<size_t>(repeat_hist_len) * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, ctx.stream()));
    }
    cuda_ops::topk_batch_f32((row ? *row : work_.logits).ptr<float>(), 1, vocab_size, k, out_values, out_indices,
                             ctx.stream(), scratch, presence_mask, params.presence_penalty, nullptr, -1, nullptr,
                             dev_repeat, repeat_hist_len, repeat_win, params.repeat_penalty);
    std::array<float, cuda_ops::kTopKMax> scores{};
    std::array<int32_t, cuda_ops::kTopKMax> ids{};
    float* val_dst = use_pinned ? staging.topk_vals : scores.data();
    int32_t* id_dst = use_pinned ? staging.topk_ids : ids.data();
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(val_dst, out_values, static_cast<size_t>(k) * sizeof(float),
                                       cudaMemcpyDeviceToHost, ctx.stream()));
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(id_dst, out_indices, static_cast<size_t>(k) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    weights_.finish_moe_async_step(ctx, false);

    SamplingParams eff = params;
    if (eff.temperature > 0.0f && draft_temp_scale > 0.0f && draft_temp_scale != 1.0f)
        eff.temperature = std::max(1e-4f, eff.temperature * draft_temp_scale);
    auto q = Sampler::distribution_topk({val_dst, static_cast<size_t>(k)}, {id_dst, static_cast<size_t>(k)}, eff);
    const float conf = q.empty() ? 0.0f : static_cast<float>(q.front().first);
    const int32_t tok = params.temperature > 0.0f ? Sampler::draw(q, rng) : q.front().second;
    std::sort(q.begin(), q.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    TopKDistributionSample out;
    out.token = tok;
    out.confidence = conf;
    out.distribution = std::move(q);
    out.topk_vals.assign(val_dst, val_dst + k);
    out.topk_ids.assign(id_dst, id_dst + k);
    return out;
}

size_t CudaExecutor::inspect_scratch(CudaContext& ctx) {
    auto& arena = ctx.scratch_arena();
    struct RestoreProbe {
        CudaArena& arena;
        CudaArena::Mark mark;
        ~RestoreProbe() { arena.track_peak(false); arena.reset(mark); }
    } restore{arena, arena.mark()};
    CudaSessionManager probe_session(weights_, [] {});
    probe_session.start_sessions(sessions_.dtype(), 0);
    CudaExecutor probe(weights_, probe_session);
    // A short synthetic prompt must still size the full prefill tile used
    // by long inputs. Splitting it also trains the live expert cache on zeros.
    probe.sizing_workspace_ = true;
    probe.work_.logits = cuda_scratch(ctx, {weights_.config().vocab_size});
    probe.work_.token_ids = cuda_scratch(ctx, {1}, DType::I32);
    const int rows = probe.prefill_batch_limit(ctx);
    const std::vector<int32_t> tokens(rows, 0);
    const auto prior_used = arena.used();
    arena.track_peak(true);
    (void)probe.prefill_cuda_impl(ctx, tokens.data(), rows, 0, true, nullptr, nullptr, false, {}, nullptr, false);
    probe_session.reset_kv_and_state(ctx);
    (void)probe.prefill_cuda_impl(ctx, tokens.data(), 1, 0, true, nullptr, nullptr, false, {}, nullptr, false);
    decode_argmax(ctx, probe.work_.logits, probe.work_.token_ids, weights_.config().vocab_size);
    ctx.synchronize();
    return arena.peak() - prior_used;
}

void CudaExecutor::project_mtp_input(CudaContext& ctx, const Tensor& ids, const float* seed, float* projected,
                                     int rows, bool zero_first, bool fused, const CudaIRVision& vision) {
    const auto& mtp = weights_.mtp();
    const auto& cfg = weights_.config().dense;
    const int H = cfg.hidden_size;
    const auto stream = ctx.stream();
    auto restore = ctx.scratch_arena().scoped_rewind();
    auto emb = cuda_scratch(ctx, {rows, H});
    auto concat = cuda_scratch(ctx, {rows, 2 * H});
    const auto emit_normalized = [&](const float* input, const Tensor& norm, float* dest, int count) {
        if (count == 1) {
            cuda_ops::rmsnorm_f32(input, norm.ptr<float>(), dest, 1, H, cfg.rms_norm_eps, stream);
        } else if (count > 1) {
            cuda_ops::rmsnorm_f32(input, norm.ptr<float>(), projected, count, H, cfg.rms_norm_eps, stream);
            const size_t width = H * sizeof(float);
            FUSIONRT_CUDA_CHECK(cudaMemcpy2DAsync(dest, 2 * width, projected, width, width, count,
                                                 cudaMemcpyDeviceToDevice, stream));
        }
    };
    embed_tokens(ctx, mtp.embedding, ids, emb, rows, H, 1.f);
    replace_image_embeddings(ctx, emb, vision.chunk_begin, rows, H, vision.spans);
    emit_normalized(emb.ptr<float>(), mtp.enorm, concat.ptr<float>(), rows);
    auto* seed_dest = concat.ptr<float>() + H;
    const int zero_rows = zero_first ? 1 : 0;
    if (zero_first) FUSIONRT_CUDA_CHECK(cudaMemsetAsync(seed_dest, 0, H * sizeof(float), stream));
    if (rows > zero_rows) emit_normalized(seed, mtp.hnorm, seed_dest + zero_rows * 2 * H, rows - zero_rows);
    dispatch_linear(ctx, concat.ptr<float>(), mtp.projection, projected, rows, H, 2 * H, fused);
    if (mtp.projection_scale != 1.f) cuda_ops::scale_f32(projected, rows * H, mtp.projection_scale, stream);
}

void CudaExecutor::append_mtp_kv_rows(CudaContext& ctx, const Tensor& ids, const float* seed,
                                      int position, int rows, bool fused, const CudaIRVision& vision) {
    auto restore = ctx.scratch_arena().scoped_rewind();
    const auto& layer = weights_.dense_layers().back();
    const auto& cache = sessions_.kv().back();
    const auto& cfg = layer.cfg;
    const int H = cfg.hidden_size, K = cfg.num_key_value_heads * cfg.head_dim;
    auto projected = cuda_scratch(ctx, {rows, H});
    project_mtp_input(ctx, ids, seed, projected.ptr<float>(), rows, position == 0, fused, vision);
    auto normalized = cuda_scratch(ctx, {rows, H});
    auto key = cuda_scratch(ctx, {rows, K});
    const auto value = layer.v_proj.data ? cuda_scratch(ctx, {rows, K}) : Tensor{};
    const auto stream = ctx.stream();
    cuda_ops::rmsnorm_f32(projected.ptr<float>(), layer.attn_norm_w.ptr<float>(), normalized.ptr<float>(),
                          rows, H, cfg.rms_norm_eps, stream);
    dispatch_linear(ctx, normalized.ptr<float>(), layer.k_proj, key.ptr<float>(), rows, K, H, fused);
    if (value.data) dispatch_linear(ctx, normalized.ptr<float>(), layer.v_proj, value.ptr<float>(), rows, K, H, fused);
    const int rotary = cfg.rotary_dims();
    // A verified row needs only K and V. The discarded query, attention and FFN never affect them.
    cuda_ops::fused_bias_qk_norm_rope_kv_append_f32(nullptr, key.ptr<float>(), value.ptr<float>(),
        nullptr, layer.k_norm_w.ptr<float>(), nullptr, layer.k_bias.ptr<float>(), layer.v_bias.ptr<float>(),
        false, nullptr, nullptr, rows, 0, cfg.num_key_value_heads, cfg.head_dim, rotary, position, nullptr,
        cfg.rope_theta, cfg.rms_norm_eps, cfg.rope_neox, stream, 0, K, K, layer.rope_factors.ptr<float>(), cache.dtype,
        cache, layer.v_norm, {vision.positions, vision.rope_offset, cfg.mrope_sections[0],
                             cfg.mrope_sections[1], cfg.mrope_sections[2]});
}

void CudaExecutor::commit_mtp_rows(CudaContext& ctx, const Verify& verify, std::span<const int32_t> tokens,
                                    int position, bool pending_kv_written, bool fused) {
    if (tokens.empty()) return;
    auto restore = ctx.scratch_arena().scoped_rewind();
    auto* seeds = verify.mtp_rows.ptr<float>();
    const auto trunk = CudaTrunkPolicy::from(weights_.config());
    const bool layered = trunk.is_layered();
    const int H = weights_.config().dense.hidden_size;
    const int seed_cols = trunk.draft_seed_columns(H);
    const int rows = static_cast<int>(tokens.size());
    const int first = pending_kv_written ? 1 : 0;
    if (rows > first) {
        auto ids = cuda_scratch(ctx, {rows - first}, DType::I32);
        if (first == 0) FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(seeds, mtp_seed_.ptr(), mtp_seed_.nbytes(),
                                                           cudaMemcpyDeviceToDevice, ctx.stream()));
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(ids.ptr(), tokens.data() + first, (rows - first) * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, ctx.stream()));
        if (layered) {
            append_layered_draft_kv(ctx, weights_, sessions_,
                ids, seeds + static_cast<size_t>(first) * seed_cols, position + first, rows - first, false, fused,
                tokens.subspan(static_cast<size_t>(first)));
        } else {
            append_mtp_kv_rows(ctx, ids, seeds + first * H, position + first, rows - first, fused,
                               {nullptr, verify.rope_offset, {}, 0});
        }
    }
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(mtp_seed_.ptr(), seeds + static_cast<size_t>(rows) * seed_cols, mtp_seed_.nbytes(),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
    sessions_.set_mtp_kv_valid_len(position + rows);
}

struct CudaExecutor::MtpDraft {
    static constexpr int kShortlistBase = 24576;
    static constexpr int kShortlistDyn = 8192;
    static constexpr int kShortlistCap = kShortlistBase + kShortlistDyn;
    static constexpr int kMaxChain = MtpDepthController::max_depth;

    CudaIRWorkspace ws;
    Tensor args, seed, hidden, probability, mass;
    Tensor chain_tokens, chain_confs;
    Tensor step_vals, step_ids, topk_scratch;
    Tensor chain_vals, chain_ids, chain_probs, repeat_hist;
    int topk_cap = 0;

    // Single pinned host block for zero-sync device-chained drafting.
    std::unique_ptr<void, decltype(&cuda_host_free)> pinned{nullptr, cuda_host_free};
    int32_t* h_args0 = nullptr;       // [3]: anchor, pos0, pos0+1
    int32_t* h_step_pos = nullptr;    // [kMaxChain * 2]: pos_i, pos_i+1 per step
    int32_t* h_tokens = nullptr;      // [kMaxChain]
    float* h_confs = nullptr;         // [kMaxChain]
    int32_t* h_repeat = nullptr;      // [kTopKMaxRepeatWindow]
    float* h_vals = nullptr;          // [kMaxChain * topk_cap]
    int32_t* h_ids = nullptr;         // [kMaxChain * topk_cap]
    float* h_probs = nullptr;         // [kMaxChain * topk_cap]

    Tensor shortlist_ids;
    std::vector<int32_t> shortlist_host;
    std::vector<uint8_t> shortlist_in_set;
    uint64_t shortlist_cursor = 0;
    int shortlist_dirty_lo = 0;
    int shortlist_dirty_hi = 0;
    int shortlist_len = 0;
    explicit MtpDraft(const MiniGraph& ir) : ws(ir) {}
};

static bool supports_indexed_mtp_head(const Tensor& h, int cols) {
    if (!h.data || h.hadamard_block || cols <= 0 || cols % 32 != 0 ||
        (reinterpret_cast<uintptr_t>(h.ptr()) & 15u) != 0) return false;
    switch (h.dtype) {
        case DType::Q4_0: case DType::Q8_0: return true;
        case DType::Q4_K: case DType::Q4_KA: case DType::Q5_K: case DType::Q6_K:
        case DType::Q4_A: case DType::Q6_A: case DType::Q8_A: return cols % 256 == 0;
        default: return false;
    }
}

bool CudaExecutor::can_device_chain_mtp() const {
    const bool layered = CudaTrunkPolicy::from(weights_.config()).is_layered();
    if (layered) return weights_.mtp().embedding.data != nullptr;
    return weights_.mtp().embedding.data != nullptr;
}

CudaExecutor::Request<CudaExecutor::MtpDraft> CudaExecutor::begin_mtp(CudaContext& ctx, bool cutoff,
                                                                      int stochastic_top_k) {
    Request<MtpDraft> draft(new MtpDraft(weights_.mtp().graph), [](MtpDraft* p) { delete p; });
    const int H = weights_.config().dense.hidden_size;
    const int vocab = weights_.config().vocab_size;
    const int seed_cols = CudaTrunkPolicy::from(weights_.config()).draft_seed_columns(H);
    draft->args = cuda_scratch(ctx, {3}, DType::I32);
    draft->seed = cuda_scratch(ctx, {1, seed_cols});
    draft->hidden = cuda_scratch(ctx, {1, seed_cols});
    draft->chain_tokens = cuda_scratch(ctx, {MtpDraft::kMaxChain}, DType::I32);
    draft->chain_confs = cuda_scratch(ctx, {MtpDraft::kMaxChain});
    if (cutoff) {
        draft->probability = cuda_scratch(ctx, {1});
        draft->mass = cuda_scratch(ctx, {cuda_ops::kArgmaxParts});
    }
    const auto& mtp = weights_.mtp();
    const Tensor& head = mtp.draft_head_q4.data ? mtp.draft_head_q4 : mtp.head;
    const bool has_static_d2t = mtp.draft_vocab > 0 && mtp.draft_vocab < vocab;
    const char* no_sl = std::getenv("FUSIONRT_MTP_NO_SHORTLIST");
    if (!has_static_d2t && vocab > MtpDraft::kShortlistCap * 2 && !(no_sl && no_sl[0] == '1') &&
        supports_indexed_mtp_head(head, H)) {
        draft->shortlist_len = MtpDraft::kShortlistCap;
        draft->shortlist_ids = cuda_scratch(ctx, {MtpDraft::kShortlistCap}, DType::I32);
        draft->shortlist_host.assign(static_cast<size_t>(MtpDraft::kShortlistCap), -1);
        draft->shortlist_in_set.assign(static_cast<size_t>(vocab), 0);
        for (int i = 0; i < MtpDraft::kShortlistBase; ++i) {
            draft->shortlist_host[static_cast<size_t>(i)] = i;
            draft->shortlist_in_set[static_cast<size_t>(i)] = 1;
        }
        draft->shortlist_dirty_lo = 0;
        draft->shortlist_dirty_hi = MtpDraft::kShortlistCap;
    }
    const int dvocab = draft->shortlist_len > 0 ? draft->shortlist_len
                                                : (mtp.draft_vocab > 0 ? mtp.draft_vocab : vocab);
    const int k_cap = (stochastic_top_k > 0 && stochastic_top_k <= cuda_ops::kTopKMax)
        ? std::min(dvocab, stochastic_top_k) : 0;
    draft->topk_cap = k_cap;
    if (k_cap > 0) {
        draft->step_vals = cuda_scratch(ctx, {k_cap});
        draft->step_ids = cuda_scratch(ctx, {k_cap}, DType::I32);
        draft->chain_vals = cuda_scratch(ctx, {MtpDraft::kMaxChain, k_cap});
        draft->chain_ids = cuda_scratch(ctx, {MtpDraft::kMaxChain, k_cap}, DType::I32);
        draft->chain_probs = cuda_scratch(ctx, {MtpDraft::kMaxChain, k_cap});
        draft->repeat_hist = cuda_scratch(ctx, {cuda_ops::kTopKMaxRepeatWindow}, DType::I32);
        if (dvocab > 4096) {
            const size_t sb = cuda_ops::topk_batch_scratch_bytes(1, k_cap);
            draft->topk_scratch = cuda_scratch(ctx, {static_cast<int64_t>((sb + 3) / 4)});
        }
    }
    {
        const auto device = ctx.activate();
        const size_t k_elems = static_cast<size_t>(MtpDraft::kMaxChain) * static_cast<size_t>(k_cap);
        const size_t bytes =
            (4 + MtpDraft::kMaxChain * 2 + MtpDraft::kMaxChain + cuda_ops::kTopKMaxRepeatWindow + k_elems) * sizeof(int32_t) +
            (MtpDraft::kMaxChain + 2 * k_elems) * sizeof(float);
        void* raw = nullptr;
        if (cudaHostAlloc(&raw, bytes, cudaHostAllocDefault) == cudaSuccess) {
            draft->pinned.reset(raw);
            auto* p32 = static_cast<int32_t*>(raw);
            draft->h_args0 = p32; p32 += 4;
            draft->h_step_pos = p32; p32 += MtpDraft::kMaxChain * 2;
            draft->h_tokens = p32; p32 += MtpDraft::kMaxChain;
            draft->h_repeat = p32; p32 += cuda_ops::kTopKMaxRepeatWindow;
            draft->h_ids = p32; p32 += k_elems;
            auto* pf = reinterpret_cast<float*>(p32);
            draft->h_confs = pf; pf += MtpDraft::kMaxChain;
            draft->h_vals = pf; pf += k_elems;
            draft->h_probs = pf;
        }
    }
    return draft;
}

void CudaExecutor::note_mtp_shortlist_tokens(MtpDraft& draft, std::span<const int32_t> tokens) {
    if (draft.shortlist_len <= 0 || tokens.empty()) return;
    const int vocab = static_cast<int>(draft.shortlist_in_set.size());
    for (const int32_t tok : tokens) {
        if (tok < MtpDraft::kShortlistBase || tok >= vocab) continue;
        if (draft.shortlist_in_set[static_cast<size_t>(tok)]) continue;
        const int slot = MtpDraft::kShortlistBase +
            static_cast<int>(draft.shortlist_cursor % MtpDraft::kShortlistDyn);
        ++draft.shortlist_cursor;
        const int32_t prev = draft.shortlist_host[static_cast<size_t>(slot)];
        if (prev >= 0 && prev < vocab) draft.shortlist_in_set[static_cast<size_t>(prev)] = 0;
        draft.shortlist_host[static_cast<size_t>(slot)] = tok;
        draft.shortlist_in_set[static_cast<size_t>(tok)] = 1;
        if (draft.shortlist_dirty_lo >= draft.shortlist_dirty_hi) {
            draft.shortlist_dirty_lo = slot;
            draft.shortlist_dirty_hi = slot + 1;
        } else {
            draft.shortlist_dirty_lo = std::min(draft.shortlist_dirty_lo, slot);
            draft.shortlist_dirty_hi = std::max(draft.shortlist_dirty_hi, slot + 1);
        }
    }
}

bool CudaExecutor::mtp_step(CudaContext& ctx, MtpDraft& draft, int position, int32_t token,
    bool use_draft_hidden, bool use_fused, Verify& verify, bool skip_argmax,
    bool token_on_device, bool map_output, int in_graph_topk_k) {
    const auto device = ctx.activate();
    const auto trunk = CudaTrunkPolicy::from(weights_.config());
    const bool layered = trunk.is_layered();
    const int H = weights_.config().dense.hidden_size;
    const int seed_cols = trunk.draft_seed_columns(H);
    const auto& mtp = weights_.mtp();
    const bool use_shortlist = draft.shortlist_len > 0 && draft.shortlist_ids.data != nullptr;
    if (use_shortlist && draft.shortlist_dirty_lo < draft.shortlist_dirty_hi) {
        const int n = draft.shortlist_dirty_hi - draft.shortlist_dirty_lo;
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
            draft.shortlist_ids.ptr<int32_t>() + draft.shortlist_dirty_lo,
            draft.shortlist_host.data() + draft.shortlist_dirty_lo,
            static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));
        draft.shortlist_dirty_lo = 0;
        draft.shortlist_dirty_hi = 0;
    }
    const int dvocab = use_shortlist ? draft.shortlist_len
                                     : (mtp.draft_vocab > 0 ? mtp.draft_vocab : weights_.config().vocab_size);
    const int32_t* dev_map = use_shortlist ? draft.shortlist_ids.ptr<int32_t>()
                                           : (!mtp.d2t_host.empty() ? mtp.d2t.ptr<int32_t>() : nullptr);
    const auto* seed = use_draft_hidden ? draft.hidden.ptr<float>() : mtp_seed_.ptr<float>();
    auto& spec_arena = ctx.scratch_arena();
    const auto mark = spec_arena.mark();
    auto* dev = draft.args.ptr<int32_t>();
    if (!token_on_device) {
        const int32_t args[] = {token, position, position + 1};
        if (draft.h_args0) {
            std::memcpy(draft.h_args0, args, sizeof(args));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dev, draft.h_args0, sizeof(args), cudaMemcpyHostToDevice, ctx.stream()));
        } else {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dev, args, sizeof(args), cudaMemcpyHostToDevice, ctx.stream()));
        }
    }
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(draft.seed.ptr(), seed, static_cast<size_t>(seed_cols) * sizeof(float),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
    auto ids = draft.args.slice_dim0(0, 1);
    Tensor draft_logits = dvocab == weights_.config().vocab_size ? work_.logits : work_.logits.slice_dim0(0, dvocab);
    const int graph_topk = (skip_argmax && in_graph_topk_k > 0 && in_graph_topk_k <= draft.topk_cap) ? in_graph_topk_k : 0;
    auto body = [&] {
        if (layered) {
            execute_layered_draft(ctx, weights_, sessions_,
                ids, draft.seed.ptr<float>(), draft.hidden.ptr<float>(), draft_logits,
                position, token, use_draft_hidden, use_fused, verify.draft_graph_enabled,
                use_shortlist ? draft.shortlist_ids.ptr<int32_t>() : nullptr,
                use_shortlist ? draft.shortlist_len : 0);
        } else {
            auto projected = cuda_scratch(ctx, {1, H});
            const CudaIRVision vision{nullptr, verify.rope_offset, {}, 0};
            project_mtp_input(ctx, ids, draft.seed.ptr<float>(), projected.ptr<float>(), 1, false, use_fused, vision);
            execute_ir_graph_cuda(mtp.graph, draft.ws, ctx, projected, ids, draft_logits,
                1, position, position, dev + 1, dev + 2, weights_.dense_layers(), weights_.gdn_layers(), sessions_.kv(),
                sessions_.gdn(), weights_.moe_layers(), use_fused, nullptr, nullptr, nullptr, !use_shortlist, false,
                nullptr, draft.hidden.ptr<float>(), nullptr, nullptr, vision);
            if (use_shortlist) {
                auto* q8 = spec_arena.alloc(row_nbytes(DType::Q8_1, H));
                cuda_ops::quantize_x_q8_1(draft.hidden.ptr<float>(), nullptr, nullptr, nullptr, q8, 1, H, 0.0f, ctx.stream());
                const Tensor& head = mtp.draft_head_q4.data ? mtp.draft_head_q4 : mtp.head;
                if (!cuda_ops::gemv_batched_q8_1_indexed(q8, head.ptr(), head.dtype,
                                                         draft.shortlist_ids.ptr<int32_t>(),
                                                         draft_logits.ptr<float>(), 1, dvocab, H, ctx.stream()))
                    throw std::logic_error("gemv_batched_q8_1_indexed declined shortlisted MTP head");
            }
        }
        if (mtp.head_scale != 1.f)
            cuda_ops::scale_f32(draft_logits.ptr<float>(), dvocab, mtp.head_scale, ctx.stream());
        if (!skip_argmax) {
            decode_argmax(ctx, draft_logits, ids, dvocab);
            if (draft.probability.data)
                cuda_ops::argmax_probability_f32(draft_logits.ptr<float>(), dvocab, dev,
                    draft.probability.ptr<float>(), draft.mass.ptr<float>(), ctx.stream());
            if (map_output && dev_map)
                cuda_ops::map_token_id_i32(dev, dev_map, dvocab, nullptr, ctx.stream());
        } else if (graph_topk > 0) {
            cuda_ops::topk_batch_f32(draft_logits.ptr<float>(), 1, dvocab, graph_topk,
                                     draft.step_vals.ptr<float>(), draft.step_ids.ptr<int32_t>(),
                                     ctx.stream(), draft.topk_scratch.ptr(), nullptr, 0.0f, nullptr, -1, dev_map);
        }
    };
    bool captured = false;
    if (layered) {
        body();
        captured = verify.draft_graph_enabled && layered_draft_graph_ready(sessions_);
    } else {
        const auto bucket = (static_cast<uint64_t>(
            decode_split_bucket(ctx, weights_.dense_layers().back().cfg, 1, position + 1, use_fused)) << 12) |
            (skip_argmax ? 1ull : 0ull) | (map_output ? 2ull : 0ull) | (static_cast<uint64_t>(graph_topk) << 3);
        uint64_t draft_hash = 0xcbf29ce484222325ull;
        mix_graph_ptr(draft_hash, draft.args.ptr());
        mix_graph_ptr(draft_hash, draft.seed.ptr());
        mix_graph_ptr(draft_hash, draft.hidden.ptr());
        mix_graph_ptr(draft_hash, draft.probability.ptr());
        mix_graph_ptr(draft_hash, draft.mass.ptr());
        mix_graph_ptr(draft_hash, draft.step_vals.ptr());
        mix_graph_ptr(draft_hash, draft.step_ids.ptr());
        mix_graph_ptr(draft_hash, draft.topk_scratch.ptr());
        mix_graph_ptr(draft_hash, dev_map);
        mix_graph_ptr(draft_hash, work_.logits.ptr());
        mix_graph_ptr(draft_hash, mtp.head.ptr());
        mix_graph_ptr(draft_hash, mtp.draft_head_q4.ptr());
        mix_graph_hash(draft_hash, static_cast<uint64_t>(dvocab));
        mix_graph_hash(draft_hash, static_cast<uint64_t>(spec_arena.used()));
        mix_graph_hash(draft_hash, (use_shortlist ? 1ull : 0ull) | (static_cast<uint64_t>(verify.rope_offset) << 2));
        if (!sessions_.kv().empty()) {
            mix_graph_ptr(draft_hash, sessions_.kv().back().pages);
            mix_graph_hash(draft_hash, static_cast<uint64_t>(sessions_.kv().back().dtype));
        }
        auto& draft_graph = ensure_spec_graphs().mtp_draft;
        captured = verify.draft_graph_enabled && launch_cuda_spec_graph(ctx.stream(), draft_graph,
            {bucket, use_fused, 0, draft_hash},
            sessions_.expert_residency_generation(), true, body,
            [&] { sessions_.require_cuda_graph_headroom(ctx, draft_graph.graph, position, verify.kv_end); },
            &verify.fallback);
        if (!captured) {
            spec_arena.reset(mark);
            body();
        }
    }
    spec_arena.reset(mark);
    return captured;
}

CudaExecutor::MtpChainResult CudaExecutor::mtp_draft_chain(
    CudaContext& ctx, MtpDraft& draft, Verify& verify, int start_pos, int32_t anchor,
    int limit, bool fused, bool stochastic, float spec_p_min,
    const SamplingParams& params, std::mt19937_64& rng,
    std::span<const int32_t> recent_tokens, const uint8_t* presence_mask,
    float draft_temp_scale) {
    MtpChainResult out;
    if (limit <= 0) return out;
    limit = std::min(limit, MtpDraft::kMaxChain);
    const auto device = ctx.activate();
    const auto stream = ctx.stream();
    const auto& mtp = weights_.mtp();
    const int vocab = weights_.config().vocab_size;
    const bool use_shortlist = draft.shortlist_len > 0 && draft.shortlist_ids.data != nullptr;
    const int dvocab = use_shortlist ? draft.shortlist_len
                                     : (mtp.draft_vocab > 0 ? mtp.draft_vocab : vocab);
    const int32_t* dev_map = use_shortlist ? draft.shortlist_ids.ptr<int32_t>()
                                           : (!mtp.d2t_host.empty() ? mtp.d2t.ptr<int32_t>() : nullptr);

    const int k = stochastic ? std::min(dvocab, std::min(params.top_k, draft.topk_cap)) : 0;
    const int repeat_win = (stochastic && params.repeat_penalty > 1.0f)
        ? std::min(params.repeat_last_n, cuda_ops::kTopKMaxRepeatWindow) : 0;
    const bool has_presence = stochastic && params.presence_penalty != 0.0f &&
        (presence_mask != nullptr || limit > 1);
    const bool has_repeat = stochastic && repeat_win > 0 && (!recent_tokens.empty() || limit > 1);
    const bool has_penalty = has_presence || has_repeat;

    int repeat_hist_len = 0;
    if (has_repeat && !recent_tokens.empty()) {
        repeat_hist_len = static_cast<int>(std::min(recent_tokens.size(), static_cast<size_t>(repeat_win)));
        const auto tail = recent_tokens.last(static_cast<size_t>(repeat_hist_len));
        const int32_t* rep_src = tail.data();
        if (draft.h_repeat) {
            std::memcpy(draft.h_repeat, tail.data(), static_cast<size_t>(repeat_hist_len) * sizeof(int32_t));
            rep_src = draft.h_repeat;
        }
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(draft.repeat_hist.ptr(), rep_src,
                                            static_cast<size_t>(repeat_hist_len) * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, stream));
    }

    std::array<uint64_t, MtpDraft::kMaxChain> step_seeds{};
    if (stochastic) {
        for (int i = 0; i < limit; ++i) step_seeds[static_cast<size_t>(i)] = rng();
    }
    const float eff_temp = (stochastic && params.temperature > 0.0f)
        ? std::max(1e-4f, params.temperature * (draft_temp_scale > 0.0f ? draft_temp_scale : 1.0f))
        : 0.0f;

    auto* dev = draft.args.ptr<int32_t>();
    std::array<int32_t, 3> stack_args0{anchor, start_pos, start_pos + 1};
    std::array<int32_t, MtpDraft::kMaxChain * 2> stack_step_pos{};
    for (int i = 0; i < limit; ++i) {
        if (i == 0) {
            int32_t* src = draft.h_args0 ? draft.h_args0 : stack_args0.data();
            src[0] = anchor;
            src[1] = start_pos;
            src[2] = start_pos + 1;
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dev, src, 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        } else {
            int32_t* src = draft.h_step_pos ? (draft.h_step_pos + i * 2) : (stack_step_pos.data() + i * 2);
            src[0] = start_pos + i;
            src[1] = start_pos + i + 1;
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dev + 1, src, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
        const int in_graph_topk = (stochastic && !has_penalty) ? k : 0;
        const bool used_graph = mtp_step(ctx, draft, start_pos + i, anchor, i != 0, fused, verify,
                                         stochastic, /*token_on_device=*/true, /*map_output=*/!stochastic,
                                         in_graph_topk);
        if (used_graph) ++out.graph_steps;
        ++out.steps_executed;

        if (!stochastic) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(draft.chain_tokens.ptr<int32_t>() + i, dev, sizeof(int32_t),
                                                cudaMemcpyDeviceToDevice, stream));
            if (draft.probability.data) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(draft.chain_confs.ptr<float>() + i, draft.probability.ptr<float>(),
                                                    sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }
        } else {
            if (has_penalty) {
                cuda_ops::topk_batch_f32(
                    work_.logits.ptr<float>(), 1, dvocab, k,
                    draft.step_vals.ptr<float>(), draft.step_ids.ptr<int32_t>(), stream,
                    draft.topk_scratch.ptr(), presence_mask, params.presence_penalty,
                    i > 0 ? draft.chain_tokens.ptr<int32_t>() : nullptr, i, dev_map,
                    repeat_hist_len > 0 ? draft.repeat_hist.ptr<int32_t>() : nullptr,
                    repeat_hist_len, repeat_win, params.repeat_penalty);
            }
            const size_t off = static_cast<size_t>(i) * static_cast<size_t>(k);
            cuda_ops::sample_from_topk_f32(
                draft.step_vals.ptr<float>(), draft.step_ids.ptr<int32_t>(), k,
                eff_temp, params.top_p, params.min_p, step_seeds[static_cast<size_t>(i)],
                draft.chain_probs.ptr<float>() + off,
                draft.chain_tokens.ptr<int32_t>() + i,
                dev,
                draft.chain_confs.ptr<float>() + i,
                stream);
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(draft.chain_vals.ptr<float>() + off, draft.step_vals.ptr<float>(),
                                                static_cast<size_t>(k) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(draft.chain_ids.ptr<int32_t>() + off, draft.step_ids.ptr<int32_t>(),
                                                static_cast<size_t>(k) * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
        }
    }

    std::array<int32_t, MtpDraft::kMaxChain> stack_tokens{};
    std::array<float, MtpDraft::kMaxChain> stack_confs{};
    std::vector<float> stack_probs, stack_vals;
    std::vector<int32_t> stack_ids;
    int32_t* h_toks = draft.h_tokens ? draft.h_tokens : stack_tokens.data();
    float* h_cfs = draft.h_confs ? draft.h_confs : stack_confs.data();
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(h_toks, draft.chain_tokens.ptr(),
                                        static_cast<size_t>(limit) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    const bool read_confs = stochastic || draft.probability.data != nullptr;
    if (read_confs) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(h_cfs, draft.chain_confs.ptr(),
                                            static_cast<size_t>(limit) * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    float* h_pr = nullptr;
    float* h_vl = nullptr;
    int32_t* h_id = nullptr;
    const size_t total_k = static_cast<size_t>(limit) * static_cast<size_t>(k);
    if (stochastic && total_k > 0) {
        if (draft.h_probs && draft.h_vals && draft.h_ids) {
            h_pr = draft.h_probs;
            h_vl = draft.h_vals;
            h_id = draft.h_ids;
        } else {
            stack_probs.resize(total_k);
            stack_vals.resize(total_k);
            stack_ids.resize(total_k);
            h_pr = stack_probs.data();
            h_vl = stack_vals.data();
            h_id = stack_ids.data();
        }
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(h_pr, draft.chain_probs.ptr(), total_k * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(h_vl, draft.chain_vals.ptr(), total_k * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(h_id, draft.chain_ids.ptr(), total_k * sizeof(int32_t),
                                            cudaMemcpyDeviceToHost, stream));
    }
    ctx.synchronize();

    out.tokens.reserve(static_cast<size_t>(limit));
    out.confidences.reserve(static_cast<size_t>(limit));
    if (stochastic) {
        out.topk_k = k;
        out.distributions.reserve(static_cast<size_t>(limit));
        out.topk_vals.reserve(total_k);
        out.topk_ids.reserve(total_k);
    }
    for (int i = 0; i < limit; ++i) {
        const int32_t tok = h_toks[i];
        if (tok < 0 || tok >= vocab) throw std::runtime_error("MTP draft found no selectable logits");
        const float conf = read_confs ? h_cfs[i] : 1.0f;
        if (spec_p_min > 0.0f && conf < spec_p_min) {
            out.cutoff = true;
            break;
        }
        out.tokens.push_back(tok);
        out.confidences.push_back(conf);
        if (stochastic) {
            const size_t off = static_cast<size_t>(i) * static_cast<size_t>(k);
            Sampler::Distribution dist;
            dist.reserve(static_cast<size_t>(k));
            for (int j = 0; j < k; ++j) {
                const int32_t id = h_id[off + static_cast<size_t>(j)];
                const float pr = h_pr[off + static_cast<size_t>(j)];
                if (id >= 0 && pr > 0.0f) dist.emplace_back(static_cast<double>(pr), id);
            }
            std::sort(dist.begin(), dist.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
            out.distributions.push_back(std::move(dist));
            out.topk_vals.insert(out.topk_vals.end(), h_vl + off, h_vl + off + k);
            out.topk_ids.insert(out.topk_ids.end(), h_id + off, h_id + off + k);
        }
    }
    return out;
}

std::pair<int32_t, float> CudaExecutor::read_mtp(CudaContext& ctx, const MtpDraft& draft) {
    int32_t proposal = -1;
    float confidence = 1.f;
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(&proposal, draft.args.ptr(), sizeof(proposal),
                                       cudaMemcpyDeviceToHost, ctx.stream()));
    if (draft.probability.data)
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(&confidence, draft.probability.ptr(), sizeof(confidence),
                                           cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    if (proposal < 0) throw std::runtime_error("MTP draft found no selectable logits");
    const auto& row_map = draft.shortlist_len > 0 ? draft.shortlist_host : weights_.mtp().d2t_host;
    if (!row_map.empty()) {
        if (static_cast<size_t>(proposal) >= row_map.size())
            throw std::runtime_error("MTP draft index out of row_map range");
        proposal = row_map[static_cast<size_t>(proposal)];
        if (proposal < 0) throw std::runtime_error("MTP draft selected an empty shortlist slot");
    }
    return {proposal, confidence};
}

CudaExecutor::MtpSample CudaExecutor::read_mtp_stochastic(CudaContext& ctx, const MtpDraft& draft,
                                                          const SamplingParams& params,
                                                          std::mt19937_64& rng,
                                                          const std::vector<int32_t>& recent_tokens,
                                                          const uint8_t* presence_mask,
                                                          std::span<const int32_t> extra_seen) {
    const auto& mtp = weights_.mtp();
    const bool use_shortlist = draft.shortlist_len > 0 && draft.shortlist_ids.data != nullptr;
    const int dvocab = use_shortlist ? draft.shortlist_len
                                     : (mtp.draft_vocab > 0 ? mtp.draft_vocab : weights_.config().vocab_size);
    const auto& host_map = use_shortlist ? draft.shortlist_host : mtp.d2t_host;
    const int32_t* dev_map = use_shortlist ? draft.shortlist_ids.ptr<int32_t>()
                                           : (!mtp.d2t_host.empty() ? mtp.d2t.ptr<int32_t>() : nullptr);
    const bool has_map = !host_map.empty();
    Sampler::Distribution q;
    const bool repeat_gpu_ok = params.repeat_penalty <= 1.0f || params.repeat_last_n <= cuda_ops::kTopKMaxRepeatWindow;
    if (params.top_k > 0 && params.top_k <= cuda_ops::kTopKMax && repeat_gpu_ok) {
        const int k = std::min(dvocab, params.top_k);
        auto& arena = ctx.scratch_arena();
        auto rewind = arena.scoped_rewind();
        auto* out_vals = static_cast<float*>(arena.alloc(static_cast<size_t>(k) * sizeof(float)));
        auto* out_ids = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(k) * sizeof(int32_t)));
        int32_t* dev_extra = nullptr;
        const int n_extra = static_cast<int>(std::min(extra_seen.size(), size_t{8}));
        if (n_extra > 0 && (params.presence_penalty != 0.0f || params.repeat_penalty > 1.0f)) {
            dev_extra = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(n_extra) * sizeof(int32_t)));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dev_extra, extra_seen.data(),
                                                static_cast<size_t>(n_extra) * sizeof(int32_t),
                                                cudaMemcpyHostToDevice, ctx.stream()));
        }
        int32_t* dev_repeat = nullptr;
        int repeat_hist_len = 0;
        const int repeat_win = params.repeat_penalty > 1.0f ? std::min(params.repeat_last_n, cuda_ops::kTopKMaxRepeatWindow) : 0;
        if (repeat_win > 0 && !recent_tokens.empty()) {
            repeat_hist_len = static_cast<int>(std::min(recent_tokens.size(), static_cast<size_t>(repeat_win)));
            const int32_t* tail = recent_tokens.data() + (recent_tokens.size() - static_cast<size_t>(repeat_hist_len));
            dev_repeat = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(repeat_hist_len) * sizeof(int32_t)));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dev_repeat, tail,
                                                static_cast<size_t>(repeat_hist_len) * sizeof(int32_t),
                                                cudaMemcpyHostToDevice, ctx.stream()));
        }
        void* scratch = dvocab > 4096 ? arena.alloc(cuda_ops::topk_batch_scratch_bytes(1, k)) : nullptr;
        cuda_ops::topk_batch_f32(work_.logits.ptr<float>(), 1, dvocab, k, out_vals, out_ids,
                                 ctx.stream(), scratch, presence_mask, params.presence_penalty,
                                 dev_extra, n_extra, dev_map,
                                 dev_repeat, repeat_hist_len, repeat_win, params.repeat_penalty);
        std::array<float, cuda_ops::kTopKMax> scores{};
        std::array<int32_t, cuda_ops::kTopKMax> ids{};
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(scores.data(), out_vals, static_cast<size_t>(k) * sizeof(float),
                                           cudaMemcpyDeviceToHost, ctx.stream()));
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(ids.data(), out_ids, static_cast<size_t>(k) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, ctx.stream()));
        ctx.synchronize();
        q = Sampler::distribution_topk({scores.data(), static_cast<size_t>(k)}, {ids.data(), static_cast<size_t>(k)}, params);
    } else {
        Tensor slice = dvocab == weights_.config().vocab_size ? work_.logits : work_.logits.slice_dim0(0, dvocab);
        auto host = ctx.download(slice);
        if (!has_map) {
            std::vector<int32_t> merged;
            const auto* hist = &recent_tokens;
            if (!extra_seen.empty()) {
                merged = recent_tokens;
                merged.insert(merged.end(), extra_seen.begin(), extra_seen.end());
                hist = &merged;
            }
            q = Sampler::distribution(host.data<float>(), dvocab, *hist, params);
        } else {
            // Map draft logits to target IDs via d2t/shortlist on host for full-vocab fallback.
            std::vector<float> scores(host.data<float>(), host.data<float>() + dvocab);
            if (params.repeat_penalty != 1.0f || params.presence_penalty != 0.0f) {
                std::unordered_map<int32_t, int> id_to_draft;
                id_to_draft.reserve(static_cast<size_t>(dvocab));
                for (int i = 0; i < dvocab; ++i) {
                    const int32_t tid = host_map[static_cast<size_t>(i)];
                    if (tid >= 0) id_to_draft[tid] = i;
                }
                auto apply_seen = [&](std::span<const int32_t> seq, bool repeat_win) {
                    for (int32_t t : seq) {
                        auto it = id_to_draft.find(t);
                        if (it == id_to_draft.end()) continue;
                        float& s = scores[static_cast<size_t>(it->second)];
                        if (repeat_win && params.repeat_penalty != 1.0f)
                            s = s > 0.f ? s / params.repeat_penalty : s * params.repeat_penalty;
                        else if (!repeat_win && params.presence_penalty != 0.0f)
                            s -= params.presence_penalty;
                    }
                };
                if (params.presence_penalty != 0.0f) {
                    const size_t p_off = std::min(recent_tokens.size(), params.prompt_tokens);
                    std::unordered_set<int32_t> uniq(recent_tokens.begin() + p_off, recent_tokens.end());
                    uniq.insert(extra_seen.begin(), extra_seen.end());
                    std::vector<int32_t> uv(uniq.begin(), uniq.end());
                    apply_seen(uv, false);
                }
                if (params.repeat_penalty != 1.0f) {
                    const size_t n_rec = recent_tokens.size();
                    const size_t win = static_cast<size_t>(std::max(0, params.repeat_last_n));
                    const size_t start = n_rec > win ? n_rec - win : 0;
                    std::unordered_set<int32_t> uniq(recent_tokens.begin() + start, recent_tokens.end());
                    uniq.insert(extra_seen.begin(), extra_seen.end());
                    std::vector<int32_t> uv(uniq.begin(), uniq.end());
                    apply_seen(uv, true);
                }
            }
            SamplingParams no_pen = params;
            no_pen.repeat_penalty = 1.0f;
            no_pen.presence_penalty = 0.0f;
            q = Sampler::distribution(scores.data(), dvocab, {}, no_pen);
            for (auto& [prob, id] : q) id = host_map[static_cast<size_t>(id)];
        }
    }
    const float confidence = q.empty() ? 0.0f : static_cast<float>(q.front().first);
    const int32_t proposal = Sampler::draw(q, rng);
    std::sort(q.begin(), q.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    return {proposal, confidence, std::move(q)};
}

struct CudaExecutor::Bench {
    CudaIRWorkspace ws;
    std::unique_ptr<void, decltype(&cuda_host_free)> host_logits{nullptr, cuda_host_free};
    int32_t* host_args = nullptr;
    size_t logits_bytes = 0;
    Tensor args;
    CudaGraphExec graph;
    PrefillReplay prefill_replay;
    cudaStream_t stream;
    int decode_bucket = -1;
    int prefix_cut = 0;
    bool prefix_captured = false;
    bool prefix_capture_failed = false;
#ifdef FUSIONRT_HAS_NVRTC
    bool megakernel = false;
#endif
    Bench(const MiniGraph& ir, const CudaModelWeights& weights, cudaStream_t s) : ws(ir, &weights), stream(s) {}
    ~Bench() { (void)cudaStreamSynchronize(stream); }
};

CudaExecutor::Request<CudaExecutor::Bench> CudaExecutor::begin_bench(CudaContext& ctx, int pp) {
    apply_device_tuning(ctx);
    Request<Bench> bench(new Bench(weights_.fused_ir(), weights_, ctx.stream()), [](Bench* p) { delete p; });
    void* host_ptr = nullptr;
    bench->logits_bytes = work_.logits.nbytes();
    FUSIONRT_CUDA_CHECK(cuda_host_alloc(&host_ptr, bench->logits_bytes + sizeof(int32_t) * std::max(pp, 3)));
    bench->host_logits.reset(host_ptr);
    bench->host_args = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(host_ptr) + bench->logits_bytes);
    return bench;
}

int32_t* CudaExecutor::bench_args(Bench& b) { return b.host_args; }

void CudaExecutor::prepare_bench_decode(CudaContext& ctx, Bench& b, bool allow_megakernel) {
    b.args = cuda_scratch(ctx, {3}, DType::I32);
#ifdef FUSIONRT_HAS_NVRTC
    if (!decode_jit_.empty()) b.ws.decode_jit = &decode_jit_;
    b.megakernel = allow_megakernel && megakernel_ && !prof_acc().enabled && !decode_step_prof().enabled &&
        !ctx.moe_route_trace && megakernel_->bind(ctx, sessions_);
#else
    (void)allow_megakernel;
#endif
}

bool CudaExecutor::bench_prefill_prefers_eager(CudaContext& ctx, int pp) const {
    // Production uses the eager IR prefill. Prefer it over capture or prefix replay
    // when either skipping a non-final chunk or compacting a single chunk saves work,
    // or when MoE experts are partially offloaded (only decode/verify uses async_ring graphs).
    if (pp <= 1) return false;
    if (!all_experts_resident(weights_.moe_layers())) return true;
    const auto prune = prefill_row_prune(ctx, weights_, weights_.fused_ir(), capture_mtp_hidden_);
    return prune.tail && (prune.compact_last || pp > prefill_batch_limit(ctx));
}

bool CudaExecutor::bench_prefill(CudaContext& ctx, Bench& b, int pp, bool replay_prefix, bool* rows_pruned) {
    const auto device = ctx.activate();
    execute_prefill_chunks(ctx, b.host_args, pp, 0, true, nullptr, nullptr, true, false, {}, nullptr,
                         replay_prefix ? &b.prefill_replay : nullptr, true, 0, rows_pruned);
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(b.host_logits.get(), work_.logits.ptr(), b.logits_bytes,
                                       cudaMemcpyDeviceToHost, ctx.stream()));
    return replay_prefix && b.prefill_replay.replayed;
}

void CudaExecutor::bench_decode(CudaContext& ctx, Bench& b, int pos, bool graph) {
    const auto device = ctx.activate();
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(b.args.ptr(), b.host_args, b.args.nbytes(), cudaMemcpyHostToDevice, ctx.stream()));
#ifdef FUSIONRT_HAS_NVRTC
    if (b.megakernel) {
        auto* input = b.args.ptr<int>();
        if (megakernel_->launch(ctx, megakernel_->step(work_.hidden.ptr<float>(), work_.logits.ptr<float>(),
                                                      input, input + 1, input + 2))) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(b.host_logits.get(), work_.logits.ptr(), b.logits_bytes,
                                               cudaMemcpyDeviceToHost, ctx.stream()));
            return;
        }
        b.megakernel = false;
        megakernel_->release_workspace();
    }
#endif
    const int H = static_cast<int>(weights_.embeddings().shape[1]);
    auto embed_step = [&] {
        if (!weights_.upload_token_rows(ctx, {b.host_args, 1}, work_.hidden.ptr<float>(), weights_.config().embed_scale))
            embed_tokens(ctx, weights_.embeddings(), b.args, work_.hidden, 1, H, weights_.config().embed_scale);
    };
    const MoeDecodeScope moe_decode(&ctx);
    if (CudaTrunkPolicy::from(weights_.config()).is_layered()) {
        auto& dp = decode_step_prof();
        dp.begin_step_if_enabled();
        const auto step_t0 = dp.active ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (dp.active) {
            if (!dp.ev_step_start) FUSIONRT_CUDA_CHECK(cudaEventCreate(&dp.ev_step_start));
            if (!dp.ev_embed_done) FUSIONRT_CUDA_CHECK(cudaEventCreate(&dp.ev_embed_done));
            FUSIONRT_CUDA_CHECK(cudaEventRecord(dp.ev_step_start, ctx.stream()));
            embed_step();
            FUSIONRT_CUDA_CHECK(cudaEventRecord(dp.ev_embed_done, ctx.stream()));
        } else {
            embed_step();
        }
        execute_layered_trunk(ctx, weights_, sessions_,
            work_.hidden, {b.host_args, 1}, work_.logits, 1, pos, true, true, false,
            false, nullptr, nullptr, nullptr, nullptr, graph, false,
            graph ? b.args.ptr<int32_t>() + 1 : nullptr,
            graph ? b.args.ptr<int32_t>() + 2 : nullptr);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(b.host_logits.get(), work_.logits.ptr(), b.logits_bytes,
                                           cudaMemcpyDeviceToHost, ctx.stream()));
        if (dp.active) {
            FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            weights_.finish_moe_async_step(ctx, false);
            dp.step_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - step_t0).count();
            dp.finish_step_and_print(ctx.stream(), "bench_decode");
        }
    } else {
        embed_step();
        execute_ir_graph_cuda(weights_.fused_ir(), b.ws, ctx, work_.hidden, b.args, work_.logits, 1, pos, pos,
            graph ? b.args.ptr<int32_t>() + 1 : nullptr, graph ? b.args.ptr<int32_t>() + 2 : nullptr,
            weights_.dense_layers(), weights_.gdn_layers(), sessions_.kv(), sessions_.gdn(), weights_.moe_layers(), true);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(b.host_logits.get(), work_.logits.ptr(), b.logits_bytes,
                                           cudaMemcpyDeviceToHost, ctx.stream()));
    }
}

bool CudaExecutor::bench_decode_prefix(CudaContext& ctx, Bench& b, int pos) {
    const auto device = ctx.activate();
    set_token(ctx, b.host_args);
    const MoeDecodeScope moe_decode(&ctx);
    bool fused = true, has_argmax = false;
    const bool replayed = run_forward_token_step_cuda(ctx, weights_.config(), weights_.embeddings(),
        weights_.fused_ir(), b.ws, work_.hidden, work_.logits, work_.token_ids, work_.position,
        work_.kv_length, nullptr, weights_.dense_layers(), weights_.gdn_layers(), sessions_.kv(), sessions_.gdn(),
        weights_.moe_layers(), sessions_, b.prefix_capture_failed,
        b.graph, b.prefix_captured, fused, has_argmax, b.decode_bucket, b.prefix_cut,
        pos, true, true, false);
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(b.host_logits.get(), work_.logits.ptr(), b.logits_bytes,
                                       cudaMemcpyDeviceToHost, ctx.stream()));
    return replayed;
}

bool CudaExecutor::bench_decode_needs_capture(CudaContext& ctx, const Bench& b, int pos) const {
#ifdef FUSIONRT_HAS_NVRTC
    if (b.megakernel) return !b.graph.valid();
#endif
    return b.decode_bucket != decode_split_bucket(ctx, weights_.config().dense, 1, pos + 1, true);
}

void CudaExecutor::capture_bench(CudaContext& ctx, Bench& b, int size_or_pos, bool prefill) {
    if (prof_acc().enabled) throw std::runtime_error("FUSIONRT_PROFILE uses event timing outside CUDA Graph capture");
    sessions_.require_cuda_graph_headroom(ctx, b.graph);
    if (prefill) prepare_cuda_ir_capture(weights_.fused_ir(), ctx, size_or_pos, true, false);
    else if (!all_experts_resident(weights_.moe_layers())) (void)all_experts_graph_eligible(&ctx, weights_.moe_layers());
    const auto capture = [&] {
        if (prefill) bench_prefill(ctx, b, size_or_pos);
        else bench_decode(ctx, b, size_or_pos, true);
    };
#ifdef FUSIONRT_HAS_NVRTC
    try {
        b.graph.capture(ctx.stream(), capture);
    } catch (const cuda_jit::JitCaptureRejected&) {
        cuda_jit::require_jit_stream_healthy(ctx.stream(), "CUDA benchmark graph capture");
        if (std::exchange(b.megakernel, false)) megakernel_->release_workspace();
        b.ws.decode_jit = nullptr;
        b.graph.capture(ctx.stream(), capture);
    }
#else
    b.graph.capture(ctx.stream(), capture);
#endif
    if (!prefill) b.decode_bucket = decode_split_bucket(ctx, weights_.config().dense, 1, size_or_pos + 1, true);
}

void CudaExecutor::launch_bench(CudaContext& ctx, Bench& b) {
    if (!all_experts_resident(weights_.moe_layers())) {
        for (const auto& p : weights_.moe_pools()) {
            if (p) p->begin_async_step(ctx, ctx.stream());
        }
    }
    b.graph.launch(ctx.stream());
}

void CudaExecutor::clear_bench_graph(Bench& b) {
    b.graph.reset();
    b.prefill_replay = {};
    b.prefix_captured = false;
}

}  // namespace fusionrt
#endif
