#include "adaptive_draft.h"
#include "cuda_executor_internal.h"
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
#include "../core/moe_elastic_budget.h"
#include "../core/moe_route_trace.h"
#include "fusionrt/cost_model.h"
#include "fusionrt/sampler.h"
#include "fusionrt/transition_profile.h"
#include "fusionrt/vision.h"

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

namespace cuda_exec_detail {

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

void decode_argmax(CudaContext& ctx, const Tensor& logits, Tensor& token, int vocab_size,
                          int* graph_pos, int* graph_kv_len) {
    auto& arena = ctx.scratch_arena();
    auto mark = arena.mark();
    void* scratch = vocab_size >= 32768 ? arena.alloc(cuda_ops::kArgmaxScratchBytes) : nullptr;
    cuda_ops::argmax_f32(logits.ptr<float>(), vocab_size, token.ptr<int32_t>(), ctx.stream(),
                         scratch, graph_pos, graph_kv_len, static_cast<int>(token.shape[0] - 1));
    arena.reset(mark);
}

bool all_experts_resident(const std::vector<CudaSparseMoELayer>& layers) {
    return std::all_of(layers.begin(), layers.end(), [](const auto& layer) {
        return layer.cfg.gpu_resident_experts == layer.cfg.num_experts;
    });
}

bool moe_layer_graph_eligible(CudaContext* ctx, const CudaSparseMoELayer& layer) {
    if (layer.cfg.gpu_resident_experts == layer.cfg.num_experts) return true;
    auto* pool = layer.global_pool.get();
    if (!pool || layer.pool_layer_index < 0 || pool->prefill_active) return false;
    if (layer.cfg.top_k > cuda_ops::kMoeAsyncMaxK) return false;
    if (!ctx) return pool->l1_slots > 0 && pool->d_slot_map.data != nullptr;
    return ctx->cpu_moe_q8() && !ctx->moe_route_trace && pool->ensure_async_ring(*ctx);
}

bool all_experts_graph_eligible(CudaContext* ctx, const std::vector<CudaSparseMoELayer>& layers) {
    return std::all_of(layers.begin(), layers.end(), [&](const auto& layer) {
        return moe_layer_graph_eligible(ctx, layer);
    });
}

std::optional<std::pair<int, int>> resident_graph_prefix(const MiniGraph& graph, const std::vector<CudaSparseMoELayer>& layers,
                                  CudaIRWorkspace* ws) {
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

}  // namespace cuda_exec_detail

using namespace cuda_exec_detail;

bool CudaModelWeights::recommended_cuda_graph() const {
    if (CudaTrunkPolicy::from(config()).is_layered()) return recommend_cuda_graph_ && !streams_weights();
    return recommend_cuda_graph_ && (!streams_weights() || resident_graph_prefix(fused_ir(), moe_layers()).has_value());
}

namespace cuda_exec_detail {
void embed_tokens(CudaContext& ctx, const Tensor& table, const Tensor& ids, Tensor& hidden,
                         int rows, int width, float scale, int* invalid_token) {
    cuda_ops::embed_lookup_f32(table.ptr(), table.dtype, ids.ptr<int32_t>(), hidden.ptr<float>(),
                               rows, width, static_cast<int>(table.shape[0]), ctx.stream(), invalid_token);
    if (table.hadamard_block) {
        cuda_ops::blockwise_hadamard_f32(hidden.ptr<float>(), table.hadamard_signs, hidden.ptr<float>(),
                                         rows, width, table.hadamard_block, ctx.stream(), true);
    }
    if (scale != 1.0f) cuda_ops::scale_f32(hidden.ptr<float>(), rows * width, scale, ctx.stream());
}

bool run_forward_token_step_cuda(
    CudaContext& ctx, const HybridModelConfig& cfg,
    const Tensor& tok_embeddings, const MiniGraph& ir, CudaIRWorkspace& ws,
    Tensor& hidden_buf, Tensor& logits_buf, Tensor& tok_id_dev, Tensor& pos_dev, Tensor& kv_len_dev, int* invalid_token,
    const std::vector<CudaDenseGQALayer>& dense_layers,
    const std::vector<CudaGatedDeltaNetLayer>& gdn_layers,
    const std::vector<CudaKvView>& kv_states, const std::vector<CudaGdnState>& gdn_states,
    const std::vector<CudaSparseMoELayer>& moe_layers,
    const CudaSessionManager& sessions, DecodeGraphAdmission& capture_admission,
    CudaGraphExec& decode_graph, bool& graph_captured, bool& graph_fused_flag, bool& graph_has_argmax,
    int& graph_split_bucket, int& graph_prefix_cut,
    int pos, bool use_fused, bool use_graph, bool with_argmax, bool first_step,
    OpTrace* trace, CudaOpTimer* timer, int rope_offset, int kv_end) {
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
            capture_admission.denied(pos / kKvPageTokens, dynamic_cast<const CudaGraphHeadroomError*>(&error) != nullptr);
            std::clog << "CUDA Graph capture failed, using eager: " << error.what() << '\n';
            run_body(false);
            return false;
        }
    };

    use_graph &= capture_admission.allows(pos / kKvPageTokens);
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

}  // namespace cuda_exec_detail

int CudaExecutor::prefill_batch_limit(CudaContext& ctx, bool verify) const {
    return prefill_workspace(ctx, verify, ctx.prefill_batch()).rows;
}

CudaExecutor::PrefillWorkspace CudaExecutor::prefill_workspace(CudaContext& ctx, bool verify,
                                                              int row_limit, size_t resident_bytes) const {
    const auto& d = weights_.config().dense;
    const auto& g = weights_.config().gdn;
    const size_t dense_extra = cuda_dense_prefill_floats_per_row(d, weights_.dense_layers());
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
    struct PendingRange {
        size_t key_index = 0;
        size_t first_host = 0;
        size_t host_count = 0;
    };
    std::vector<PendingRange> pending_ranges;
    std::vector<HostTensor> hosts;
    std::vector<std::pair<const void*, size_t>> sources;
    auto prepare = [&](const Tensor& t) {
        const auto bytes = t.contiguous_bytes();
        if (t.backend != Backend::CUDA || (bytes && !t.data))
            throw std::invalid_argument("Invalid CUDA download source");
        const auto dims = t.dimensions();
        HostTensor ht = HostTensor::create({dims.begin(), dims.end()}, t.dtype);
        ht.desc.name = t.name;
        hosts.push_back(std::move(ht));
        sources.emplace_back(t.ptr(), bytes);
    };
    for (size_t s = 0; s < spans.size(); ++s) {
        const auto& span = spans[s];
        // Hash projected content, not placeholder IDs or CUDA addresses. DeepStack
        // inputs affect the trunk independently of the initial image rows.
        uint64_t hash = kVisionFeatureHashSeed;
        if (span.content_hash.has_value()) {
            hash = *span.content_hash;
        } else {
            const size_t first = hosts.size();
            prepare(span.rows);
            for (const auto& t : span.deepstack) prepare(t);
            pending_ranges.push_back({s, first, hosts.size() - first});
        }
        keys.push_back({span.start, span.start + static_cast<int>(span.rows.shape[0]),
                        span.grid_width, span.grid_height, span.bidirectional, hash});
    }
    if (!pending_ranges.empty()) {
        const auto device = ctx.activate();
        bool pending_sync = false;
        struct SyncGuard {
            CudaContext& ctx;
            bool& pending;
            ~SyncGuard() {
                if (pending) (void)cudaStreamSynchronize(ctx.stream());
            }
        } guard{ctx, pending_sync};
        for (size_t i = 0; i < hosts.size(); ++i) {
            if (!sources[i].second) continue;
            pending_sync = true;
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(hosts[i].storage.data(), sources[i].first,
                                                sources[i].second, cudaMemcpyDeviceToHost, ctx.stream()));
        }
        if (pending_sync) {
            ctx.synchronize();
            pending_sync = false;
        }
        for (const auto& range : pending_ranges) {
            uint64_t hash = kVisionFeatureHashSeed;
            for (size_t i = 0; i < range.host_count; ++i)
                hash = mix_vision_feature_bytes(hash, hosts[range.first_host + i].bytes());
            keys[range.key_index].content = hash;
        }
    }
    return keys;
}

namespace cuda_exec_detail {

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
}  // namespace cuda_exec_detail

namespace {
constexpr int kWindowPrefillRows = kMoePrefillLayerTileRows;
}  // namespace

void CudaExecutor::execute_prefill_chunks(CudaContext& ctx, const int32_t* token_ids, int count,
                                         int start_pos, bool use_fused, LayerTrace* layer_trace,
                                         OpTrace* op_trace, bool compute_logits, bool save_prefix_checkpoints,
                                         std::span<const InputEmbedding> inputs_embeds,
                                         const std::atomic_bool* cancel, PrefillReplay* replay, bool allow_row_prune,
                                         int prefix_anchor_tokens, bool* rows_pruned, int rope_offset,
                                         DraftProvider* draft, CudaPrefillProgress* progress) {
    // Admission covers the whole turn. Map KV and side state only through
    // this phase, and release all borrowed expert windows before growing.
    std::optional<ImagePrefillSuffix> suffix;
    if (use_fused && !capture_mtp_hidden_ && !sizing_workspace_ && !layer_trace && !op_trace &&
        !replay && !ctx.moe_route_trace &&
        !weights_.loop_plan().enabled()) {
        const auto images = inputs_embeds;
        const int origin = start_pos;
        const int initial_offset = rope_offset;
        while (count > 0) {
            int rows = sessions_.elastic_prefill_rows(start_pos, count);
            if (rows >= count) break;
            if (inputs_embeds.empty() && save_prefix_checkpoints && prefix_anchor_tokens > start_pos + rows &&
                prefix_anchor_tokens - start_pos - rows < kWindowPrefillRows / 2)
                rows = std::min(count, prefix_anchor_tokens - start_pos);
            const auto phase = image_prefill_phase(inputs_embeds, count, rows);
            rows = phase.rows;
            if (rows == count) break; // A leading image includes the final logits row.
            const bool anchor = save_prefix_checkpoints && prefix_anchor_tokens > start_pos &&
                                prefix_anchor_tokens <= start_pos + rows;
            const bool skip = draft && draft->window_size() > 0 && count - rows >= draft->window_size();
            execute_prefill_phase(ctx, token_ids, rows, start_pos, use_fused, nullptr, nullptr, false,
                                  anchor, phase.spans, cancel, nullptr, false, prefix_anchor_tokens, nullptr,
                                  rope_offset, skip ? nullptr : draft, progress);
            if (skip) draft->skip_prefill(start_pos, rows, {token_ids, static_cast<size_t>(rows)});
            weights_.finish_moe_async_step(ctx, true);
            start_pos += rows;
            token_ids += rows;
            count -= rows;
            if (anchor && start_pos == prefix_anchor_tokens)
                save_prefix_checkpoint(ctx, start_pos, nullptr, true);
            if (!inputs_embeds.empty()) {
                // Always rebase from the original suffix. Earlier cached
                // images are already accounted for in initial_offset.
                suffix.emplace(images, start_pos - origin);
                inputs_embeds = suffix->spans;
                rope_offset = initial_offset + suffix->rope_offset;
            }
        }
    }
    execute_prefill_phase(ctx, token_ids, count, start_pos, use_fused, layer_trace, op_trace, compute_logits,
                          save_prefix_checkpoints, inputs_embeds, cancel, replay, allow_row_prune,
                          prefix_anchor_tokens, rows_pruned, rope_offset, draft, progress);
}

void CudaExecutor::execute_prefill_phase(CudaContext& ctx, const int32_t* token_ids, int count,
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
    const bool loop_enabled = weights_.loop_plan().enabled();
    const int nextn_cols = trunk.draft_seed_columns(H);
    const auto& ir = use_fused ? weights_.fused_ir() : weights_.raw_ir();
    CudaIRWorkspace ws(ir, &weights_);
    ws.dsa_keys = &sessions_.dsa_keys();
    if (!layered && !loop_enabled && allow_row_prune && compute_logits && !layer_trace && !op_trace && !replay && inputs_embeds.empty() && !rope_offset) {
        const auto prune = prefill_row_prune(ctx, weights_, ir, capture_mtp_hidden_);
        ws.prefill_tail = prune.tail;
        ws.compact_prefill_last = prune.compact_last;
    }
    const auto prefix = !layered && !loop_enabled && replay && replay->enabled && inputs_embeds.empty() && !rope_offset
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
    // Adaptive CPU routing depends on current residency and observed timings.
    // Keep it out of both shared-window paths for reproducible prompt state.
    const bool allow_adaptive_share = !(weights_.config().qwen4exp.enabled() && qwen4_prefill::enabled());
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
    // A cached image leaves only a scalar rotary offset. These text paths
    // pass it through to attention; no image mask or DeepStack rows remain.
    const bool shared_text_window = inputs_embeds.empty() &&
        (!layered || (cpu_passes > 1) || (pcie_bw > cpu_bw)) && count >= minimum &&
        !pools.empty() && std::ranges::all_of(pools, [](const auto& p) { return p && p->readonly_cache; });
    const bool allow_prefill_windows = !loop_enabled &&
        (count >= kWindowPrefillRows || image_window || shared_text_window) &&
        !ctx.moe_route_trace && (!cancel || !cancel->load(std::memory_order_relaxed));
    const auto ranked_mode = qwen4_prefill::ranked_prompt(pools);
    const bool ranked_chunks = !loop_enabled && layered && use_fused && !allow_prefill_windows && !sizing_workspace_ &&
        !ctx.moe_route_trace && !replay && inputs_embeds.empty() && !layer_trace && !op_trace &&
        ranked_mode != qwen4_prefill::RankedPrompt::Disabled;
    const bool group_prompt = !loop_enabled && ranked_chunks && !capture_mtp_hidden_ && !pa.enabled &&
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
    if (!loop_enabled && allow_prefill_windows && use_fused && !prefix && !ws.prefill_tail) {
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
    if (lean_checkpoints && inputs_embeds.empty() && !rope_offset && count >= kWindowPrefillRows &&
        prefix_anchor_tokens > start_pos && prefix_anchor_tokens < end &&
        (prefix_anchor_tokens - start_pos) < kWindowPrefillRows / 2) {
        prefix_anchor_tokens = 0;
    }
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
            const bool layered_tiled = !layer_tile && layered && rows > kMoePrefillUntiledRows;
            if (layer_tile) tile = std::min(rows, layer_tile);
            else if (layered_tiled) tile = kMoePrefillLayerTileRows;
            if (tile < minimum || (!layered_tiled && rows % tile && rows % tile < minimum)) return false;
            begin += rows;
            if (start_pos + begin == boundary && boundary < end) boundary = checkpoint_after(boundary, cursor);
        }
        return true;
    };

    std::vector<CudaIRSegment> layer_plan;
    int layer_tile = 0;
    bool pool_entered = false;
    bool borrowed_res_hc_bf16 = false;
    const int logical_rows = std::min({count, ctx.prefill_batch(), weights_.config().dense.max_seq_len});
    // A ranked sweep also needs grouped projection and residual storage. The
    // eager row limit alone can fit the input while the live tensors overflow.
    if (layered && !ordered_layers.empty() &&
        (count > capacity || (ranked_mode == qwen4_prefill::RankedPrompt::NativeFp4 && !sizing_workspace_)) && !capture_mtp_hidden_ &&
        !layer_trace && !op_trace && !replay &&
        (inputs_embeds.empty() || (image_window && !gemma_images && image_end == end))) {
        // Borrow a contiguous slice of the MoE L1 tail as transient prefill scratch so long prompts
        // execute in a single cold-expert sweep instead of streaming cold weights once per 4K chunk.
        const int max_single_rows = std::min({count, weights_.config().dense.max_seq_len, detail::kMoePrefillSweepRows});
        const int baseline_rows = (count <= max_single_rows) ? count : ((count + 1) / 2 <= max_single_rows ? (count + 1) / 2 : max_single_rows);
        // A wider sweep changes only the storage lifetime across layers. Keep
        // the exact 1024-row trunk tiles and all checkpoint boundaries. If the
        // GPU pool cannot lend enough consecutive slots, retry the original plan.
        const bool has_mmq_moe = std::ranges::any_of(weights_.moe_layers(), [](const auto& ml) {
            return ml.gpu_gate_up_w.data != nullptr && !cuda_ops::native_fp4_moe(ml.gpu_gate_up_w.dtype);
        });
        const auto try_sweep_impl = [&](int target_rows, bool include_qsa_dequant, bool include_moe_chunk,
                                        bool compact = false) {
            const auto& d = weights_.config().dense;
            const auto& g = weights_.config().gdn;
            const auto physical = cuda_prefill_rows(static_cast<size_t>(target_rows), true);
            const size_t sub_rows = physical.attention;
            const size_t residual_streams = static_cast<size_t>(trunk.layered_residual_streams);
            const size_t ple_w = weights_.has_per_layer_embeddings()
                ? static_cast<size_t>(weights_.per_layer_embedding_width())
                : static_cast<size_t>(weights_.layered_ple_width());
            // Preserve the FP32 residuals of the offset-aware window path.
            const bool use_bf16_res_hc = !rope_offset && weights_.config().qwen4exp.enabled() && !qwen4_prefill::active &&
                !layer_trace && use_fused && !capture_mtp_hidden_ && ctx.info().sm_major >= 8 &&
                target_rows >= kMoePrefillLayerTileRows;
            const size_t res_hc_bytes = detail::checked_align_up(
                residual_streams * static_cast<size_t>(d.hidden_size) *
                    prefill_residual_column_bytes(target_rows, use_bf16_res_hc),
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
            const size_t need_scratch = detail::checked_align_up(carry_bytes + draft_bytes + sub_bytes + (size_t{16} << 20), size_t{256});
            const int saved_checkpoint = checkpoint;
            const size_t saved_next_cp = next_checkpoint;
            if (lean_checkpoints && count <= target_rows) {
                checkpoint = single_sweep_checkpoint(start_pos, end, prefix_anchor_tokens, save_prefix_checkpoints);
                next_checkpoint = full_page_offsets.size();
            }
            const bool rows_ok = grouped_rows_fit(target_rows, 0);
            const int sweeps = std::max(1, (count + std::max(1, target_rows) - 1) / std::max(1, target_rows));
            if (rows_ok && prefill_pool_guard.enter(count, true, ordered_layers, kBorrowedGroupedFloor, true,
                                                    need_scratch, res_hc_bytes,
                                                    allow_adaptive_share && target_rows <= kMoePrefillUntiledRows,
                                                    compact ? std::optional{draft_bytes} : std::nullopt,
                                                    sweeps) &&
                prefill_pool_guard.borrowed_scratch() != nullptr) {
                // Only the final unreserved tile after an explicit checkpoint
                // can share this sweep. Leave the live logits row untouched.
                const int suffix_rows = end - checkpoint;
                if (inputs_embeds.empty() && !rope_offset &&
                    target_rows == count && start_pos == 0 && use_fused && !compute_logits && !sizing_workspace_ &&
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
                borrowed_res_hc_bf16 = use_bf16_res_hc;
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
        if (!pool_entered && sessions_.has_elastic_vmm_pools()) {
            // Before falling back to eager rows, trade overlap for fewer
            // full scans of the expert bank. Positions stay in the original
            // arena and offset-aware residuals keep the FP32 layout above.
            for (int rows = kMoePrefillUbatchMax; rows > capacity && rows >= kWindowPrefillRows; rows /= 2) {
                if (rows <= count && try_sweep_impl(rows, false, false, true)) break;
            }
        }
    }
    if (!pool_entered && !layered && !ordered_layers.empty() && std::max(count, logical_rows) > capacity &&
        !capture_mtp_hidden_ && !layer_trace && !op_trace && inputs_embeds.empty()) {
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
                    const int sweeps = std::max(1, (count + std::max(1, target_rows) - 1) / std::max(1, target_rows));
                    if (grouped_rows_fit(target_rows, target_tile) &&
                        prefill_pool_guard.enter(count, true, ordered_layers, kBorrowedGroupedFloor, true,
                                                 need_scratch, 0, false, std::nullopt, sweeps) &&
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
                const int sweeps = std::max(1, (count + std::max(1, logical_rows) - 1) / std::max(1, logical_rows));
                if (grouped_rows_fit(logical_rows, tiled.rows) &&
                    prefill_pool_guard.enter(count, true, ordered_layers, tiled.grouped_bytes, true, 0, 0, false,
                                             std::nullopt, sweeps)) {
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
        const int sweeps = std::max(1, (count + std::max(1, capacity) - 1) / std::max(1, capacity));
        prefill_pool_guard.enter(count, allow_prefill_windows, ordered_layers, eager.grouped_bytes,
                                 /*require_shared=*/count < kWindowPrefillRows, 0, 0,
                                 allow_adaptive_share && !(layered && capacity > kMoePrefillUntiledRows),
                                 std::nullopt, sweeps);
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
                prompt_suffix.get(), rows >= kWindowPrefillRows || !inputs_embeds.empty() ? progress : nullptr,
                borrowed_res_hc_bf16 && nextn == nullptr);
            if (draft) {
                if (group && observation) group->commit(ctx, *draft, position, *observation, host_tokens);
                else if (need_draft_chunk) draft->commit(ctx, position, rows, host_tokens);
                else draft->skip_prefill(position, rows, host_tokens);
            }
            if (group) {
                group->publish();
                for (const auto& pool : weights_.moe_pools()) {
                    if (pool && !pool->fprof_seeded && !pool->has_decoded()) {
                        pool->promote_cold_start_from_prefill(ctx);
                    }
                }
            }
        } else if (layer_tile) {
            execute_cuda_layer_prefill(ctx, ws, sessions_, layer_plan, hidden, ids, work_.logits,
                position, rows, layer_tile, last && compute_logits, cancel, progress, rope_offset);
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
        } else if (save_prefix_checkpoints && !last && (borrowed_scratch_scope || layer_tile) &&
                   !prompt_suffix && position + rows < end && safe_boundary(position + rows) == position + rows) {
            // Live-slot checkpoints are O(1) (~67 MiB on Qwen4-35B-A3B regardless of context),
            // so preserve completed sweep boundaries for rollback on cancel or save failure.
            save_prefix_checkpoint(ctx, position + rows, nullptr, position + rows == prefix_anchor_tokens);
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
    // Each pass inherits the offset from cached images and advances it only
    // for images consumed here. The KV cursor always advances by physical rows.
    if (!inputs_embeds.empty() && !layer_trace && !op_trace && use_fused &&
        !capture_mtp_hidden_ && !ctx.moe_route_trace && !weights_.moe_pools().empty() &&
        CudaTrunkPolicy::from(weights_.config()).is_layered()) {
        const int anchor = save_prefix_checkpoints && prefix_anchor_tokens > start_pos
            ? prefix_anchor_tokens - start_pos : 0;
        const auto plan = image_prefill_plan(inputs_embeds, count, anchor, kWindowPrefillRows, kKvPageTokens);
        const auto consume = [&](int rows, std::span<const InputEmbedding> images) {
            const bool skip = draft && draft->window_size() > 0 && count - rows >= draft->window_size();
            execute_prefill_chunks(ctx, token_ids, rows, start_pos, use_fused, nullptr, nullptr, false,
                                   save_prefix_checkpoints, images, cancel, nullptr, false, prefix_anchor_tokens,
                                   nullptr, rope_offset, skip ? nullptr : draft, progress);
            if (skip) draft->skip_prefill(start_pos, rows, {token_ids, static_cast<size_t>(rows)});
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
        // Return the borrowed scratch and retain a checkpoint after the image.
        // The remaining text can be a short logits tail or a long continuation.
        if (plan.media) {
            consume(plan.media, inputs_embeds);
            inputs_embeds = {};
        }
    }
    // Once a windowed prompt reaches a checkpoint, replay its unaligned
    // tail like live decode, including when no disk archive is configured.
    const bool loop_enabled = weights_.loop_plan().enabled();
    const bool canonical = !loop_enabled && weights_.config().qwen4exp.enabled() && ctx.kv_dtype() != DType::F32 &&
        use_fused && !layer_trace && !op_trace && inputs_embeds.empty() && !rope_offset &&
        (qwen4_prefill::enabled() || (!ctx.moe_route_trace &&
         static_cast<int64_t>(start_pos) + count >= kWindowPrefillRows &&
         qwen4_prefill::ranked_prompt(weights_.moe_pools()) == qwen4_prefill::RankedPrompt::NativeFp4));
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
                                   save_prefix_checkpoints, inputs_embeds, cancel, nullptr, allow_row_prune && !loop_enabled,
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
    using Kind = CudaSessionManager::CheckpointKind;
    const auto kind = canonical_prompt ? Kind::canonical_prompt : logits ? Kind::prompt : Kind::intermediate;
    sessions_.save_cuda_checkpoint(ctx, tokens, logits, hidden, pinned, kind);
}

std::vector<float> CudaExecutor::prefill_cached(CudaContext& ctx, const std::vector<int32_t>& prompt,
                                               bool fused, int* prefilled_tokens, LayerTrace* trace,
                                               OpTrace* op_trace, const std::atomic_bool* cancel,
                                               int prefix_anchor_tokens, std::span<const InputEmbedding> embeds,
                                               std::span<const CudaPrefixImage> images, DraftProvider* draft,
                                               CudaPrefillProgress* progress, bool internal_continuation,
                                               GenerationStats::PrefixReuse* reuse) {
    if (cancel && cancel->load(std::memory_order_relaxed)) throw CudaPrefillCancelled{};
    TransitionProfiler::instance().reset();
    const int length = static_cast<int>(prompt.size());
    int safe_prefix = 0;
    sessions_.set_last_prefix_prepare_ms(0.0);
    try {
        using Output = CudaSessionManager::PrefixOutput;
        const auto prep_t0 = std::chrono::steady_clock::now();
        auto [prefix, checkpoint_pages, common] = sessions_.prepare_prefix(ctx, prompt, fused,
            trace || op_trace ? Output::recompute_logits : Output::cached_logits,
            work_.logits, capture_mtp_hidden_ ? &mtp_seed_ : nullptr, false, images);
        const double prep_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - prep_t0).count();
        sessions_.set_last_prefix_prepare_ms(prep_ms);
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
        if (reuse) *reuse = {common, prefix};
        if (progress) progress->start(prefix);
        if (draft) (void)draft->rewind_to(std::span<const int32_t>(prompt).first(static_cast<size_t>(prefix)), images);
        if (checkpoint_pages && prefix_anchor_tokens > 0 && prefix_anchor_tokens < length &&
            prefix == prefix_anchor_tokens && !sessions_.pin_checkpoint(prefix_anchor_tokens)) {
            save_prefix_checkpoint(ctx, prefix_anchor_tokens, nullptr, true);
        }
        std::vector<float> logits;
        if (prefix == length) {
            sessions_.materialize_deferred_regrow(ctx);
            if (!capture_mtp_hidden_) ensure_kv(ctx, length, length);
            auto saved_logits = ctx.download(work_.logits);
            logits.assign(saved_logits.data<float>(), saved_logits.data<float>() + weights_.config().vocab_size);
        } else {
            const bool measure_prefill = prefix == 0 &&
                (capture_mtp_hidden_ || (fused && !trace && !op_trace && embeds.empty()));
            const auto start = measure_prefill ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const ImagePrefillSuffix suffix(embeds, prefix);
            logits = prefill_cuda_impl(ctx, prompt.data() + prefix, length - prefix, prefix, fused,
                                       trace, op_trace, checkpoint_pages, suffix.spans, cancel, !draft,
                                       prefix_anchor_tokens, suffix.rope_offset, draft, progress);
            sessions_.materialize_deferred_regrow(ctx);
            if (measure_prefill) sessions_.observe_prefix_prefill(length, std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count());
            const bool canonical = weights_.config().qwen4exp.enabled() &&
                qwen4_prefill::enabled() && embeds.empty() && fused && length - prefix >= 2 &&
                qwen4_prefill::aligned_checkpoint(length) &&
                (prefix == 0 || sessions_.is_canonical_prompt_checkpoint(prefix));
            // A retry may contain noncanonical sampled IDs. Keep the external
            // prompt available if the client re-encodes the answer differently.
            if (internal_continuation) save_decode_checkpoint(ctx, length, &work_.logits);
            else save_prefix_checkpoint(ctx, length, &work_.logits, false, canonical);
        }
        sessions_.retain_tokens(prompt, fused, images);
        if (prefilled_tokens) *prefilled_tokens = length - prefix;
        return logits;
    } catch (const CudaPrefillCancelled&) {
        sessions_.discard_deferred_regrow(ctx);
        const int rollback_limit = sessions_.gdn().empty() ? safe_prefix : length;
        sessions_.rollback_to_prefix(ctx, prompt, rollback_limit, fused, images);
        throw;
    } catch (...) {
        sessions_.discard_deferred_regrow(ctx);
        sessions_.clear_cuda_history();
        sessions_.truncate(0);
        sessions_.trim_active_qsa_backing(ctx, 0);
        throw;
    }
}

int CudaExecutor::prefill_draft_cached(CudaContext& ctx, const std::vector<int32_t>& prompt, bool fused,
                                       const std::atomic_bool* cancel) {
    if (cancel && cancel->load(std::memory_order_relaxed)) throw CudaPrefillCancelled{};
    const auto hit = sessions_.prepare_prefix(ctx, prompt, fused, CudaSessionManager::PrefixOutput::state_only);
    const int prefix = hit.length;
    const int length = static_cast<int>(prompt.size());
    if (prefix == length) ensure_kv(ctx, length, length);
    else {
        execute_prefill_chunks(ctx, prompt.data() + prefix, length - prefix, prefix, fused, nullptr, nullptr,
                               false, hit.checkpoint_pages, {}, cancel);
        save_prefix_checkpoint(ctx, length, nullptr);
    }
    return prefix;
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

void CudaExecutor::prepare_decode_kv(CudaContext& ctx, int first_write, int tokens, int end, bool graph, bool ensure) {
    const auto generation = sessions_.expert_residency_generation();
    const int horizon = std::max(tokens, end);
    sessions_.prepare_decode_memory(ctx, first_write, horizon, graph);
    if (ensure) ensure_kv(ctx, first_write, tokens);
    // A resize (including one by KV growth) invalidated the executable.
    // Pay for recapture before binding it, never inside a graph traversal.
    if (graph && generation != sessions_.expert_residency_generation())
        sessions_.prepare_cuda_graph_memory(ctx, first_write, horizon);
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
    DecodeGraphAdmission capture;
    VerificationGraphAdmission layered_capture;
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
    prepare_decode_kv(ctx, pos, pos + 1, r.kv_end, graph, ensure);
    const bool layered = CudaTrunkPolicy::from(weights_.config()).is_layered();
    const int page = pos / kKvPageTokens;
    if (graph && !r.trace && layered && layered_verification_deferred(sessions_, 1) &&
        r.layered_capture.prepare(page, [&] {
            const auto pending_kv = sessions_.pending_graph_kv_bytes(pos, std::max(pos + 1, r.kv_end));
            return sample_cuda_memory(ctx).has_graph_headroom(ctx.device_profile().elastic_vram, pending_kv);
        })) {
        prepare_layered_verification(ctx, sessions_, 1, pos, std::max(pos + 1, r.kv_end));
    }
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
    if (layered) {
        auto& dp = decode_step_prof();
        if (r.trace) r.trace->bind_device(ctx.device_identity());
        dp.begin_step_if_enabled(r.trace != nullptr);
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
        const bool use_layered_graph = graph && r.trace == nullptr;
        if (use_layered_graph) {
            const int kv_len = pos + 1;
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(work_.position.ptr(), &pos, sizeof(pos), cudaMemcpyHostToDevice, ctx.stream()));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(work_.kv_length.ptr(), &kv_len, sizeof(kv_len), cudaMemcpyHostToDevice, ctx.stream()));
        }
        execute_layered_trunk(ctx, weights_, sessions_,
            work_.hidden, {&host_tok, 1}, work_.logits, 1, pos, r.fused, true, false,
            false, nullptr, nullptr, nullptr, nullptr, use_layered_graph, false,
            use_layered_graph ? work_.position.ptr<int>() : nullptr,
            use_layered_graph ? work_.kv_length.ptr<int>() : nullptr,
            use_layered_graph ? std::max(pos + 1, r.kv_end) : 0,
            nullptr, r.rope_offset);
        if (use_layered_graph && layered_verification_deferred(sessions_, 1))
            r.layered_capture.denied(page);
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
            dp.finish_step(ctx.stream(), "decode", r.trace);
        }
        return use_layered_graph && layered_trunk_graph_ready(sessions_, 1);
    }
    const bool used_graph = run_forward_token_step_cuda(ctx, weights_.config(), weights_.embeddings(), r.ir, r.ws,
        work_.hidden, work_.logits, work_.token_ids, work_.position, work_.kv_length, work_.invalid_token.ptr<int>(),
        weights_.dense_layers(), weights_.gdn_layers(), sessions_.kv(), sessions_.gdn(), weights_.moe_layers(),
        sessions_, r.capture, work_.decode_graph, work_.graph_captured, work_.graph_fused, work_.graph_has_argmax,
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
    if (weights_.loop_plan().enabled()) return false;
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
        prepare_decode_kv(ctx, row.position, row.position + 1, row.position + 1, false);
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
    std::span<const int32_t> repeat_history, float draft_temp_scale,
    std::span<const int32_t> extra_seen) {
    const int vocab_size = weights_.config().vocab_size;
    const int k = params.temperature <= 0.0f ? 1 : std::min(vocab_size, params.top_k);
    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();
    auto& staging = ensure_verify_staging(ctx);
    const bool use_pinned = staging.block != nullptr;
    auto* out_values = static_cast<float*>(arena.alloc(static_cast<size_t>(k) * sizeof(float)));
    auto* out_indices = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(k) * sizeof(int32_t)));
    void* scratch = vocab_size > 4096 ? arena.alloc(cuda_ops::topk_batch_scratch_bytes(1, k)) : nullptr;
    int32_t* dev_extra = nullptr;
    int n_extra = 0;
    if (!extra_seen.empty() && (params.presence_penalty != 0.0f || params.repeat_penalty > 1.0f)) {
        if (extra_seen.size() > 8) {
            throw std::invalid_argument("sample_topk_distribution_gpu extra_seen exceeds 8");
        }
        n_extra = static_cast<int>(extra_seen.size());
        dev_extra = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(n_extra) * sizeof(int32_t)));
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dev_extra, extra_seen.data(),
                                            static_cast<size_t>(n_extra) * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, ctx.stream()));
    }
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
                             ctx.stream(), scratch, presence_mask, params.presence_penalty, dev_extra, n_extra, nullptr,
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

}  // namespace fusionrt
#endif
