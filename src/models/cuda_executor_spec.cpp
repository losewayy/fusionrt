#include "cuda_executor_internal.h"
#include "adaptive_draft.h"
#include "draft_provider.h"
#include "cuda_memory_budget.h"
#include "cuda_moe_pool.h"
#include "cuda_trunk_policy.h"
#include "gdn_replay_records.h"
#include "../cuda/sequence/flash_attention.h"
#include "../core/spec_cost.h"
#include "fusionrt/sampler.h"

#ifdef FUSIONRT_ENABLE_CUDA

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <unordered_set>

namespace fusionrt {

using namespace cuda_exec_detail;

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
    CudaSpecGraphEntry mtp_chain_while;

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
    spec_graphs_->mtp_chain_while.graph.reset();
    spec_graphs_->mtp_chain_while.failed_key.reset();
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
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    Tensor chain_ctrl;
    cuda_ops::MtpChainControl* h_chain_ctrl = nullptr;
#endif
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
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    static_assert(MtpDraft::kMaxChain <= 8, "MtpChainControl::seeds must cover MtpDraft::kMaxChain");
    draft->chain_ctrl = cuda_scratch(
        ctx, {static_cast<int64_t>((sizeof(cuda_ops::MtpChainControl) + 3) / 4)}, DType::I32);
#endif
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
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
        const size_t ctrl_bytes = ((sizeof(cuda_ops::MtpChainControl) + 15) / 16) * 16;
#else
        const size_t ctrl_bytes = 0;
#endif
        const size_t bytes =
            ctrl_bytes +
            (4 + MtpDraft::kMaxChain * 2 + MtpDraft::kMaxChain + cuda_ops::kTopKMaxRepeatWindow + k_elems) * sizeof(int32_t) +
            (MtpDraft::kMaxChain + 2 * k_elems) * sizeof(float);
        void* raw = nullptr;
        if (cudaHostAlloc(&raw, bytes, cudaHostAllocDefault) == cudaSuccess) {
            draft->pinned.reset(raw);
            auto* base_u8 = static_cast<uint8_t*>(raw);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
            draft->h_chain_ctrl = reinterpret_cast<cuda_ops::MtpChainControl*>(base_u8);
#endif
            auto* p32 = reinterpret_cast<int32_t*>(base_u8 + ctrl_bytes);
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
    int executed_limit = limit;
    bool used_while_graph = false;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    cuda_ops::MtpChainControl stack_ctrl{};
#endif

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    static const bool cond_graph_disabled = []() {
        const char* e = std::getenv("FUSIONRT_MTP_NO_COND_GRAPH");
        return e && e[0] == '1';
    }();
    const auto trunk = CudaTrunkPolicy::from(weights_.config());
    const bool layered = trunk.is_layered();
    const bool same_bucket = !layered && !weights_.dense_layers().empty() &&
        decode_split_bucket(ctx, weights_.dense_layers().back().cfg, 1, start_pos + 1, fused) ==
        decode_split_bucket(ctx, weights_.dense_layers().back().cfg, 1, start_pos + limit, fused);
    if (!cond_graph_disabled && !layered && verify.draft_graph_enabled && !has_penalty &&
        same_bucket && draft.chain_ctrl.data != nullptr && (!stochastic || k > 0)) {
        if (use_shortlist && draft.shortlist_dirty_lo < draft.shortlist_dirty_hi) {
            const int n = draft.shortlist_dirty_hi - draft.shortlist_dirty_lo;
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                draft.shortlist_ids.ptr<int32_t>() + draft.shortlist_dirty_lo,
                draft.shortlist_host.data() + draft.shortlist_dirty_lo,
                static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            draft.shortlist_dirty_lo = 0;
            draft.shortlist_dirty_hi = 0;
        }
        const int H = weights_.config().dense.hidden_size;
        const int seed_cols = trunk.draft_seed_columns(H);
        const int graph_topk = stochastic ? k : 0;
        auto& spec_arena = ctx.scratch_arena();
        const auto mark = spec_arena.mark();
        auto ids = draft.args.slice_dim0(0, 1);
        Tensor draft_logits = dvocab == vocab ? work_.logits : work_.logits.slice_dim0(0, dvocab);
        auto* ctrl_dev = reinterpret_cast<cuda_ops::MtpChainControl*>(draft.chain_ctrl.ptr());

        const auto bucket = (static_cast<uint64_t>(
            decode_split_bucket(ctx, weights_.dense_layers().back().cfg, 1, start_pos + 1, fused)) << 12) |
            (stochastic ? 1ull : 0ull) | (static_cast<uint64_t>(graph_topk) << 3);
        uint64_t chain_hash = 0xcbf29ce484222325ull;
        mix_graph_ptr(chain_hash, ctrl_dev);
        mix_graph_ptr(chain_hash, draft.args.ptr());
        mix_graph_ptr(chain_hash, mtp_seed_.ptr());
        mix_graph_ptr(chain_hash, draft.seed.ptr());
        mix_graph_ptr(chain_hash, draft.hidden.ptr());
        mix_graph_ptr(chain_hash, draft.probability.ptr());
        mix_graph_ptr(chain_hash, draft.mass.ptr());
        mix_graph_ptr(chain_hash, draft.chain_tokens.ptr());
        mix_graph_ptr(chain_hash, draft.chain_confs.ptr());
        mix_graph_ptr(chain_hash, draft.step_vals.ptr());
        mix_graph_ptr(chain_hash, draft.step_ids.ptr());
        mix_graph_ptr(chain_hash, draft.chain_probs.ptr());
        mix_graph_ptr(chain_hash, draft.chain_vals.ptr());
        mix_graph_ptr(chain_hash, draft.chain_ids.ptr());
        mix_graph_ptr(chain_hash, draft.topk_scratch.ptr());
        mix_graph_ptr(chain_hash, dev_map);
        mix_graph_ptr(chain_hash, work_.logits.ptr());
        mix_graph_ptr(chain_hash, mtp.head.ptr());
        mix_graph_ptr(chain_hash, mtp.draft_head_q4.ptr());
        mix_graph_hash(chain_hash, static_cast<uint64_t>(dvocab));
        mix_graph_hash(chain_hash, static_cast<uint64_t>(seed_cols));
        mix_graph_hash(chain_hash, static_cast<uint64_t>(spec_arena.used()));
        mix_graph_hash(chain_hash, (use_shortlist ? 1ull : 0ull) | (static_cast<uint64_t>(verify.rope_offset) << 2));
        if (!sessions_.kv().empty()) {
            mix_graph_ptr(chain_hash, sessions_.kv().back().pages);
            mix_graph_hash(chain_hash, static_cast<uint64_t>(sessions_.kv().back().dtype));
        }

        const CudaSpecGraphKey key{bucket, fused, 0, chain_hash};
        auto& entry = ensure_spec_graphs().mtp_chain_while;
        const uint64_t gen = sessions_.expert_residency_generation();
        if (entry.residency_generation != gen) {
            entry.graph.reset();
            entry.residency_generation = gen;
            entry.failed_key.reset();
        }
        bool ready = entry.graph.valid() && entry.key == key;
        if (!ready && (!entry.failed_key || *entry.failed_key != key)) {
            auto init_fn = [&](cudaGraphConditionalHandle handle) {
                cuda_ops::mtp_chain_while_init(
                    handle, ctrl_dev, dev, mtp_seed_.ptr<float>(), draft.seed.ptr<float>(), seed_cols, stream);
            };
            auto body_fn = [&](cudaGraphConditionalHandle handle) {
                const auto body_mark = spec_arena.mark();
                auto projected = cuda_scratch(ctx, {1, H});
                const CudaIRVision vision{nullptr, verify.rope_offset, {}, 0};
                project_mtp_input(ctx, ids, draft.seed.ptr<float>(), projected.ptr<float>(), 1, false, fused, vision);
                execute_ir_graph_cuda(mtp.graph, draft.ws, ctx, projected, ids, draft_logits,
                    1, start_pos, start_pos, dev + 1, dev + 2, weights_.dense_layers(), weights_.gdn_layers(),
                    sessions_.kv(), sessions_.gdn(), weights_.moe_layers(), fused, nullptr, nullptr, nullptr,
                    !use_shortlist, false, nullptr, draft.hidden.ptr<float>(), nullptr, nullptr, vision);
                if (use_shortlist) {
                    auto* q8 = spec_arena.alloc(row_nbytes(DType::Q8_1, H));
                    cuda_ops::quantize_x_q8_1(draft.hidden.ptr<float>(), nullptr, nullptr, nullptr, q8, 1, H, 0.0f, stream);
                    const Tensor& head = mtp.draft_head_q4.data ? mtp.draft_head_q4 : mtp.head;
                    if (!cuda_ops::gemv_batched_q8_1_indexed(q8, head.ptr(), head.dtype,
                                                             draft.shortlist_ids.ptr<int32_t>(),
                                                             draft_logits.ptr<float>(), 1, dvocab, H, stream))
                        throw std::logic_error("gemv_batched_q8_1_indexed declined shortlisted MTP head");
                }
                if (mtp.head_scale != 1.f)
                    cuda_ops::scale_f32(draft_logits.ptr<float>(), dvocab, mtp.head_scale, stream);
                if (!stochastic) {
                    decode_argmax(ctx, draft_logits, ids, dvocab);
                    if (draft.probability.data) {
                        cuda_ops::argmax_probability_f32(draft_logits.ptr<float>(), dvocab, dev,
                            draft.probability.ptr<float>(), draft.mass.ptr<float>(), stream);
                    }
                    if (dev_map) cuda_ops::map_token_id_i32(dev, dev_map, dvocab, nullptr, stream);
                    cuda_ops::mtp_chain_while_advance_greedy(
                        handle, ctrl_dev, dev,
                        draft.probability.data ? draft.probability.ptr<float>() : nullptr,
                        draft.hidden.ptr<float>(), draft.seed.ptr<float>(), seed_cols,
                        draft.chain_tokens.ptr<int32_t>(),
                        draft.probability.data ? draft.chain_confs.ptr<float>() : nullptr,
                        stream);
                } else {
                    cuda_ops::topk_batch_f32(draft_logits.ptr<float>(), 1, dvocab, graph_topk,
                                             draft.step_vals.ptr<float>(), draft.step_ids.ptr<int32_t>(),
                                             stream, draft.topk_scratch.ptr(), nullptr, 0.0f, nullptr, -1, dev_map);
                    cuda_ops::mtp_chain_while_sample_and_advance_stoch(
                        handle, ctrl_dev, dev,
                        draft.step_vals.ptr<float>(), draft.step_ids.ptr<int32_t>(), graph_topk,
                        draft.hidden.ptr<float>(), draft.seed.ptr<float>(), seed_cols,
                        draft.chain_probs.ptr<float>(), draft.chain_vals.ptr<float>(),
                        draft.chain_ids.ptr<int32_t>(), draft.chain_tokens.ptr<int32_t>(),
                        draft.chain_confs.ptr<float>(), stream);
                }
                spec_arena.reset(body_mark);
            };
            try {
                sessions_.require_cuda_graph_headroom(ctx, entry.graph, start_pos, verify.kv_end);
                entry.graph.capture_while(stream, init_fn, body_fn);
                entry.key = key;
                ready = true;
            } catch (const CudaGraphHeadroomError&) {
                entry.graph.reset();
                entry.failed_key = key;
                spec_arena.reset(mark);
            } catch (const std::runtime_error&) {
                entry.graph.reset();
                entry.failed_key = key;
                spec_arena.reset(mark);
            }
        }
        spec_arena.reset(mark);

        if (ready) {
            auto* h_ctrl = draft.h_chain_ctrl ? draft.h_chain_ctrl : &stack_ctrl;
            h_ctrl->anchor = anchor;
            h_ctrl->start_pos = start_pos;
            h_ctrl->limit = limit;
            h_ctrl->step = 0;
            h_ctrl->executed = 0;
            h_ctrl->spec_p_min = spec_p_min;
            h_ctrl->eff_temp = eff_temp;
            h_ctrl->top_p = params.top_p;
            h_ctrl->min_p = params.min_p;
            h_ctrl->pad = 0;
            for (int i = 0; i < limit; ++i) h_ctrl->seeds[i] = step_seeds[static_cast<size_t>(i)];
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                ctrl_dev, h_ctrl, sizeof(cuda_ops::MtpChainControl), cudaMemcpyHostToDevice, stream));
            entry.graph.launch(stream);
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                &h_ctrl->executed,
                reinterpret_cast<const uint8_t*>(ctrl_dev) + offsetof(cuda_ops::MtpChainControl, executed),
                sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            used_while_graph = true;
        }
    }
#endif

    if (!used_while_graph) {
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
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    if (used_while_graph) {
        const auto* h_ctrl = draft.h_chain_ctrl ? draft.h_chain_ctrl : &stack_ctrl;
        executed_limit = std::clamp(h_ctrl->executed, 0, limit);
        out.steps_executed = executed_limit;
        out.graph_steps = executed_limit;
    }
#endif

    out.tokens.reserve(static_cast<size_t>(executed_limit));
    out.confidences.reserve(static_cast<size_t>(executed_limit));
    if (stochastic) {
        out.topk_k = k;
        out.distributions.reserve(static_cast<size_t>(executed_limit));
        out.topk_vals.reserve(static_cast<size_t>(executed_limit) * static_cast<size_t>(k));
        out.topk_ids.reserve(static_cast<size_t>(executed_limit) * static_cast<size_t>(k));
    }
    for (int i = 0; i < executed_limit; ++i) {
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


}  // namespace fusionrt
#endif
