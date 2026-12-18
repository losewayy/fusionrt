#include "cuda_executor_internal.h"
#include "cuda_moe_pool.h"
#include "cuda_trunk_policy.h"

#ifdef FUSIONRT_ENABLE_CUDA

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace fusionrt {

using namespace cuda_exec_detail;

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
