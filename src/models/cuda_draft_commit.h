#pragma once

#ifdef FUSIONRT_ENABLE_CUDA
#include "draft_provider.h"
#include "fusionrt/cuda_backend.h"
#include <chrono>

namespace fusionrt {

// Request-local. Host graph time includes the synchronization; device spans can overlap.
struct DraftPhaseProfile {
    using Clock = std::chrono::steady_clock;
    CudaTimingEvent graph_start, graph_end, fold_start, fold_end;
    int anchors = 0, graphs = 0, folds = 0;
    double anchor_host_ms = 0, graph_host_ms = 0, sync_host_ms = 0;
    double graph_stream_ms = 0, fold_stream_ms = 0;
    static double ms(Clock::time_point first, Clock::time_point last) {
        return std::chrono::duration<double, std::milli>(last - first).count();
    }
};

// A proposal consumes the draft ring, never the retired observation frame.
// Keep graph scratch at its captured addresses and lend only that frame to
// target replay. Both streams must be finished before returning pinned picks.
inline void run_draft_graph(CudaContext& ctx, CudaGraphExec& graph, Tensor& frame,
                            const DraftCommit* pending, DraftPhaseProfile* phases = nullptr) {
    const auto stream = ctx.stream();
    const auto aux = ctx.aux_stream();
    using Clock = DraftPhaseProfile::Clock;
    const auto start = phases ? Clock::now() : Clock::time_point{};
    const auto launch = [&](cudaStream_t s) {
        if (phases) phases->graph_start.record(s);
        graph.launch(s);
        if (phases) phases->graph_end.record(s);
    };
    const auto finish = [&](bool folded) {
        const auto submitted = phases ? Clock::now() : Clock::time_point{};
        FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!phases) return;
        const auto end = Clock::now();
        ++phases->graphs;
        phases->graph_host_ms += DraftPhaseProfile::ms(start, end);
        phases->sync_host_ms += DraftPhaseProfile::ms(submitted, end);
        // The existing stream join covers both end events.
        phases->graph_stream_ms += phases->graph_end.elapsed_since(phases->graph_start);
        if (folded) {
            ++phases->folds;
            phases->fold_stream_ms += phases->fold_end.elapsed_since(phases->fold_start);
        }
    };
    if (!pending || !aux || !frame.data || pending->scratch_bytes > frame.nbytes()) {
        launch(stream);
        finish(false);
        return;
    }
    // Includes the preceding draft ring append, metadata and anchor upload.
    FUSIONRT_CUDA_CHECK(cudaEventRecord(ctx.aux_fork_event(), stream));
    FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(aux, ctx.aux_fork_event(), 0));
    try {
        launch(aux);
        FUSIONRT_CUDA_CHECK(cudaEventRecord(ctx.aux_join_event(), aux));
        {
            CudaArena::BorrowedScope scratch(ctx.scratch_arena(), frame.ptr(), frame.nbytes());
            if (phases) phases->fold_start.record(stream);
            pending->submit();
            if (phases) phases->fold_end.record(stream);
        }
        FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(stream, ctx.aux_join_event(), 0));
        finish(true);
    } catch (...) {
        // A failing replay may skip the join. Do not leave graph writes alive
        // beyond the caller's scratch scope or its session rollback.
        (void)cudaStreamSynchronize(aux);
        throw;
    }
}

}  // namespace fusionrt
#endif
