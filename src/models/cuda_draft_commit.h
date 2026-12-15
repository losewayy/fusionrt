#pragma once

#ifdef FUSIONRT_ENABLE_CUDA
#include "draft_provider.h"
#include "fusionrt/cuda_backend.h"

namespace fusionrt {

// A proposal consumes the draft ring, never the retired observation frame.
// Keep graph scratch at its captured addresses and lend only that frame to
// target replay. Both streams must be finished before returning pinned picks.
inline void run_draft_graph(CudaContext& ctx, CudaGraphExec& graph, Tensor& frame,
                            const DraftCommit* pending) {
    const auto stream = ctx.stream();
    const auto aux = ctx.aux_stream();
    if (!pending || !aux || !frame.data || pending->scratch_bytes > frame.nbytes()) {
        graph.launch(stream);
        FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream));
        return;
    }
    // Includes the preceding draft ring append, metadata and anchor upload.
    FUSIONRT_CUDA_CHECK(cudaEventRecord(ctx.aux_fork_event(), stream));
    FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(aux, ctx.aux_fork_event(), 0));
    try {
        graph.launch(aux);
        FUSIONRT_CUDA_CHECK(cudaEventRecord(ctx.aux_join_event(), aux));
        {
            CudaArena::BorrowedScope scratch(ctx.scratch_arena(), frame.ptr(), frame.nbytes());
            pending->submit();
        }
        FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(stream, ctx.aux_join_event(), 0));
        FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream));
    } catch (...) {
        // A failing replay may skip the join. Do not leave graph writes alive
        // beyond the caller's scratch scope or its session rollback.
        (void)cudaStreamSynchronize(aux);
        throw;
    }
}

}  // namespace fusionrt
#endif
