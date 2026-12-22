#pragma once

#include "cuda_dispatch.h"
#include "draft_provider.h"
#include "../core/cpu_moe.h"
#include "../cuda/qwen4_prefill_policy.h"

#include <atomic>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

namespace fusionrt {

class CudaModelWeights;
class ExpertStore;

// The short, ranked path streams no complete layer through VRAM. Give the OS
// the same read-ahead opportunity as the large-prompt upload path.
class PromptReadAhead {
public:
    void start(const CudaModelWeights& weights);

private:
    struct Source {
        std::shared_ptr<const ExpertStore> store;
        std::vector<int32_t> locations;
    };
    std::vector<Source> sources_;
    std::vector<std::jthread> readers_;  // join before releasing the mapping owners
};
struct CudaMoePool;

// Shared by ordinary and grouped MoE. Keep the router and shared projection
// on the exact same dispatch (including short-row padding and stream joins).
namespace moe_detail {
int expert_projection_rows(CudaContext&, const CudaSparseMoELayer&, int rows, int tile,
                           bool use_fused, int route_pos);
void route_moe(CudaContext&, const CudaSparseMoELayer&, const Tensor&, Tensor&, Tensor&, Tensor&, int, float);
void run_shared_expert(CudaContext&, const CudaSparseMoELayer&, const Tensor&, Tensor&, int, bool, bool,
                       const Tensor* staging = nullptr);
bool launch_shared_expert_async(CudaContext&, const CudaSparseMoELayer&, const Tensor&, Tensor&, int,
                                cudaStream_t, cudaStream_t);
}  // namespace moe_detail

// One layer-major group, with a frozen expert map. Only the CPU expert jobs
// and same-expert GPU projections cross tile boundaries. Causal layers,
// the router, reduction and draft KV stay tiled.
class CudaPromptGroup {
public:
    static constexpr int tile = qwen4_prefill::kMixedRows;
    static constexpr int base_rows = 64;
    static constexpr int max_rows = MappedRankWorkspace::rows;
    static constexpr int width(int hidden) {
        if (hidden <= 2048) return max_rows;
        const int scaled = (max_rows * 2048 / hidden) / base_rows * base_rows;
        return scaled > base_rows ? scaled : base_rows;
    }
    static bool supported(CudaContext&, const CudaModelWeights&);
    static int chunk_rows(int available);

    CudaPromptGroup(CudaContext&, const CudaModelWeights&, int rows, const std::atomic_bool* cancel);
    void forward(CudaContext&, const CudaSparseMoELayer&, Tensor&);
    void publish();
    DraftObservation observe(CudaContext&, DraftProvider&, int position);
    void commit(CudaContext&, DraftProvider&, int position, const DraftObservation&, std::span<const int32_t>);

private:
    const CudaModelWeights& weights_;
    const int rows_;
    const std::atomic_bool* cancel_;
    std::vector<int32_t> routes_;
    size_t layers_done_ = 0;
    std::vector<int> misses_;
    Tensor first_tap_;
};

}  // namespace fusionrt
