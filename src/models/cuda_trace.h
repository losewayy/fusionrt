#pragma once

#include "cuda_ir.h"

#ifdef FUSIONRT_ENABLE_CUDA
namespace fusionrt {

struct GqaWork {
    int64_t pairs = 0;
    int64_t kv_rows = 0;
    int64_t partial_writes = 0, partial_reads = 0, repeated_queries = 0;
    int64_t peak_partial_bytes = 0;
    int64_t merge_splits = 0;
    const char* execution = "cuda_gqa";
    bool fused_bias = false;
    const char* compute_class = "fp32";

    void add_partials(int heads, int dim, int splits, int populated) {
        const int64_t bytes = static_cast<int64_t>(heads) * splits * (dim + 2) * sizeof(float);
        partial_writes += bytes;
        partial_reads += int64_t{heads} * (2LL * splits + int64_t{populated} * dim) * sizeof(float);
        peak_partial_bytes = std::max(peak_partial_bytes, bytes);
        repeated_queries += splits - 1;
        merge_splits += populated;
    }

    void count_mask(int start, int rows, int window, const int* image_bounds) {
        int64_t union_end = 0;
        for (int row = 0; row < rows; ++row) {
            const int64_t causal_end = static_cast<int64_t>(start) + row + 1;
            int64_t first = window > 0 ? std::max<int64_t>(0, causal_end - window) : 0;
            int64_t end = causal_end;
            if (image_bounds && image_bounds[2 * row] >= 0) {
                first = std::min<int64_t>(first, image_bounds[2 * row]);
                end = image_bounds[2 * row + 1];
            }
            pairs += end - first;
            kv_rows += std::max<int64_t>(0, end - std::max(first, union_end));
            union_end = std::max(union_end, end);
        }
    }
};

struct CudaNodeObservation {
    CudaLinearObservation linear;
    GqaWork gqa;
    MoeTraceWork moe;
    int mla_splits = 1;
    int gdn_state_tile = 0;
    bool executed = false;
    bool packed_input = false;
    bool packed_output = false;
};

class CudaTraceObserver {
public:
    CudaTraceObserver(CudaContext& ctx, const MiniGraph& graph, CudaOpTimer* timer, OpTrace* trace);
    CudaNodeObservation* begin(size_t node);
    void end(size_t index, const IRNode& node, const std::vector<Tensor>& buffers);
    void end_ple();
    void collect(int first, int end, int rows, int pos, int start_pos, bool compute_logits, bool all_logits,
                 const int* image_bounds, const std::vector<CudaDenseGQALayer>& dense_layers,
                 const std::vector<CudaKvView>& kv_states, const std::vector<CudaSparseMoELayer>& moe_layers);

private:
    double elapsed(size_t node) const;
    CudaContext& ctx_;
    const MiniGraph& graph_;
    CudaOpTimer* timer_;
    OpTrace* trace_;
    std::vector<CudaNodeObservation> observations_;
};

}  // namespace fusionrt
#endif
