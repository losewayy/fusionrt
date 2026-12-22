#pragma once

#include "cuda_decode_jit.h"

#include "cuda_dispatch.h"
#include "cuda_graph_prefix.h"
#include "cuda_prefill_rows.h"
#include "cuda_weights.h"
#include "gdn_replay_records.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <algorithm>
#include <cmath>

namespace fusionrt {

inline constexpr int kMaxDecodeSplits = 128;

namespace cuda_ops {
void prepare_mmq_capture(DType dtype, bool gated, bool wide_gated);
}  // namespace cuda_ops

struct CudaSpecGraphKey {
    uint64_t bucket = 0;
    bool fused = false;
    int prefix_cut = 0;
    uint64_t layout_hash = 0;
    bool operator==(const CudaSpecGraphKey&) const = default;
};

struct CudaSpecGraphEntry {
    CudaGraphExec graph;
    CudaSpecGraphKey key{};
    uint64_t residency_generation = 0;
    std::optional<CudaSpecGraphKey> failed_key{};
};

// Shared by the draft graph and all verify widths for one turn.
struct CudaSpecGraphFallback {
    bool warned = false;
    bool headroom_denied = false;
    int page = -1;
    void begin_page(int current) {
        if (current <= page) return;
        page = current;
        headroom_denied = false;
    }
};

bool launch_cuda_spec_graph(cudaStream_t stream, CudaSpecGraphEntry& entry, CudaSpecGraphKey key,
                            uint64_t residency_generation, bool eligible, const std::function<void()>& body,
                            const std::function<void()>& prepare = {}, CudaSpecGraphFallback* fallback = nullptr,
                            bool* freshly_captured = nullptr);
void prepare_cuda_ir_capture(const MiniGraph& graph, CudaContext& ctx, int rows, bool use_fused, bool verify);

int mla_attention_splits(const CostHardware& hw, const DenseGQAConfig& cfg, int rows, int visible);

struct CudaIRWorkspace {
    const MiniGraph* plan_graph;
    const CudaModelWeights* weights;
    const std::vector<Tensor>* dsa_keys = nullptr;
    std::optional<CudaPrefillTail> prefill_tail;
    bool compact_prefill_last = false;
    bool prefill_rows_pruned = false;
#ifdef FUSIONRT_HAS_NVRTC
    const CudaDecodeJitPlan* decode_jit = nullptr;
#endif

    bool can_split(int cut, int boundary) {
        if (cut <= 0 || static_cast<size_t>(cut) >= split_proofs.size() ||
            plan_graph->nodes[cut - 1].out != boundary) return false;
        auto& proof = split_proofs[cut];
        if (proof < 0) proof = cuda_ir_can_split(*plan_graph, cut, boundary);
        return proof == 1;
    }
    std::vector<int8_t> split_proofs;
    std::vector<int> last_use;
    std::vector<Tensor> bufs;
    std::vector<Tensor> loop_route_pins;
    int loop_route_pin_rows = 0;
    int loop_route_pin_top_k = 0;
    std::shared_ptr<CudaArena> loop_route_pin_arena;

    void ensure_loop_route_pins(const std::vector<CudaSparseMoELayer>& moe_layers, int rows) {
        if (rows <= 0) return;
        int max_slot = -1;
        int max_top_k = 0;
        for (const auto& node : plan_graph->nodes) {
            if (!node.alive || node.op != OpKind::MOE_FFN_BLOCK || node.route_pin_slot < 0) continue;
            if (node.route_pin_slot > max_slot) max_slot = node.route_pin_slot;
            if (node.layer_index >= 0 && static_cast<size_t>(node.layer_index) < moe_layers.size()) {
                max_top_k = std::max(max_top_k, moe_layers[static_cast<size_t>(node.layer_index)].cfg.top_k);
            }
        }
        if (max_slot < 0 || max_top_k <= 0) return;
        const size_t slots = static_cast<size_t>(max_slot) + 1;
        if (loop_route_pins.size() >= slots && loop_route_pin_rows >= rows &&
            loop_route_pin_top_k >= max_top_k) {
            return;
        }
        const int alloc_rows = std::max(rows, loop_route_pin_rows);
        const int alloc_top_k = std::max(max_top_k, loop_route_pin_top_k);
        const auto align_up = [](size_t bytes) {
            constexpr size_t a = CudaArena::default_alignment;
            return (bytes + a - 1) & ~(a - 1);
        };
        const size_t slot_bytes = align_up(
            static_cast<size_t>(alloc_rows) * static_cast<size_t>(alloc_top_k) * sizeof(int32_t));
        const size_t total_bytes = align_up(slots * slot_bytes);
        if (!loop_route_pin_arena) loop_route_pin_arena = std::make_shared<CudaArena>();
        loop_route_pin_arena->init(total_bytes);
        loop_route_pins.resize(slots);
        for (size_t s = 0; s < slots; ++s) {
            loop_route_pins[s] = loop_route_pin_arena->alloc_tensor({alloc_rows, alloc_top_k}, DType::I32);
        }
        loop_route_pin_rows = alloc_rows;
        loop_route_pin_top_k = alloc_top_k;
    }

    explicit CudaIRWorkspace(const MiniGraph& graph, const CudaModelWeights* model = nullptr)
        : plan_graph(&graph), weights(model), split_proofs(graph.nodes.size(), -1),
          last_use(graph.values.size(), -1), bufs(graph.values.size()) {
        graph.validate();
        int num_nodes = static_cast<int>(graph.nodes.size());
        for (int i = 0; i < num_nodes; ++i) {
            if (!graph.nodes[i].alive) continue;
            for (int vid : graph.nodes[i].inputs) last_use[vid] = i;
        }
        last_use[graph.output_value] = num_nodes;
    }
};
class CudaOpTimer {
public:
    explicit CudaOpTimer(size_t count) : events_(count + 1) {
        try {
            for (auto& pair : events_) {
                FUSIONRT_CUDA_CHECK(cudaEventCreate(&pair[0]));
                FUSIONRT_CUDA_CHECK(cudaEventCreate(&pair[1]));
            }
        } catch (...) {
            release();
            throw;
        }
    }
    ~CudaOpTimer() { release(); }
    cudaEvent_t event(size_t node, int endpoint) const { return events_[node][endpoint]; }
private:
    void release() {
        for (auto& pair : events_) for (auto e : pair) if (e) cudaEventDestroy(e);
    }
    std::vector<std::array<cudaEvent_t, 2>> events_;
};

// Count useful arithmetic and logical device-buffer traffic, including packed
// weights and intermediate buffers. Cache-line traffic depends on the GPU.
struct CudaIRSegment {
    int first, end;
    int input_value;
    int boundary_value = -1;
    Tensor* boundary = nullptr;
    bool device_moe_routing = false;
    CudaMoePrefillTile* moe_tile = nullptr;
};

struct CudaIRVision {
    const int32_t* positions = nullptr;
    int rope_offset = 0;
    std::span<const InputEmbedding> spans;
    int chunk_begin = 0;
};

struct CudaIRDecodeLayer {
    const cuda_ops::CudaPagedDecodeRow* rows;
    int max_splits;
};

// Independent sequences, never successive positions of a verification/prefill span.
struct CudaIRDecodeBatch {
    std::span<const CudaIRDecodeLayer> layers;
    int max_length;
};

template<bool Observe = false>
void execute_ir_graph_cuda(
    const MiniGraph& g, CudaIRWorkspace& ws, CudaContext& ctx,
    const Tensor& x_input, const Tensor& token_ids, Tensor& logits_buf,
    int M, int pos_host, int start_pos,
    const int* pos_dev, const int* kv_len_dev,
    const std::vector<CudaDenseGQALayer>& dense_layers,
    const std::vector<CudaGatedDeltaNetLayer>& gdn_layers,
    const std::vector<CudaKvView>& kv_states, const std::vector<CudaGdnState>& gdn_states,
    const std::vector<CudaSparseMoELayer>& moe_layers,
    bool use_fused, OpTrace* op_trace = nullptr, CudaOpTimer* timer = nullptr,
    LayerTrace* layer_trace = nullptr, bool compute_logits = true, bool all_logits = false,
    const CudaIRSegment* segment = nullptr, float* nextn_out = nullptr, GdnReplay* replay = nullptr, const int* image_bounds = nullptr,
    CudaIRVision vision = {}, const CudaIRDecodeBatch* decode_batch = nullptr,
    bool verify_decode_math = false);

}  // namespace fusionrt
#endif
