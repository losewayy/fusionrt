#pragma once

#include "cuda_dispatch.h"
#include "cuda_moe_prefill.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <map>
#include <memory>

namespace fusionrt {

// Elastic MoE expert pool planned next to the fixed resident prefix. The same
// device bytes serve two states without reallocation:
//  - Resident (decode/verify): per-layer slices cache hot cold-experts. The
//    host keeps the authoritative copy, so eviction never writes back.
//  - Stream (large-T prefill): the pool becomes one or two whole-layer upload
//    windows. A private copy stream double-buffers layer L+1 while the compute
//    stream runs layer L's grouped MMQ over fixed residents plus the window.
struct MoeWindowPlan {
    size_t pool_bytes = 0;
    int windows = 1;      // 2 when the pool holds two missing-layer images
    int layer_count = 0;  // MoE layers with cold experts (resident slices)
};

// Minimum rows before whole-layer streaming beats the CPU complement: the
// upload must cost less than the CPU time it replaces. Falls back to a
// conservative block when bandwidths are unknown.
int moe_stream_min_rows(const CostHardware& hw, size_t upload_bytes, size_t expert_stride,
                        int top_k, int minimum_rows);

class CudaMoeWindow {
public:
    CudaMoeWindow(CudaContext& ctx, const MoeWindowPlan& plan);
    ~CudaMoeWindow();
    CudaMoeWindow(const CudaMoeWindow&) = delete;
    CudaMoeWindow& operator=(const CudaMoeWindow&) = delete;

    bool enabled() const { return plan_.pool_bytes != 0 && !disabled_; }
    size_t pool_bytes() const { return plan_.pool_bytes; }
    int windows() const { return plan_.windows; }

    // Large-T prefill: upload the layer's deterministic cold-expert prefix into
    // Window[parity], run the grouped MMQ on the compute stream and prefetch the
    // next registered layer into the other window. host_map receives the window
    // slot per expert (-1 = CPU complement). Returns false when ineligible; the
    // caller then keeps the legacy scratch-arena path.
    bool stream_layer(CudaContext& ctx, const CudaSparseMoELayer& layer, int M, int minimum_rows,
                      std::span<const int32_t> ids, int32_t* host_map, const float* x,
                      const int32_t* device_ids, const float* weights, float* output,
                      bool add_to_output, MoeTraceWork* trace);

    // Small-T decode: compute routes that hit the resident cache on the GPU and
    // admit a bandwidth-priced fraction of the missing experts over the copy
    // stream while the CPU computes the complement. host_map receives the cache
    // slot per expert for CPU exclusion. Returns false when nothing ran on GPU.
    bool decode_layer(CudaContext& ctx, const CudaSparseMoELayer& layer,
                      std::span<const int32_t> ids, std::span<const float> route_weights,
                      int32_t* host_map, const float* x, const int32_t* device_ids,
                      const float* weights, float* output, bool add_to_output, MoeTraceWork* trace);

    // Drain in-flight copies and release device/pinned resources. Idempotent;
    // also run by the destructor so mid-pipeline cancellation stays safe.
    void retire();

private:
    struct LayerState {
        const CudaSparseMoELayer* layer = nullptr;
        int ordinal = -1;              // resident slice index
        size_t stride = 0;             // per-expert device bytes (3 projections)
        int capacity = 0;              // resident cache slots
        Tensor gate, up, down;         // views into the resident slice
        Tensor map;                    // persistent device expert->slot map
        std::vector<int32_t> slot_to_expert, expert_to_slot;
        std::vector<uint64_t> last_use;
    };

    bool ensure_allocated(CudaContext& ctx);
    void enter_stream(CudaContext& ctx);
    void enter_resident(CudaContext& ctx);
    void reset_pipeline();
    LayerState& register_layer(CudaContext& ctx, const CudaSparseMoELayer& layer);
    // Deterministic cold-expert selection shared by the actual upload and the
    // cross-layer prefetch (ascending expert id within the cold set).
    std::vector<int> cold_selection(const CudaSparseMoELayer& layer, int slots) const;
    void fill_stream_packet(CudaContext& ctx, const CudaSparseMoELayer& layer,
                            std::span<const int> experts, uint8_t* ring, int32_t* host_map);
    void enqueue_stream_upload(CudaContext& ctx, int window, size_t bytes);
    bool prefetch_next(CudaContext& ctx, int moe_index);
    int admit_experts(CudaContext& ctx, LayerState& state, const CudaSparseMoELayer& layer,
                      std::span<const int32_t> ids, std::span<const float> route_weights,
                      MoeTraceWork* trace);

    CudaContext& ctx_;
    MoeWindowPlan plan_;
    CUcontext driver_ = nullptr;
    bool disabled_ = false, allocated_ = false;
    enum class Mode { Resident, Stream } mode_ = Mode::Resident;

    CudaArena pool_;
    uint8_t* ring_ = nullptr;          // pinned staging, windows() * window_bytes
    size_t ring_half_ = 0;
    cudaStream_t copy_stream_ = nullptr;
    std::array<cudaEvent_t, 2> upload_done_{}, compute_done_{};
    int next_window_ = 0, pending_layer_ = -1;
    bool events_recorded_ = false;

    // Decode admission bounce ring and its cross-stream contracts.
    uint8_t* bounce_ = nullptr;
    size_t bounce_stride_ = 0;
    std::array<cudaEvent_t, 4> bounce_ready_{};
    int bounce_cursor_ = 0;
    uint8_t* map_bounce_ = nullptr;
    size_t map_bounce_bytes_ = 0;
    cudaEvent_t map_ready_ = nullptr, decode_upload_done_ = nullptr, decode_done_ = nullptr;

    std::map<int, LayerState> layers_;
    uint64_t clock_ = 0;
};

using CudaMoeWindowPtr = std::unique_ptr<CudaMoeWindow, void (*)(CudaMoeWindow*)>;
CudaMoeWindowPtr make_cuda_moe_window(CudaContext& ctx, const MoeWindowPlan& plan);

}  // namespace fusionrt
#endif