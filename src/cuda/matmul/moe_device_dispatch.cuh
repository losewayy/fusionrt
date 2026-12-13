#pragma once

#include "fusionrt/types.h"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <atomic>

namespace fusionrt::cuda_ops {

// Format-polymorphic eligibility for the device-planned zero-doorbell MoE path.
// Every supported codec shares the same packed-weight read contract, so the
// planner never needs a model-family or per-format special case.
enum class MoeDeviceCodec : uint8_t {
    None = 0,
    Q4_K,
    Q4_0,
    IQ4_XS,
    MXFP4,
    NVFP4,
};

inline MoeDeviceCodec moe_device_codec(DType format) {
    switch (format) {
        case DType::Q4_K: return MoeDeviceCodec::Q4_K;
        case DType::Q4_0: return MoeDeviceCodec::Q4_0;
        case DType::IQ4_XS: return MoeDeviceCodec::IQ4_XS;
        case DType::MXFP4: return MoeDeviceCodec::MXFP4;
        case DType::NVFP4:
        case DType::NVFP4_SCALED: return MoeDeviceCodec::NVFP4;
        default: return MoeDeviceCodec::None;
    }
}

inline bool moe_device_planned_eligible(DType format) {
    return moe_device_codec(format) != MoeDeviceCodec::None;
}

inline const char* moe_device_codec_name(MoeDeviceCodec codec) {
    switch (codec) {
        case MoeDeviceCodec::Q4_K: return "q4_k";
        case MoeDeviceCodec::Q4_0: return "q4_0";
        case MoeDeviceCodec::IQ4_XS: return "iq4_xs";
        case MoeDeviceCodec::MXFP4: return "mxfp4";
        case MoeDeviceCodec::NVFP4: return "nvfp4";
        default: return "none";
    }
}

inline constexpr int kMoeVerifyWindows = 8;  // MTP / speculative T=1..8 verify windows
inline constexpr int kMoeMaxTopK = 8;

// One mapped, coherent doorbell shared by the plan kernel and the host.
// The device writes `has_miss`; the host only services misses when it is set,
// which is the zero-doorbell fast path for an all-resident route set.
struct MoeDoorbell {
    int32_t has_miss;
    int32_t reserved;
    uint32_t device_epoch;
    uint32_t host_ack;
};

// Owns the mirrored device slot map plus per-window hit/miss plan buffers.
// All device state is derived from GlobalExpertArena::slot_map(), so swapping
// a resident expert only requires another sync_slot_map() call.
class MoeDeviceDispatchState {
public:
    MoeDeviceDispatchState() = default;
    ~MoeDeviceDispatchState();
    MoeDeviceDispatchState(const MoeDeviceDispatchState&) = delete;
    MoeDeviceDispatchState& operator=(const MoeDeviceDispatchState&) = delete;

    bool init(int total_experts, int experts_per_layer, int max_top_k, cudaStream_t stream);
    void release();
    bool ready() const { return ready_; }
    int total_experts() const { return total_experts_; }
    int experts_per_layer() const { return experts_per_layer_; }
    int max_top_k() const { return max_top_k_; }

    // Mirrors the arena slot table into device memory (gid -> L1 slot or -1).
    bool sync_slot_map(const int32_t* host_slot_map, cudaStream_t stream);
    const int32_t* d_slot_map() const { return d_slot_map_; }

    // Plans one verify window on the device. `T` is 1..8 and `K <= max_top_k`.
    bool launch(int layer, const int32_t* d_routed_ids, const float* d_routed_weights,
                int T, int K, cudaStream_t stream);

    // Hit/miss plan buffers of a completed window (T in 1..8).
    const int32_t* hit_tokens(int T) const;
    const int32_t* hit_slots(int T) const;
    const float* hit_weights(int T) const;
    const int32_t* miss_tokens(int T) const;
    const int32_t* miss_experts(int T) const;
    const float* miss_weights(int T) const;
    const int32_t* d_hit_count(int T) const;
    const int32_t* d_miss_count(int T) const;
    int32_t* d_has_miss();

    // Copies the window counters into host storage. Only needed when the
    // doorbell rings, i.e. never on the all-resident fast path.
    bool fetch_counts(int T, cudaStream_t stream);
    int32_t host_hit_count(int T) const;
    int32_t host_miss_count(int T) const;
    bool counts_fetched(int T) const;

    // Doorbell reads require the planning stream to have completed.
    bool doorbell_ringing() const { return host_bell_ && host_bell_->has_miss != 0; }
    bool zero_doorbell_fast_path(int T, cudaStream_t stream);

private:
    int window_offset(int window) const { return (window - 1) * window_stride_; }

    bool ready_ = false;
    int total_experts_ = 0;
    int experts_per_layer_ = 0;
    int max_top_k_ = 0;
    int window_stride_ = 0;

    int32_t* d_slot_map_ = nullptr;
    int32_t* d_hit_tokens_ = nullptr;
    int32_t* d_hit_slots_ = nullptr;
    float* d_hit_weights_ = nullptr;
    int32_t* d_miss_tokens_ = nullptr;
    int32_t* d_miss_experts_ = nullptr;
    float* d_miss_weights_ = nullptr;
    int32_t* d_hit_count_ = nullptr;
    int32_t* d_miss_count_ = nullptr;

    MoeDoorbell* host_bell_ = nullptr;
    MoeDoorbell* device_bell_ = nullptr;

    int32_t host_hit_count_[kMoeVerifyWindows]{};
    int32_t host_miss_count_[kMoeVerifyWindows]{};
    bool counts_fetched_[kMoeVerifyWindows]{};
};

inline constexpr int kMoeAsyncMaxM = 9;
inline constexpr int kMoeAsyncMaxK = 16;
inline constexpr int kMoePrefetchSlots = 2;
inline constexpr int kMoeZcMaxExperts = 12;
inline constexpr int kMoeZcMaxRoutes = 64;

// Device-built plan for zero-copy PCIe cold experts evaluated on the compute
// stream inside the single-graph async MoE ring (zero second stream, zero WDDM flush).
struct MoeZcPlan {
    int32_t n_groups;
    int32_t group_expert[kMoeZcMaxExperts];
    int32_t group_start[kMoeZcMaxExperts + 1];
    int32_t dst[kMoeZcMaxRoutes];
    int32_t tok[kMoeZcMaxRoutes];
    uint8_t is_zc[kMoeZcMaxRoutes];
};

// One optional (expert + 1, relative slot) pair plus the target dispatch generation.
constexpr uint16_t moe_prefetch_route(int expert, int slot) {
    return static_cast<uint16_t>((expert + 1) * kMoePrefetchSlots + slot);
}

// Coherent mapped host slot metadata per MoE layer for zero-doorbell graph-safe dispatch.
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4324)
#endif
struct alignas(64) MoeAsyncSlotMeta {
    volatile uint32_t doorbell;   // (seq << 1) | (miss_count > 0 ? 1u : 0u)
    volatile uint32_t done_seq;   // set to seq by CPU worker after miss outputs are written
    uint32_t seq;
    int32_t M;
    int32_t K;
    int32_t miss_count;
    int32_t zc_count;
    uint32_t prefetch_hit_slots;
    alignas(4) uint32_t prefetch_generation; // host publishes between traversals
    uint32_t keep_ranks; // CPU publishes per-route projections instead of a pre-reduced sum.
    alignas(8) uint64_t prefetch_ready; // device-only; producer release, dispatch acquire
    uint64_t wait_ns;
    int32_t routed_ids[kMoeAsyncMaxM * kMoeAsyncMaxK];
    float routed_weights[kMoeAsyncMaxM * kMoeAsyncMaxK];
    uint8_t miss_mask[kMoeAsyncMaxM * kMoeAsyncMaxK];
    uint8_t zc_mask[kMoeAsyncMaxM * kMoeAsyncMaxK];
};
#ifdef _MSC_VER
#pragma warning(pop)
#endif

// Graph-capturable GPU->CPU mapped ring for all MoE layers in a pool.
class MoeAsyncRingState {
public:
    MoeAsyncRingState() = default;
    ~MoeAsyncRingState();
    MoeAsyncRingState(const MoeAsyncRingState&) = delete;
    MoeAsyncRingState& operator=(const MoeAsyncRingState&) = delete;

    bool init(int num_layers, int hidden, int max_k, cudaStream_t stream, bool keep_ranks = false);
    void release();
    bool ready() const { return ready_; }
    int num_layers() const { return num_layers_; }
    int hidden() const { return hidden_; }
    int max_k() const { return max_k_; }
    void set_abort();

    void abort_worker() {
        failed_.store(true, std::memory_order_release);
        set_abort();
    }
    void check_worker() const;

    // Ranked projections never alias the per-layer CPU sums. Each dispatch,
    // wait, and merge is ordered on the pool's single inference stream, so the
    // next doorbell cannot expose the buffer until the last merge has read it.
    float* host_ranks() const {
        return ready_ && ranked_ ? host_cpu_out_ + static_cast<size_t>(num_layers_) * kMoeAsyncMaxM * hidden_ : nullptr;
    }
    const float* device_ranks() const {
        return ready_ && ranked_ ? dev_cpu_out_ + static_cast<size_t>(num_layers_) * kMoeAsyncMaxM * hidden_ : nullptr;
    }

    void launch_dispatch(int layer, int experts, const int32_t* d_slot_map,
                         const int32_t* topk_ids, const float* topk_w, const float* x_norm,
                         int M, int K, cudaStream_t stream, int32_t* resolved = nullptr,
                         int prefetch_base = 0,
                         const uint8_t* const* d_pin_gate_ptrs = nullptr,
                         MoeZcPlan* d_zc_plan = nullptr, int zc_max_experts = 0, bool keep_ranks = false);
    void publish_prefetch(int layer, uint32_t generation, uint16_t route, cudaStream_t stream);
    void revoke_prefetch(int layer, uint32_t generation, uint16_t route, cudaStream_t stream);
    void launch_wait_done(int layer, cudaStream_t stream, bool profile = false);
    void launch_merge_out(int layer, const float* moe_out, float* x_in_out,
                          int total_elems, bool has_gpu_out, bool add_residual, cudaStream_t stream,
                          const float* shared_out = nullptr, bool pdl_dependent = false);

    MoeAsyncSlotMeta* host_meta(int layer) const {
        return (ready_ && layer >= 0 && layer < num_layers_) ? host_meta_ + layer : nullptr;
    }
    const float* host_x_in(int layer) const {
        return (ready_ && layer >= 0 && layer < num_layers_)
            ? host_x_in_ + static_cast<size_t>(layer) * kMoeAsyncMaxM * hidden_
            : nullptr;
    }
    float* host_cpu_out(int layer) const {
        return (ready_ && layer >= 0 && layer < num_layers_)
            ? host_cpu_out_ + static_cast<size_t>(layer) * kMoeAsyncMaxM * hidden_
            : nullptr;
    }

private:
    bool ready_ = false;
    bool ranked_ = false;
    std::atomic<bool> failed_{false};
    int num_layers_ = 0;
    int hidden_ = 0;
    int max_k_ = 0;

    MoeAsyncSlotMeta* host_meta_ = nullptr;
    MoeAsyncSlotMeta* dev_meta_ = nullptr;
    float* host_x_in_ = nullptr;
    float* dev_x_in_ = nullptr;
    float* host_cpu_out_ = nullptr;
    float* dev_cpu_out_ = nullptr;
    uint32_t* host_abort_ = nullptr;
    uint32_t* dev_abort_ = nullptr;
    uint32_t* d_layer_seq_ = nullptr;
    int32_t* d_layer_miss_ = nullptr;
};

}  // namespace fusionrt::cuda_ops
