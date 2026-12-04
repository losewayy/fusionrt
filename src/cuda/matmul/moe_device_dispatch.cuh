#pragma once

#include "fusionrt/types.h"

#include <cuda_runtime_api.h>

#include <cstdint>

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

}  // namespace fusionrt::cuda_ops
