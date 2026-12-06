#pragma once

#include "fusionrt/cuda_backend.h"
#include "fusionrt/packed_weight_source.h"

#include <array>
#include <atomic>
#include <vector>
#include <mutex>
#include <span>

namespace fusionrt {

class ExpertStore;

struct ExpertUpload {
    uint8_t* destination;
    PackedWeightSource source;
};

enum class ExpertUploadPhase { Load, Decode, Prefill, Restore };

// Model-owned staging for immutable encoded expert bytes. Logical residency
// stays in the slot planner; this object owns DMA source addresses and their
// lifetime across the compute and upload streams.
class CudaExpertCache {
public:
    static constexpr size_t slot_bytes = 64 * size_t{1024} * 1024;
    static constexpr size_t slot_count = 4;

    explicit CudaExpertCache(CudaContext&);
    ~CudaExpertCache();

    void retain_source(std::shared_ptr<const ExpertStore>);
    void upload(std::span<const ExpertUpload>, cudaStream_t, ExpertUploadPhase);

private:
    static constexpr size_t max_copies = 128;
    struct PackTask {
        PackedWeightSource source;
        uint8_t* destination;
        size_t offset;
        size_t size;
    };
    struct Slot {
        std::unique_ptr<uint8_t, decltype(&cuda_host_free)> host{nullptr, cuda_host_free};
        uint8_t* device_alias = nullptr;
        std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, decltype(&cudaEventDestroy)>
            ready{nullptr, cudaEventDestroy}, packed{nullptr, cudaEventDestroy};
        std::array<PackTask, max_copies> tasks{};
        size_t task_count = 0;
        std::atomic<uint64_t>* decode_pack_ns = nullptr;
        bool busy = false;
    };
    struct Transfer {
        uint64_t bytes = 0;
        uint64_t pack_ns = 0;
        uint64_t wait_ns = 0;
        uint64_t submit_ns = 0;
    };

    Slot& acquire(Transfer&);
    static void pack(std::span<const PackTask>) noexcept;
    static void CUDART_CB pack_decode(void*) noexcept;

    CudaContext& ctx_;
    CUcontext context_;
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)>
        pack_stream_{nullptr, cudaStreamDestroy};
    std::vector<std::shared_ptr<const ExpertStore>> sources_;
    std::atomic<uint64_t> decode_pack_ns_{0};
    std::mutex mutex_;
    std::array<Slot, slot_count> slots_;
    std::array<Transfer, 4> stats_{};
    size_t next_ = 0;
};

}  // namespace fusionrt
