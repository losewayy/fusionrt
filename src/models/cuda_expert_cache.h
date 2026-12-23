#pragma once

#include "fusionrt/cuda_backend.h"
#include "fusionrt/packed_weight_source.h"

#include <array>
#include <atomic>
#include <memory>
#include <vector>
#include <mutex>
#include <span>

namespace fusionrt {

class DirectMappedReader;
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
    void set_direct_io_overflow(bool enabled) noexcept {
        direct_io_overflow_.store(enabled, std::memory_order_release);
    }
    bool direct_io_overflow() const noexcept {
        return direct_io_overflow_.load(std::memory_order_acquire);
    }
    void upload(std::span<const ExpertUpload>, cudaStream_t, ExpertUploadPhase);
    void upload_prefetched(std::span<const ExpertUpload>, cudaStream_t);
    void upload_resident(std::span<const ExpertUpload>, cudaStream_t, CpuWorkers&);

private:
    void upload_impl(std::span<const ExpertUpload>, cudaStream_t, ExpertUploadPhase, CpuWorkers*, bool use_direct);
    static constexpr size_t max_copies = 128;
    struct PackTask {
        PackedWeightSource source;
        uint8_t* destination;
        size_t offset;
        size_t size;
    };
    struct Slot {
        std::unique_ptr<uint8_t, decltype(&cuda_host_free)> host{nullptr, cuda_host_free};
        std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, decltype(&cudaEventDestroy)>
            ready{nullptr, cudaEventDestroy};
        std::array<PackTask, max_copies> tasks{};
        size_t task_count = 0;
        bool busy = false;
    };
    struct Transfer {
        uint64_t bytes = 0;
        uint64_t direct_io_bytes = 0;
        uint64_t pack_ns = 0;
        uint64_t wait_ns = 0;
        uint64_t submit_ns = 0;
    };

    Slot& acquire(Transfer&);
    uint64_t pack(std::span<const PackTask>, bool use_direct, ExpertUploadPhase) noexcept;

    CudaContext& ctx_;
    CUcontext context_;
    std::unique_ptr<DirectMappedReader> direct_reader_;
    std::atomic<bool> direct_io_overflow_{false};
    std::vector<std::shared_ptr<const ExpertStore>> sources_;
    std::mutex mutex_;
    std::array<Slot, slot_count> slots_;
    std::array<Transfer, 4> stats_{};
    size_t next_ = 0;
};

}  // namespace fusionrt
