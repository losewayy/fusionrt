#include "cuda_expert_cache.h"
#include "expert_store.h"
#include "../core/cpu_moe.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>

namespace fusionrt {
namespace {

using Clock = std::chrono::steady_clock;

uint64_t elapsed_ns(Clock::time_point start) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
}

}  // namespace

CudaExpertCache::CudaExpertCache(CudaContext& ctx) : ctx_(ctx), context_(ctx.driver_context()) {
    const auto device = ctx.activate();
    cudaStream_t pack_stream = nullptr;
    FUSIONRT_CUDA_CHECK(cudaStreamCreateWithFlags(&pack_stream, cudaStreamNonBlocking));
    pack_stream_.reset(pack_stream);
    for (auto& slot : slots_) {
        uint8_t* host = nullptr;
        FUSIONRT_CUDA_CHECK(cuda_host_alloc(&host, slot_bytes, cudaHostAllocMapped));
        slot.host.reset(host);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
        void* alias = nullptr;
        FUSIONRT_CUDA_CHECK(cudaHostGetDevicePointer(&alias, host, 0));
        slot.device_alias = static_cast<uint8_t*>(alias);
#endif
        cudaEvent_t ready = nullptr;
        FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        slot.ready.reset(ready);
        cudaEvent_t packed = nullptr;
        FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&packed, cudaEventDisableTiming));
        slot.packed.reset(packed);
        slot.decode_pack_ns = &decode_pack_ns_;
    }
    std::clog << "MoE readonly expert cache: host_slots=" << slot_count
              << " host_slot_bytes=" << slot_bytes << '\n';
}

CudaExpertCache::~CudaExpertCache() {
    const CudaDeviceGuard device(context_, std::nothrow);
    (void)cudaStreamSynchronize(pack_stream_.get());
    pack_stream_.reset();
    for (auto& slot : slots_) {
        if (slot.busy) (void)cudaEventSynchronize(slot.ready.get());
        slot.ready.reset();
        slot.packed.reset();
        slot.host.reset();
    }
    stats_[static_cast<size_t>(ExpertUploadPhase::Decode)].pack_ns =
        decode_pack_ns_.load(std::memory_order_relaxed);
    static constexpr std::array names{"load", "decode", "prefill", "restore"};
    for (size_t i = 0; i < names.size(); ++i) {
        const auto& s = stats_[i];
        if (!s.bytes) continue;
        std::clog << "MoE readonly uploads: phase=" << names[i] << " bytes=" << s.bytes
                  << " mmap_pack_ns=" << s.pack_ns << " slot_wait_ns=" << s.wait_ns
                  << " submit_ns=" << s.submit_ns << " expert_d2h_bytes=0"
                  << " pageable_h2d_bytes=0\n";
    }
}

void CudaExpertCache::retain_source(std::shared_ptr<const ExpertStore> source) {
    sources_.push_back(std::move(source));
}

void CudaExpertCache::pack(std::span<const PackTask> tasks) noexcept {
    for (const auto& task : tasks) {
        task.source.pack(task.destination, task.offset, task.size);
    }
}

void CUDART_CB CudaExpertCache::pack_decode(void* payload) noexcept {
    const auto& slot = *static_cast<Slot*>(payload);
    const auto start = Clock::now();
    pack(std::span(slot.tasks).first(slot.task_count));
    slot.decode_pack_ns->fetch_add(elapsed_ns(start), std::memory_order_relaxed);
}

CudaExpertCache::Slot& CudaExpertCache::acquire(Transfer& transfer) {
    for (size_t n = 0; n < slots_.size(); ++n) {
        const size_t i = (next_ + n) % slots_.size();
        auto& slot = slots_[i];
        if (slot.busy) {
            const auto status = cudaEventQuery(slot.ready.get());
            if (status == cudaErrorNotReady) {
                (void)cudaGetLastError();
                continue;
            }
            FUSIONRT_CUDA_CHECK(status);
        }
        next_ = (i + 1) % slots_.size();
        slot.busy = false;
        return slot;
    }
    auto& slot = slots_[next_];
    const auto start = Clock::now();
    FUSIONRT_CUDA_CHECK(cudaEventSynchronize(slot.ready.get()));
    transfer.wait_ns += elapsed_ns(start);
    next_ = (next_ + 1) % slots_.size();
    slot.busy = false;
    return slot;
}

void CudaExpertCache::upload(std::span<const ExpertUpload> copies, cudaStream_t stream, ExpertUploadPhase phase) {
    const bool async_pack = phase == ExpertUploadPhase::Decode;
    const bool parallel_pack = !async_pack;
    for (const auto& copy : copies) {
        const auto& src = copy.source;
        if (!copy.destination || !src.values || src.empty() || !src.block_bytes ||
            src.block_bytes > slot_bytes || src.size() % src.block_bytes)
            throw std::invalid_argument("Invalid expert upload span");
    }
    size_t entry = 0, offset = 0;
    while (entry < copies.size()) {
        std::lock_guard lock(mutex_);
        auto& transfer = stats_.at(static_cast<size_t>(phase));
        auto& slot = acquire(transfer);
        std::array<void*, max_copies> destinations{};
        std::array<void*, max_copies> sources{};
        std::array<void*, max_copies> aliases{};
        std::array<size_t, max_copies> sizes{};
        size_t count = 0, used = 0;
        slot.task_count = 0;
        const auto pack_start = Clock::now();
        while (entry < copies.size() && used < slot_bytes && count < max_copies) {
            const auto& copy = copies[entry];
            const size_t remaining = std::min(copy.source.size() - offset, slot_bytes - used);
            const size_t len = remaining - remaining % copy.source.block_bytes;
            if (!len) break;  // Leave an incomplete final block for the next slot.
            auto* host = slot.host.get() + used;
            if (async_pack || parallel_pack) {
                slot.tasks[slot.task_count++] = {copy.source, host, offset, len};
            } else {
                copy.source.pack(host, offset, len);
            }
            destinations[count] = copy.destination + offset;
            sources[count] = host;
            if (slot.device_alias) aliases[count] = slot.device_alias + used;
            sizes[count++] = len;
            used += len;
            offset += len;
            if (offset == copy.source.size()) {
                ++entry;
                offset = 0;
            }
        }
        if (parallel_pack) {
            // The CPU slices write disjoint spans of this reserved slot. Join
            // them before submitting DMA; the Decode callback stays independent.
            const auto tasks = std::span<const PackTask>(slot.tasks).first(slot.task_count);
            if (tasks.size() > 1) {
                ctx_.cpu_workers().run(static_cast<int64_t>(tasks.size()), [&](int64_t begin, int64_t end) {
                    pack(tasks.subspan(static_cast<size_t>(begin), static_cast<size_t>(end - begin)));
                });
            } else {
                pack(tasks);
            }
        }
        if (!async_pack) transfer.pack_ns += elapsed_ns(pack_start);
        const auto submit = Clock::now();
        try {
            if (async_pack) {
                // Packing does not read GPU slots. Do it before the destination
                // stream reaches its victim-consumer fence. The callback uses
                // only host memory; the DMA and publication remain stream-ordered.
                FUSIONRT_CUDA_CHECK(cudaLaunchHostFunc(pack_stream_.get(), pack_decode, &slot));
                FUSIONRT_CUDA_CHECK(cudaEventRecord(slot.packed.get(), pack_stream_.get()));
                FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(stream, slot.packed.get(), 0));
            }
            // Coalesce adjacent host+device spans and transfer via pinned H2D DMA.
            // On Windows WDDM CUDA 13, cudaMemcpyBatchAsync with UVA device aliases
            // falls back to a ~2 GB/s copy kernel instead of the hardware PCIe DMA engine.
            size_t i = 0;
            while (i < count) {
                auto* dst = static_cast<uint8_t*>(destinations[i]);
                auto* src = static_cast<uint8_t*>(sources[i]);
                size_t total_len = sizes[i];
                ++i;
                while (i < count &&
                       static_cast<uint8_t*>(destinations[i]) == dst + total_len &&
                       static_cast<uint8_t*>(sources[i]) == src + total_len) {
                    total_len += sizes[i];
                    ++i;
                }
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst, src, total_len,
                                                    cudaMemcpyHostToDevice, stream));
            }
            FUSIONRT_CUDA_CHECK(cudaEventRecord(slot.ready.get(), stream));
            slot.busy = true;
        } catch (...) {
            // A later API error cannot cancel work already submitted.
            if (async_pack) (void)cudaStreamSynchronize(pack_stream_.get());
            (void)cudaStreamSynchronize(stream);
            throw;
        }
        transfer.submit_ns += elapsed_ns(submit);
        transfer.bytes += used;
    }
}

}  // namespace fusionrt
