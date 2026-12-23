#include "cuda_expert_cache.h"
#include "expert_store.h"
#include "fusionrt/transition_profile.h"
#include "../io/direct_mapped_reader.h"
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

CudaExpertCache::CudaExpertCache(CudaContext& ctx)
    : ctx_(ctx), context_(ctx.driver_context()), direct_reader_(std::make_unique<DirectMappedReader>()) {
    const auto device = ctx.activate();
    for (auto& slot : slots_) {
        uint8_t* host = nullptr;
        FUSIONRT_CUDA_CHECK(cuda_host_alloc(&host, slot_bytes, cudaHostAllocMapped));
        slot.host.reset(host);
        cudaEvent_t ready = nullptr;
        FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        slot.ready.reset(ready);
    }
    std::clog << "MoE readonly expert cache: host_slots=" << slot_count
              << " host_slot_bytes=" << slot_bytes << '\n';
}

CudaExpertCache::~CudaExpertCache() {
    const CudaDeviceGuard device(context_, std::nothrow);
    for (auto& slot : slots_) {
        if (slot.busy) (void)cudaEventSynchronize(slot.ready.get());
        slot.ready.reset();
        slot.host.reset();
    }
    static constexpr std::array names{"load", "decode", "prefill", "restore"};
    for (size_t i = 0; i < names.size(); ++i) {
        const auto& s = stats_[i];
        if (!s.bytes) continue;
        std::clog << "MoE readonly uploads: phase=" << names[i] << " bytes=" << s.bytes
                  << " direct_io_bytes=" << s.direct_io_bytes
                  << " mmap_pack_ns=" << s.pack_ns << " slot_wait_ns=" << s.wait_ns
                  << " submit_ns=" << s.submit_ns << " expert_d2h_bytes=0"
                  << " pageable_h2d_bytes=0\n";
    }
}

void CudaExpertCache::retain_source(std::shared_ptr<const ExpertStore> source) {
    sources_.push_back(std::move(source));
}

uint64_t CudaExpertCache::pack(std::span<const PackTask> tasks, bool use_direct, ExpertUploadPhase phase) noexcept {
    uint64_t direct_bytes = 0;
    uint64_t local_read_ns = 0;
    uint64_t local_encode_ns = 0;
    const bool track = (phase == ExpertUploadPhase::Prefill || phase == ExpertUploadPhase::Restore);
    if (use_direct) {
        thread_local DirectMappedReader::ThreadScratch scratch;
        for (const auto& task : tasks) {
            if (direct_reader_->pack_source_or_fallback(
                    task.source, task.destination, task.offset, task.size, scratch,
                    phase == ExpertUploadPhase::Restore,
                    track ? &local_read_ns : nullptr,
                    track ? &local_encode_ns : nullptr)) {
                direct_bytes += task.size;
            }
        }
    } else {
        for (const auto& task : tasks) {
            const auto t0 = track ? Clock::now() : Clock::time_point{};
            task.source.pack(task.destination, task.offset, task.size);
            if (track) local_encode_ns += TransitionProfiler::elapsed_ns(t0);
        }
    }
    if (track) {
        auto& prof = TransitionProfiler::instance();
        if (phase == ExpertUploadPhase::Prefill) {
            if (local_read_ns) prof.prefill_direct_io_worker_ns.fetch_add(local_read_ns, std::memory_order_relaxed);
            if (local_encode_ns) prof.prefill_encode_worker_ns.fetch_add(local_encode_ns, std::memory_order_relaxed);
        } else {
            if (local_read_ns) prof.restore_direct_io_worker_ns.fetch_add(local_read_ns, std::memory_order_relaxed);
            if (local_encode_ns) prof.restore_encode_worker_ns.fetch_add(local_encode_ns, std::memory_order_relaxed);
        }
    }
    return direct_bytes;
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
    const bool direct = phase == ExpertUploadPhase::Load || direct_io_overflow_.load(std::memory_order_acquire);
    upload_impl(copies, stream, phase, nullptr, direct);
}

void CudaExpertCache::upload_prefetched(std::span<const ExpertUpload> copies, cudaStream_t stream) {
    upload_impl(copies, stream, ExpertUploadPhase::Prefill, nullptr, false);
}

void CudaExpertCache::upload_resident(std::span<const ExpertUpload> copies, cudaStream_t stream,
                                     CpuWorkers& packers) {
    upload_impl(copies, stream, ExpertUploadPhase::Load, &packers, true);
}

void CudaExpertCache::upload_impl(std::span<const ExpertUpload> copies, cudaStream_t stream,
                                 ExpertUploadPhase phase, CpuWorkers* packers, bool use_direct) {
    // The pool's issuer runs decode packing while the CPU team computes misses.
    // Other phases have that team to themselves and can pack each slice in parallel.
    const bool parallel_pack = phase != ExpertUploadPhase::Decode;
    constexpr size_t kPipelineChunkBytes = 32 * size_t{1024} * 1024;
    static_assert(kPipelineChunkBytes <= slot_bytes);
    size_t total_bytes = 0;
    for (const auto& copy : copies) {
        const auto& src = copy.source;
        if (!copy.destination || !src.values || src.empty() || !src.block_bytes ||
            src.block_bytes > slot_bytes || src.size() % src.block_bytes)
            throw std::invalid_argument("Invalid expert upload span");
        if (total_bytes <= kPipelineChunkBytes) {
            total_bytes += std::min(src.size(), kPipelineChunkBytes + 1 - total_bytes);
        }
    }
    // Cap bulk Prefill/Restore staging chunks to 16 MiB across >=4 slots so
    // slot 0 starts PCIe DMA early instead of stalling until 64 MiB is packed.
    // Single copies larger than 16 MiB expand their chunk up to slot_bytes.
    const bool pipeline_chunks =
        (phase == ExpertUploadPhase::Prefill || phase == ExpertUploadPhase::Restore) &&
        slot_count >= 4 &&
        total_bytes > kPipelineChunkBytes;
    size_t entry = 0, offset = 0;
    while (entry < copies.size()) {
        std::lock_guard lock(mutex_);
        auto& transfer = stats_.at(static_cast<size_t>(phase));
        const uint64_t wait_before = transfer.wait_ns;
        auto& slot = acquire(transfer);
        const uint64_t slot_wait_ns = transfer.wait_ns - wait_before;
        if (slot_wait_ns > 0) {
            auto& prof = TransitionProfiler::instance();
            if (phase == ExpertUploadPhase::Prefill) {
                prof.prefill_slot_wait_ns.fetch_add(slot_wait_ns, std::memory_order_relaxed);
            } else if (phase == ExpertUploadPhase::Restore) {
                prof.restore_slot_wait_ns.fetch_add(slot_wait_ns, std::memory_order_relaxed);
            }
        }
        const size_t chunk_limit = pipeline_chunks
            ? std::min(slot_bytes, std::max(kPipelineChunkBytes, copies[entry].source.size() - offset))
            : slot_bytes;
        std::array<void*, max_copies> destinations{};
        std::array<void*, max_copies> sources{};
        std::array<size_t, max_copies> sizes{};
        std::array<size_t, max_copies> dst_groups{};
        size_t count = 0, used = 0;
        slot.task_count = 0;
        const auto pack_start = Clock::now();
        uint64_t direct_bytes = 0;
        while (entry < copies.size() && used < chunk_limit && count < max_copies) {
            const auto& copy = copies[entry];
            const size_t remaining = std::min(copy.source.size() - offset, chunk_limit - used);
            const size_t len = remaining - remaining % copy.source.block_bytes;
            if (!len) break;  // Leave an incomplete final block for the next slot.
            auto* host = slot.host.get() + used;
            if (parallel_pack) {
                slot.tasks[slot.task_count++] = {copy.source, host, offset, len};
            } else if (use_direct) {
                thread_local DirectMappedReader::ThreadScratch scratch;
                // CPU misses may have already touched the raw weights before promotion.
                if (direct_reader_->pack_source_or_fallback(
                        copy.source, host, offset, len, scratch, /*reuse_resident=*/true)) {
                    direct_bytes += len;
                }
            } else {
                copy.source.pack(host, offset, len);
            }
            destinations[count] = copy.destination + offset;
            sources[count] = host;
            dst_groups[count] = entry;
            sizes[count++] = len;
            used += len;
            offset += len;
            if (offset == copy.source.size()) {
                ++entry;
                offset = 0;
            }
        }
        if (parallel_pack) {
            // The CPU slices write disjoint spans of this reserved slot.
            // Schedule slow file-backed Direct I/O tasks before fast RAM copies
            // (LPT order) and dispatch via completion-driven dynamic work-stealing
            // so heterogeneous I/O vs RAM chunks never stall on static stragglers.
            auto mutable_tasks = std::span<PackTask>(slot.tasks).first(slot.task_count);
            if (mutable_tasks.size() > 1) {
                std::stable_partition(mutable_tasks.begin(), mutable_tasks.end(),
                                      [](const PackTask& t) { return t.source.file_backed; });
                const auto tasks = std::span<const PackTask>(mutable_tasks);
                std::atomic<size_t> next_task{0};
                std::atomic<uint64_t> par_direct{0};
                auto& team = packers ? *packers : ctx_.cpu_workers();
                team.run_dynamic([&](int64_t, int64_t) {
                    uint64_t local_got = 0;
                    while (true) {
                        const size_t idx = next_task.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= tasks.size()) break;
                        local_got += pack(tasks.subspan(idx, 1), use_direct, phase);
                    }
                    if (local_got) par_direct.fetch_add(local_got, std::memory_order_relaxed);
                });
                direct_bytes += par_direct.load(std::memory_order_relaxed);
            } else {
                const auto tasks = std::span<const PackTask>(mutable_tasks);
                direct_bytes += pack(tasks, use_direct, phase);
            }
        }
        const uint64_t chunk_pack_ns = elapsed_ns(pack_start);
        transfer.direct_io_bytes += direct_bytes;
        transfer.pack_ns += chunk_pack_ns;
        const auto submit = Clock::now();
        try {
            // Coalesce adjacent host+device spans and transfer via pinned H2D DMA.
            // On Windows WDDM CUDA 13, cudaMemcpyBatchAsync with UVA device aliases
            // falls back to a ~2 GB/s copy kernel instead of the hardware PCIe DMA engine.
            size_t i = 0;
            while (i < count) {
                auto* dst = static_cast<uint8_t*>(destinations[i]);
                auto* src = static_cast<uint8_t*>(sources[i]);
                const size_t dst_group = dst_groups[i];
                size_t total_len = sizes[i];
                ++i;
                while (i < count &&
                       dst_groups[i] == dst_group &&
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
            if (pipeline_chunks && entry < copies.size()) {
                // Flush WDDM user-mode queue so this chunk's H2D starts on PCIe
                // while CPU workers pack the next staging slot.
                const auto q_status = cudaStreamQuery(stream);
                if (q_status == cudaErrorNotReady) (void)cudaGetLastError();
                else FUSIONRT_CUDA_CHECK(q_status);
            }
        } catch (...) {
            // A later API error cannot cancel work already submitted.
            (void)cudaStreamSynchronize(stream);
            throw;
        }
        const uint64_t chunk_submit_ns = elapsed_ns(submit);
        transfer.submit_ns += chunk_submit_ns;
        transfer.bytes += used;
        if (phase == ExpertUploadPhase::Prefill) {
            auto& prof = TransitionProfiler::instance();
            prof.prefill_pack_wall_ns.fetch_add(chunk_pack_ns, std::memory_order_relaxed);
            if (direct_bytes) prof.prefill_direct_io_bytes.fetch_add(direct_bytes, std::memory_order_relaxed);
            prof.prefill_h2d_submit_ns.fetch_add(chunk_submit_ns, std::memory_order_relaxed);
            prof.prefill_h2d_bytes.fetch_add(used, std::memory_order_relaxed);
        } else if (phase == ExpertUploadPhase::Restore) {
            auto& prof = TransitionProfiler::instance();
            prof.restore_pack_wall_ns.fetch_add(chunk_pack_ns, std::memory_order_relaxed);
            if (direct_bytes) prof.restore_direct_io_bytes.fetch_add(direct_bytes, std::memory_order_relaxed);
            prof.restore_h2d_submit_ns.fetch_add(chunk_submit_ns, std::memory_order_relaxed);
            prof.restore_h2d_bytes.fetch_add(used, std::memory_order_relaxed);
        }
    }
}

}  // namespace fusionrt
