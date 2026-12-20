#pragma once

#ifdef FUSIONRT_ENABLE_CUDA
#include "cuda_resident_upload.h"
#include "../core/elastic_working_set.h"

#include <atomic>
#include <stop_token>
#include <thread>

namespace fusionrt::resident_upload {

// An uploaded dense matrix has no use in the host working set. For experts,
// a full sweep and KV growth may borrow the tail of the bank. Leave that
// copy file-backed; advise only the prefix needed to fit the CPU complement.
class MappedLoad {
#ifdef _WIN32
    using Matrix = std::array<const HostTensor*, 3>;
    std::vector<std::shared_ptr<const ExpertStore>> leases_;
    std::vector<Matrix> bank_;
    std::vector<std::vector<HostTensor>> dense_;
    size_t page_bytes_ = 0;
    size_t value_bytes_ = 0;
    size_t cold_count_ = 0;
    std::atomic<size_t> ready_{0};
    std::jthread release_;

    void retire(const HostTensor& src) const noexcept {
        const auto view = src.bytes();
        elastic_host::retire_mapped_pages(view.data(), view.size(), page_bytes_);
    }
#endif
public:
    void start(const model_io::LoadedModelRaw& raw, const CudaMoePool& pool,
               std::span<const PoolAssign> assignments,
               const std::vector<std::vector<int32_t>>& ranks, bool uploaded_embeddings) {
#ifdef _WIN32
        if (!pool.has_elastic_vmm() || raw.layers.empty() ||
            pool.E <= 0 || pool.min_l1_slots <= 0 || pool.min_l1_slots > pool.l1_slots) return;
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        page_bytes_ = info.dwPageSize;
        if (!page_bytes_) return;
        // plan_resident_upload has already checked every rank, slot and bank.
        try {
            dense_.resize(raw.layers.size());
            bank_.resize(static_cast<size_t>(pool.l1_slots));
            const auto add = [&](size_t index, const HostTensor& src) {
                if (src.is_file_backed() && !src.is_pinned()) dense_[index].push_back(src);
            };
            if (uploaded_embeddings) add(0, raw.tok_embeddings);
            add(0, raw.lm_head_w);
            for (size_t i = 0; i < raw.layers.size(); ++i) {
                const auto& layer = raw.layers[i];
                for (auto* tensor : {&layer.qkv_proj, &layer.q_proj, &layer.k_proj, &layer.v_proj, &layer.z_proj,
                                     &layer.a_proj, &layer.b_proj, &layer.o_proj, &layer.shared_down,
                                     &layer.shared_gate_up, &layer.qwen4.attention.up, &layer.qwen4.feed_forward.up,
                                     &layer.qwen4.ple.key, &layer.qwen4.ple.value,
                                     &layer.qwen4.indexer.q_proj, &layer.qwen4.indexer.k_proj}) add(i, *tensor);
                const auto& slots = assignments[i].slot_assignment;
                if (slots.empty()) continue;
                const auto& store = layer.expert_store;
                if (!store->has_encoded_planes()) return;
                leases_.push_back(store);
                if (slots.size() > static_cast<size_t>(pool.E)) return;
                cold_count_ += static_cast<size_t>(pool.E) - slots.size();
                for (size_t r = 0; r < slots.size(); ++r) {
                    const size_t e = ranks.empty() || ranks.at(i).empty() ? r : static_cast<size_t>(ranks.at(i).at(r));
                    auto& entry = bank_.at(static_cast<size_t>(slots[r]));
                    size_t bytes = 0;
                    for (size_t p = 0; p < entry.size(); ++p) {
                        if (!store->expert_bytes(p)) continue;
                        const auto& values = store->mapped_expert(p, e).values;
                        if (!values.is_file_backed() || values.is_pinned()) return;
                        bytes += values.bytes().size();
                        entry[p] = &values;
                    }
                    if (!bytes || (value_bytes_ && value_bytes_ != bytes)) return;
                    value_bytes_ = bytes;
                }
            }
            if (!value_bytes_ || !cold_count_) return;
            release_ = std::jthread([this](std::stop_token stop) {
                std::stop_callback wake(stop, [this] {
                    ready_.store(dense_.size() + 1, std::memory_order_release);
                    ready_.notify_all();
                });
                for (size_t i = 0; i < dense_.size(); ++i) {
                    size_t cur = ready_.load(std::memory_order_acquire);
                    while (!stop.stop_requested() && cur <= i) {
                        ready_.wait(cur, std::memory_order_acquire);
                        cur = ready_.load(std::memory_order_acquire);
                    }
                    if (stop.stop_requested()) return;
                    for (const auto& tensor : dense_[i]) retire(tensor);
                }
            });
        } catch (const std::system_error&) {
            // Keep the usual process-wide pressure handler if the worker cannot start.
        } catch (const std::bad_alloc&) {
            // The upload itself can continue without a page plan.
        }
#else
        (void)raw; (void)pool; (void)assignments; (void)ranks; (void)uploaded_embeddings;
#endif
    }

    void complete_layer(size_t i) noexcept {
#ifdef _WIN32
        if (release_.joinable()) {
            ready_.store(i + 1, std::memory_order_release);
            ready_.notify_one();
        }
#else
        (void)i;
#endif
    }

    void finish(CudaMoePool& pool, size_t ram_reserve) {
#ifdef _WIN32
        if (!release_.joinable()) return;
        ready_.store(dense_.size(), std::memory_order_release);
        ready_.notify_one();
        release_.join();
        if (!elastic_host::host_memory_healthy()) return;
        const auto available = query_host_available_memory_bytes();
        if (!available) return;
        // The complement can displace clean duplicates. Account for the
        // configured reserve once, without imposing a second desktop target.
        const auto count = elastic_host::retired_value_slots(available, ram_reserve,
            cold_count_, value_bytes_, static_cast<size_t>(pool.min_l1_slots));
        for (size_t i = 0; i < count; ++i)
            for (const auto* tensor : bank_[i]) if (tensor) retire(*tensor);
        // Advisory only: the OS can still remove any of the remaining clean pages.
        pool.host_copy_begin = static_cast<int>(count);
#else
        (void)pool;
        (void)ram_reserve;
#endif
    }
};

}  // namespace fusionrt::resident_upload
#endif
