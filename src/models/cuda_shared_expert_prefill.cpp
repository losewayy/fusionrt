#include "cuda_shared_expert_prefill.h"

#include "../core/moe_window_layout.h"
#include "../core/elastic_working_set.h"
#include "cuda_dispatch.h"
#include "cuda_moe_pool.h"
#include "expert_store.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <utility>

namespace fusionrt {
namespace {

#ifdef _WIN32
// During a sweep the pool cannot shrink or admit other experts. Advise
// only the stable, unborrowed prefix: CPU-only experts and the window
// being restored still need their mapped bytes. The prefetcher is joined
// before residency can change again.
void make_prefetch_room(CudaMoePool& pool, int stop, size_t page, size_t budget) {
    size_t advised = 0;
    while (pool.host_copy_begin < stop && advised < budget) {
        const int slot = pool.host_copy_begin;
        const int gid = pool.arena.slot_expert(slot);
        if (gid < 0 || static_cast<size_t>(gid / pool.E) >= pool.layers.size()) return;
        const auto* layer = pool.layers[static_cast<size_t>(gid / pool.E)].layer;
        const auto expert = static_cast<size_t>(gid % pool.E);
        if (!layer || expert >= layer->expert_to_slot.size() || layer->expert_to_slot[expert] != slot ||
            !layer->expert_store || !layer->expert_store->has_encoded_planes() ||
            layer->expert_store->mapped_layout() != MappedWeightLayout::ModelOptNvfp4) return;
        const auto& store = *layer->expert_store;
        for (size_t p = 0; p < 3; ++p) {
            if (!store.expert_bytes(p)) continue;
            const auto& src = store.mapped_expert(p, expert).values;
            if (!src.is_file_backed() || src.is_pinned()) continue;
            const auto view = src.bytes();
            advised += elastic_host::retire_mapped_pages(view.data(), view.size(), page);
        }
        ++pool.host_copy_begin;
    }
}
#endif

constexpr size_t kWindowAlignment = 256;

std::array<size_t, 3> strides(const CudaMoePool& p) {
    return {p.unit_gate, p.unit_up, p.unit_down};
}

std::array<const Tensor*, 3> banks(const CudaMoePool& p) {
    return {&p.gpu_gate_up_w, &p.gpu_up_w, &p.gpu_down_w};
}

bool has_matching_source(const CudaSparseMoELayer& layer, const CudaMoePool& pool) {
    if (!layer.expert_store || layer.borrowed_gate_up_w.data || layer.cfg.gpu_resident_experts <= 0 ||
        layer.expert_to_slot.size() != static_cast<size_t>(pool.E)) return false;

    const auto stride = strides(pool);
    const auto resident = banks(pool);
    for (size_t p = 0; p < stride.size(); ++p) {
        const auto& host = layer.expert_store->plane(p);
        if (!stride[p]) {
            if (layer.expert_store->expert_bytes(p) != 0) return false;
            continue;
        }
        if (resident[p]->dtype != host.desc.dtype || host.desc.hadamard_block || host.hadamard_signs ||
            host.desc.shape[0] != pool.E || layer.expert_store->expert_bytes(p) != stride[p]) return false;
    }
    return true;
}

}  // namespace

std::unique_ptr<CudaSharedExpertPrefill> CudaSharedExpertPrefill::plan(
    CudaContext& ctx, std::span<const std::shared_ptr<CudaMoePool>> pools,
    std::span<const CudaSparseMoELayer> ordered_layers, size_t grouped_workspace,
    size_t extra_scratch_bytes, size_t extra_aux_scratch_bytes) {
    if (pools.empty() || ordered_layers.empty()) return {};
    auto prefill = std::unique_ptr<CudaSharedExpertPrefill>(new CudaSharedExpertPrefill(ctx));
    size_t covered = 0;
    size_t histogram_bytes = 0;
    for (const auto& pool : pools) {
        // If this pool cannot stand alone with a single window, there is no
        // matching per-pool warm target to preserve. Do not borrow from it.
        if (!pool->readonly_cache || pool->readonly_cache != pools.front()->readonly_cache ||
            pool->disjoint_l2 || pool->prefill_active || pool->prefill_restore_failed ||
            pool->l1_slots <= pool->E || !pool->arena.initialized() ||
            !pool->prefill_pinned_maps[0] || !pool->prefill_pinned_maps[1]) return {};
        covered += pool->layers.size();
        histogram_bytes += detail::checked_align_up(pool->layers.size() * pool->E * sizeof(int32_t), kWindowAlignment);
    }
    if (covered != ordered_layers.size()) return {};
    int previous_layer = -1;
    size_t table_bytes = 0;
    for (const auto& layer : ordered_layers) {
        const auto* pool = layer.global_pool.get();
        const auto index = static_cast<size_t>(layer.pool_layer_index);
        if (!pool || std::ranges::none_of(pools, [pool](const auto& p) { return p.get() == pool; }) ||
            index >= pool->layers.size() || pool->layers[index].layer != &layer ||
            layer.model_layer_index <= previous_layer || !has_matching_source(layer, *pool)) return {};
        prefill->layers_.push_back({&layer});
        previous_layer = layer.model_layer_index;
        table_bytes += layer.expert_to_slot.size() * sizeof(int32_t);
    }
    const auto& scratch = ctx.scratch_arena();
    const auto offset = detail::checked_align_up(scratch.used(), kWindowAlignment);
    // Pool entry may allocate a histogram per pool before the shared map.
    const size_t metadata = histogram_bytes + detail::checked_align_up(table_bytes, kWindowAlignment);
    if (offset > scratch.capacity() || metadata > scratch.capacity() - offset) return {};
    const size_t workspace_for_moe = extra_scratch_bytes > 0
        ? grouped_workspace
        : (metadata < grouped_workspace ? grouped_workspace - metadata : 0);
    if (!workspace_for_moe) return {};
    const int min_rows = cuda_mmq_prefill_min_rows(ctx);
    for (const auto& layer : ordered_layers) {
        const auto& cfg = layer.cfg;
        if (!cuda_ops::moe_grouped_window_fits(layer.gpu_gate_up_w, layer.gpu_up_w, layer.gpu_down_w,
                min_rows, cfg.hidden_size, cfg.intermediate_size, cfg.top_k, cfg.num_experts,
                {layer.gate_scale.ptr<float>(), layer.up_scale.ptr<float>()}, workspace_for_moe)) return {};
    }
    // A previously queued Decode promotion may have changed the hot tail.
    // Pick window sizes only after its device bytes and slot map agree.
    for (const auto& pool : pools) {
        pool->finish_async_step(ctx, ctx.stream(), true);
        pool->drain_swaps(ctx.stream());
    }
    if (!prefill->choose_donor(pools, extra_scratch_bytes, extra_aux_scratch_bytes)) return {};
    return prefill;
}

std::array<size_t, 3> CudaSharedExpertPrefill::cold_bytes(const CudaMoePool& donor, size_t borrowed) const {
    std::array<size_t, 3> bytes{};
    for (const auto& entry : layers_) {
        const auto& layer = *entry.weights;
        const auto& pool = *layer.global_pool;
        const int cutoff = pool.l1_slots - (&pool == &donor ? static_cast<int>(borrowed) : 0);
        const auto count = std::ranges::count_if(layer.expert_to_slot,
            [cutoff](int slot) { return slot < 0 || slot >= cutoff; });
        const auto stride = strides(pool);
        for (size_t p = 0; p < bytes.size(); ++p) {
            const size_t need = static_cast<size_t>(count) * stride[p];
            bytes[p] = std::max(bytes[p], detail::checked_align_up(need, kWindowAlignment));
        }
    }
    return bytes;
}

bool CudaSharedExpertPrefill::choose_donor(std::span<const std::shared_ptr<CudaMoePool>> pools,
                                           size_t extra_scratch_bytes, size_t extra_aux_scratch_bytes) {
    size_t least_bytes = std::numeric_limits<size_t>::max();
    size_t chosen_scratch_slots = 0;
    size_t chosen_aux_slots = 0;
    int chosen_aux_plane = -1;
    for (const auto& pool : pools) {
        const auto stride = strides(*pool);
        const auto resident = banks(*pool);
        const auto slots = static_cast<size_t>(pool->l1_slots);
        size_t scratch_slots = 0;
        size_t aux_slots = 0;
        int aux_plane = -1;
        if (extra_scratch_bytes > 0) {
            if (!stride[0]) continue;
            if (extra_aux_scratch_bytes > 0) {
                if (stride[1] > 0) aux_plane = 1;
                else if (stride[2] > 0) aux_plane = 2;
            }
            const size_t primary_bytes = (aux_plane >= 0) ? extra_scratch_bytes : (extra_scratch_bytes + extra_aux_scratch_bytes);
            scratch_slots = 1 + (primary_bytes - 1) / stride[0];
            if (aux_plane >= 0) {
                aux_slots = 1 + (extra_aux_scratch_bytes - 1) / stride[static_cast<size_t>(aux_plane)];
            }
            if (std::max(scratch_slots, aux_slots) >= slots) continue;
        }
        const size_t max_scratch_slots = std::max(scratch_slots, aux_slots);
        // Borrowing a slot makes its owner cold. Find the smallest tail that
        // fits both the optional transient scratch slice(s) and two complements.
        size_t borrow = max_scratch_slots;
        std::array<size_t, 3> need{};
        while (borrow < slots) {
            need = cold_bytes(*pool, borrow);
            size_t window_slots = 0;
            for (size_t p = 0; p < need.size(); ++p) {
                if (!need[p]) continue;
                const size_t reserved_p = (p == 0) ? scratch_slots : (static_cast<int>(p) == aux_plane ? aux_slots : 0);
                if (!stride[p] || reserved_p >= slots || need[p] > ((slots - reserved_p) * stride[p]) / windows_.size()) {
                    window_slots = slots;
                    break;
                }
                window_slots = std::max(window_slots, 1 + (windows_.size() * need[p] - 1) / stride[p]);
            }
            const size_t next = window_slots >= slots ? slots : (max_scratch_slots + window_slots);
            if (next <= borrow) break;
            borrow = next;
        }
        if (!borrow || borrow >= slots || borrow * pool->slot_weight_bytes() >= least_bytes) continue;
        bool aligned = true;
        for (size_t p = 0; p < need.size(); ++p) {
            if (!need[p]) continue;
            const auto* tail = resident[p]->ptr<uint8_t>() + (slots - borrow) * stride[p];
            aligned &= reinterpret_cast<uintptr_t>(tail) % kWindowAlignment == 0;
        }
        if (scratch_slots > 0) {
            const auto* sptr = resident[0]->ptr<uint8_t>() + (slots - scratch_slots) * stride[0];
            aligned &= reinterpret_cast<uintptr_t>(sptr) % kWindowAlignment == 0;
        }
        if (aux_slots > 0 && aux_plane >= 0) {
            const auto* aptr = resident[static_cast<size_t>(aux_plane)]->ptr<uint8_t>() +
                               (slots - aux_slots) * stride[static_cast<size_t>(aux_plane)];
            aligned &= reinterpret_cast<uintptr_t>(aptr) % kWindowAlignment == 0;
        }
        if (!aligned) continue;
        least_bytes = borrow * pool->slot_weight_bytes();
        donor_ = pool.get();
        donor_cutoff_ = static_cast<int>(slots - borrow);
        chosen_scratch_slots = scratch_slots;
        chosen_aux_slots = aux_slots;
        chosen_aux_plane = aux_plane;
        plane_bytes_ = need;
    }
    if (!donor_) return false;
    const auto stride = strides(*donor_);
    const auto resident = banks(*donor_);
    const auto layout = chosen_aux_plane == 1
        ? detail::plan_moe_windows(static_cast<size_t>(donor_->l1_slots), static_cast<size_t>(donor_cutoff_),
                                   chosen_scratch_slots, chosen_aux_slots, stride, plane_bytes_, kWindowAlignment)
        : std::nullopt;
    if (layout) {
        for (size_t i = 0; i < windows_.size(); ++i) {
            for (size_t p = 0; p < plane_bytes_.size(); ++p) {
                const auto [bank, first] = layout->windows.at(i).at(p);
                windows_[i].planes[p] = resident[bank]->ptr<uint8_t>() + first * stride[bank];
            }
        }
        donor_cutoff_ = static_cast<int>(layout->retained);
    } else {
        for (size_t p = 0; p < plane_bytes_.size(); ++p) {
            if (!plane_bytes_[p]) continue;
            auto* tail = resident[p]->ptr<uint8_t>() + static_cast<size_t>(donor_cutoff_) * stride[p];
            for (size_t i = 0; i < windows_.size(); ++i)
                windows_[i].planes[p] = tail + i * plane_bytes_[p];
        }
    }
    if (chosen_scratch_slots > 0) {
        const size_t slots = static_cast<size_t>(donor_->l1_slots);
        scratch_base_ = resident[0]->ptr<uint8_t>() + (slots - chosen_scratch_slots) * stride[0];
        scratch_bytes_ = chosen_scratch_slots * stride[0];
        if (chosen_aux_slots > 0 && chosen_aux_plane >= 0) {
            const auto ap = static_cast<size_t>(chosen_aux_plane);
            aux_scratch_base_ = resident[ap]->ptr<uint8_t>() + (slots - chosen_aux_slots) * stride[ap];
            aux_scratch_bytes_ = chosen_aux_slots * stride[ap];
        }
    }
    return true;
}

void CudaSharedExpertPrefill::open_stream() {
    cudaStream_t stream = nullptr;
    FUSIONRT_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    copy_.reset(stream);
    for (auto& window : windows_) {
        cudaEvent_t event = nullptr;
        FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        window.ready.reset(event);
        FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        window.used.reset(event);
    }
}

void CudaSharedExpertPrefill::start() {
    open_stream();
    size_t entries = 0;
    for (const auto& entry : layers_) entries += entry.weights->expert_to_slot.size();
    auto* device_map = static_cast<int32_t*>(ctx_.scratch_arena().alloc(entries * sizeof(int32_t)));
    for (auto& entry : layers_) {
        const auto& layer = *entry.weights;
        const auto& pool = *layer.global_pool;
        if (!pool.prefill_active) throw std::logic_error("Shared MoE pool did not enter prefill");
        const int cutoff = &pool == donor_ ? donor_cutoff_ : pool.l1_slots;
        const auto stride = strides(pool);
        auto* loc = pool.prefill_pinned_maps[0].get() + static_cast<size_t>(layer.pool_layer_index) * pool.E;
        int cold = 0;
        for (int e = 0; e < pool.E; ++e) {
            const int slot = layer.expert_to_slot[static_cast<size_t>(e)];
            loc[e] = slot >= 0 && slot < cutoff ? slot : ~cold++;
        }
        for (size_t p = 0; p < stride.size(); ++p) {
            if (static_cast<size_t>(cold) * stride[p] > plane_bytes_[p])
                throw std::logic_error("Expert residency changed after sizing shared windows");
        }
        // The SM120 matrix instruction consumes the original adjacent
        // nibbles. Keep mapped codes and scales contiguous in each cold
        // slot; resident and pinned experts keep their canonical codec.
        if (!pool.pinned_l2_active && layer.expert_store->mapped_layout() == MappedWeightLayout::ModelOptNvfp4 &&
            layer.gpu_gate_up_w.dtype == DType::NVFP4 && layer.gpu_up_w.data &&
            layer.gpu_up_w.dtype == DType::NVFP4 && layer.gpu_down_w.dtype == DType::NVFP4 &&
            layer.gate_scale.data && layer.up_scale.data && cuda_ops::native_fp4_moe(DType::NVFP4) &&
            std::all_of(stride.begin(), stride.end(), [](size_t bytes) { return bytes && bytes % 16 == 0; })) {
            entry.streamed_layout = MappedWeightLayout::ModelOptNvfp4;
        }
        entry.host_locations = loc;
        entry.device_locations = device_map;
        device_map += pool.E;
        // Keep the signed address table separate from Decode's slot map.
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(entry.device_locations, loc,
            static_cast<size_t>(pool.E) * sizeof(int32_t), cudaMemcpyHostToDevice, copy_.get()));
    }
    reserved_ = layers_.size();
    upload_job_.store(0, std::memory_order_release);
    issuer_ = std::thread([this] { issue_uploads(); });
    prefetcher_ = std::thread([this] { prefetch_mmap_loop(); });
    started_ = true;
    std::clog << "MoE readonly prefill: shared double window layers=" << layers_.size()
              << " borrowed_slots=" << donor_->l1_slots - donor_cutoff_
              << " borrowed_bytes=" << static_cast<size_t>(donor_->l1_slots - donor_cutoff_) * donor_->slot_weight_bytes()
              << '\n';
}

// Only the bound checkpoint suffix guarantees a single sweep with no
// unreserved continuation. Decide before any window has been consumed.
void CudaSharedExpertPrefill::mark_state_only_tail(const CudaSparseMoELayer& layer) {
    std::lock_guard lock(mutex_);
    if (started_ && !stopping_ && !failure_ && !drained_ && donor_ && donor_->fprof_seeded &&
        !donor_->pinned_l2_active && scratch_base_ && aux_scratch_base_ &&
        consumed_ == 0 && reserved_ == layers_.size() && layers_.size() > windows_.size() &&
        layers_.back().weights == &layer)
        state_only_tail_.store(true, std::memory_order_release);
}

void CudaSharedExpertPrefill::begin_chunk(bool has_next) {
    {
        std::lock_guard lock(mutex_);
        reserved_ = consumed_ + layers_.size() * (has_next ? 2 : 1);
    }
    cv_.notify_all();
}

const CudaSharedExpertPrefill::Layer& CudaSharedExpertPrefill::current_layer(const CudaSparseMoELayer& layer) const {
    const auto& entry = layers_[consumed_ % layers_.size()];
    if (entry.weights != &layer) throw std::logic_error("Shared MoE prefill layer order mismatch");
    return entry;
}

int CudaSharedExpertPrefill::prepare(const CudaSparseMoELayer& layer, cudaStream_t stream,
                                     std::span<const int32_t> device_routes) {
    current_layer(layer);
    const auto i = consumed_ % windows_.size();
    if (consumed_ >= reserved_) {
        // The unreserved tail takes over the copy stream. The issuer can
        // still be packing the retired window, even after publishing the last job.
        {
            std::unique_lock lock(mutex_);
            cv_.wait(lock, [this] { return !restoring_ || failure_; });
            if (failure_) std::rethrow_exception(failure_);
        }
        std::vector<uint8_t> selected;
        if (!device_routes.empty()) {
            std::vector<int32_t> ids(device_routes.size());
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(ids.data(), device_routes.data(), device_routes.size_bytes(),
                                                cudaMemcpyDeviceToHost, stream));
            FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream));
            selected.resize(static_cast<size_t>(layer.global_pool->E));
            for (int id : ids) selected.at(static_cast<size_t>(id)) = 1;
        }
        upload_layer(consumed_, selected);
    } else {
        std::unique_lock lock(mutex_);
        cv_.wait(lock, [this] { return failure_ || submitted_ > consumed_; });
        if (failure_) std::rethrow_exception(failure_);
    }
    FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(stream, windows_[i].ready.get(), 0));
    return static_cast<int>(i);
}

cuda_ops::MoeWindowBank CudaSharedExpertPrefill::bank(const CudaSparseMoELayer& layer, int index) const {
    const auto& entry = current_layer(layer);
    const auto& p = windows_.at(static_cast<size_t>(index)).planes;
    return {entry.device_locations, p[0], p[1], p[2], entry.streamed_layout};
}

void CudaSharedExpertPrefill::retire(const CudaSparseMoELayer& layer, int index, cudaStream_t stream) {
    current_layer(layer);
    const auto i = consumed_ % windows_.size();
    if (static_cast<size_t>(index) != i) throw std::logic_error("Shared MoE prefill retired the wrong window");
    FUSIONRT_CUDA_CHECK(cudaEventRecord(windows_[i].used.get(), stream));
    {
        std::lock_guard lock(mutex_);
        ++consumed_;
    }
    cv_.notify_all();
}

void CudaSharedExpertPrefill::prefetch_mmap_loop() {
    // Run Windows PrefetchVirtualMemory on a dedicated background thread so
    // cold NVMe I/O never blocks upload_layer(0) or stalls issue_uploads().
    // Start at layer 1 because layer 0 is packed immediately across all CPU
    // workers at full queue depth.
#ifdef _WIN32
    // Include the current upload and the next two layers. Reading farther
    // ahead can compete with packing the active double buffer on Windows.
    constexpr size_t kMmapLookaheadLayers = 3;
    auto& resident = *donor_;
    const int stop = resident.has_elastic_vmm()
        ? std::min({donor_cutoff_, resident.min_l1_slots, resident.vmm_gate->config().fixed_cells}) : 0;
    SYSTEM_INFO info{};
    if (resident.host_copy_begin >= 0 && resident.host_copy_begin < stop &&
        !resident.pinned_l2_active && !resident.prefetch && !resident.disjoint_l2 && resident.E > 0 &&
        resident.layers.size() == layers_.size()) GetSystemInfo(&info);
    const size_t window = plane_bytes_[0] + plane_bytes_[1] + plane_bytes_[2];
    // As mapped layers enter the working set, the OS may start trimming
    // pages needed by the packer. Offer it redundant pages from the stable
    // GPU prefix first. Only replace observed growth, at most one transfer
    // per prefetch. This neither reserves memory nor blocks an allocation.
    const bool recycle = info.dwPageSize && scratch_base_ && aux_scratch_base_ && resident.fprof_seeded;
    const size_t watermark = recycle ? elastic_host::free_watermark_bytes() : 0;
    size_t previous = recycle ? elastic_host::process_working_set_bytes() : 0;
#else
    constexpr size_t kMmapLookaheadLayers = 8;
#endif
    size_t prefetched = layers_.size() > 1 ? 1 : layers_.size();
    while (prefetched < layers_.size()) {
        size_t job = upload_job_.load(std::memory_order_acquire);
        size_t target = std::min(layers_.size(), job + kMmapLookaheadLayers);
        if (prefetched >= target) {
            std::unique_lock lock(mutex_);
            cv_.wait(lock, [this, prefetched] {
                return stopping_ ||
                    std::min(layers_.size(), upload_job_.load(std::memory_order_acquire) + kMmapLookaheadLayers) > prefetched;
            });
            if (stopping_) return;
            continue;
        }
        if (prefetched + 1 == layers_.size() && state_only_tail_.load(std::memory_order_acquire)) return;
#ifdef _WIN32
        if (info.dwPageSize && resident.host_copy_begin < stop) {
            const size_t available = query_host_available_memory_bytes();
            size_t need = elastic_host::prefetch_deficit(available, window,
                                                          kMmapLookaheadLayers + windows_.size());
            const size_t current = recycle ? elastic_host::process_working_set_bytes() : 0;
            if (available && available < watermark && previous && current > previous) {
                need = std::max(need, std::min({window, current - previous, watermark - available}));
            }
            if (need) make_prefetch_room(resident, stop, info.dwPageSize, need);
            previous = recycle && need ? elastic_host::process_working_set_bytes() : current;
        }
#endif
        const auto& entry = layers_[prefetched++];
        if (entry.weights && entry.weights->expert_store && entry.weights->global_pool) {
            const auto& pool = *entry.weights->global_pool;
            const int pl = entry.weights->pool_layer_index;
            bool need_mmap = !pool.pinned_l2_active;
            if (!need_mmap && pl >= 0) {
                for (int e = 0; e < pool.E; ++e) {
                    if (entry.host_locations[e] < 0 && !pool.pin_l2_has(pl, e)) {
                        need_mmap = true;
                        break;
                    }
                }
            }
            if (need_mmap) {
                entry.weights->expert_store->prefetch_cold(
                    {entry.host_locations, static_cast<size_t>(pool.E)});
            }
        }
    }
}

std::array<bool, 3> CudaSharedExpertPrefill::restored_planes(
    const CudaMoePool& pool, int slot, int32_t gid) const {
    if (!drained_ || &pool != donor_ || slot < donor_cutoff_) return {};
    const auto index = static_cast<size_t>(slot - donor_cutoff_);
    if (index >= restored_.size() || restored_[index].gid != gid) return {};
    return restored_[index].ready;
}

void CudaSharedExpertPrefill::restore_retired_window(size_t last_job) {
    // An upload skipped for the state-only tail leaves its window free.
    // Rebuild it while the preceding FFN is still reading the other window.
    const bool idle = last_job + 1 == layers_.size() && state_only_tail_.load(std::memory_order_acquire);
    auto wait_previous = [&] {
        std::unique_lock lock(mutex_);
        cv_.wait(lock, [&] { return stopping_ || consumed_ >= last_job; });
        return !stopping_ && reserved_ == last_job + 1;
    };
    if (!idle && !wait_previous()) return;
    const auto& retired = windows_[(last_job - 1) % windows_.size()];
    const auto& active = windows_[last_job % windows_.size()];
    auto& pool = *donor_;
    const auto resident = banks(pool);
    const auto stride = strides(pool);
    std::vector<RestoredSlot> slots(static_cast<size_t>(pool.l1_slots - donor_cutoff_));
    for (size_t i = 0; i < slots.size(); ++i)
        slots[i].gid = pool.arena.slot_expert(donor_cutoff_ + static_cast<int>(i));

    // Logical windows may occupy different physical banks. Keep clean planes
    // in place. A straddling plane always waits for the later reader.
    std::vector<ExpertUpload> early, copies;
    for (size_t p = 0; p < stride.size(); ++p) {
        if (!stride[p]) continue;
        auto* base = resident[p]->ptr<uint8_t>() + static_cast<size_t>(donor_cutoff_) * stride[p];
        for (size_t i = 0; i < slots.size(); ++i) {
            auto& slot = slots[i];
            if (slot.gid < 0) continue;
            auto* dst = base + i * stride[p];
            const auto begin = reinterpret_cast<uintptr_t>(dst);
            const auto overlaps = [begin, size = stride[p]](const void* ptr, size_t bytes) {
                const auto addr = reinterpret_cast<uintptr_t>(ptr);
                return bytes && begin < addr + bytes && addr < begin + size;
            };
            const auto touches = [&](const Window& window) {
                for (size_t q = 0; q < plane_bytes_.size(); ++q)
                    if (overlaps(window.planes[q], plane_bytes_[q])) return true;
                return false;
            };
            if (overlaps(scratch_base_, scratch_bytes_) || overlaps(aux_scratch_base_, aux_scratch_bytes_)) continue;
            const bool in_active = touches(active);
            if (in_active && !idle) continue;
            const bool in_retired = touches(retired);
            if (in_retired || in_active) {
                int l = -1, e = -1;
                GlobalExpertArena::split_id(slot.gid, pool.E, &l, &e);
                const auto& layer = *pool.layers.at(static_cast<size_t>(l)).layer;
                (in_retired ? copies : early).push_back({dst, layer.expert_store->expert(p, e)});
            }
            slot.ready[p] = true;
        }
    }
    if (idle) {
        // The previous use of the idle window was fenced before publishing
        // its ready event. Reuse those bytes during the penultimate FFN.
        pool.readonly_cache->upload(early, copy_.get(), ExpertUploadPhase::Restore);
        if (!wait_previous()) return;
    }
    FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(copy_.get(), retired.used.get(), 0));
    pool.readonly_cache->upload(copies, copy_.get(), ExpertUploadPhase::Restore);
    restored_ = std::move(slots);
}

void CudaSharedExpertPrefill::restore_aux_prefix(const CudaSparseMoELayer& layer, const void* residual,
                                                 size_t bytes, cudaStream_t stream, bool final_release) {
    if (!aux_scratch_base_ || residual != aux_scratch_base_ || bytes > aux_scratch_bytes_ ||
        !started_ || drained_ || !donor_ || !donor_->fprof_seeded || donor_->pinned_l2_active ||
        !donor_->readonly_cache || layers_.empty() || layers_.back().weights != &layer ||
        stream != ctx_.stream()) return;
    auto& pool = *donor_;
    constexpr size_t p = 1;  // auxiliary HC occupies the tail of the up projection
    const auto step = strides(pool)[p];
    if (!step || aux_scratch_bytes_ % step || bytes < step) return;
    const auto count = aux_scratch_bytes_ / step;
    const auto tail = static_cast<size_t>(pool.l1_slots - donor_cutoff_);
    if (count > tail) return;
    auto* base = pool.gpu_up_w.ptr<uint8_t>() + (static_cast<size_t>(pool.l1_slots) - count) * step;
    if (base != aux_scratch_base_) return;
    const auto overlaps = [begin = reinterpret_cast<uintptr_t>(base), size = aux_scratch_bytes_]
                          (const void* ptr, size_t n) {
        const auto offset = reinterpret_cast<uintptr_t>(ptr);
        return n && begin < offset + n && offset < begin + size;
    };
    if (overlaps(scratch_base_, scratch_bytes_)) return;
    for (const auto& win : windows_)
        for (size_t q = 0; q < plane_bytes_.size(); ++q)
            if (overlaps(win.planes[q], plane_bytes_[q])) return;

    // No further reservation is made for the fused suffix. The issuer
    // only waits for the preceding window's retirement, already recorded
    // by this thread. Hand off copy_ and restored_ before using either.
    {
        std::unique_lock lock(mutex_);
        if (consumed_ + 1 != reserved_ || consumed_ % layers_.size() != layers_.size() - 1) return;
        // Releases are cumulative. When the copy stream is still busy
        // rebuilding the windows, defer the handoff until a later tile.
        if (!final_release && state_only_tail_.load(std::memory_order_relaxed) &&
            !failure_ && (submitted_ != reserved_ || restoring_)) return;
        cv_.wait(lock, [&] { return stopping_ || failure_ || (submitted_ == reserved_ && !restoring_); });
        if (failure_) std::rethrow_exception(failure_);
        if (stopping_ || restored_.size() != tail) return;
    }
    const size_t complete = bytes / step;
    std::vector<ExpertUpload> batch;
    for (size_t i = 0; i < complete; ++i) {
        const auto& slot = restored_[tail - count + i];
        if (slot.gid < 0 || slot.ready[p]) continue;
        int l = -1, e = -1;
        GlobalExpertArena::split_id(slot.gid, pool.E, &l, &e);
        const auto& weights = *pool.layers.at(static_cast<size_t>(l)).layer;
        batch.push_back({base + i * step, weights.expert_store->expert(p, e)});
    }
    if (batch.empty()) return;
    cudaEvent_t raw{};
    FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&raw, cudaEventDisableTiming));
    decltype(windows_[0].used) done(raw, cudaEventDestroy);
    FUSIONRT_CUDA_CHECK(cudaEventRecord(done.get(), stream));
    FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(copy_.get(), done.get(), 0));
    pool.readonly_cache->upload(batch, copy_.get(), ExpertUploadPhase::Restore);
    // end_prefill still checks the original owner and a clean stream drain.
    for (size_t i = 0; i < complete; ++i)
        restored_[tail - count + i].ready[p] = true;
}

void CudaSharedExpertPrefill::issue_uploads() {
    try {
        const CudaDeviceGuard device(ctx_.driver_context());
        for (size_t job = 0;; ++job) {
            {
                std::unique_lock lock(mutex_);
                cv_.wait(lock, [this, job] {
                    return stopping_ || (job < reserved_ && job < consumed_ + windows_.size());
                });
                if (stopping_) return;
            }
            upload_job_.store(job, std::memory_order_release);
            cv_.notify_all();
            if (job + 1 == layers_.size() && state_only_tail_.load(std::memory_order_acquire)) {
                // Keep prepare/retire and both event generations intact.
                // The issuer may only reach this job after retire(job-2).
                restored_.clear();
                auto& window = windows_[job % windows_.size()];
                FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(copy_.get(), window.used.get(), 0));
                FUSIONRT_CUDA_CHECK(cudaEventRecord(window.ready.get(), copy_.get()));
            } else {
                upload_layer(job);
            }
            bool restore = false;
            {
                std::lock_guard lock(mutex_);
                ++submitted_;
                // A fixed heat profile keeps the borrowed tail's original owners.
                restore = job > 0 && submitted_ == reserved_ && scratch_base_ &&
                          donor_->fprof_seeded && !donor_->pinned_l2_active;
                restoring_ = restore;
            }
            cv_.notify_all();
            if (restore) {
                restore_retired_window(job);
                {
                    std::lock_guard lock(mutex_);
                    restoring_ = false;
                }
                cv_.notify_all();
            }
        }
    } catch (...) {
        {
            std::lock_guard lock(mutex_);
            failure_ = std::current_exception();
        }
        cv_.notify_all();
    }
}

void CudaSharedExpertPrefill::upload_layer(size_t job, std::span<const uint8_t> selected) {
    // Any additional upload (even a partial route tail) can overwrite restored bytes.
    restored_.clear();
    const auto& entry = layers_[job % layers_.size()];
    const auto& layer = *entry.weights;
    const auto& pool = *layer.global_pool;
    const auto stride = strides(pool);
    const auto& window = windows_[job % windows_.size()];
    const auto stream = copy_.get();
    if (job >= windows_.size()) FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(stream, window.used.get(), 0));

    const int pl = layer.pool_layer_index;
    std::vector<ExpertUpload> uploads;
    const bool native = entry.streamed_layout == MappedWeightLayout::ModelOptNvfp4;
    uploads.reserve(static_cast<size_t>(pool.E) * stride.size() * (native ? 2 : 1));
    for (size_t p = 0; p < stride.size(); ++p) {
        if (!stride[p]) continue;
        for (int e = 0; e < pool.E; ++e) {
            if (!selected.empty() && !selected[e]) continue;
            const int slot = entry.host_locations[e];
            if (slot >= 0) continue;
            uint8_t* dst = window.planes[p] + static_cast<size_t>(~slot) * stride[p];
            if (!native && pool.pinned_l2_active && pl >= 0) {
                if (const uint8_t* src = pool.pin_l2_ptr(pl, e, p)) {
                    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst, src, stride[p], cudaMemcpyHostToDevice, stream));
                    continue;
                }
            }
            if (native) {
                const auto& matrix = layer.expert_store->mapped_expert(p, static_cast<size_t>(e));
                const auto codes = matrix.values.bytes();
                const auto scales = matrix.block_scales.bytes();
                if (codes.size() + scales.size() != stride[p])
                    throw std::logic_error("Invalid mapped expert plane size");
                uploads.push_back({dst, PackedWeightSource{codes}});
                uploads.push_back({dst + codes.size(), PackedWeightSource{scales}});
            } else {
                uploads.push_back({dst, layer.expert_store->expert(p, e)});
            }
        }
    }
    if (!uploads.empty()) {
        pool.readonly_cache->upload(uploads, stream, ExpertUploadPhase::Prefill);
    }
    FUSIONRT_CUDA_CHECK(cudaEventRecord(window.ready.get(), stream));
    // Query flushes pending WDDM submissions without waiting for the copy.
    const auto status = cudaEventQuery(window.ready.get());
    if (status == cudaErrorNotReady) (void)cudaGetLastError();
    else FUSIONRT_CUDA_CHECK(status);
}

int CudaSharedExpertPrefill::retained_slots(const CudaMoePool& pool) const {
    return started_ && &pool == donor_ ? donor_cutoff_ : pool.l1_slots;
}

void CudaSharedExpertPrefill::reuse_resident(CudaMoePool& pool, std::span<const int32_t> target,
                                           std::span<uint8_t> keep, cudaStream_t stream) const {
    const int retained = retained_slots(pool);
    const auto slots = static_cast<int>(target.size());
    std::vector<int> source(static_cast<size_t>(slots), -1);
    std::vector<uint8_t> in_use(static_cast<size_t>(slots));
    for (int dst = 0; dst < slots; ++dst) {
        keep[dst] = dst < retained && target[dst] == pool.arena.slot_expert(dst);
        if (keep[dst] || target[dst] < 0) continue;
        const int src = pool.arena.l1_slot(target[dst]);
        if (src < 0 || src >= retained) continue;
        if (in_use[src]) throw std::logic_error("Duplicate expert in MoE restore target");
        source[dst] = src;
        in_use[src] = 1;
    }
    const auto stride = strides(pool);
    const auto resident = banks(pool);
    // Follow chains from destinations whose old bytes are not needed. Cycles
    // stay unresolved and use the immutable host store rather than a bounce buffer.
    for (int slot = 0; slot < slots; ++slot) {
        if (in_use[slot]) continue;
        for (int dst = slot; source[dst] >= 0;) {
            const int src = source[dst];
            for (size_t p = 0; p < stride.size(); ++p) {
                if (!stride[p]) continue;
                auto* base = resident[p]->ptr<uint8_t>();
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(base + static_cast<size_t>(dst) * stride[p],
                    base + static_cast<size_t>(src) * stride[p], stride[p], cudaMemcpyDeviceToDevice, stream));
            }
            keep[dst] = 1;
            source[dst] = -1;
            dst = src;
        }
    }
}

void CudaSharedExpertPrefill::stop_issuer() {
    if (!issuer_.joinable() && !prefetcher_.joinable()) return;
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    cv_.notify_all();
    if (issuer_.joinable()) issuer_.join();
    if (prefetcher_.joinable()) prefetcher_.join();
}

void CudaSharedExpertPrefill::finish() {
    if (drained_) return;
    stop_issuer();
    const auto upload = copy_ ? cudaStreamSynchronize(copy_.get()) : cudaSuccess;
    const auto compute = started_ ? cudaStreamSynchronize(ctx_.stream()) : cudaSuccess;
    drained_ = true;
    if (upload != cudaSuccess || compute != cudaSuccess || failure_) restored_.clear();
    FUSIONRT_CUDA_CHECK(upload);
    FUSIONRT_CUDA_CHECK(compute);
    if (failure_) std::rethrow_exception(failure_);
}

CudaSharedExpertPrefill::~CudaSharedExpertPrefill() {
    if (!drained_) {
        stop_issuer();
        if (copy_) (void)cudaStreamSynchronize(copy_.get());
        if (started_) (void)cudaStreamSynchronize(ctx_.stream());
    }
}

bool CudaExpertPrefillPhase::enter(int tokens, bool enable, std::span<const CudaSparseMoELayer> ordered_layers,
                                  size_t grouped_workspace, bool require_shared, size_t extra_scratch_bytes,
                                  size_t extra_aux_scratch_bytes) {
    if (!enable || pools_.empty()) return false;
    for (const auto& pool : pools_) {
        if (pool->prefill_restore_failed)
            throw std::runtime_error("Could not restore CUDA MoE residency; reload the model");
        if (pool->prefill_active) throw std::logic_error("CUDA MoE pool already has an active prefill");
    }
    const char* profile = std::getenv("FUSIONRT_PREFILL_PROFILE");
    const bool measure = profile && profile[0] == '1';
    const auto start = measure ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    shared_ = CudaSharedExpertPrefill::plan(ctx_, pools_, ordered_layers, grouped_workspace,
                                            extra_scratch_bytes, extra_aux_scratch_bytes);
    if (require_shared && !shared_) return false;
    for (const auto& pool : pools_) {
        ++opened_;  // Setup itself may throw after changing a pool's state.
        pool->begin_prefill(ctx_, tokens, shared_.get());
    }
    if (shared_) shared_->start();
    if (measure) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::cerr << "[PP_GUARD begin M=" << tokens << "] " << ms << "ms\n";
    }
    return shared_ != nullptr;
}

void CudaExpertPrefillPhase::begin_chunk(bool has_next) {
    if (shared_) shared_->begin_chunk(has_next);
    else for (size_t i = 0; i < opened_; ++i) pools_[i]->set_prefill_has_more_chunks(has_next);
}

void CudaExpertPrefillPhase::finish() {
    if (!opened_) return;
    const char* profile = std::getenv("FUSIONRT_PREFILL_PROFILE");
    const bool measure = profile && profile[0] == '1';
    const auto start = measure ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::exception_ptr failure;
    try {
        if (shared_) shared_->finish();
    } catch (...) {
        failure = std::current_exception();
    }
    for (size_t i = 0; i < opened_; ++i) {
        try {
            pools_[i]->end_prefill(ctx_);
        } catch (...) {
            if (!failure) failure = std::current_exception();
        }
    }
    opened_ = 0;
    if (failure) std::rethrow_exception(failure);
    if (measure) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::cerr << "[PP_GUARD end] " << ms << "ms\n";
    }
}

CudaExpertPrefillPhase::~CudaExpertPrefillPhase() {
    try {
        finish();
    } catch (const std::exception& error) {
        std::cerr << "Could not finish CUDA MoE prefill cleanup: " << error.what() << '\n';
    }
}

}  // namespace fusionrt
