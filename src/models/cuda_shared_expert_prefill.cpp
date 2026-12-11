#include "cuda_shared_expert_prefill.h"

#include "cuda_dispatch.h"
#include "cuda_moe_pool.h"
#include "expert_store.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace fusionrt {
namespace {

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
    std::span<const CudaSparseMoELayer> ordered_layers, size_t grouped_workspace) {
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
    if (offset > scratch.capacity() || metadata > scratch.capacity() - offset || metadata >= grouped_workspace) return {};
    const int min_rows = cuda_mmq_prefill_min_rows(ctx);
    for (const auto& layer : ordered_layers) {
        const auto& cfg = layer.cfg;
        if (!cuda_ops::moe_grouped_window_fits(layer.gpu_gate_up_w, layer.gpu_up_w, layer.gpu_down_w,
                min_rows, cfg.hidden_size, cfg.intermediate_size, cfg.top_k, cfg.num_experts,
                {layer.gate_scale.ptr<float>(), layer.up_scale.ptr<float>()}, grouped_workspace - metadata)) return {};
    }
    // A previously queued Decode promotion may have changed the hot tail.
    // Pick window sizes only after its device bytes and slot map agree.
    for (const auto& pool : pools) {
        pool->finish_async_step(ctx, ctx.stream(), true);
        pool->drain_swaps(ctx.stream());
    }
    if (!prefill->choose_donor(pools)) return {};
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

bool CudaSharedExpertPrefill::choose_donor(std::span<const std::shared_ptr<CudaMoePool>> pools) {
    size_t least_bytes = std::numeric_limits<size_t>::max();
    for (const auto& pool : pools) {
        const auto stride = strides(*pool);
        const auto resident = banks(*pool);
        const auto slots = static_cast<size_t>(pool->l1_slots);
        // Borrowing a slot makes its owner cold. Find the smallest tail that
        // still fits two complements even after accounting for its evictions.
        size_t borrow = 0;
        std::array<size_t, 3> need{};
        while (borrow < slots) {
            need = cold_bytes(*pool, borrow);
            size_t next = 0;
            for (size_t p = 0; p < need.size(); ++p) {
                if (!need[p]) continue;
                if (!stride[p] || need[p] > (slots * stride[p]) / windows_.size()) {
                    next = slots;
                    break;
                }
                next = std::max(next, 1 + (windows_.size() * need[p] - 1) / stride[p]);
            }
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
        if (!aligned) continue;
        least_bytes = borrow * pool->slot_weight_bytes();
        donor_ = pool.get();
        donor_cutoff_ = static_cast<int>(slots - borrow);
        plane_bytes_ = need;
    }
    if (!donor_) return false;
    const auto stride = strides(*donor_);
    const auto resident = banks(*donor_);
    for (size_t p = 0; p < plane_bytes_.size(); ++p) {
        if (!plane_bytes_[p]) continue;
        auto* tail = resident[p]->ptr<uint8_t>() + static_cast<size_t>(donor_cutoff_) * stride[p];
        for (size_t i = 0; i < windows_.size(); ++i)
            windows_[i].planes[p] = tail + i * plane_bytes_[p];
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
        entry.host_locations = loc;
        entry.device_locations = device_map;
        device_map += pool.E;
        // Keep the signed address table separate from Decode's slot map.
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(entry.device_locations, loc,
            static_cast<size_t>(pool.E) * sizeof(int32_t), cudaMemcpyHostToDevice, copy_.get()));
    }
    reserved_ = layers_.size();
    issuer_ = std::thread([this] { issue_uploads(); });
    started_ = true;
    std::clog << "MoE readonly prefill: shared double window layers=" << layers_.size()
              << " borrowed_slots=" << donor_->l1_slots - donor_cutoff_
              << " borrowed_bytes=" << static_cast<size_t>(donor_->l1_slots - donor_cutoff_) * donor_->slot_weight_bytes()
              << '\n';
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

int CudaSharedExpertPrefill::prepare(const CudaSparseMoELayer& layer, cudaStream_t stream) {
    current_layer(layer);
    const auto i = consumed_ % windows_.size();
    {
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
    return {entry.device_locations, p[0], p[1], p[2]};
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

void CudaSharedExpertPrefill::issue_uploads() {
    try {
        const CudaDeviceGuard device(ctx_.driver_context());
        size_t prefetched = 0;
        constexpr size_t kMmapLookaheadLayers = 6;
        for (size_t job = 0;; ++job) {
            {
                std::unique_lock lock(mutex_);
                cv_.wait(lock, [this, job] {
                    return stopping_ || (job < reserved_ && job < consumed_ + windows_.size());
                });
                if (stopping_) return;
            }
            const size_t target_prefetch = std::min(layers_.size(), job + kMmapLookaheadLayers);
            while (prefetched < target_prefetch) {
                const auto& entry = layers_[prefetched++];
                if (entry.weights && entry.weights->expert_store && entry.weights->global_pool) {
                    entry.weights->expert_store->prefetch_cold(
                        {entry.host_locations, static_cast<size_t>(entry.weights->global_pool->E)});
                }
            }
            upload_layer(job);
            {
                std::lock_guard lock(mutex_);
                ++submitted_;
            }
            cv_.notify_all();
        }
    } catch (...) {
        {
            std::lock_guard lock(mutex_);
            failure_ = std::current_exception();
        }
        cv_.notify_all();
    }
}

void CudaSharedExpertPrefill::upload_layer(size_t job) {
    const auto& entry = layers_[job % layers_.size()];
    const auto& layer = *entry.weights;
    const auto& pool = *layer.global_pool;
    const auto stride = strides(pool);
    const auto& window = windows_[job % windows_.size()];
    const auto stream = copy_.get();
    if (job >= windows_.size()) FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(stream, window.used.get(), 0));

    std::vector<ExpertUpload> uploads;
    uploads.reserve(static_cast<size_t>(pool.E) * stride.size());
    for (size_t p = 0; p < stride.size(); ++p) {
        if (!stride[p]) continue;
        for (int e = 0; e < pool.E; ++e) {
            const int slot = entry.host_locations[e];
            if (slot >= 0) continue;
            uploads.push_back({window.planes[p] + static_cast<size_t>(~slot) * stride[p],
                               layer.expert_store->expert(p, e)});
        }
    }
    pool.readonly_cache->upload(uploads, stream, ExpertUploadPhase::Prefill);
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
    if (!issuer_.joinable()) return;
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    cv_.notify_all();
    issuer_.join();
}

void CudaSharedExpertPrefill::finish() {
    if (drained_) return;
    stop_issuer();
    const auto upload = copy_ ? cudaStreamSynchronize(copy_.get()) : cudaSuccess;
    const auto compute = started_ ? cudaStreamSynchronize(ctx_.stream()) : cudaSuccess;
    drained_ = true;
    FUSIONRT_CUDA_CHECK(upload);
    FUSIONRT_CUDA_CHECK(compute);
}

CudaSharedExpertPrefill::~CudaSharedExpertPrefill() {
    if (!drained_) {
        stop_issuer();
        if (copy_) (void)cudaStreamSynchronize(copy_.get());
        if (started_) (void)cudaStreamSynchronize(ctx_.stream());
    }
}

bool CudaExpertPrefillPhase::enter(int tokens, bool enable, std::span<const CudaSparseMoELayer> ordered_layers,
                                  size_t grouped_workspace, bool require_shared) {
    if (!enable || pools_.empty()) return false;
    for (const auto& pool : pools_) {
        if (pool->prefill_restore_failed)
            throw std::runtime_error("Could not restore CUDA MoE residency; reload the model");
        if (pool->prefill_active) throw std::logic_error("CUDA MoE pool already has an active prefill");
    }
    const char* profile = std::getenv("FUSIONRT_PREFILL_PROFILE");
    const bool measure = profile && profile[0] == '1';
    const auto start = measure ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    shared_ = CudaSharedExpertPrefill::plan(ctx_, pools_, ordered_layers, grouped_workspace);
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
