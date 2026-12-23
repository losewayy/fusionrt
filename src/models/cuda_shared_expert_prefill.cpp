#include "cuda_shared_expert_prefill.h"
#include "fusionrt/cost_model.h"
#include "fusionrt/transition_profile.h"

#include "../core/moe_window_layout.h"
#include "../core/elastic_working_set.h"
#include "cuda_dispatch.h"
#include "cuda_memory_budget.h"
#include "cuda_moe_prefill.h"
#include "cuda_moe_pool.h"
#include "expert_store.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace fusionrt {
namespace {

std::mutex& sweep_times_mutex() {
    static std::mutex m;
    return m;
}

std::unordered_map<const CudaSharedExpertPrefill*, TransitionProfiler::Clock::time_point>& sweep_start_times() {
    static std::unordered_map<const CudaSharedExpertPrefill*, TransitionProfiler::Clock::time_point> map;
    return map;
}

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
    const auto resident = banks(pool);
    if (!layer.expert_store || layer.borrowed_gate_up_w.data ||
        !resident[0]->data || !resident[2]->data ||
        (layer.cfg.gpu_resident_experts <= 0 && !pool.has_elastic_vmm()) ||
        layer.expert_to_slot.size() != static_cast<size_t>(pool.E)) return false;

    const auto stride = strides(pool);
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

bool layer_uses_mmap_read(const CudaSparseMoELayer* weights, MappedWeightLayout streamed_layout,
                          size_t layer_index, size_t window_bytes) {
    if (!weights || !weights->expert_store || !weights->global_pool) return false;
    const auto& pool = *weights->global_pool;
    if (!pool.readonly_cache) return false;
    // Matches upload_layer(): when Direct I/O is disabled, prefill reads via mmap.
    if (!pool.readonly_cache->direct_io_overflow()) return true;
    // ModelOptNvfp4 streams raw mapped codes+scales without src.encode, so
    // DirectMappedReader checks OS working-set residency (reuse_resident=true).
    if (streamed_layout == MappedWeightLayout::ModelOptNvfp4) return true;
    // When Direct I/O is active for BlockNvfp4, only non-zero raw-plane layers
    // staged into pinned L2 windows call upload_prefetched() (mmap read).
    return layer_index != 0 && !weights->expert_store->has_encoded_planes() &&
           pool.pinned_l2.can_stage_prefetched_window(window_bytes);
}

}  // namespace

std::unique_ptr<CudaSharedExpertPrefill> CudaSharedExpertPrefill::plan(
    CudaContext& ctx, std::span<const std::shared_ptr<CudaMoePool>> pools,
    std::span<const CudaSparseMoELayer> ordered_layers, size_t grouped_workspace,
    size_t extra_scratch_bytes, size_t extra_aux_scratch_bytes, std::optional<size_t> compact_pending) {
    if (pools.empty() || ordered_layers.empty()) return {};
    auto prefill = std::unique_ptr<CudaSharedExpertPrefill>(new CudaSharedExpertPrefill(ctx));
    size_t covered = 0;
    size_t histogram_bytes = 0;
    for (const auto& pool : pools) {
        // If this pool cannot stand alone with a single window, there is no
        // matching per-pool warm target to preserve. Do not borrow from it.
        if (!pool->readonly_cache || pool->readonly_cache != pools.front()->readonly_cache ||
            pool->disjoint_l2 || pool->prefill_active || pool->prefill_restore_failed ||
            pool->effective_l1_slots() <= pool->E || !pool->arena.initialized() ||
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
        if (moe_expert_options(layer).active()) return {};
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
    if (compact_pending) {
        // A single upload window can leave room for a much larger row tile.
        // Try it only after every double-buffered in-pool layout has failed.
        prefill->windows_.resize(1);
        if (prefill->choose_donor(pools, extra_scratch_bytes, extra_aux_scratch_bytes)) return prefill;
        // A fragmented expert bank may still fit the windows and residuals.
        // Use live free memory only until this phase drains, before KV grows.
        // Draft observation may use a separate allocation on the final tile.
        const auto room = sample_cuda_memory(ctx).expert_room(ctx.device_profile().elastic_vram, false, *compact_pending);
        if (!extra_scratch_bytes || extra_scratch_bytes > room.grow_bytes) return {};
        prefill->windows_.resize(2);
        if (!prefill->choose_donor(pools, 0, extra_aux_scratch_bytes)) {
            prefill->windows_.resize(1);
            if (!prefill->choose_donor(pools, 0, extra_aux_scratch_bytes)) return {};
        }
        void* storage = nullptr;
        const auto status = cudaMalloc(&storage, extra_scratch_bytes);
        if (status == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            return {};
        }
        FUSIONRT_CUDA_CHECK(status);
        prefill->temporary_.reset(storage);
        prefill->scratch_base_ = storage;
        prefill->scratch_bytes_ = extra_scratch_bytes;
    } else if (!prefill->choose_donor(pools, extra_scratch_bytes, extra_aux_scratch_bytes)) return {};
    return prefill;
}

CudaSharedExpertPrefill::DonorPool* CudaSharedExpertPrefill::find_donor(const CudaMoePool& pool) {
    for (auto& d : donors_) {
        if (d.pool == &pool) return &d;
    }
    return nullptr;
}

const CudaSharedExpertPrefill::DonorPool* CudaSharedExpertPrefill::find_donor(const CudaMoePool& pool) const {
    for (const auto& d : donors_) {
        if (d.pool == &pool) return &d;
    }
    return nullptr;
}

void CudaSharedExpertPrefill::clear_restored() {
    for (auto& d : donors_) d.restored.clear();
}

std::array<size_t, 3> CudaSharedExpertPrefill::cold_bytes(
    std::span<const CudaMoePool* const> candidate_pools,
    std::span<const size_t> candidate_retained) const {
    std::array<size_t, 3> bytes{};
    for (const auto& entry : layers_) {
        const auto& layer = *entry.weights;
        const auto& pool = *layer.global_pool;
        int cutoff = pool.effective_l1_slots();
        for (size_t i = 0; i < candidate_pools.size(); ++i) {
            if (candidate_pools[i] == &pool) {
                cutoff = static_cast<int>(candidate_retained[i]);
                break;
            }
        }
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
    auto try_candidates = [&](std::span<CudaMoePool* const> cand) -> std::optional<detail::MoeBorrowLayout> {
        std::vector<detail::MoeBorrowPool> desc;
        desc.reserve(cand.size());
        for (auto* pool : cand) {
            const auto stride = strides(*pool);
            const auto resident = banks(*pool);
            for (size_t b = 0; b < stride.size(); ++b) {
                if (!stride[b]) continue;
                if (!resident[b] || !resident[b]->data ||
                    reinterpret_cast<uintptr_t>(resident[b]->ptr<uint8_t>()) % kWindowAlignment != 0)
                    return std::nullopt;
            }
            desc.push_back({static_cast<size_t>(pool->effective_l1_slots()), pool->slot_weight_bytes(), stride});
        }
        return detail::plan_moe_borrow_layout(
            desc, extra_scratch_bytes, extra_aux_scratch_bytes, kWindowAlignment,
            [&](std::span<const size_t> ret) { return cold_bytes(cand, ret); }, windows_.size());
    };

    std::vector<CudaMoePool*> best_cand;
    std::optional<detail::MoeBorrowLayout> best_plan;

    for (const auto& pool : pools) {
        std::array<CudaMoePool*, 1> single{pool.get()};
        auto plan = try_candidates(single);
        if (plan && (!best_plan || plan->total_borrowed_bytes < best_plan->total_borrowed_bytes)) {
            best_plan = std::move(plan);
            best_cand.assign(single.begin(), single.end());
        }
    }
    if (pools.size() > 1) {
        std::vector<CudaMoePool*> all;
        all.reserve(pools.size());
        for (const auto& pool : pools) all.push_back(pool.get());
        auto plan = try_candidates(all);
        if (plan && (!best_plan || plan->total_borrowed_bytes < best_plan->total_borrowed_bytes)) {
            best_plan = std::move(plan);
            best_cand = std::move(all);
        }
    }
    if (!best_plan) return false;

    donors_.clear();
    for (size_t i = 0; i < best_cand.size(); ++i) {
        const int ret = static_cast<int>(best_plan->retained[i]);
        if (ret < best_cand[i]->effective_l1_slots()) {
            donors_.push_back({best_cand[i], ret, {}});
        }
    }
    if (donors_.empty()) return false;

    auto resolve_ptr = [&](const detail::MoeBorrowSlice& slice) -> uint8_t* {
        if (!slice.valid()) return nullptr;
        const auto resident = banks(*best_cand.at(slice.pool));
        return resident.at(slice.bank)->ptr<uint8_t>() + slice.offset;
    };

    plane_bytes_ = best_plan->plane_bytes;
    for (size_t w = 0; w < windows_.size(); ++w) {
        for (size_t p = 0; p < plane_bytes_.size(); ++p) {
            windows_[w].planes[p] = resolve_ptr(best_plan->windows[w][p]);
        }
    }
    scratch_base_ = resolve_ptr(best_plan->scratch);
    scratch_bytes_ = best_plan->scratch.bytes;
    aux_scratch_base_ = resolve_ptr(best_plan->aux);
    aux_scratch_bytes_ = best_plan->aux.bytes;
    aux_pool_ = best_plan->aux.valid() ? best_cand.at(best_plan->aux.pool) : nullptr;
    aux_bank_ = best_plan->aux.valid() ? best_plan->aux.bank : 0;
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

void CudaSharedExpertPrefill::start(int tokens, bool allow_hybrid_share, int expected_sweeps) {
    {
        std::lock_guard lock(sweep_times_mutex());
        sweep_start_times()[this] = TransitionProfiler::Clock::now();
    }
    open_stream();
    size_t entries = 0;
    for (const auto& entry : layers_) entries += entry.weights->expert_to_slot.size();
    auto* device_map = static_cast<int32_t*>(ctx_.scratch_arena().alloc(entries * sizeof(int32_t)));
    for (auto& entry : layers_) {
        const auto& layer = *entry.weights;
        const auto& pool = *layer.global_pool;
        if (!pool.prefill_active) throw std::logic_error("Shared MoE pool did not enter prefill");
        const auto* donor = find_donor(pool);
        const int cutoff = donor ? donor->cutoff : pool.effective_l1_slots();
        const auto stride = strides(pool);
        auto* loc = pool.prefill_pinned_maps[0].get() + static_cast<size_t>(layer.pool_layer_index) * pool.E;
        int cold = 0;
        int l2_cold = 0;
        const int pl = layer.pool_layer_index;
        for (int e = 0; e < pool.E; ++e) {
            const int slot = layer.expert_to_slot[static_cast<size_t>(e)];
            if (slot >= 0 && slot < cutoff) {
                loc[e] = slot;
            } else {
                loc[e] = ~cold++;
                if (pl >= 0 && pool.pinned_l2.has(pl, e)) ++l2_cold;
            }
        }
        for (size_t p = 0; p < stride.size(); ++p) {
            if (static_cast<size_t>(cold) * stride[p] > plane_bytes_[p])
                throw std::logic_error("Expert residency changed after sizing shared windows");
        }
        // Keep BlockNvfp4 + L2 whenever L2 covers cold experts or deferred D2D
        // capture is active. Switching multi-sweep 1M prefill to ModelOptNvfp4
        // mmap discards ~5,800 L2 slots and turns a ~4-5 GB miss working set
        // into a ~15-17 GB mmap loop that thrashes OS page cache and evicts
        // ~1,900 L2 slots (measured in Full1M_r317_v4: 550s, -1,944 L2 slots).
        (void)expected_sweeps;
        const int deferred_gain = pool.has_deferred_regrow()
            ? std::max(0, (pool.deferred_l1_slots - pool.l1_slots) / std::max<int>(1, static_cast<int>(pool.layers.size())))
            : 0;
        const bool prefer_pinned_l2 = cold > 0 && (l2_cold > 0 || deferred_gain > 0);
        if (!prefer_pinned_l2 &&
            layer.expert_store->mapped_layout() == MappedWeightLayout::ModelOptNvfp4 &&
            layer.gpu_gate_up_w.dtype == DType::NVFP4 && layer.gpu_up_w.data &&
            layer.gpu_up_w.dtype == DType::NVFP4 && layer.gpu_down_w.dtype == DType::NVFP4 &&
            layer.gate_scale.data && layer.up_scale.data && cuda_ops::native_fp4_moe(DType::NVFP4) &&
            std::all_of(stride.begin(), stride.end(), [](size_t bytes) { return bytes && bytes % 16 == 0; })) {
            entry.streamed_layout = MappedWeightLayout::ModelOptNvfp4;
        } else if (layer.expert_store->mapped_layout() == MappedWeightLayout::ChannelFp8 &&
                   layer.gpu_gate_up_w.dtype == DType::F8_E4M3_SCALED &&
                   (!layer.gpu_up_w.data || layer.gpu_up_w.dtype == DType::F8_E4M3_SCALED) &&
                   layer.gpu_down_w.dtype == DType::F8_E4M3_SCALED &&
                   std::all_of(stride.begin(), stride.end(), [](size_t bytes) { return !bytes || bytes % 128 == 0; })) {
            // Both resident L1 slots, pinned L2, and streamed window slots share
            // the planar ChannelFp8 layout regardless of prefer_pinned_l2.
            entry.streamed_layout = MappedWeightLayout::ChannelFp8;
        }
        entry.host_locations = loc;
        entry.device_locations = device_map;
        device_map += pool.E;
        // Keep the signed address table separate from Decode's slot map.
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(entry.device_locations, loc,
            static_cast<size_t>(pool.E) * sizeof(int32_t), cudaMemcpyHostToDevice, copy_.get()));
    }
    pool_hybrid_.clear();
    const char* share_env = std::getenv("FUSIONRT_PREFILL_CPU_SHARE");
    const bool share_disabled = share_env && share_env[0] == '0';
    // Enable hybrid CPU/GPU split only on multi-layer pools over small/medium
    // prefill windows (<= 2048 tokens) where host compute can overlap GPU DMA.
    if (allow_hybrid_share && !share_disabled && tokens > 0 && tokens <= 2048 && layers_.size() >= 6) {
        const auto& hw = ctx_.cost_hardware();
        for (const auto& entry : layers_) {
            const auto* w = entry.weights;
            if (!w || !w->global_pool) continue;
            const auto* pool = w->global_pool.get();
            if (find_pool_hybrid(pool)) continue;

            bool pool_cpu_ready = true;
            size_t pool_layers = 0;
            for (const auto& le : layers_) {
                if (!le.weights || le.weights->global_pool.get() != pool) continue;
                ++pool_layers;
                const auto& lw = *le.weights;
                if (lw.cpu_down_w.bytes().empty() &&
                    !(lw.expert_store && lw.expert_store->has_encoded_planes())) {
                    pool_cpu_ready = false;
                    break;
                }
            }
            if (!pool_cpu_ready || pool_layers == 0) continue;

            double total_bytes = 0.0;
            double total_elems = 0.0;
            auto add_plane = [&](const Tensor& t) {
                if (!t.data || t.ndim < 1) return;
                const double elems = static_cast<double>(t.numel());
                if (elems <= 0.0) return;
                total_elems += elems;
                total_bytes += static_cast<double>(t.nbytes());
            };
            add_plane(w->gpu_gate_up_w);
            add_plane(w->gpu_up_w);
            add_plane(w->gpu_down_w);
            const DType dt = w->gpu_gate_up_w.dtype;
            const double bytes_per_weight = total_elems > 0.0
                ? total_bytes / total_elems
                : (static_cast<double>(dtype_type_size(dt)) /
                   std::max<size_t>(1, dtype_block_size(dt)));
            const double gpu_tc_tflops = dtype_is_fp8(dt)
                ? hw.fp16_tc_tflops
                : (hw.int8_tc_tflops > 0.0 ? hw.int8_tc_tflops : hw.fp16_tc_tflops);
            const int avg_rows = std::max(1, (tokens * w->cfg.top_k + w->cfg.num_experts - 1) /
                                             std::max(1, w->cfg.num_experts));
            const double init_share = select_moe_prefill_cpu_share(hw, bytes_per_weight, gpu_tc_tflops, avg_rows);
            // Require >= 20% analytical CPU share so split/sync overhead pays off,
            // and clamp the initial share into [0.15, 0.70] before EMA feedback settles.
            if (init_share >= 0.20) {
                PoolHybridState state;
                state.pool = pool;
                state.enabled = true;
                // A/B exploration pairs pool layers (0,2) GPU-only vs (1,3) hybrid.
                // Pools with fewer than 4 layers cannot complete the pair test, so skip
                // exploration and trust the analytical init_share directly.
                state.ab_decided = (pool_layers < 4);
                state.share = std::clamp(init_share, 0.15, 0.70);
                pool_hybrid_.push_back(state);
            }
        }
    }
    for (const auto& d : donors_) {
        if (d.pool->has_deferred_regrow() && d.cutoff > d.pool->l1_slots) {
            d.pool->prepare_deferred_capture(d.cutoff);
        }
    }
    upload_job_.store(0, std::memory_order_release);
    multi_chunk_.store(false, std::memory_order_release);
    const size_t window_bytes = plane_bytes_[0] + plane_bytes_[1] + plane_bytes_[2];
    bool need_prefetch = false;
    for (size_t i = 1; i < layers_.size(); ++i) {
        if (layer_uses_mmap_read(layers_[i].weights, layers_[i].streamed_layout, i, window_bytes)) {
            need_prefetch = true;
            break;
        }
    }
    if (hybrid_cpu_share()) {
        reserved_ = 0;
    } else {
        reserved_ = layers_.size();
        issuer_ = std::thread([this] { issue_uploads(); });
    }
    if (need_prefetch) {
        prefetcher_ = std::thread([this] { prefetch_mmap_loop(); });
    }
    started_ = true;
    size_t borrowed_slots = 0;
    size_t borrowed_bytes = 0;
    for (const auto& d : donors_) {
        const int live_borrowed = std::max(0, d.pool->l1_slots - d.cutoff);
        const size_t n = static_cast<size_t>(live_borrowed);
        borrowed_slots += n;
        borrowed_bytes += n * d.pool->slot_weight_bytes();
    }
    std::clog << "MoE readonly prefill: shared " << (windows_.size() == 2 ? "double" : "single")
              << " window layers=" << layers_.size()
              << " borrowed_slots=" << borrowed_slots
              << " borrowed_bytes=" << borrowed_bytes;
    for (const auto& s : pool_hybrid_) {
        if (s.enabled) std::clog << " hybrid_cpu_share=" << s.share;
    }
    if (temporary_) std::clog << " temporary_bytes=" << scratch_bytes_;
    if (donors_.size() > 1) std::clog << " donor_pools=" << donors_.size();
    std::clog << '\n';
}

// Only the bound checkpoint suffix guarantees a single sweep with no
// unreserved continuation. Decide before any window has been consumed.
void CudaSharedExpertPrefill::mark_state_only_tail(const CudaSparseMoELayer& layer) {
    std::lock_guard lock(mutex_);
    const bool fprof_ready = !donors_.empty() && std::ranges::all_of(donors_, [](const DonorPool& d) {
        return d.pool->fprof_seeded;
    });
    if (windows_.size() > 1 && started_ && !stopping_ && !failure_ && !drained_ && fprof_ready &&
        scratch_base_ && aux_scratch_base_ &&
        consumed_ == 0 && reserved_ == layers_.size() && layers_.size() > windows_.size() &&
        layers_.back().weights == &layer)
        state_only_tail_.store(true, std::memory_order_release);
}

void CudaSharedExpertPrefill::begin_chunk(bool has_next) {
    // Upload ownership is fixed at start(). The hybrid trial can disable
    // every CPU share mid-chunk without starting a background issuer.
    if (has_next) multi_chunk_.store(true, std::memory_order_release);
    if (!issuer_.joinable()) return;
    {
        std::lock_guard lock(mutex_);
        reserved_ = consumed_ + layers_.size() * (has_next ? 2 : 1);
    }
    cv_.notify_all();
}

std::span<const int32_t> CudaSharedExpertPrefill::host_locations(const CudaSparseMoELayer& layer) const {
    const auto& entry = current_layer(layer);
    return {entry.host_locations, static_cast<size_t>(layer.global_pool->E)};
}

CudaSharedExpertPrefill::PoolHybridState* CudaSharedExpertPrefill::find_pool_hybrid(
    const CudaMoePool* pool) noexcept {
    if (!pool) return nullptr;
    for (auto& s : pool_hybrid_) {
        if (s.pool == pool) return &s;
    }
    return nullptr;
}

const CudaSharedExpertPrefill::PoolHybridState* CudaSharedExpertPrefill::find_pool_hybrid(
    const CudaMoePool* pool) const noexcept {
    if (!pool) return nullptr;
    for (const auto& s : pool_hybrid_) {
        if (s.pool == pool) return &s;
    }
    return nullptr;
}

bool CudaSharedExpertPrefill::hybrid_cpu_share() const noexcept {
    return std::ranges::any_of(pool_hybrid_, [](const PoolHybridState& s) { return s.enabled; });
}

bool CudaSharedExpertPrefill::hybrid_cpu_share(const CudaMoePool* pool) const noexcept {
    const auto* state = find_pool_hybrid(pool);
    return state && state->enabled;
}

double CudaSharedExpertPrefill::next_hybrid_share(const CudaMoePool* pool,
                                                  size_t pool_layer_index) const noexcept {
    const auto* state = find_pool_hybrid(pool);
    if (!state || !state->enabled || state->share <= 0.0) return 0.0;
    // Self-verifying A/B gate on the first two layer pairs within this pool:
    // pool layers 0 and 2 run GPU-only (still skipping unrouted experts),
    // pool layers 1 and 3 run hybrid.
    if (!state->ab_decided && (pool_layer_index == 0 || pool_layer_index == 2)) return 0.0;
    return state->share;
}

void CudaSharedExpertPrefill::observe_hybrid_layer(const CudaMoePool* pool,
                                                   size_t pool_layer_index,
                                                   int cpu_experts, int gpu_experts,
                                                   double cpu_ms, double total_ms) noexcept {
    auto* state = find_pool_hybrid(pool);
    if (!state || !state->enabled || !(total_ms > 0.0) || !std::isfinite(total_ms)) return;
    if (!state->ab_decided) {
        if (pool_layer_index == 0 || pool_layer_index == 2) {
            state->ab_gpu_ms += total_ms;
            ++state->ab_gpu_count;
        } else if (pool_layer_index == 1 || pool_layer_index == 3) {
            state->ab_hyb_ms += total_ms;
            ++state->ab_hyb_count;
            if (pool_layer_index == 3) {
                // Require hybrid mode to beat GPU-only by at least 2% on average
                // across the A/B pair before keeping it enabled.
                if (state->ab_gpu_count > 0 && state->ab_hyb_count > 0 &&
                    state->ab_gpu_ms > 0.0 &&
                    (state->ab_hyb_ms / state->ab_hyb_count) >=
                        (state->ab_gpu_ms / state->ab_gpu_count) * 0.98) {
                    state->share = 0.0;
                    state->ab_decided = true;
                    state->enabled = false;
                    return;
                }
                state->ab_decided = true;
            }
        }
    }
    if (cpu_experts > 0 && gpu_experts > 0 && cpu_ms > 0.0 && std::isfinite(cpu_ms)) {
        const double c = cpu_ms / static_cast<double>(cpu_experts);
        const double g = total_ms / static_cast<double>(gpu_experts);
        // EMA smoothing balances adaptation to routing skew against per-layer jitter;
        // clamp runtime share to [0.10, 0.75] so neither side is starved.
        constexpr double kAlpha = 0.25;
        state->ema_cpu_ms_per_exp = state->ema_cpu_ms_per_exp > 0.0
            ? std::lerp(state->ema_cpu_ms_per_exp, c, kAlpha) : c;
        state->ema_gpu_ms_per_exp = state->ema_gpu_ms_per_exp > 0.0
            ? std::lerp(state->ema_gpu_ms_per_exp, g, kAlpha) : g;
        if (state->ema_cpu_ms_per_exp + state->ema_gpu_ms_per_exp > 0.0) {
            state->share = std::clamp(
                state->ema_gpu_ms_per_exp / (state->ema_cpu_ms_per_exp + state->ema_gpu_ms_per_exp),
                0.10, 0.75);
        }
    }
}

int CudaSharedExpertPrefill::prepare_selected(const CudaSparseMoELayer& layer, cudaStream_t stream,
                                              std::span<const uint8_t> selected) {
    current_layer(layer);
    const auto i = consumed_ % windows_.size();
    upload_job_.store(consumed_, std::memory_order_release);
    cv_.notify_all();
    upload_layer(consumed_, selected);
    FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(stream, windows_[i].ready.get(), 0));
    return static_cast<int>(i);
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
            const auto t_wait = TransitionProfiler::Clock::now();
            cv_.wait(lock, [this] { return !restoring_ || failure_; });
            TransitionProfiler::instance().issuer_wait_ns.fetch_add(
                TransitionProfiler::elapsed_ns(t_wait), std::memory_order_relaxed);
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
        return prepare_selected(layer, stream, selected);
    } else {
        std::unique_lock lock(mutex_);
        const auto t_wait = TransitionProfiler::Clock::now();
        cv_.wait(lock, [this] { return failure_ || submitted_ > consumed_; });
        TransitionProfiler::instance().issuer_wait_ns.fetch_add(
            TransitionProfiler::elapsed_ns(t_wait), std::memory_order_relaxed);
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
    auto& resident = *donors_.front().pool;
    const int stop = (donors_.size() == 1 && resident.has_elastic_vmm())
        ? std::min({donors_.front().cutoff, resident.min_l1_slots, resident.vmm_gate->config().fixed_cells}) : 0;
    SYSTEM_INFO info{};
    if (resident.host_copy_begin >= 0 && resident.host_copy_begin < stop &&
        !resident.prefetch && !resident.disjoint_l2 && resident.E > 0 &&
        resident.layers.size() == layers_.size()) GetSystemInfo(&info);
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
    const size_t window = plane_bytes_[0] + plane_bytes_[1] + plane_bytes_[2];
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
        const size_t layer_idx = prefetched++;
        const auto& entry = layers_[layer_idx];
        if (!layer_uses_mmap_read(entry.weights, entry.streamed_layout, layer_idx, window)) continue;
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
        if (entry.weights && entry.weights->expert_store && entry.weights->global_pool) {
            const auto& pool = *entry.weights->global_pool;
            const int pl = entry.weights->pool_layer_index;
            if (entry.streamed_layout == MappedWeightLayout::ModelOptNvfp4 || !pool.pin_l2_active() || pl < 0) {
                entry.weights->expert_store->prefetch_cold(
                    {entry.host_locations, static_cast<size_t>(pool.E)});
            } else {
                // Only prefetch cold experts missing from host L2 (pinned or
                // anonymous CPU-L2 RAM); never fault cached experts back into
                // the OS page cache.
                std::vector<int32_t> unpinned_locs(static_cast<size_t>(pool.E), 0);
                bool any_unpinned = false;
                for (int e = 0; e < pool.E; ++e) {
                    if (entry.host_locations[e] < 0 && !pool.pinned_l2.has(pl, e)) {
                        unpinned_locs[static_cast<size_t>(e)] = entry.host_locations[e];
                        any_unpinned = true;
                    }
                }
                if (any_unpinned) {
                    entry.weights->expert_store->prefetch_cold(unpinned_locs);
                }
            }
        }
    }
}

std::array<bool, 3> CudaSharedExpertPrefill::restored_planes(
    const CudaMoePool& pool, int slot, int32_t gid) const {
    const auto* donor = find_donor(pool);
    if (!drained_ || !donor || slot < donor->cutoff) return {};
    const auto index = static_cast<size_t>(slot - donor->cutoff);
    if (index >= donor->restored.size() || donor->restored[index].gid != gid) return {};
    return donor->restored[index].ready;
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

    // Logical windows may occupy different physical banks or pools. Keep clean
    // planes in place. A straddling plane always waits for the later reader.
    struct DirectL2Copy {
        void* dst;
        const uint8_t* src;
        size_t bytes;
    };
    std::vector<DirectL2Copy> early_l2, copies_l2;
    std::vector<ExpertUpload> early, copies;
    std::vector<std::vector<RestoredSlot>> per_donor(donors_.size());
    for (size_t di = 0; di < donors_.size(); ++di) {
        auto& pool = *donors_[di].pool;
        const int cutoff = donors_[di].cutoff;
        if (pool.l1_slots <= cutoff) continue;
        const auto resident = banks(pool);
        const auto stride = strides(pool);
        auto& slots = per_donor[di];
        slots.resize(static_cast<size_t>(pool.l1_slots - cutoff));
        for (size_t i = 0; i < slots.size(); ++i)
            slots[i].gid = pool.arena.slot_expert(cutoff + static_cast<int>(i));

        for (size_t p = 0; p < stride.size(); ++p) {
            if (!stride[p]) continue;
            auto* base = resident[p]->ptr<uint8_t>() + static_cast<size_t>(cutoff) * stride[p];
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
                    const int32_t l2_slot = pool.pinned_l2.slot_of(l, e);
                    if (l2_slot >= 0 && pool.pinned_l2.is_slot_pinned(l2_slot)) {
                        if (const uint8_t* src = pool.pin_l2_ptr(l, e, p, /*require_pinned=*/true)) {
                            (in_retired ? copies_l2 : early_l2).push_back({dst, src, stride[p]});
                        } else {
                            const auto& layer = *pool.layers.at(static_cast<size_t>(l)).layer;
                            (in_retired ? copies : early).push_back({dst, layer.expert_store->expert(p, e)});
                        }
                    } else if (l2_slot >= 0) {
                        if (const uint8_t* src = pool.pin_l2_ptr(l, e, p, /*require_pinned=*/false)) {
                            (in_retired ? copies : early).push_back({
                                dst, PackedWeightSource{std::span<const uint8_t>{src, stride[p]},
                                                        /*file_backed=*/false}});
                        } else {
                            const auto& layer = *pool.layers.at(static_cast<size_t>(l)).layer;
                            (in_retired ? copies : early).push_back({dst, layer.expert_store->expert(p, e)});
                        }
                    } else {
                        const auto& layer = *pool.layers.at(static_cast<size_t>(l)).layer;
                        (in_retired ? copies : early).push_back({dst, layer.expert_store->expert(p, e)});
                    }
                }
                slot.ready[p] = true;
            }
        }
    }
    auto* cache = donors_.front().pool->readonly_cache.get();
    if (idle) {
        // The previous use of the idle window was fenced before publishing
        // its ready event. Reuse those bytes during the penultimate FFN.
        for (const auto& c : early_l2) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(c.dst, c.src, c.bytes, cudaMemcpyHostToDevice, copy_.get()));
        }
        if (!early_l2.empty() && !early.empty()) {
            // Flush WDDM user-mode queue so pinned-L2 H2D overlaps host staging.
            const auto q_status = cudaStreamQuery(copy_.get());
            if (q_status == cudaErrorNotReady) (void)cudaGetLastError();
            else FUSIONRT_CUDA_CHECK(q_status);
        }
        if (!early.empty()) cache->upload(early, copy_.get(), ExpertUploadPhase::Restore);
        if (!wait_previous()) return;
    }
    FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(copy_.get(), retired.used.get(), 0));
    for (const auto& c : copies_l2) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(c.dst, c.src, c.bytes, cudaMemcpyHostToDevice, copy_.get()));
    }
    if (!copies_l2.empty() && !copies.empty()) {
        // Flush WDDM user-mode queue so pinned-L2 H2D overlaps host staging.
        const auto q_status = cudaStreamQuery(copy_.get());
        if (q_status == cudaErrorNotReady) (void)cudaGetLastError();
        else FUSIONRT_CUDA_CHECK(q_status);
    }
    if (!copies.empty()) cache->upload(copies, copy_.get(), ExpertUploadPhase::Restore);
    for (size_t di = 0; di < donors_.size(); ++di) {
        donors_[di].restored = std::move(per_donor[di]);
    }
}

void CudaSharedExpertPrefill::restore_aux_prefix(const CudaSparseMoELayer& layer, const void* residual,
                                                 size_t bytes, cudaStream_t stream, bool final_release) {
    if (!aux_scratch_base_ || residual != aux_scratch_base_ || bytes > aux_scratch_bytes_ ||
        !started_ || drained_ || !aux_pool_ || !aux_pool_->fprof_seeded ||
        !aux_pool_->readonly_cache || layers_.empty() || layers_.back().weights != &layer ||
        stream != ctx_.stream()) return;
    auto* donor = find_donor(*aux_pool_);
    if (!donor) return;
    auto& pool = *aux_pool_;
    const size_t p = aux_bank_;
    const auto resident = banks(pool);
    const auto step = strides(pool).at(p);
    if (!step || !resident.at(p) || aux_scratch_bytes_ % step || bytes < step) return;
    const auto count = aux_scratch_bytes_ / step;
    if (pool.l1_slots <= donor->cutoff) return;
    const auto tail = static_cast<size_t>(pool.l1_slots - donor->cutoff);
    if (count > tail) return;
    auto* base = resident[p]->ptr<uint8_t>() + (static_cast<size_t>(pool.l1_slots) - count) * step;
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
    // by this thread. Hand off copy_ and restored before using either.
    {
        std::unique_lock lock(mutex_);
        if (consumed_ + 1 != reserved_ || consumed_ % layers_.size() != layers_.size() - 1) return;
        // Releases are cumulative. When the copy stream is still busy
        // rebuilding the windows, defer the handoff until a later tile.
        if (!final_release && state_only_tail_.load(std::memory_order_relaxed) &&
            !failure_ && (submitted_ != reserved_ || restoring_)) return;
        const auto t_wait = TransitionProfiler::Clock::now();
        cv_.wait(lock, [&] { return stopping_ || failure_ || (submitted_ == reserved_ && !restoring_); });
        TransitionProfiler::instance().issuer_wait_ns.fetch_add(
            TransitionProfiler::elapsed_ns(t_wait), std::memory_order_relaxed);
        if (failure_) std::rethrow_exception(failure_);
        if (stopping_ || donor->restored.size() != tail) return;
    }
    const size_t complete = bytes / step;
    struct DirectL2Aux {
        void* dst;
        const uint8_t* src;
    };
    std::vector<DirectL2Aux> direct_l2;
    std::vector<ExpertUpload> batch;
    for (size_t i = 0; i < complete; ++i) {
        const auto& slot = donor->restored[tail - count + i];
        if (slot.gid < 0 || slot.ready[p]) continue;
        int l = -1, e = -1;
        GlobalExpertArena::split_id(slot.gid, pool.E, &l, &e);
        const int32_t l2_slot = pool.pinned_l2.slot_of(l, e);
        if (l2_slot >= 0 && pool.pinned_l2.is_slot_pinned(l2_slot)) {
            if (const uint8_t* src = pool.pin_l2_ptr(l, e, p, /*require_pinned=*/true)) {
                direct_l2.push_back({base + i * step, src});
            } else {
                const auto& weights = *pool.layers.at(static_cast<size_t>(l)).layer;
                batch.push_back({base + i * step, weights.expert_store->expert(p, e)});
            }
        } else if (l2_slot >= 0) {
            if (const uint8_t* src = pool.pin_l2_ptr(l, e, p, /*require_pinned=*/false)) {
                batch.push_back({base + i * step,
                                 PackedWeightSource{std::span<const uint8_t>{src, step}, /*file_backed=*/false}});
            } else {
                const auto& weights = *pool.layers.at(static_cast<size_t>(l)).layer;
                batch.push_back({base + i * step, weights.expert_store->expert(p, e)});
            }
        } else {
            const auto& weights = *pool.layers.at(static_cast<size_t>(l)).layer;
            batch.push_back({base + i * step, weights.expert_store->expert(p, e)});
        }
    }
    if (direct_l2.empty() && batch.empty()) return;
    cudaEvent_t raw{};
    FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&raw, cudaEventDisableTiming));
    decltype(windows_[0].used) done(raw, cudaEventDestroy);
    FUSIONRT_CUDA_CHECK(cudaEventRecord(done.get(), stream));
    FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(copy_.get(), done.get(), 0));
    for (const auto& c : direct_l2) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(c.dst, c.src, step, cudaMemcpyHostToDevice, copy_.get()));
    }
    if (!direct_l2.empty() && !batch.empty()) {
        // Flush WDDM user-mode queue so pinned-L2 H2D overlaps host staging.
        const auto q_status = cudaStreamQuery(copy_.get());
        if (q_status == cudaErrorNotReady) (void)cudaGetLastError();
        else FUSIONRT_CUDA_CHECK(q_status);
    }
    if (!batch.empty()) pool.readonly_cache->upload(batch, copy_.get(), ExpertUploadPhase::Restore);
    // end_prefill still checks the original owner and a clean stream drain.
    for (size_t i = 0; i < complete; ++i)
        donor->restored[tail - count + i].ready[p] = true;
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
                clear_restored();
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
                const bool fprof_ready = !donors_.empty() && std::ranges::all_of(donors_, [](const DonorPool& d) {
                    return d.pool->fprof_seeded;
                });
                restore = windows_.size() > 1 && job > 0 && submitted_ == reserved_ && scratch_base_ && fprof_ready;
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
    clear_restored();
    const auto& entry = layers_[job % layers_.size()];
    const auto& layer = *entry.weights;
    const auto& pool = *layer.global_pool;
    const auto stride = strides(pool);
    const auto& window = windows_[job % windows_.size()];
    const auto stream = copy_.get();
    if (job >= windows_.size()) FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(stream, window.used.get(), 0));

    const int pl = layer.pool_layer_index;
    static const bool pprof = []() {
        const char* e = std::getenv("FUSIONRT_PREFILL_PROFILE");
        return e && e[0] == '1';
    }();
    const auto t_up0 = pprof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    size_t l2_experts = 0;
    size_t l2_ram_experts = 0;
    size_t l2_calls = 0;
    size_t l2_bytes = 0;
    uint64_t l2_pageable_bytes = 0;
    uint64_t nvme_bytes = 0;
    // Per-expert tier bitmask: 0x1 = pinned L2, 0x2 = pageable L2, 0x4 = NVMe/store.
    std::vector<uint8_t> expert_tier(static_cast<size_t>(pool.E), 0);
    bool hit_nvme_store = false;
    std::vector<ExpertUpload> uploads;
    const bool native = entry.streamed_layout == MappedWeightLayout::ModelOptNvfp4;
    uploads.reserve(static_cast<size_t>(pool.E) * stride.size() * (native ? 2 : 1));
    for (size_t p = 0; p < stride.size(); ++p) {
        if (!stride[p]) continue;
        PinnedL2Run run;
        auto flush_l2 = [&]() {
            if (!run.bytes) return;
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(run.dst, run.src, run.bytes, cudaMemcpyHostToDevice, stream));
            ++l2_calls;
            l2_bytes += run.bytes;
            run = {};
        };
        for (int e = 0; e < pool.E; ++e) {
            if (!selected.empty() && !selected[e]) continue;
            const int slot = entry.host_locations[e];
            if (slot >= 0) continue;
            uint8_t* dst = window.planes[p] + static_cast<size_t>(~slot) * stride[p];
            if (!native && pl >= 0) {
                const int32_t l2_slot = pool.pinned_l2.slot_of(pl, e);
                if (l2_slot >= 0) {
                    if (pool.pinned_l2.is_slot_pinned(l2_slot)) {
                        size_t slab_tail = 0;
                        if (const uint8_t* src = pool.pinned_l2.ptr(pl, e, p, &slab_tail, /*require_pinned=*/true)) {
                            ++l2_experts;
                            expert_tier[static_cast<size_t>(e)] |= 0x1u;
                            if (run.can_extend(dst, src)) {
                                run.bytes += stride[p];
                                --run.remaining_slots;
                            } else {
                                flush_l2();
                                run = {dst, src, stride[p], slab_tail};
                            }
                            continue;
                        }
                    } else if (const uint8_t* src = pool.pinned_l2.ptr(pl, e, p, nullptr, /*require_pinned=*/false)) {
                        ++l2_ram_experts;
                        l2_pageable_bytes += stride[p];
                        expert_tier[static_cast<size_t>(e)] |= 0x2u;
                        uploads.push_back({dst, PackedWeightSource{
                            std::span<const uint8_t>{src, stride[p]}, /*file_backed=*/false}});
                        continue;
                    }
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
                nvme_bytes += stride[p];
                expert_tier[static_cast<size_t>(e)] |= 0x4u;
                hit_nvme_store = true;
            } else {
                uploads.push_back({dst, layer.expert_store->expert(p, e)});
                nvme_bytes += stride[p];
                expert_tier[static_cast<size_t>(e)] |= 0x4u;
                hit_nvme_store = true;
            }
        }
        flush_l2();
    }
    {
        uint64_t pinned_exp = 0;
        uint64_t pageable_exp = 0;
        uint64_t nvme_exp = 0;
        for (uint8_t flags : expert_tier) {
            if (flags & 0x4u) ++nvme_exp;
            else if (flags & 0x2u) ++pageable_exp;
            else if (flags & 0x1u) ++pinned_exp;
        }
        auto& prof = TransitionProfiler::instance();
        if (pinned_exp) prof.l2_pinned_experts.fetch_add(pinned_exp, std::memory_order_relaxed);
        if (l2_bytes) prof.l2_pinned_bytes.fetch_add(l2_bytes, std::memory_order_relaxed);
        if (l2_calls) prof.l2_pinned_calls.fetch_add(l2_calls, std::memory_order_relaxed);
        if (pageable_exp) prof.l2_pageable_experts.fetch_add(pageable_exp, std::memory_order_relaxed);
        if (l2_pageable_bytes) prof.l2_pageable_bytes.fetch_add(l2_pageable_bytes, std::memory_order_relaxed);
        if (nvme_exp) prof.nvme_prefill_experts.fetch_add(nvme_exp, std::memory_order_relaxed);
        if (nvme_bytes) prof.nvme_prefill_bytes.fetch_add(nvme_bytes, std::memory_order_relaxed);
    }
    if (!uploads.empty()) {
        if (hit_nvme_store) {
            const_cast<ElasticPinnedL2&>(pool.pinned_l2).note_foreground_storage_read();
        }
        if (l2_calls > 0) {
            // Flush WDDM user-mode queue so pinned-L2 H2D DMAs start on PCIe
            // in parallel with CPU memcpy / SSD packing inside upload().
            const auto q_status = cudaStreamQuery(stream);
            if (q_status == cudaErrorNotReady) (void)cudaGetLastError();
            else FUSIONRT_CUDA_CHECK(q_status);
        }
        // Single-chunk prefill (reuse=1) uses Direct I/O to avoid polluting OS
        // page cache and evicting host L2. Multi-chunk prefill sweeps the same
        // L2-missing cold experts K >= 2 times: allow OS page cache reuse for
        // only those missing experts while host memory is not under pressure.
        const size_t bytes = plane_bytes_[0] + plane_bytes_[1] + plane_bytes_[2];
        const bool allow_multichunk_pagecache =
            multi_chunk_.load(std::memory_order_acquire) && !elastic_host::under_pressure();
        if (allow_multichunk_pagecache ||
            (job % layers_.size() != 0 && !layer.expert_store->has_encoded_planes() &&
             pool.pinned_l2.can_stage_prefetched_window(bytes)))
            pool.readonly_cache->upload_prefetched(uploads, stream);
        else
            pool.readonly_cache->upload(uploads, stream, ExpertUploadPhase::Prefill);
    }
    if (!native && pool.deferred_capture_limit_ > pool.l1_slots && pl >= 0) {
        const auto d2d_t0 = TransitionProfiler::Clock::now();
        uint64_t d2d_calls = 0;
        uint64_t d2d_bytes = 0;
        const auto resident = banks(pool);
        for (int e = 0; e < pool.E; ++e) {
            if (!selected.empty() && !selected[e]) continue;
            const int slot = entry.host_locations[e];
            if (slot >= 0) continue;
            const size_t gid = static_cast<size_t>(pl) * static_cast<size_t>(pool.E) + static_cast<size_t>(e);
            if (gid >= pool.deferred_slot_by_gid_.size()) continue;
            const int dst_slot = pool.deferred_slot_by_gid_[gid];
            if (dst_slot < pool.l1_slots || dst_slot >= pool.deferred_capture_limit_) continue;
            if (pool.deferred_captured_[static_cast<size_t>(dst_slot)]) continue;
            for (size_t p = 0; p < stride.size(); ++p) {
                if (!stride[p]) continue;
                const uint8_t* src = window.planes[p] + static_cast<size_t>(~slot) * stride[p];
                uint8_t* dst = resident[p]->ptr<uint8_t>() + static_cast<size_t>(dst_slot) * stride[p];
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst, src, stride[p], cudaMemcpyDeviceToDevice, stream));
                ++d2d_calls;
                d2d_bytes += stride[p];
            }
            pool.deferred_captured_[static_cast<size_t>(dst_slot)] = 1;
        }
        if (d2d_calls > 0) {
            auto& prof = TransitionProfiler::instance();
            prof.d2d_capture_submit_ns.fetch_add(TransitionProfiler::elapsed_ns(d2d_t0), std::memory_order_relaxed);
            prof.d2d_capture_calls.fetch_add(d2d_calls, std::memory_order_relaxed);
            prof.d2d_capture_bytes.fetch_add(d2d_bytes, std::memory_order_relaxed);
        }
    }
    FUSIONRT_CUDA_CHECK(cudaEventRecord(window.ready.get(), stream));
    // Query flushes pending WDDM submissions without waiting for the copy.
    const auto status = cudaEventQuery(window.ready.get());
    if (status == cudaErrorNotReady) (void)cudaGetLastError();
    else FUSIONRT_CUDA_CHECK(status);
    if (pprof && (job == 0 || job == layers_.size() / 2 || job + 1 == layers_.size())) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_up0).count();
        std::fprintf(stderr, "[PP_UPLOAD job=%zu] l2_planes=%zu l2_ram_planes=%zu l2_calls=%zu l2_mib=%.1f fallback_planes=%zu host_ms=%.2f\n",
                     job, l2_experts, l2_ram_experts, l2_calls, static_cast<double>(l2_bytes) / (1024.0 * 1024.0),
                     uploads.size(), ms);
    }
}

int CudaSharedExpertPrefill::retained_slots(const CudaMoePool& pool) const {
    if (!started_) return pool.l1_slots;
    const auto* donor = find_donor(pool);
    return donor ? donor->cutoff : pool.l1_slots;
}

void CudaSharedExpertPrefill::reuse_resident(CudaMoePool& pool, std::span<const int32_t> target,
                                           std::span<uint8_t> keep, cudaStream_t stream) const {
    const int retained = std::min(pool.l1_slots, retained_slots(pool));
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
    const auto t_sync = TransitionProfiler::Clock::now();
    const auto upload = copy_ ? cudaStreamSynchronize(copy_.get()) : cudaSuccess;
    const auto compute = started_ ? cudaStreamSynchronize(ctx_.stream()) : cudaSuccess;
    TransitionProfiler::instance().window_ready_wait_ns.fetch_add(
        TransitionProfiler::elapsed_ns(t_sync), std::memory_order_relaxed);
    drained_ = true;
    {
        std::lock_guard lock(sweep_times_mutex());
        auto& map = sweep_start_times();
        auto it = map.find(this);
        if (it != map.end()) {
            TransitionProfiler::instance().prefill_sweep_ns.fetch_add(
                TransitionProfiler::elapsed_ns(it->second), std::memory_order_relaxed);
            map.erase(it);
        }
    }
    if (upload != cudaSuccess || compute != cudaSuccess || failure_) clear_restored();
    FUSIONRT_CUDA_CHECK(upload);
    FUSIONRT_CUDA_CHECK(compute);
    if (failure_) std::rethrow_exception(failure_);
    if (started_)
        std::fprintf(stderr, "MoE shared prefill completed: window_calls=%zu cpu_calls=%zu cpu_routes=%zu\n",
                     consumed_, cpu_calls_, cpu_routes_);
}

CudaSharedExpertPrefill::~CudaSharedExpertPrefill() {
    {
        std::lock_guard lock(sweep_times_mutex());
        sweep_start_times().erase(this);
    }
    if (!drained_) {
        stop_issuer();
        if (copy_) (void)cudaStreamSynchronize(copy_.get());
        if (started_) (void)cudaStreamSynchronize(ctx_.stream());
    }
}

bool CudaExpertPrefillPhase::enter(int tokens, bool enable, std::span<const CudaSparseMoELayer> ordered_layers,
                                  size_t grouped_workspace, bool require_shared, size_t extra_scratch_bytes,
                                  size_t extra_aux_scratch_bytes, bool allow_hybrid_share,
                                  std::optional<size_t> compact_pending, int expected_sweeps) {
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
                                              extra_scratch_bytes, extra_aux_scratch_bytes, compact_pending);
    if (require_shared && !shared_) return false;
    for (const auto& pool : pools_) {
        ++opened_;  // Setup itself may throw after changing a pool's state.
        pool->begin_prefill(ctx_, tokens, shared_.get());
    }
    if (shared_) shared_->start(tokens, allow_hybrid_share, expected_sweeps);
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
    using Clock = std::chrono::steady_clock;
    const auto t0 = measure ? Clock::now() : Clock::time_point{};
    std::exception_ptr failure;
    try {
        if (shared_) shared_->finish();
    } catch (...) {
        failure = std::current_exception();
    }
    const auto t_shared = measure ? Clock::now() : Clock::time_point{};
    for (size_t i = 0; i < opened_; ++i) {
        try {
            pools_[i]->end_prefill(ctx_, /*shared_phase_finish=*/true);
        } catch (...) {
            if (!failure) failure = std::current_exception();
        }
    }
    const auto t_restore = measure ? Clock::now() : Clock::time_point{};
    const auto t_end_sync = TransitionProfiler::Clock::now();
    for (size_t i = 0; i < opened_; ++i) {
        try {
            pools_[i]->finish_prefill_sync(ctx_);
        } catch (...) {
            if (!failure) failure = std::current_exception();
        }
    }
    TransitionProfiler::instance().window_ready_wait_ns.fetch_add(
        TransitionProfiler::elapsed_ns(t_end_sync), std::memory_order_relaxed);
    const auto t_sync = measure ? Clock::now() : Clock::time_point{};
    for (size_t i = 0; i < opened_; ++i) {
        try {
            if (!failure && !pools_[i]->prefill_restore_failed) {
                (void)pools_[i]->commit_deferred_regrow(ctx_);
            } else {
                pools_[i]->discard_deferred_regrow(ctx_);
            }
        } catch (...) {
            if (!failure) failure = std::current_exception();
        }
    }
    try {
        elastic_host::reclaim_after_inference_phase();
    } catch (...) {
        if (!failure) failure = std::current_exception();
    }
    for (size_t i = 0; i < opened_; ++i) {
        try {
            pools_[i]->reclaim_after_prefill();
        } catch (...) {
            if (!failure) failure = std::current_exception();
        }
    }
    const auto t_end = measure ? Clock::now() : Clock::time_point{};
    opened_ = 0;
    if (failure) std::rethrow_exception(failure);
    if (measure) {
        auto ms = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::cerr << "[PP_GUARD end] " << ms(t0, t_end) << "ms (shared=" << ms(t0, t_shared)
                  << " restore=" << ms(t_shared, t_restore)
                  << " sync=" << ms(t_restore, t_sync)
                  << " reclaim=" << ms(t_sync, t_end) << ")\n";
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
