#include "cuda_moe_prefetch.h"
#include "cuda_moe_pool.h"
#include "cuda_weights.h"
#include "../core/moe_prefetch.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <system_error>
#include <thread>
#if defined(_MSC_VER) || defined(__x86_64__)
#include <immintrin.h>
#endif

namespace fusionrt {
namespace {

using Clock = std::chrono::steady_clock;
using cuda_ops::kMoeAsyncMaxK;
using cuda_ops::kMoeAsyncMaxM;
constexpr float default_confidence = 0.35f;
constexpr float low_hit_confidence = 0.50f;
constexpr int sample_rows = 16;
constexpr int sample_stride = sample_rows * kMoeAsyncMaxK;

uint64_t model_key(const CudaModelWeights& weights) {
    uint64_t key = 14695981039346656037ull;
    const auto add = [&](uint64_t value) { key = (key ^ value) * 1099511628211ull; };
    for (const unsigned char c : weights.config().model_architecture) add(c);
    add(weights.config().vocab_size);
    for (const auto& layer : weights.moe_layers()) {
        add(layer.model_layer_index);
        add(layer.cfg.hidden_size);
        add(layer.cfg.intermediate_size);
        add(layer.cfg.num_experts);
        add(layer.cfg.top_k);
        add(static_cast<uint64_t>(layer.gpu_gate_up_w.dtype));
        add(static_cast<uint64_t>(layer.gpu_down_w.dtype));
    }
    return key;
}

bool event_done(cudaEvent_t event) {
    const auto status = cudaEventQuery(event);
    if (status == cudaErrorNotReady) {
        (void)cudaGetLastError();
        return false;
    }
    FUSIONRT_CUDA_CHECK(status);
    return true;
}

struct Routes {
    uint64_t frame = 0;
    uint32_t generation = 0;
    uint32_t hits = 0;
    int rows = 0, k = 0, misses = 0;
    std::array<int32_t, sample_stride> ids{};

    std::span<const int32_t> view() const {
        return std::span(ids).first(static_cast<size_t>(rows) * k);
    }
};

}  // namespace

MoePrefetchMode moe_prefetch_mode() {
    const auto* value = std::getenv("FUSIONRT_MOE_PREFETCH");
    const std::string_view mode = value ? value : "";
    if (mode == "0") return MoePrefetchMode::Off;
    if (mode == "1") return MoePrefetchMode::Enabled;
    if (mode == "reserve") return MoePrefetchMode::Reserve;
    return MoePrefetchMode::Auto;
}

bool moe_prefetch_allowed(const CudaContext& ctx, MoePrefetchMode mode, bool readonly_source) {
    if (!ctx.cpu_moe_q8() || mode == MoePrefetchMode::Off) return false;
    if (mode == MoePrefetchMode::Reserve) return true;
    const auto& hw = ctx.cost_hardware();
    const auto& profile = ctx.device_profile();
    const auto nonnegative = [](double value) { return std::isfinite(value) && value >= 0; };
    if (!std::isfinite(hw.pcie_h2d_gbps) || hw.pcie_h2d_gbps <= 0 ||
        !nonnegative(hw.pcie_latency_us) || !nonnegative(profile.launch_floor_us) ||
        !nonnegative(profile.cpu_ddr_bw_gbps) || !nonnegative(hw.cpu_q4_gemv_gbps)) return false;
    if (mode == MoePrefetchMode::Enabled) return true;
    return !readonly_source && hw.cpu_q4_gemv_gbps > 0 && hw.pcie_h2d_gbps >= 0.6 * hw.cpu_q4_gemv_gbps;
}

struct CudaMoePrefetch::State {
    struct Layer {
        CudaMoePool* pool = nullptr;
        int local = -1;
        bool active = false;
        bool can_upload = false;
        uint64_t frame = 0;
        uint32_t expected = 0, observed = 0, generation = 0, retired = 0, issued = 0;
        Routes pending;
        std::vector<int32_t> resident, l2;
    };

    struct Slot {
        CudaMoePool* pool = nullptr;
        int relative = -1;
        int target = -1, expert = -1, lease = -1;
        uint64_t frame = 0;
        uint32_t generation = 0;
        bool uploaded = false, accounted = false;
    };

    explicit State(CudaContext& ctx)
        : context(ctx.driver_context()), compute(ctx.stream()),
          pcie_gbps(ctx.cost_hardware().pcie_h2d_gbps),
          launch_us(ctx.device_profile().launch_floor_us), pcie_us(ctx.cost_hardware().pcie_latency_us),
          cpu_ddr_gbps(ctx.device_profile().cpu_ddr_bw_gbps > 0 ? ctx.device_profile().cpu_ddr_bw_gbps : 30.0) {}

    ~State() {
        {
            const std::lock_guard guard(mutex);
            thread.request_stop();
        }
        cv.notify_all();
        if (thread.joinable()) thread.join();
        const CudaDeviceGuard guard(context, std::nothrow);
        if (copy) (void)cudaStreamSynchronize(copy);
        if (sample_pending) (void)cudaEventSynchronize(sample_event);
        for (auto& slot : slots) {
            if (slot.lease >= 0) slot.pool->prefetch_l2_lease.store(-1, std::memory_order_release);
            slot.pool->prefetch = nullptr;
        }
        if (copy_done) (void)cudaEventDestroy(copy_done);
        if (sample_event) (void)cudaEventDestroy(sample_event);
        if (copy) (void)cudaStreamDestroy(copy);
        if (staging) (void)cuda_host_free(staging);
        if (samples) (void)cuda_host_free(samples);
        if (started) {
            std::clog << "MoE cross-layer prefetch: issued=" << issued << " hit=" << hits
                      << " late=" << late << " unused=" << unused << " cpu_misses=" << cpu_misses
                      << " h2d_bytes=" << h2d_bytes << " hit_routes=" << hit_routes
                      << " dispatches=" << dispatches << " cpu_routes=" << cpu_routes << '\n';
        }
    }

    void collect(Layer& layer) {
        if (!layer.active || layer.expected == layer.observed) return;
        const auto* meta = layer.pool->async_ring->host_meta(layer.local);
        if ((meta->doorbell >> 1) != layer.expected) return;
        std::atomic_thread_fence(std::memory_order_acquire);
        const int rows = meta->M, k = meta->K;
        if (rows < 1 || rows > kMoeAsyncMaxM || k < 1 || k > kMoeAsyncMaxK) return;
        layer.observed = layer.expected;
        auto& out = layer.pending;
        out.frame = layer.frame;
        out.generation = layer.generation;
        out.hits = meta->prefetch_hit_slots;
        out.rows = rows;
        out.k = k;
        out.misses = meta->miss_count;
        std::copy_n(meta->routed_ids, rows * k, out.ids.begin());
    }

    void learn(int target, const Routes& batch, const std::vector<Routes>& routes) {
        for (int d = 1; d <= 2 && target >= d; ++d) {
            const auto& source = routes[target - d];
            if (source.frame == batch.frame && source.rows == batch.rows && source.k)
                predictor->observe(target, d, source.view(), batch.view(), batch.rows, source.k, batch.k);
        }
    }

    void account(int layer, const Routes& route) {
        ++dispatches;
        cpu_misses += route.misses;
        cpu_routes += route.rows * route.k;
        for (auto& slot : slots) {
            if (slot.target != layer || slot.generation != route.generation) continue;
            const auto count = std::ranges::count(route.view(), slot.expert);
            if (route.hits & (1u << slot.relative)) {
                ++hits;
                hit_routes += count;
            } else if (count) {
                ++late;
            } else {
                ++unused;
            }
            slot.accounted = true;
            if (++recent_issued >= 24) {
                const auto successful = hits - previous_hits;
                // Cool down poor predictions or copies that missed the deadline.
                confidence = successful * 3 < recent_issued ? low_hit_confidence : default_confidence;
                retry_frame = successful * 8 < recent_issued ? route.frame + 24 : route.frame;
                recent_issued = 0;
                previous_hits = hits;
            }
        }
    }

    void recycle(uint64_t current_frame, int current_layer) {
        if (copy_in_flight && event_done(copy_done)) {
            copy_in_flight = false;
            for (auto& slot : slots) {
                if (slot.target < 0 || slot.uploaded) continue;
                slot.uploaded = true;
                if (slot.lease >= 0) {
                    slot.pool->prefetch_l2_lease.store(-1, std::memory_order_release);
                    slot.lease = -1;
                }
            }
        }
        const std::unique_lock submission(cuda_graph_submission_mutex(), std::try_to_lock);
        if (!submission) return;
        const std::lock_guard guard(mutex);
        for (auto& slot : slots) {
            if (slot.target < 0 || !slot.uploaded) continue;
            const auto& target = layers[slot.target];
            const bool retired = target.retired == slot.generation || target.generation != slot.generation;
            const bool pending = target.pending.generation == slot.generation && target.pending.rows;
            const bool passed = slot.accounted && current_frame == slot.frame && current_layer > slot.target;
            if (!passed && !(retired && (slot.accounted || !pending))) continue;
            // The old consumer is past this slot. Queue revocation on the
            // same stream that will overwrite it, before returning it to the pool.
            slot.pool->async_ring->revoke_prefetch(target.local, slot.generation,
                cuda_ops::moe_prefetch_route(slot.expert, slot.relative), copy);
            FUSIONRT_CUDA_CHECK(cudaPeekAtLastError());
            if (!slot.accounted) ++unused;
            slot.target = -1;
        }
    }

    Slot* reserve(int source, int target, const Routes& routes) {
        auto& layer = layers[target];
        const std::lock_guard guard(mutex);
        if (!layer.active || !layer.can_upload || layer.frame != routes.frame ||
            layer.observed == layer.expected || layer.issued == layer.generation) return nullptr;
        const auto* meta = layer.pool->async_ring->host_meta(layer.local);
        if ((meta->doorbell >> 1) == layer.expected) return nullptr;
        MoePrefetchPredictor::Candidate candidate;
        if (!predictor->predict(source, target - source, routes.view(), layer.resident, {&candidate, 1}) ||
            candidate.confidence < confidence) return nullptr;
        auto it = std::ranges::find_if(slots, [&](const auto& slot) {
            return slot.pool == layer.pool && slot.target < 0;
        });
        if (it == slots.end()) return nullptr;
        const int lease = layer.pool->disjoint_l2 ? layer.l2[candidate.expert] : -1;
        if (layer.pool->disjoint_l2 && lease < 0) return nullptr;
        it->target = target;
        it->expert = candidate.expert;
        it->frame = routes.frame;
        it->generation = layer.generation;
        it->lease = lease;
        it->uploaded = it->accounted = false;
        if (lease >= 0) layer.pool->prefetch_l2_lease.store(lease, std::memory_order_release);
        return &*it;
    }

    void submit(int target, Slot& slot) {
        auto& layer = layers[target];
        auto& pool = *layer.pool;
        const bool from_pinned_l2 = pool.readonly_cache && pool.pin_l2_has(layer.local, slot.expert);
        std::vector<ExpertUpload> packed;
        if (pool.readonly_cache && !from_pinned_l2) {
            packed.reserve(3);
            pool.append_readonly_upload(packed, *pool.layers[layer.local].layer,
                                        slot.expert, pool.l1_slots + slot.relative);
            size_t offset = 0;
            for (const auto& upload : packed) {
                upload.source.pack(staging + offset, 0, upload.source.size());
                offset += upload.source.size();
            }
        }

        const auto drop = [&] {
            if (slot.lease >= 0) pool.prefetch_l2_lease.store(-1, std::memory_order_release);
            slot.lease = slot.target = -1;
        };
        const std::unique_lock capture(cuda_graph_submission_mutex(), std::try_to_lock);
        if (!capture) {
            drop();
            return;
        }
        {
            const std::lock_guard guard(mutex);
            const auto* meta = pool.async_ring->host_meta(layer.local);
            if (!layer.active || layer.generation != slot.generation ||
                (meta->doorbell >> 1) == layer.expected) {
                drop();
                return;
            }
            layer.issued = layer.generation;
            // The read-only pool can also submit H2D from an elastic slab.
            // Announce that lease before finish() can retire this generation;
            // drain_l2_source() must fence it before any slab gets trimmed.
            if (from_pinned_l2) {
                slot.lease = pool.pinned_l2.slot_of(layer.local, slot.expert);
                if (slot.lease < 0) {
                    drop();
                    return;
                }
                pool.prefetch_l2_lease.store(slot.lease, std::memory_order_release);
            }
        }

        if (from_pinned_l2) {
            const int dst_slot = pool.l1_slots + slot.relative;
            if (!pool.try_copy_expert_from_pinned_l2(layer.local, slot.expert, dst_slot,
                                                     pool.l1_slots + pool.prefetch_slots, copy, slot.lease)) {
                drop();
                return;
            }
        } else if (pool.readonly_cache) {
            size_t offset = 0;
            for (const auto& upload : packed) {
                const auto bytes = upload.source.size();
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(upload.destination, staging + offset, bytes,
                                                   cudaMemcpyHostToDevice, copy));
                offset += bytes;
            }
        } else {
            const auto& slab = pool.l2_slabs[slot.lease / pool.l2_slab_slots];
            const int index = slot.lease % pool.l2_slab_slots;
            const auto transfer = [&](const Tensor& bank, const uint8_t* source, size_t unit) {
                if (!unit) return;
                auto* dst = bank.ptr<uint8_t>() + (pool.l1_slots + slot.relative) * unit;
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(const_cast<uint8_t*>(dst), source + index * unit, unit,
                                                   cudaMemcpyHostToDevice, copy));
            };
            transfer(pool.gpu_gate_up_w, slab.gate_host.get(), pool.unit_gate);
            transfer(pool.gpu_up_w, slab.up_host.get(), pool.unit_up);
            transfer(pool.gpu_down_w, slab.down_host.get(), pool.unit_down);
        }
        const auto publication = cuda_ops::moe_prefetch_route(slot.expert, slot.relative);
        pool.async_ring->publish_prefetch(layer.local, slot.generation, publication, copy);
        FUSIONRT_CUDA_CHECK(cudaPeekAtLastError());
        FUSIONRT_CUDA_CHECK(cudaEventRecord(copy_done, copy));
        copy_in_flight = true;
        ++issued;
        h2d_bytes += pool.slot_weight_bytes();
    }

    void process(int layer, const Routes& batch, bool live) {
        const auto now = Clock::now();
        if (live && batch.frame == timed_frame && layer == timed_layer + 1) {
            const double interval = std::chrono::duration<double, std::micro>(now - last_route).count();
            // Accept layer times up to 50 ms so large offloaded MoE layers (2-15 ms/layer)
            // still calibrate and enable cross-layer prefetch instead of staying at 0 forever.
            if (interval > launch_us && interval < 50000.0) layer_us = layer_us ? 0.9 * layer_us + 0.1 * interval : interval;
        }
        if (live) {
            last_route = now;
            timed_frame = batch.frame;
            timed_layer = layer;
        }
        account(layer, batch);
        recycle(batch.frame, layer);
        // Batched verification still trains the predictor but never competes for DMA.
        if (batch.rows == 1 && live && !copy_in_flight && batch.frame >= retry_frame && layer_us > 0 && pcie_gbps > 0) {
            const std::lock_guard predict_lock(predictor_mutex);
            for (int d = 2; d >= 1; --d) {
                const int target = layer + d;
                if (target >= static_cast<int>(layers.size()) || !layers[target].pool) continue;
                const auto& pool = *layers[target].pool;
                const int planes = pool.unit_up ? 3 : 2;
                const double bytes = static_cast<double>(pool.slot_weight_bytes());
                const double pack_us = pool.readonly_cache ? bytes / (1000.0 * std::max(1.0, cpu_ddr_gbps)) : 0;
                const double transfer_us = pack_us + bytes / (1000.0 * pcie_gbps) + planes * pcie_us;
                const double budget = d * layer_us - 2 * launch_us;
                if (!std::isfinite(transfer_us) || !std::isfinite(budget) || budget < transfer_us) continue;
                auto* slot = reserve(layer, target, batch);
                if (!slot) continue;
                submit(target, *slot);
                break;
            }
        }
        const std::lock_guard learn_lock(predictor_mutex);
        history[layer] = batch;
        learn(layer, batch, history);
    }

    bool process_samples() {
        {
            const std::lock_guard guard(mutex);
            if (!sample_pending || !event_done(sample_event)) return false;
            for (size_t i = 0; i < prefill_samples.size(); ++i) {
                auto& batch = prefill_samples[i];
                std::copy_n(samples + i * sample_stride, batch.rows * batch.k, batch.ids.begin());
            }
            // The host sample metadata cannot be reused until learning finishes.
        }
        {
            const std::lock_guard guard(predictor_mutex);
            for (int i = 0; i < static_cast<int>(prefill_samples.size()); ++i) {
                const auto& batch = prefill_samples[i];
                if (batch.rows) learn(i, batch, prefill_samples);
            }
        }
        const std::lock_guard guard(mutex);
        sample_pending = false;
        return true;
    }

    // Called under the submission mutex after a successful copy-stream join.
    void retire_failed_copy() {
        const std::lock_guard guard(mutex);
        for (const auto& layer : layers) {
            if (!layer.pool) continue;
            auto* meta = layer.pool->async_ring->host_meta(layer.local);
            std::atomic_ref(meta->prefetch_generation).store(0, std::memory_order_release);
        }
        for (auto& slot : slots) {
            if (slot.lease < 0) continue;
            slot.pool->prefetch_l2_lease.store(-1, std::memory_order_release);
            slot.lease = -1;
        }
    }

    void run(std::stop_token stop) noexcept {
        try {
            {
                std::unique_lock lock(mutex);
                cv.wait(lock, [&] { return started || stop.stop_requested(); });
                if (stop.stop_requested()) return;
            }
            const CudaDeviceGuard guard(context);
            const int count = static_cast<int>(layers.size());
            int cursor = 0;
            for (;;) {
                Routes batch;
                int found = -1;
                bool live = false;
                {
                    const std::lock_guard lock(mutex);
                    for (int offset = 0; offset < count; ++offset) {
                        const int i = (cursor + offset) % count;
                        auto& layer = layers[i];
                        if (!layer.pending.rows) collect(layer);
                        if (!layer.pending.rows) continue;
                        batch = layer.pending;
                        layer.pending.rows = 0;
                        live = layer.active && batch.frame == layer.frame;
                        found = i;
                        cursor = (i + 1) % count;
                        break;
                    }
                }
                const bool stopping = stop.stop_requested();
                if (found >= 0) {
                    process(found, batch, live && !stopping);
                    continue;
                }
                if (process_samples()) continue;
                if (stopping) break;
                if (copy_in_flight) recycle(0, -1);
                std::unique_lock lock(mutex);
                if (!active_layers) {
                    if (copy_in_flight || sample_pending) {
                        cv.wait_for(lock, std::chrono::microseconds(200), [&] {
                            return stop.stop_requested() || active_layers;
                        });
                    } else {
                        // Sleep cleanly when completely idle instead of waking at 10 kHz.
                        cv.wait(lock, [&] {
                            return stop.stop_requested() || active_layers || sample_pending;
                        });
                    }
                } else {
                    lock.unlock();
#if defined(_MSC_VER) || defined(__x86_64__)
                    _mm_pause();
#else
                    std::this_thread::yield();
#endif
                }
            }
        } catch (const std::exception& error) {
            failed.store(true, std::memory_order_release);
            const CudaDeviceGuard guard(context, std::nothrow);
            const std::lock_guard submission(cuda_graph_submission_mutex());
            if (cudaStreamSynchronize(copy) == cudaSuccess) retire_failed_copy();
            std::clog << "MoE cross-layer prefetch stopped: " << error.what() << '\n';
        }
    }

    CUcontext context;
    cudaStream_t compute, copy = nullptr;
    cudaEvent_t copy_done = nullptr, sample_event = nullptr;
    uint8_t* staging = nullptr;
    int32_t* samples = nullptr;
    mutable std::mutex mutex, predictor_mutex;
    std::condition_variable cv;
    std::optional<MoePrefetchPredictor> predictor;
    std::vector<Layer> layers;
    std::vector<Slot> slots;
    std::vector<Routes> history, prefill_samples;
    std::jthread thread;
    int active_layers = 0;
    uint64_t frame = 0, sample_frame = 0;
    std::atomic_bool failed{false};
    bool started = false;
    bool sample_open = false, sample_pending = false, copy_in_flight = false;
    double pcie_gbps, launch_us, pcie_us, cpu_ddr_gbps, layer_us = 0;
    Clock::time_point last_route;
    uint64_t timed_frame = 0, retry_frame = 0;
    int timed_layer = -1;
    float confidence = default_confidence;
    uint64_t issued = 0, hits = 0, late = 0, unused = 0, h2d_bytes = 0, hit_routes = 0;
    uint64_t cpu_misses = 0, cpu_routes = 0, dispatches = 0, recent_issued = 0, previous_hits = 0;
};

CudaMoePrefetch::CudaMoePrefetch(std::unique_ptr<State> state) : state_(std::move(state)) {}
CudaMoePrefetch::~CudaMoePrefetch() = default;

std::shared_ptr<CudaMoePrefetch> CudaMoePrefetch::prepare(CudaContext& ctx, size_t layer_count, size_t staging_bytes) {
    auto state = std::make_unique<State>(ctx);
    if (cudaStreamCreateWithFlags(&state->copy, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&state->copy_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&state->sample_event, cudaEventDisableTiming) != cudaSuccess ||
        (staging_bytes && cuda_host_alloc(reinterpret_cast<void**>(&state->staging), staging_bytes,
                                         cudaHostAllocDefault) != cudaSuccess) ||
        cuda_host_alloc(reinterpret_cast<void**>(&state->samples), layer_count * sample_stride * sizeof(int32_t),
                        cudaHostAllocDefault) != cudaSuccess) {
        (void)cudaGetLastError();
        return {};
    }
    auto* const worker_state = state.get();
    try {
        state->thread = std::jthread([worker_state](std::stop_token stop) { worker_state->run(stop); });
    } catch (const std::system_error&) {
        return {};
    }
    return std::shared_ptr<CudaMoePrefetch>(new CudaMoePrefetch(std::move(state)));
}

void CudaMoePrefetch::attach(CudaModelWeights& weights) {
    auto& s = *state_;
    std::vector<int> experts;
    for (const auto& layer : weights.moe_layers()) experts.push_back(layer.cfg.num_experts);
    s.layers.resize(experts.size());
    s.history.resize(experts.size());
    s.prefill_samples.resize(experts.size());
    s.predictor.emplace(experts, model_key(weights));
    const auto& profile = weights.config().moe.heat_profile;
    if (!profile.empty() && s.predictor->load(std::filesystem::path(std::u8string(profile.begin(), profile.end()))))
        std::clog << "MoE cross-layer prefetch loaded fprof transitions\n";
    for (const auto& pool : weights.moe_pools()) {
        if (!pool->prefetch_slots) continue;
        for (size_t i = 0; i < pool->layers.size(); ++i) {
            auto& layer = s.layers[pool->layers[i].model_moe_index];
            layer.pool = pool.get();
            layer.local = static_cast<int>(i);
            layer.resident.resize(pool->E);
            if (pool->disjoint_l2) layer.l2.resize(pool->E);
        }
        for (int i = 0; i < pool->prefetch_slots; ++i) s.slots.push_back({pool.get(), i});
        pool->prefetch = this;
    }
    {
        const std::lock_guard guard(s.mutex);
        s.started = true;
    }
    s.cv.notify_one();
}

void CudaMoePrefetch::begin(CudaMoePool& pool) {
    auto& s = *state_;
    {
        const std::lock_guard lock(s.mutex);
        if (s.failed.load(std::memory_order_acquire)) return;
        if (!s.active_layers) ++s.frame;
        for (const auto& ref : pool.layers) {
            auto& layer = s.layers[ref.model_moe_index];
            if (!layer.active) ++s.active_layers;
            layer.active = true;
            layer.frame = s.frame;
            auto* meta = pool.async_ring->host_meta(layer.local);
            layer.expected = meta->seq + 1;
            if (++layer.generation == 0) ++layer.generation;
            std::atomic_ref(meta->prefetch_generation).store(layer.generation, std::memory_order_release);
            layer.can_upload = !pool.swap_in_flight && !s.sample_open;
            if (layer.can_upload) {
                std::ranges::copy(ref.layer->expert_to_slot, layer.resident.begin());
                if (pool.disjoint_l2) std::ranges::copy(ref.expert_to_l2_slot, layer.l2.begin());
            }
        }
    }
    s.cv.notify_one();
}

void CudaMoePrefetch::finish(CudaMoePool& pool) {
    auto& s = *state_;
    const std::lock_guard lock(s.mutex);
    for (const auto& ref : pool.layers) {
        auto& layer = s.layers[ref.model_moe_index];
        if (!layer.active) continue;
        s.collect(layer);
        auto* meta = pool.async_ring->host_meta(layer.local);
        std::atomic_ref(meta->prefetch_generation).store(0, std::memory_order_release);
        layer.retired = layer.generation;
        layer.active = false;
        --s.active_layers;
    }
}

void CudaMoePrefetch::drain_l2_source(const CudaMoePool& pool) {
    auto& s = *state_;
    if (pool.prefetch_l2_lease.load(std::memory_order_acquire) < 0 &&
        !s.failed.load(std::memory_order_acquire)) return;
    // After finish() no new lease can be taken for this pool. Serialize with
    // an issuer that passed its final check but has not queued all planes yet.
    const std::lock_guard submission(cuda_graph_submission_mutex());
    FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(s.copy));
    if (s.failed.load(std::memory_order_acquire)) s.retire_failed_copy();
}

void CudaMoePrefetch::begin_sample(cudaStream_t stream) {
    auto& s = *state_;
    const std::lock_guard lock(s.mutex);
    if (s.failed.load(std::memory_order_acquire) || s.sample_pending || stream != s.compute) return;
    s.sample_open = true;
    ++s.sample_frame;
    for (auto& batch : s.prefill_samples) batch.rows = 0;
}

void CudaMoePrefetch::record_sample(int layer, const int32_t* ids, int rows, int top_k, cudaStream_t stream) {
    auto& s = *state_;
    if (!s.sample_open || top_k > kMoeAsyncMaxK) return;
    auto& batch = s.prefill_samples[layer];
    if (batch.rows) return;  // Only the first rows of a chunk, even when tiled.
    const int count = std::min(rows, sample_rows);
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(s.samples + layer * sample_stride, ids,
                                       count * top_k * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    batch.rows = count;
    batch.k = top_k;
    batch.frame = s.sample_frame;
}

void CudaMoePrefetch::end_sample(cudaStream_t stream) {
    auto& s = *state_;
    if (!s.sample_open) return;
    bool notify = false;
    {
        const std::lock_guard lock(s.mutex);
        s.sample_open = false;
        if (cudaEventRecord(s.sample_event, stream) == cudaSuccess) {
            s.sample_pending = true;
            notify = true;
        }
    }
    if (notify) s.cv.notify_one();
}

std::string CudaMoePrefetch::fprof_section() const {
    const std::lock_guard lock(state_->predictor_mutex);
    return state_->predictor->fprof_section();
}

}  // namespace fusionrt
