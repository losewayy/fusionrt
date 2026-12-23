#include "cuda_moe_window.h"
#include "fusionrt/cost_model.h"
#include "fusionrt/cuda_host_memory.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace fusionrt {

namespace {

constexpr size_t kAlign = 256;

size_t align_up(size_t bytes) { return detail::checked_align_up(bytes, kAlign); }

// Per-expert plane units and the aligned offsets of a `slots`-wide image. The
// layout matches the grouped-MMQ tensor views {slots, out, in} per projection.
size_t plane_layout(const CudaSparseMoELayer& layer, int slots,
                    std::array<size_t, 3>& offsets, std::array<size_t, 3>& units) {
    const std::array<const HostTensor*, 3> host{&layer.cpu_gate_up_w, &layer.cpu_up_w, &layer.cpu_down_w};
    size_t bytes = 0;
    for (size_t i = 0; i < host.size(); ++i) {
        const auto& d = host[i]->desc;
        if (!d.ndim || !d.shape[0]) { offsets[i] = 0; units[i] = 0; continue; }
        units[i] = d.nbytes() / static_cast<size_t>(d.shape[0]);
        offsets[i] = bytes;
        bytes += align_up(static_cast<size_t>(slots) * units[i]);
    }
    return bytes;
}

int host_first_expert(const CudaSparseMoELayer& layer) {
    const int borrowed = layer.borrowed_gate_up_w.data ? static_cast<int>(layer.borrowed_gate_up_w.shape[0]) : 0;
    return layer.expert_to_slot.empty() ? layer.cfg.gpu_resident_experts - borrowed : 0;
}

bool is_cold_expert(const CudaSparseMoELayer& layer, int expert, int host_first, int host_count) {
    const int experts = layer.cfg.num_experts;
    if (expert < host_first || expert - host_first >= host_count || expert >= experts) return false;
    return layer.expert_to_slot.empty() ? expert >= layer.cfg.gpu_resident_experts
                                        : layer.expert_to_slot[expert] < 0;
}

}  // namespace

int moe_stream_min_rows(const CostHardware& hw, size_t upload_bytes, size_t expert_stride,
                        int top_k, int minimum_rows) {
    const int floor = std::max(1, minimum_rows);
    if (expert_stride && top_k > 0 && hw.pcie_h2d_gbps > 0 && hw.cpu_q4_gemv_gbps > 0) {
        const double upload_ns = static_cast<double>(upload_bytes) / hw.pcie_h2d_gbps;
        const double per_row_cpu_ns = static_cast<double>(top_k) * expert_stride / hw.cpu_q4_gemv_gbps;
        // Require a 25% margin over the crossover so streaming strictly wins.
        const double rows = upload_ns * 1.25 / per_row_cpu_ns;
        if (rows < 65535.0) return std::max(floor, static_cast<int>(std::ceil(rows)));
    }
    return std::max(floor, 256);
}

CudaMoeWindow::CudaMoeWindow(CudaContext& ctx, const MoeWindowPlan& plan) : ctx_(ctx), plan_(plan) {}

CudaMoeWindow::~CudaMoeWindow() { retire(); }

void CudaMoeWindow::attach_slot_borrower(ElasticSlotBorrower* borrower, uint8_t* l1_slot_base,
                                         size_t l1_slot_bytes) {
    borrower_ = borrower;
    l1_slot_base_ = borrower ? l1_slot_base : nullptr;
    l1_slot_bytes_ = borrower ? l1_slot_bytes : 0;
}

bool CudaMoeWindow::borrowed_prefill_active() const {
    return borrower_ && borrower_->active() && l1_slot_base_ && l1_slot_bytes_;
}

void* CudaMoeWindow::borrowed_ring_base(int ring) const {
    if (!borrowed_prefill_active() || ring < 0 || ring >= ElasticSlotPlan::kRingCount) return nullptr;
    const auto& range = borrower_->plan().rings[ring];
    if (range.empty()) return nullptr;
    return l1_slot_base_ + static_cast<size_t>(range.begin) * l1_slot_bytes_;
}

size_t CudaMoeWindow::borrowed_ring_bytes(int ring) const {
    if (!borrowed_prefill_active() || ring < 0 || ring >= ElasticSlotPlan::kRingCount) return 0;
    return static_cast<size_t>(borrower_->plan().rings[ring].slots()) * l1_slot_bytes_;
}

CudaMoeWindow::PrefillWindows CudaMoeWindow::prefill_windows(bool allow_borrow) const {
    PrefillWindows windows;
    windows.count = std::max(1, plan_.windows);
    windows.bytes = ring_half_;
    // The double-buffered events only exist for a pool planned with two windows.
    const bool use_borrow = allow_borrow && plan_.windows >= 2;
    const size_t ring0 = use_borrow ? borrowed_ring_bytes(0) : 0;
    const size_t ring1 = use_borrow ? borrowed_ring_bytes(1) : 0;
    if (ring0 && ring1) {
        windows.count = ElasticSlotPlan::kRingCount;
        windows.bytes = std::min(ring0, ring1);
        windows.borrowed = true;
    }
    return windows;
}

uint8_t* CudaMoeWindow::prefill_window_base(int window, bool borrowed) const {
    if (borrowed) return static_cast<uint8_t*>(borrowed_ring_base(window));
    return static_cast<uint8_t*>(pool_.base()) + static_cast<size_t>(window) * ring_half_;
}

bool CudaMoeWindow::begin_prefill_borrow(int token_count, double borrow_fraction) {
    return borrower_ && borrower_->enter_prefill(token_count, borrow_fraction);
}

ElasticSlotBorrower::LeaveResult CudaMoeWindow::end_prefill_borrow() {
    if (!borrower_) return {};
    return borrower_->leave_prefill();
}

bool CudaMoeWindow::ensure_allocated(CudaContext& ctx) {
    if (disabled_) return false;
    if (allocated_) return true;
    driver_ = ctx.driver_context();
    const CudaDeviceGuard guard(driver_, std::nothrow);

    size_t pool_bytes = align_up(plan_.pool_bytes);
    int windows = std::max(1, plan_.windows);
    try {
        pool_.init(pool_bytes);
    } catch (const std::exception&) {
        // VRAM tighter than planned: fall back to a single half-size window.
        windows = 1;
        pool_bytes = align_up(pool_bytes / 2);
        try {
            pool_.init(pool_bytes);
        } catch (const std::exception&) {
            disabled_ = true;
            return false;
        }
    }
    pool_bytes = pool_.capacity();
    ring_half_ = pool_bytes / static_cast<size_t>(windows);
    ring_half_ -= ring_half_ % kAlign;
    plan_.pool_bytes = pool_bytes;
    plan_.windows = windows;

    if (cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking) != cudaSuccess) {
        copy_stream_ = nullptr;
        pool_.release();
        disabled_ = true;
        return false;
    }
    const auto stream = ctx.stream();
    for (int w = 0; w < windows; ++w) {
        FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&upload_done_[w], cudaEventDisableTiming));
        FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&compute_done_[w], cudaEventDisableTiming));
        FUSIONRT_CUDA_CHECK(cudaEventRecord(upload_done_[w], stream));
        FUSIONRT_CUDA_CHECK(cudaEventRecord(compute_done_[w], stream));
    }
    FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&decode_upload_done_, cudaEventDisableTiming));
    FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&decode_done_, cudaEventDisableTiming));
    FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&map_ready_, cudaEventDisableTiming));
    FUSIONRT_CUDA_CHECK(cudaEventRecord(decode_upload_done_, stream));
    FUSIONRT_CUDA_CHECK(cudaEventRecord(decode_done_, stream));
    FUSIONRT_CUDA_CHECK(cudaEventRecord(map_ready_, stream));
    events_recorded_ = true;
    allocated_ = true;
    return true;
}

void CudaMoeWindow::reset_pipeline() {
    if (copy_stream_) cudaStreamSynchronize(copy_stream_);
    pending_layer_ = -1;
    next_window_ = 0;
}

void CudaMoeWindow::enter_stream(CudaContext& ctx) {
    if (mode_ == Mode::Stream) return;
    const CudaDeviceGuard guard(driver_, std::nothrow);
    cudaStreamSynchronize(ctx.stream());
    reset_pipeline();
    resident_prepopulated_ = false;  // streaming overwrites the resident slices
    wait_resident_upload_ = false;
    mode_ = Mode::Stream;
}

void CudaMoeWindow::enter_resident(CudaContext& ctx) {
    if (mode_ == Mode::Resident) return;
    // The previous prefill window contents are gone; rebuild full hot residency
    // so Decode never leaves the cold slice empty or reads a stale map.
    populate_resident(ctx);
}

bool CudaMoeWindow::ensure_ring(CudaContext& ctx) {
    (void)ctx;
    if (ring_) return true;
    const CudaDeviceGuard guard(driver_, std::nothrow);
    const int windows = std::max(1, plan_.windows);
    if (cuda_host_alloc(reinterpret_cast<void**>(&ring_), ring_half_ * static_cast<size_t>(windows)) == cudaSuccess)
        return true;
    ring_ = nullptr;
    cudaGetLastError();
    if (windows > 1 && cuda_host_alloc(reinterpret_cast<void**>(&ring_), ring_half_) == cudaSuccess) {
        // Pinned host RAM is scarce: collapse to a single staging half and drop
        // double-buffering (prefetch_next checks plan_.windows < 2).
        plan_.windows = 1;
        return true;
    }
    ring_ = nullptr;
    cudaGetLastError();
    return false;
}

void CudaMoeWindow::release_registered(LayerState& state) {
    if (driver_) {
        const CudaDeviceGuard guard(driver_, std::nothrow);
        for (auto*& ptr : state.registered_ptrs_) {
            if (ptr) { (void)cuda_host_unregister(const_cast<void*>(ptr)); ptr = nullptr; }
        }
        if (state.pinned_map) { cuda_host_free(state.pinned_map); state.pinned_map = nullptr; }
        (void)cudaGetLastError();
    } else {
        for (auto*& ptr : state.registered_ptrs_) ptr = nullptr;
        state.pinned_map = nullptr;
    }
    if (state.registered_bytes <= registered_bytes_) registered_bytes_ -= state.registered_bytes;
    else registered_bytes_ = 0;
    state.registered_bytes = 0;
    state.host_registered = false;
    state.pinned_map_slots = -1;
}

bool CudaMoeWindow::register_host(LayerState& state, const CudaSparseMoELayer& layer) {
    const CudaDeviceGuard guard(driver_, std::nothrow);
    const std::array<const HostTensor*, 3> host{&layer.cpu_gate_up_w, &layer.cpu_up_w, &layer.cpu_down_w};
    if (!max_register_bytes_) {
        const size_t avail = query_host_available_memory_bytes();
        const auto pin_usage = cuda_pinned_host_usage();
        const size_t pin_headroom = pin_usage.limit_bytes > pin_usage.reserved_bytes
            ? (pin_usage.limit_bytes - pin_usage.reserved_bytes) : 0;
        constexpr size_t kStagingReserve = size_t{512} << 20;
        const size_t usable_pins = pin_headroom > kStagingReserve ? (pin_headroom - kStagingReserve) : 0;
        const size_t ram_cap = avail ? (avail / 2) : (size_t{2} << 30);
        max_register_bytes_ = std::min(ram_cap, usable_pins);
    }
    size_t layer_bytes = 0;
    for (const auto* ht : host) layer_bytes += ht->bytes().size();
    if (!layer_bytes || layer_bytes > max_register_bytes_ || registered_bytes_ + layer_bytes > max_register_bytes_)
        return false;
    for (size_t i = 0; i < host.size(); ++i) {
        const auto bytes = host[i]->bytes();
        if (bytes.empty()) continue;
        const void* ptr = bytes.data();
        if (cuda_host_register(const_cast<void*>(ptr), bytes.size(), cudaHostRegisterReadOnly) != cudaSuccess) {
            (void)cudaGetLastError();
            release_registered(state);
            return false;
        }
        state.registered_ptrs_[i] = ptr;
    }
    const size_t map_bytes = align_up(static_cast<size_t>(layer.cfg.num_experts) * sizeof(int32_t));
    int32_t* map = nullptr;
    if (cuda_host_alloc(reinterpret_cast<void**>(&map), map_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        release_registered(state);
        return false;
    }
    std::memset(map, 0xFF, map_bytes);
    state.pinned_map = map;
    state.pinned_map_slots = -1;
    state.registered_bytes = layer_bytes;
    registered_bytes_ += layer_bytes;
    state.host_registered = true;
    return true;
}

void CudaMoeWindow::fill_pinned_map(LayerState& state, std::span<const int> selected) {
    if (!state.pinned_map) return;
    const int E = state.layer->cfg.num_experts;
    const size_t map_bytes = align_up(static_cast<size_t>(E) * sizeof(int32_t));
    const int slots = static_cast<int>(selected.size());
    if (state.pinned_map_slots == slots) return;
    // The map image only changes when the slot count changes; drain the copy
    // stream once so no in-flight DMA still reads the buffer being rewritten.
    if (copy_stream_) cudaStreamSynchronize(copy_stream_);
    std::memset(state.pinned_map, 0xFF, map_bytes);
    for (int s = 0; s < slots; ++s) state.pinned_map[selected[s]] = s;
    state.pinned_map_slots = slots;
}

void CudaMoeWindow::enqueue_zero_copy_upload(CudaContext& ctx, LayerState& state,
                                             const CudaSparseMoELayer& layer, int slots, int window,
                                             bool borrowed) {
    (void)ctx;
    const CudaDeviceGuard guard(driver_, std::nothrow);
    const int E = layer.cfg.num_experts;
    const size_t map_bytes = align_up(static_cast<size_t>(E) * sizeof(int32_t));
    const std::array<const HostTensor*, 3> host{&layer.cpu_gate_up_w, &layer.cpu_up_w, &layer.cpu_down_w};
    std::array<size_t, 3> offsets{}, units{};
    plane_layout(layer, slots, offsets, units);
    auto* device = prefill_window_base(window, borrowed);
    // Wait for the window's previous compute, then DMA the map and three planes
    // straight from the read-only pinned host tensors.
    FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, compute_done_[window], 0));
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(device, state.pinned_map, map_bytes, cudaMemcpyHostToDevice, copy_stream_));
    for (size_t i = 0; i < host.size(); ++i) {
        if (!units[i]) continue;
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(device + map_bytes + offsets[i], host[i]->bytes().data(),
            static_cast<size_t>(slots) * units[i], cudaMemcpyHostToDevice, copy_stream_));
    }
    FUSIONRT_CUDA_CHECK(cudaEventRecord(upload_done_[window], copy_stream_));
}

void CudaMoeWindow::populate_resident(CudaContext& ctx) {
    const CudaDeviceGuard guard(driver_, std::nothrow);
    const auto stream = ctx.stream();
    cudaStreamSynchronize(stream);
    reset_pipeline();
    if (copy_stream_) {
        bool any = false;
        for (auto& [index, state] : layers_) {
            if (state.capacity <= 0 || !state.map.data) continue;
            auto selected = cold_selection(*state.layer, state.capacity);
            const int E = state.layer->cfg.num_experts;
            const size_t map_bytes = align_up(static_cast<size_t>(E) * sizeof(int32_t));
            std::fill(state.slot_to_expert.begin(), state.slot_to_expert.end(), -1);
            std::fill(state.expert_to_slot.begin(), state.expert_to_slot.end(), -1);
            std::fill(state.last_use.begin(), state.last_use.end(), 0);
            std::array<size_t, 3> offsets{}, units{};
            plane_layout(*state.layer, state.capacity, offsets, units);
            const std::array<const HostTensor*, 3> host{
                &state.layer->cpu_gate_up_w, &state.layer->cpu_up_w, &state.layer->cpu_down_w};
            auto* slice = static_cast<uint8_t*>(state.map.data);
            const int host_first = host_first_expert(*state.layer);
            const int n_sel = static_cast<int>(selected.size());
            bool contiguous = n_sel > 0;
            for (int s = 0; s < n_sel; ++s) {
                const int expert = selected[s];
                state.slot_to_expert[s] = expert;
                state.expert_to_slot[expert] = s;
                state.last_use[s] = ++clock_;
                if (expert != host_first + s) contiguous = false;
            }
            if (contiguous && state.host_registered && state.pinned_map) {
                fill_pinned_map(state, selected);
                for (size_t i = 0; i < host.size(); ++i) {
                    if (!units[i]) continue;
                    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                        slice + map_bytes + offsets[i],
                        host[i]->bytes().data(),
                        static_cast<size_t>(n_sel) * units[i],
                        cudaMemcpyHostToDevice, copy_stream_));
                }
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(state.map.data, state.pinned_map,
                    map_bytes, cudaMemcpyHostToDevice, copy_stream_));
            } else if (contiguous) {
                for (size_t i = 0; i < host.size(); ++i) {
                    if (!units[i]) continue;
                    FUSIONRT_CUDA_CHECK(cudaMemcpy(
                        slice + map_bytes + offsets[i],
                        host[i]->bytes().data(),
                        static_cast<size_t>(n_sel) * units[i],
                        cudaMemcpyHostToDevice));
                }
                FUSIONRT_CUDA_CHECK(cudaMemcpy(state.map.data, state.expert_to_slot.data(),
                    static_cast<size_t>(E) * sizeof(int32_t), cudaMemcpyHostToDevice));
            } else {
                for (int s = 0; s < n_sel; ++s) {
                    const int expert = selected[s];
                    for (size_t i = 0; i < host.size(); ++i) {
                        if (!units[i]) continue;
                        FUSIONRT_CUDA_CHECK(cudaMemcpy(
                            slice + map_bytes + offsets[i] + static_cast<size_t>(s) * units[i],
                            host[i]->bytes().data() + static_cast<size_t>(expert - host_first) * units[i], units[i],
                            cudaMemcpyHostToDevice));
                    }
                }
                FUSIONRT_CUDA_CHECK(cudaMemcpy(state.map.data, state.expert_to_slot.data(),
                    static_cast<size_t>(E) * sizeof(int32_t), cudaMemcpyHostToDevice));
            }
            any = true;
        }
        if (any) {
            FUSIONRT_CUDA_CHECK(cudaEventRecord(map_ready_, copy_stream_));
            FUSIONRT_CUDA_CHECK(cudaEventRecord(decode_upload_done_, copy_stream_));
            resident_prepopulated_ = true;
            wait_resident_upload_ = true;
        }
    }
    mode_ = Mode::Resident;
}

void CudaMoeWindow::register_layers(CudaContext& ctx, std::span<const CudaSparseMoELayer> layers) {
    if (disabled_ || !plan_.pool_bytes) return;
    if (!ensure_allocated(ctx)) return;
    const CudaDeviceGuard guard(driver_, std::nothrow);
    for (const auto& layer : layers) {
        const int experts = layer.cfg.num_experts;
        bool cold = false;
        if (layer.expert_to_slot.empty()) {
            cold = layer.cfg.gpu_resident_experts < experts;
        } else {
            for (int e = 0; e < experts; ++e)
                if (layer.expert_to_slot[e] < 0) { cold = true; break; }
        }
        if (cold) register_layer(ctx, layer);
    }
    if (mode_ == Mode::Resident) populate_resident(ctx);
}

CudaMoeWindow::LayerState& CudaMoeWindow::register_layer(CudaContext& ctx, const CudaSparseMoELayer& layer) {
    const int key = layer.model_layer_index;
    auto it = layers_.find(key);
    if (it != layers_.end()) return it->second;
    LayerState state;
    state.layer = &layer;
    state.ordinal = static_cast<int>(layers_.size());
    const int minimum = cuda_mmq_prefill_min_rows(ctx);
    state.stride = streamed_expert_stride(layer, ctx, minimum, minimum);
    const int experts = layer.cfg.num_experts;
    state.expert_to_slot.assign(experts, -1);
    if (state.stride && plan_.layer_count > 0 && state.ordinal < plan_.layer_count) {
        // Prefix-fill resident slices in layer order so early cold layers become
        // 100% GPU-resident during Decode (eliminating per-layer CPU dispatch &
        // D2H sync overhead, matching select_moe_placement's prefix_boundary optimum).
        const int host_first = host_first_expert(layer);
        const int host_count = static_cast<int>(layer.cpu_down_w.desc.shape[0]);
        int total_cold = 0;
        for (int e = 0; e < experts; ++e)
            if (is_cold_expert(layer, e, host_first, host_count)) ++total_cold;
        const size_t map_bytes = align_up(static_cast<size_t>(experts) * sizeof(int32_t));
        const size_t begin = align_up(resident_cursor_);
        const size_t remaining = plan_.pool_bytes > begin + map_bytes ? plan_.pool_bytes - begin - map_bytes : 0;
        const size_t fit = std::min<size_t>(static_cast<size_t>(total_cold), remaining / state.stride);
        state.capacity = static_cast<int>(std::min<size_t>(fit, INT_MAX));
        state.fully_resident = total_cold > 0 && state.capacity >= total_cold;
        if (state.capacity > 0) {
            auto* base = static_cast<uint8_t*>(pool_.base()) + begin;
            state.map = Tensor::make_contiguous({experts}, DType::I32, Backend::CUDA);
            state.map.data = base;
            std::array<size_t, 3> offsets{}, units{};
            const size_t planes_bytes = plane_layout(layer, state.capacity, offsets, units);
            const std::array<const HostTensor*, 3> host{&layer.cpu_gate_up_w, &layer.cpu_up_w, &layer.cpu_down_w};
            std::array<Tensor*, 3> views{&state.gate, &state.up, &state.down};
            for (size_t i = 0; i < host.size(); ++i) {
                const auto& d = host[i]->desc;
                if (!d.ndim) continue;
                *views[i] = Tensor::make_contiguous({state.capacity, d.shape[1], d.shape[2]}, d.dtype, Backend::CUDA);
                views[i]->data = base + map_bytes + offsets[i];
            }
            resident_cursor_ = align_up(begin + map_bytes + planes_bytes);
            state.slot_to_expert.assign(state.capacity, -1);
            state.last_use.assign(state.capacity, 0);
        }
    }
    // Contiguous cold experts can be pinned read-only for direct window DMA; the
    // overflow-safe strided/mapped layouts keep the memcpy-staged ring path.
    if (state.stride && layer.expert_to_slot.empty()) register_host(state, layer);
    return layers_.emplace(key, std::move(state)).first->second;
}

std::vector<int> CudaMoeWindow::cold_selection(const CudaSparseMoELayer& layer, int slots) const {
    std::vector<int> selected;
    if (slots <= 0) return selected;
    const int host_first = host_first_expert(layer);
    const int host_count = static_cast<int>(layer.cpu_down_w.desc.shape[0]);
    for (int e = 0; e < layer.cfg.num_experts && static_cast<int>(selected.size()) < slots; ++e)
        if (is_cold_expert(layer, e, host_first, host_count)) selected.push_back(e);
    return selected;
}

void CudaMoeWindow::fill_stream_packet(CudaContext& ctx, const CudaSparseMoELayer& layer,
                                       std::span<const int> experts, uint8_t* ring, int32_t* host_map) {
    const int e_count = layer.cfg.num_experts;
    const size_t map_bytes = align_up(static_cast<size_t>(e_count) * sizeof(int32_t));
    const int slots = static_cast<int>(experts.size());
    std::array<size_t, 3> offsets{}, units{};
    plane_layout(layer, slots, offsets, units);
    auto* ring_map = reinterpret_cast<int32_t*>(ring);
    std::fill_n(ring_map, map_bytes / sizeof(int32_t), -1);
    if (host_map) std::fill_n(host_map, e_count, -1);
    const int host_first = host_first_expert(layer);
    const std::array<const HostTensor*, 3> host{&layer.cpu_gate_up_w, &layer.cpu_up_w, &layer.cpu_down_w};
    // Map entries are tiny and written once; the weight planes are the 851 MiB
    // cold set, so copy them across the CPU worker pool instead of one thread.
    for (int slot = 0; slot < slots; ++slot) {
        ring_map[experts[slot]] = slot;
        if (host_map) host_map[experts[slot]] = slot;
    }
    ctx.cpu_workers().run(slots, [&](int64_t begin, int64_t end) {
        for (int64_t slot = begin; slot < end; ++slot) {
            const auto expert = static_cast<size_t>(experts[slot] - host_first);
            for (size_t i = 0; i < host.size(); ++i) {
                if (!units[i]) continue;
                std::memcpy(ring + map_bytes + offsets[i] + static_cast<size_t>(slot) * units[i],
                    host[i]->bytes().data() + expert * units[i], units[i]);
            }
        }
    });
}

void CudaMoeWindow::enqueue_stream_upload(CudaContext& ctx, int window, size_t bytes, bool borrowed) {
    (void)ctx;
    auto* device = prefill_window_base(window, borrowed);
    // The window's previous compute must finish before the copy stream overwrites it.
    FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, compute_done_[window], 0));
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(device, ring_ + static_cast<size_t>(window) * ring_half_,
                                        bytes, cudaMemcpyHostToDevice, copy_stream_));
    FUSIONRT_CUDA_CHECK(cudaEventRecord(upload_done_[window], copy_stream_));
}

bool CudaMoeWindow::prefetch_next(CudaContext& ctx, int moe_index) {
    if (plan_.windows < 2 || !allocated_) return false;
    auto it = layers_.upper_bound(moe_index);
    if (it == layers_.end()) it = layers_.begin();
    if (it == layers_.end() || it->first == moe_index || !it->second.stride) return false;
    auto& next = it->second;
    const size_t map_bytes = align_up(static_cast<size_t>(next.layer->cfg.num_experts) * sizeof(int32_t));
    const int host_first = host_first_expert(*next.layer);
    const auto contiguous = [&](std::span<const int> picked) {
        for (int s = 0; s < static_cast<int>(picked.size()); ++s)
            if (picked[s] != host_first + s) return false;
        return true;
    };
    const bool zero_copy_host = next.host_registered && next.pinned_map;
    auto windows = prefill_windows(zero_copy_host);
    if (windows.bytes <= map_bytes) return false;
    auto selected = cold_selection(*next.layer, static_cast<int>((windows.bytes - map_bytes) / next.stride));
    if (selected.empty()) return false;
    bool zero_copy = zero_copy_host && contiguous(selected);
    if (zero_copy_host && !zero_copy) {
        // Borrowed rings serve zero-copy DMA only; fall back to the pool halves.
        windows = prefill_windows(false);
        if (windows.bytes <= map_bytes) return false;
        selected = cold_selection(*next.layer, static_cast<int>((windows.bytes - map_bytes) / next.stride));
        if (selected.empty()) return false;
        zero_copy = contiguous(selected);
    }
    if (windows.count < 2) return false;
    if (!zero_copy && !ensure_ring(ctx)) return false;
    if (!windows.borrowed) windows.count = std::min(windows.count, std::max(1, plan_.windows));
    const int window = next_window_ % std::max(1, windows.count);
    if (zero_copy) {
        // Zero-copy DMA needs no CPU-side buffer, so never block on upload_done_.
        fill_pinned_map(next, selected);
        enqueue_zero_copy_upload(ctx, next, *next.layer, static_cast<int>(selected.size()), window, windows.borrowed);
    } else {
        std::array<size_t, 3> offsets{}, units{};
        const size_t bytes = map_bytes + plane_layout(*next.layer, static_cast<int>(selected.size()), offsets, units);
        // Ring half reuse: wait for the previous upload out of this half to drain.
        FUSIONRT_CUDA_CHECK(cudaEventSynchronize(upload_done_[window]));
        fill_stream_packet(ctx, *next.layer, selected, ring_ + static_cast<size_t>(window) * ring_half_, nullptr);
        enqueue_stream_upload(ctx, window, bytes, windows.borrowed);
    }
    pending_layer_ = it->first;
    return true;
}

bool CudaMoeWindow::can_stream_full_layer(CudaContext& ctx, const CudaSparseMoELayer& layer,
                                          int M, int minimum_rows, bool add_to_output) {
    if (!enabled() || ctx.moe_route_trace) return false;
    cudaStreamCaptureStatus capture;
    FUSIONRT_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone) return false;
    if (!ensure_allocated(ctx)) return false;
    auto& state = register_layer(ctx, layer);
    const int H = layer.cfg.hidden_size, I = layer.cfg.intermediate_size;
    const int E = layer.cfg.num_experts, K = layer.cfg.top_k;
    const size_t map_bytes = align_up(static_cast<size_t>(E) * sizeof(int32_t));
    if (!state.stride) return false;
    const int host_first = host_first_expert(layer);
    const int host_count = static_cast<int>(layer.cpu_down_w.desc.shape[0]);
    int total_cold = 0;
    bool contiguous = true;
    for (int e = 0; e < E; ++e) {
        if (!is_cold_expert(layer, e, host_first, host_count)) continue;
        if (e != host_first + total_cold) contiguous = false;
        ++total_cold;
    }
    if (total_cold <= 0) return false;
    const bool zero_copy = state.host_registered && state.pinned_map && contiguous;
    const auto windows = prefill_windows(zero_copy);
    if (windows.bytes <= map_bytes) return false;
    const int max_slots = static_cast<int>((windows.bytes - map_bytes) / state.stride);
    if (max_slots < total_cold) return false;
    const int min_rows = moe_stream_min_rows(ctx.cost_hardware(), windows.bytes, state.stride, K, minimum_rows);
    if (M < min_rows) return false;

    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();
    if (add_to_output) {
        const size_t out_bytes = static_cast<size_t>(M) * H * sizeof(float);
        const size_t start = align_up(arena.used());
        if (start > arena.capacity() || out_bytes > arena.capacity() - start) return false;
        (void)arena.alloc(out_bytes);
    }
    int batch = M;
    while (batch >= minimum_rows && !cuda_ops::moe_grouped_mmq_fits(arena, batch, H, I, K, total_cold)) batch /= 2;
    if (batch < minimum_rows) return false;
    if (!zero_copy && !ensure_ring(ctx)) return false;
    return true;
}

bool CudaMoeWindow::stream_layer(CudaContext& ctx, const CudaSparseMoELayer& layer, int M, int minimum_rows,
                                 std::span<const int32_t> ids, int32_t* host_map, const float* x,
                                 const int32_t* device_ids, const float* weights, float* output,
                                 bool add_to_output, MoeTraceWork* trace) {
    if (!enabled() || ctx.moe_route_trace) return false;
    cudaStreamCaptureStatus capture;
    FUSIONRT_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone) return false;
    if (!ensure_allocated(ctx)) return false;
    auto& state = register_layer(ctx, layer);
    const int H = layer.cfg.hidden_size, I = layer.cfg.intermediate_size;
    const int E = layer.cfg.num_experts, K = layer.cfg.top_k;
    const size_t map_bytes = align_up(static_cast<size_t>(E) * sizeof(int32_t));
    const auto decline = [&]() {
        if (pending_layer_ == layer.model_layer_index) reset_pipeline();
        return false;
    };
    if (!state.stride) return decline();
    const int host_first = host_first_expert(layer);
    const bool zero_copy_host = state.host_registered && state.pinned_map;
    const auto contiguous = [&](std::span<const int> picked) {
        for (int s = 0; s < static_cast<int>(picked.size()); ++s)
            if (picked[s] != host_first + s) return false;
        return true;
    };
    // Borrowed L1 rings serve zero-copy DMA only; if the host tensor layout is
    // strided, retry with the private pool halves used by the memcpy staging.
    auto windows = prefill_windows(zero_copy_host);
    if (windows.bytes <= map_bytes) return decline();
    auto selected = cold_selection(layer, static_cast<int>((windows.bytes - map_bytes) / state.stride));
    if (selected.empty()) return decline();
    bool zero_copy = zero_copy_host && contiguous(selected);
    if (zero_copy_host && !zero_copy) {
        windows = prefill_windows(false);
        if (windows.bytes <= map_bytes) return decline();
        selected = cold_selection(layer, static_cast<int>((windows.bytes - map_bytes) / state.stride));
        if (selected.empty()) return decline();
        zero_copy = contiguous(selected);
    }
    const int min_rows = moe_stream_min_rows(ctx.cost_hardware(), windows.bytes, state.stride, K, minimum_rows);
    if (M < min_rows) return decline();
    const int slots = static_cast<int>(selected.size());

    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();
    float* acc = nullptr;
    if (add_to_output) {
        const size_t out_bytes = static_cast<size_t>(M) * H * sizeof(float);
        const size_t start = align_up(arena.used());
        if (start > arena.capacity() || out_bytes > arena.capacity() - start) return decline();
        acc = static_cast<float*>(arena.alloc(out_bytes));
    }
    int batch = M;
    while (batch >= minimum_rows && !cuda_ops::moe_grouped_mmq_fits(arena, batch, H, I, K, slots)) batch /= 2;
    if (batch < minimum_rows) return decline();

    if (mode_ != Mode::Stream) enter_stream(ctx);
    if (!zero_copy && !ensure_ring(ctx)) return decline();
    // A failed double-half pinned allocation collapses the pool to one window.
    if (!windows.borrowed) windows.count = std::min(windows.count, std::max(1, plan_.windows));
    const int window = next_window_ % std::max(1, windows.count);
    std::array<size_t, 3> offsets{}, units{};
    const size_t bytes = map_bytes + plane_layout(layer, slots, offsets, units);
    // host_map always reflects this call's deterministic selection when provided.
    if (host_map) {
        std::fill_n(host_map, E, -1);
        for (int slot = 0; slot < slots; ++slot) host_map[selected[slot]] = slot;
    }
    if (pending_layer_ == layer.model_layer_index) {
        pending_layer_ = -1;  // upload already enqueued by the previous prefetch
    } else if (zero_copy) {
        if (pending_layer_ >= 0) reset_pipeline();
        fill_pinned_map(state, selected);
        enqueue_zero_copy_upload(ctx, state, layer, slots, window, windows.borrowed);
    } else {
        if (pending_layer_ >= 0) reset_pipeline();
        FUSIONRT_CUDA_CHECK(cudaEventSynchronize(upload_done_[window]));
        fill_stream_packet(ctx, layer, selected, ring_ + static_cast<size_t>(window) * ring_half_, host_map);
        enqueue_stream_upload(ctx, window, bytes, windows.borrowed);
    }
    const auto stream = ctx.stream();
    FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(stream, upload_done_[window], 0));
    auto* device = prefill_window_base(window, windows.borrowed);
    const std::array<const HostTensor*, 3> host{&layer.cpu_gate_up_w, &layer.cpu_up_w, &layer.cpu_down_w};
    std::array<Tensor, 3> gpu{};
    for (size_t i = 0; i < host.size(); ++i) {
        const auto& d = host[i]->desc;
        if (!d.ndim) continue;
        gpu[i] = Tensor::make_contiguous({slots, d.shape[1], d.shape[2]}, d.dtype, Backend::CUDA);
        gpu[i].data = device + map_bytes + offsets[i];
    }
    float* dst = add_to_output ? acc : output;
    const auto launch = [&](int begin, int count) {
        const auto row = static_cast<size_t>(begin);
        return cuda_ops::moe_grouped_mmq_f32(x + row * H, device_ids + row * K, weights + row * K,
            reinterpret_cast<int32_t*>(device), gpu[0], gpu[1], gpu[2], dst + row * H,
            count, H, I, K, E, layer.geglu, arena, stream, 0);
    };
    if (!launch(0, batch)) throw std::logic_error("Preflighted MoE window workspace no longer fits");
    for (int begin = batch; begin < M; begin += batch)
        if (!launch(begin, std::min(batch, M - begin)))
            throw std::logic_error("Grouped MoE window tail exceeds its batch scratch");
    if (add_to_output) cuda_ops::add_residual_f32(output, acc, output, M * H, stream);
    FUSIONRT_CUDA_CHECK(cudaEventRecord(compute_done_[window], stream));
    next_window_ = (window + 1) % std::max(1, windows.count);
    prefetch_next(ctx, layer.model_layer_index);

    if (trace) {
        trace->pcie_h2d_bytes += bytes;
        trace->gpu_bytes += bytes - map_bytes + (add_to_output ? 3LL * M * H * sizeof(float) : 0);
        if (!ids.empty()) {
            int64_t routes = 0;
            std::vector<int> counts(E, 0);
            for (int expert : ids) if (expert >= 0 && expert < E) ++counts[expert];
            for (int expert : selected) routes += counts[expert];
            trace->streamed_routes += routes;
            trace->gpu_bytes += routes * ((7LL * H + 4LL * I) * sizeof(float) +
                2 * (row_nbytes(DType::Q8_1, H) + row_nbytes(DType::Q8_1, I)));
        }
    }
    return true;
}

int CudaMoeWindow::admit_experts(CudaContext& ctx, LayerState& state, const CudaSparseMoELayer& layer,
                                 std::span<const int32_t> ids, std::span<const float> route_weights,
                                 MoeTraceWork* trace) {
    const int E = layer.cfg.num_experts, K = layer.cfg.top_k;
    const int host_first = host_first_expert(layer);
    const int host_count = static_cast<int>(layer.cpu_down_w.desc.shape[0]);
    const size_t stride = state.stride;
    // Distinct routed cold experts that are not cached, with their route weight sum.
    std::vector<std::pair<double, int>> misses;
    int replaceable = state.capacity;
    for (int k = 0; k < K; ++k) {
        const int e = ids[k];
        if (e < 0 || e >= E || !is_cold_expert(layer, e, host_first, host_count)) continue;
        if (state.expert_to_slot[e] >= 0) {
            // A hit occupies one protected slot, even for duplicate routes.
            const auto previous = ids.first(static_cast<size_t>(k));
            if (std::find(previous.begin(), previous.end(), e) == previous.end()) --replaceable;
            continue;
        }
        const double w = route_weights[k];
        auto found = std::find_if(misses.begin(), misses.end(), [&](const auto& m) { return m.second == e; });
        if (found != misses.end()) found->first += w;
        else misses.emplace_back(w, e);
    }
    if (misses.empty() || replaceable <= 0) return 0;
    std::array<size_t, 3> offsets{}, units{}, boff{};
    plane_layout(layer, state.capacity, offsets, units);
    const int admit = select_moe_pcie_count(ctx.cost_hardware(), static_cast<int>(misses.size()),
        replaceable, units, static_cast<size_t>(E) * sizeof(int32_t), ctx.moe_pcie_frac(),
        ctx.device_profile().pcie_h2d_latency_us);
    if (admit <= 0) return 0;
    std::partial_sort(misses.begin(), misses.begin() + admit, misses.end(), std::greater{});
    misses.resize(admit);

    // Grow the pinned bounce ring to this layer's stride. Each bounce slot holds
    // one expert's three projections packed at per-expert aligned offsets.
    const CudaDeviceGuard guard(driver_, std::nothrow);
    if (stride > bounce_stride_) {
        if (copy_stream_) cudaStreamSynchronize(copy_stream_);
        if (bounce_) { cuda_host_free(bounce_); bounce_ = nullptr; }
        for (auto& ev : bounce_ready_) if (ev) { cudaEventDestroy(ev); ev = nullptr; }
        if (cuda_host_alloc(reinterpret_cast<void**>(&bounce_), stride * bounce_ready_.size()) != cudaSuccess) {
            bounce_ = nullptr;
            bounce_stride_ = 0;
            (void)cudaGetLastError();
            return 0;
        }
        bounce_stride_ = stride;
        for (auto& ev : bounce_ready_) {
            FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
            FUSIONRT_CUDA_CHECK(cudaEventRecord(ev, ctx.stream()));
        }
        bounce_cursor_ = 0;
    }
    // Current routes must not be evicted out from under this token's compute.
    const auto in_routes = [&](int e) { return std::find(ids.begin(), ids.end(), e) != ids.end(); };
    const std::array<const HostTensor*, 3> host{&layer.cpu_gate_up_w, &layer.cpu_up_w, &layer.cpu_down_w};
    size_t bcur = 0;
    for (size_t i = 0; i < units.size(); ++i) { boff[i] = bcur; bcur += align_up(units[i]); }
    auto* slice = static_cast<uint8_t*>(state.map.data);
    const size_t slice_map_bytes = align_up(static_cast<size_t>(E) * sizeof(int32_t));
    int admitted = 0;
    // The previous token's gemv must finish reading the slices before overwrite.
    FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, decode_done_, 0));
    for (const auto& [weight, expert] : misses) {
        int slot = -1;
        for (int s = 0; s < state.capacity; ++s)
            if (state.slot_to_expert[s] < 0) { slot = s; break; }
        if (slot < 0) {
            uint64_t oldest = UINT64_MAX;
            for (int s = 0; s < state.capacity; ++s) {
                const int e = state.slot_to_expert[s];
                if (e >= 0 && !in_routes(e) && state.last_use[s] < oldest) { oldest = state.last_use[s]; slot = s; }
            }
        }
        if (slot < 0) break;
        const int bounce = bounce_cursor_;
        bounce_cursor_ = (bounce + 1) % static_cast<int>(bounce_ready_.size());
        FUSIONRT_CUDA_CHECK(cudaEventSynchronize(bounce_ready_[bounce]));
        // Each event protects a physical slot. Using the current layer's
        // smaller stride here could overlap a wider layer's in-flight DMA.
        auto* staging = bounce_ + static_cast<size_t>(bounce) * bounce_stride_;
        for (size_t i = 0; i < host.size(); ++i) {
            if (!units[i]) continue;
            std::memcpy(staging + boff[i],
                host[i]->bytes().data() + static_cast<size_t>(expert - host_first) * units[i], units[i]);
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(slice + slice_map_bytes + offsets[i] + static_cast<size_t>(slot) * units[i],
                staging + boff[i], units[i], cudaMemcpyHostToDevice, copy_stream_));
            if (trace) trace->pcie_h2d_bytes += static_cast<int64_t>(units[i]);
        }
        FUSIONRT_CUDA_CHECK(cudaEventRecord(bounce_ready_[bounce], copy_stream_));
        if (state.slot_to_expert[slot] >= 0) state.expert_to_slot[state.slot_to_expert[slot]] = -1;
        state.slot_to_expert[slot] = expert;
        state.expert_to_slot[expert] = slot;
        state.last_use[slot] = ++clock_;
        ++admitted;
    }
    return admitted;
}

bool CudaMoeWindow::decode_layer(CudaContext& ctx, const CudaSparseMoELayer& layer,
                                 std::span<const int32_t> ids, std::span<const float> route_weights,
                                 int32_t* host_map, const float* x, const int32_t* device_ids,
                                 const float* weights, float* output, bool add_to_output, MoeTraceWork* trace) {
    if (!enabled() || ctx.moe_route_trace) return false;
    cudaStreamCaptureStatus capture;
    FUSIONRT_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone) return false;
    if (!ensure_allocated(ctx)) return false;
    auto& state = register_layer(ctx, layer);
    const int H = layer.cfg.hidden_size, I = layer.cfg.intermediate_size;
    const int E = layer.cfg.num_experts, K = layer.cfg.top_k;
    if (!state.stride || state.capacity <= 0 || !state.map.data) return false;
    if (mode_ != Mode::Resident) enter_resident(ctx);
    // Allocate staging before mutating either side of the mapping. Under pin
    // pressure even an eviction must remain pending for the next attempt.
    const size_t map_bytes = static_cast<size_t>(E) * sizeof(int32_t);
    if (align_up(map_bytes) > map_bounce_bytes_) {
        if (copy_stream_) cudaStreamSynchronize(copy_stream_);
        if (map_bounce_) cuda_host_free(map_bounce_);
        map_bounce_ = nullptr;
        map_bounce_bytes_ = 0;
        if (cuda_host_alloc(reinterpret_cast<void**>(&map_bounce_), align_up(map_bytes)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        map_bounce_bytes_ = align_up(map_bytes);
    }
    const int host_first = host_first_expert(layer);
    const int host_count = static_cast<int>(layer.cpu_down_w.desc.shape[0]);
    // Evict experts promoted into the fixed pool so they are never double-counted.
    bool map_changed = false;
    for (int s = 0; s < state.capacity; ++s) {
        const int e = state.slot_to_expert[s];
        if (e >= 0 && !is_cold_expert(layer, e, host_first, host_count)) {
            state.slot_to_expert[s] = -1;
            state.expert_to_slot[e] = -1;
            state.last_use[s] = 0;
            map_changed = true;
        }
    }
    const int admitted = admit_experts(ctx, state, layer, ids, route_weights, trace);
    int gpu_routes = 0;
    for (int k = 0; k < K; ++k) {
        const int e = ids[k];
        if (e >= 0 && e < E && state.expert_to_slot[e] >= 0) {
            ++gpu_routes;
            state.last_use[state.expert_to_slot[e]] = ++clock_;
        }
    }
    std::copy_n(state.expert_to_slot.begin(), E, host_map);
    // Publish the device map whenever residency changed (admission or eviction of
    // a promoted expert), so the gemv and the fixed pool never double-count.
    const bool publish = map_changed || admitted > 0;
    if (publish) {
        // The previous gemv reads the device map; drain it before the rewrite.
        FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, decode_done_, 0));
        FUSIONRT_CUDA_CHECK(cudaEventSynchronize(map_ready_));
        std::memcpy(map_bounce_, state.expert_to_slot.data(), map_bytes);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(state.map.data, map_bounce_, map_bytes,
                                            cudaMemcpyHostToDevice, copy_stream_));
        FUSIONRT_CUDA_CHECK(cudaEventRecord(map_ready_, copy_stream_));
        FUSIONRT_CUDA_CHECK(cudaEventRecord(decode_upload_done_, copy_stream_));
        // An eviction-only update may have no GPU route this token. The first
        // later consumer must still wait for the revised device map.
        wait_resident_upload_ = true;
        if (trace) trace->pcie_h2d_bytes += static_cast<int64_t>(map_bytes);
    }
    if (gpu_routes == 0) return false;
    const auto stream = ctx.stream();
    if (wait_resident_upload_) {
        FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(stream, decode_upload_done_, 0));
        wait_resident_upload_ = false;
    }
    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();
    Tensor scratch_inter = cuda_scratch(ctx, {K, I});
    float* dst = output;
    Tensor tail;
    if (add_to_output) {
        tail = cuda_scratch(ctx, {1, H});
        dst = tail.ptr<float>();
    }
    cuda_ops::moe_indexed_swiglu_gemv(x, device_ids, state.gate.ptr(), state.gate.dtype,
        state.up.data ? state.up.ptr() : nullptr, state.up.dtype, state.down.ptr(), state.down.dtype,
        weights, dst, scratch_inter.ptr<float>(), H, I, K, state.capacity, stream, 0, layer.geglu,
        nullptr, nullptr, state.map.ptr<int32_t>(), 1, &arena);
    if (add_to_output) cuda_ops::add_residual_f32(output, dst, output, H, stream);
    FUSIONRT_CUDA_CHECK(cudaEventRecord(decode_done_, stream));
    if (trace) {
        trace->streamed_routes += gpu_routes;
        const int64_t per_expert = (state.gate.nbytes() + state.up.nbytes() + state.down.nbytes()) /
            std::max(1, state.capacity);
        trace->gpu_bytes += gpu_routes * (per_expert + (H + 2LL * I) * sizeof(float));
    }
    return true;
}

bool CudaMoeWindow::can_decode_full_layer(CudaContext& ctx, const CudaSparseMoELayer& layer) {
    if (!enabled() || ctx.moe_route_trace) return false;
    cudaStreamCaptureStatus capture;
    FUSIONRT_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone) return false;
    if (!ensure_allocated(ctx)) return false;
    auto& state = register_layer(ctx, layer);
    if (!state.fully_resident || state.capacity <= 0 || !state.map.data ||
        (!resident_prepopulated_ && mode_ != Mode::Stream)) return false;
    // Reject the fast path if any cached slot holds a promoted expert so decode_layer
    // evicts it and publishes the updated map via map_bounce_ instead of double-counting.
    const int host_first = host_first_expert(layer);
    const int host_count = static_cast<int>(layer.cpu_down_w.desc.shape[0]);
    for (int s = 0; s < state.capacity; ++s) {
        const int e = state.slot_to_expert[s];
        if (e >= 0 && !is_cold_expert(layer, e, host_first, host_count)) return false;
    }
    return true;
}

bool CudaMoeWindow::decode_full_layer(CudaContext& ctx, const CudaSparseMoELayer& layer,
                                      const float* x, const int32_t* device_ids,
                                      const float* weights, float* output,
                                      bool add_to_output, MoeTraceWork* trace) {
    if (!can_decode_full_layer(ctx, layer)) return false;
    if (mode_ != Mode::Resident) enter_resident(ctx);
    else if (!resident_prepopulated_) populate_resident(ctx);
    auto& state = register_layer(ctx, layer);
    if (!state.fully_resident || state.capacity <= 0 || !state.map.data) return false;
    const int H = layer.cfg.hidden_size, I = layer.cfg.intermediate_size;
    const int K = layer.cfg.top_k;
    const auto stream = ctx.stream();
    if (wait_resident_upload_) {
        FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(stream, decode_upload_done_, 0));
        wait_resident_upload_ = false;
    }
    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();
    Tensor scratch_inter = cuda_scratch(ctx, {K, I});
    float* dst = output;
    Tensor tail;
    if (add_to_output) {
        tail = cuda_scratch(ctx, {1, H});
        dst = tail.ptr<float>();
    }
    cuda_ops::moe_indexed_swiglu_gemv(x, device_ids, state.gate.ptr(), state.gate.dtype,
        state.up.data ? state.up.ptr() : nullptr, state.up.dtype, state.down.ptr(), state.down.dtype,
        weights, dst, scratch_inter.ptr<float>(), H, I, K, state.capacity, stream, 0, layer.geglu,
        nullptr, nullptr, state.map.ptr<int32_t>(), 1, &arena);
    if (add_to_output) cuda_ops::add_residual_f32(output, dst, output, H, stream);
    FUSIONRT_CUDA_CHECK(cudaEventRecord(decode_done_, stream));
    (void)trace;
    return true;
}

void CudaMoeWindow::retire() {
    if (driver_) {
        const CudaDeviceGuard guard(driver_, std::nothrow);
        if (copy_stream_) cudaStreamSynchronize(copy_stream_);
        cudaStreamSynchronize(ctx_.stream());
        // No copies remain in flight, so the pinned host expert tensors can be
        // unpinned and the per-layer map images released.
        for (auto& [index, state] : layers_) release_registered(state);
        for (int w = 0; w < 2; ++w) {
            if (upload_done_[w]) { cudaEventDestroy(upload_done_[w]); upload_done_[w] = nullptr; }
            if (compute_done_[w]) { cudaEventDestroy(compute_done_[w]); compute_done_[w] = nullptr; }
        }
        for (auto& ev : bounce_ready_) if (ev) { cudaEventDestroy(ev); ev = nullptr; }
        if (map_ready_) { cudaEventDestroy(map_ready_); map_ready_ = nullptr; }
        if (decode_upload_done_) { cudaEventDestroy(decode_upload_done_); decode_upload_done_ = nullptr; }
        if (decode_done_) { cudaEventDestroy(decode_done_); decode_done_ = nullptr; }
        if (copy_stream_) { cudaStreamDestroy(copy_stream_); copy_stream_ = nullptr; }
    }
    if (ring_) { cuda_host_free(ring_); ring_ = nullptr; }
    if (bounce_) { cuda_host_free(bounce_); bounce_ = nullptr; }
    if (map_bounce_) { cuda_host_free(map_bounce_); map_bounce_ = nullptr; }
    map_bounce_bytes_ = 0;
    bounce_stride_ = 0;
    pool_.release();
    layers_.clear();
    registered_bytes_ = 0;
    resident_cursor_ = 0;
    resident_prepopulated_ = false;
    wait_resident_upload_ = false;
    allocated_ = false;
    events_recorded_ = false;
    pending_layer_ = -1;
    next_window_ = 0;
    driver_ = nullptr;
    borrower_ = nullptr;
    l1_slot_base_ = nullptr;
    l1_slot_bytes_ = 0;
}

CudaMoeWindowPtr make_cuda_moe_window(CudaContext& ctx, const MoeWindowPlan& plan) {
    if (!plan.pool_bytes || plan.layer_count <= 0) return {nullptr, +[](CudaMoeWindow*) {}};
    return {new CudaMoeWindow(ctx, plan), +[](CudaMoeWindow* p) { delete p; }};
}

}  // namespace fusionrt
#endif
