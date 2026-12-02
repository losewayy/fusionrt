#pragma once

#include "cuda_dispatch.h"
#include "cuda_moe_plan.h"
#include "fusionrt/cost_model.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <cstring>

namespace fusionrt {

class MoeExpertCopy {
public:
    ~MoeExpertCopy() {
        if (stream_ && !submitted_) (void)cudaStreamSynchronize(stream_);
        for (auto event : available_) if (event) (void)cudaEventDestroy(event);
        for (auto event : ready_) if (event) (void)cudaEventDestroy(event);
        if (stream_) (void)cudaStreamDestroy(stream_);
    }

    void start(cudaStream_t compute) {
        FUSIONRT_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        for (size_t i = 0; i < available_.size(); ++i) {
            FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&available_[i], cudaEventDisableTiming));
            FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&ready_[i], cudaEventDisableTiming));
            // The arena slots may still be in use by earlier work.
            FUSIONRT_CUDA_CHECK(cudaEventRecord(available_[i], compute));
        }
    }

    cudaStream_t acquire(int slot, cudaStream_t compute) const {
        if (!stream_) return compute;
        FUSIONRT_CUDA_CHECK(cudaEventSynchronize(ready_[slot]));
        FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(stream_, available_[slot], 0));
        return stream_;
    }

    void wait_for_weights(int slot, cudaStream_t compute) const {
        if (!stream_) return;
        FUSIONRT_CUDA_CHECK(cudaEventRecord(ready_[slot], stream_));
        FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(compute, ready_[slot], 0));
    }

    void release(int slot, cudaStream_t compute) const {
        if (stream_) FUSIONRT_CUDA_CHECK(cudaEventRecord(available_[slot], compute));
    }

    void finish() { submitted_ = true; }

private:
    cudaStream_t stream_ = nullptr;
    std::array<cudaEvent_t, 2> available_{}, ready_{};
    bool submitted_ = false;
};

inline void project_moe_group(CudaContext& ctx, const Tensor& gate, const Tensor& up, const Tensor& down,
                              const float* x, const int32_t* routes, const float* weights, float* output,
                              int rows, int hidden, int inter, int top_k, bool geglu,
                              float* gathered, float* gate_up, float* activated, float* projected) {
    const auto stream = ctx.stream();
    cuda_ops::moe_gather_rows(x, routes, gathered, rows, hidden, top_k, stream);
    dispatch_linear(ctx, gathered, gate, gate_up, rows, up.data ? inter : 2 * inter, hidden, true);
    if (up.data) {
        auto* up_out = gate_up + static_cast<size_t>(rows) * inter;
        dispatch_linear(ctx, gathered, up, up_out, rows, inter, hidden, true);
        (geglu ? cuda_ops::geglu_f32 : cuda_ops::swiglu_f32)(
            gate_up, up_out, activated, static_cast<int64_t>(rows) * inter, stream);
    } else {
        (geglu ? cuda_ops::geglu_interleaved_f32 : cuda_ops::swiglu_interleaved_f32)(
            gate_up, activated, rows, inter, stream);
    }
    dispatch_linear(ctx, activated, down, projected, rows, hidden, inter, true);
    // Each expert contributes at most once to each token.
    cuda_ops::moe_scatter_add(projected, routes, weights, output, rows, hidden, top_k, stream);
}

inline size_t streamed_expert_stride(const CudaSparseMoELayer& layer, const CudaContext& ctx,
                                     int rows, int minimum_rows) {
    const auto& hw = ctx.cost_hardware();
    if (rows < minimum_rows || layer.cfg.gpu_resident_experts >= layer.cfg.num_experts ||
        !ctx.cpu_moe_q8() || hw.pcie_h2d_gbps <= 0 || hw.cpu_q4_gemv_gbps <= 0 || hw.hbm_bw_gbps <= 0 ||
        layer.gate_scale.data || layer.up_scale.data ||
        !layer.cpu_gate_scale.bytes().empty() || !layer.cpu_up_scale.bytes().empty()) return 0;

    const int64_t hidden = layer.cfg.hidden_size, inter = layer.cfg.intermediate_size;
    const int64_t borrowed = layer.borrowed_gate_up_w.data ? layer.borrowed_gate_up_w.shape[0] : 0;
    const int64_t host_count = layer.expert_to_slot.empty()
        ? int64_t{layer.cfg.num_experts} - layer.cfg.gpu_resident_experts + borrowed : layer.cfg.num_experts;
    const auto expert_bytes = [&](const HostTensor& weight, int64_t out, int64_t in) -> size_t {
        const auto& d = weight.desc;
        // MMQ reads whole codec and activation blocks. Output tiles may have tails.
        if (d.ndim != 3 || d.shape[0] != host_count || d.shape[1] != out || d.shape[2] != in ||
            host_count <= 0 || out <= 0 || out > INT_MAX || in <= 0 ||
            !supports_cuda_mmq_prefill(d.dtype) ||
            in % dtype_block_size(d.dtype) || in % dtype_block_size(DType::Q8_1) ||
            d.hadamard_block || weight.hadamard_signs || d.byte_offset || !d.is_contiguous() ||
            d.nbytes() > weight.bytes().size()) return 0;
        return detail::checked_align_up(d.nbytes() / host_count, size_t{256});
    };

    const bool split = layer.cpu_up_w.desc.ndim != 0;
    const auto gate = expert_bytes(layer.cpu_gate_up_w, split ? inter : 2 * inter, hidden);
    const auto up = split ? expert_bytes(layer.cpu_up_w, inter, hidden) : 0;
    const auto down = expert_bytes(layer.cpu_down_w, hidden, inter);
    return gate && down && (!split || up) ? gate + up + down : 0;
}

inline std::vector<int32_t> stream_expert_groups(CudaContext& ctx, const CudaSparseMoELayer& layer,
    std::span<const int32_t> ids, int32_t* staging, uint8_t* host_weights, size_t weight_stride,
    int base_resident, int minimum_rows,
    const float* x, const float* weights, float* output, MoeTraceWork* trace) {
    const int hidden = layer.cfg.hidden_size, inter = layer.cfg.intermediate_size;
    const int experts = layer.cfg.num_experts, top_k = layer.cfg.top_k;
    const bool mapped = !layer.expert_to_slot.empty();
    const int host_first = mapped ? 0 : base_resident;
    const int host_count = static_cast<int>(layer.cpu_down_w.desc.shape[0]);
    std::array<const HostTensor*, 3> host{&layer.cpu_gate_up_w, &layer.cpu_up_w, &layer.cpu_down_w};
    std::array<Tensor, 3> gpu{};
    std::array<size_t, 3> weight_offsets{};
    size_t offset = 0;
    for (size_t i = 0; i < host.size(); ++i) {
        const auto& desc = host[i]->desc;
        if (!desc.ndim) continue;
        gpu[i] = Tensor::make_contiguous({desc.shape[1], desc.shape[2]}, desc.dtype, Backend::CUDA);
        weight_offsets[i] = offset;
        offset += detail::checked_align_up(gpu[i].nbytes(), size_t{256});
    }
    const auto is_cold = [&](int expert) {
        return expert >= host_first && expert - host_first < host_count && expert < experts &&
               (mapped ? layer.expert_to_slot[expert] < 0 : expert >= layer.cfg.gpu_resident_experts);
    };
    std::vector<int> offsets(experts + 1);
    for (int expert : ids) if (is_cold(expert)) ++offsets[expert + 1];
    const auto& hw = ctx.cost_hardware();
    int largest = 0;
    for (int expert = 0; expert < experts; ++expert) {
        const int count = offsets[expert + 1];
        // CPU GEMV groups up to four input rows per weight fetch.
        const int cpu_passes = static_cast<int>(cost_detail::ceil_div(count, 4));
        const bool stream = count >= minimum_rows &&
            select_cold_expert_path(hw, weight_stride, cpu_passes) == ColdExpertPath::PcieStream;
        offsets[expert + 1] = offsets[expert] + (stream ? count : 0);
        largest = std::max(largest, stream ? count : 0);
    }
    if (largest == 0) return {};

    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();
    std::array<Tensor, 5> work{
        Tensor::make_contiguous({offsets.back()}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({largest, hidden}, DType::F32, Backend::CUDA),
        Tensor::make_contiguous({largest, 2LL * inter}, DType::F32, Backend::CUDA),
        Tensor::make_contiguous({largest, inter}, DType::F32, Backend::CUDA),
        Tensor::make_contiguous({largest, hidden}, DType::F32, Backend::CUDA),
    };
    auto cursor = arena.used();
    auto fits = [&](size_t bytes) {
        cursor = detail::checked_align_up(cursor, size_t{256});
        if (cursor > arena.capacity() || bytes > arena.capacity() - cursor) return false;
        cursor += bytes;
        return true;
    };
    for (const auto& w : work) if (!fits(w.nbytes())) return {};
    if (!fits(weight_stride)) return {};
    const auto prefill_bytes = largest * row_nbytes(DType::Q8_1, std::max(hidden, inter));
    // Each projection rewinds its Q8_1 scratch before the next projection.
    // Codec tile scales and native panels are not needed by the packed MMQ path.
    const auto single_end = cursor;
    if (!fits(prefill_bytes)) return {};
    cursor = single_end;
    const bool double_buffered = fits(weight_stride) && fits(prefill_bytes);
    for (auto& w : work) w.data = arena.alloc(w.nbytes());
    auto second = gpu;
    auto* weight_base = static_cast<uint8_t*>(arena.alloc(weight_stride * (double_buffered ? 2 : 1)));
    for (size_t i = 0; i < gpu.size(); ++i) {
        if (!gpu[i].ndim) continue;
        gpu[i].data = weight_base + weight_offsets[i];
        if (double_buffered) second[i].data = weight_base + weight_stride + weight_offsets[i];
    }

    std::vector<int32_t> remaining(ids.begin(), ids.end());
    auto next = offsets;
    for (size_t route = 0; route < ids.size(); ++route) {
        const int expert = ids[route];
        if (!is_cold(expert) || offsets[expert] == offsets[expert + 1]) continue;
        staging[next[expert]++] = static_cast<int32_t>(route);
        remaining[route] = -1;
    }
    const auto stream = ctx.stream();
    auto& [routes, gathered, gate_up, activated, projected] = work;
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(routes.ptr(), staging, routes.nbytes(), cudaMemcpyHostToDevice, stream));
    if (trace) trace->pcie_h2d_bytes += routes.nbytes();
    MoeExpertCopy copy;
    if (double_buffered) copy.start(stream);
    int slot = 0;
    for (int expert = 0; expert < experts; ++expert) {
        const int rows = offsets[expert + 1] - offsets[expert];
        if (rows == 0) continue;
        auto& staged = slot == 0 ? gpu : second;
        // acquire() protects pinned source reuse from the earlier DMA, and
        // orders reuse of the device slot after all three projections.
        const auto copy_stream = copy.acquire(slot, stream);
        auto* pinned = host_weights + slot * weight_stride;
        for (size_t i = 0; i < host.size(); ++i) {
            auto& w = staged[i];
            if (!w.ndim) continue;
            const auto* src = host[i]->bytes().data() + static_cast<size_t>(expert - host_first) * w.nbytes();
            if (double_buffered) std::memcpy(pinned + weight_offsets[i], src, w.nbytes());
            else FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(w.ptr(), src, w.nbytes(), cudaMemcpyHostToDevice, copy_stream));
        }
        if (double_buffered)
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(weight_base + slot * weight_stride, pinned,
                weight_stride, cudaMemcpyHostToDevice, copy_stream));
        copy.wait_for_weights(slot, stream);
        project_moe_group(ctx, staged[0], staged[1], staged[2], x, routes.ptr<int32_t>() + offsets[expert], weights,
            output, rows, hidden, inter, top_k, layer.geglu, gathered.ptr<float>(), gate_up.ptr<float>(),
            activated.ptr<float>(), projected.ptr<float>());
        copy.release(slot, stream);
        if (double_buffered) slot ^= 1;
        if (trace) {
            trace->pcie_h2d_bytes += weight_stride;
            trace->gpu_bytes += weight_stride + int64_t{rows} *
                ((7LL * hidden + 4LL * inter) * sizeof(float) + sizeof(int32_t) +
                 2 * (row_nbytes(DType::Q8_1, hidden) + row_nbytes(DType::Q8_1, inter)));
        }
    }
    copy.finish();
    return remaining;
}

}  // namespace fusionrt
#endif
