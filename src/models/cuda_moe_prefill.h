#pragma once

#include "cuda_dispatch.h"
#include "../core/cpu_moe_repack.h"
#include "fusionrt/cost_model.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "../cuda/matmul/moe_window_mmq.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <functional>

namespace fusionrt {

inline int resident_expert_slot(int expert, int experts, std::span<const int32_t> mapping) {
    if (expert < 0 || expert >= experts) return -1;
    return mapping.empty() ? expert : mapping[expert];
}

inline cuda_ops::MoeExpertOptions moe_expert_options(const CudaSparseMoELayer& layer) {
    const auto& cfg = layer.cfg;
    return {cfg.swiglu_limit, cfg.swiglu_alpha, cfg.swiglu_up_bias, cfg.scale_expert_input,
            layer.experts_gate_up_bias.data ? layer.experts_gate_up_bias.ptr<float>() : nullptr,
            layer.experts_down_bias.data ? layer.experts_down_bias.ptr<float>() : nullptr};
}

inline size_t streamed_expert_stride(const CudaSparseMoELayer& layer, const CudaContext& ctx,
                                     int rows, int minimum_rows) {
    const auto& hw = ctx.cost_hardware();
    if (rows < minimum_rows || layer.cfg.gpu_resident_experts >= layer.cfg.num_experts ||
        !ctx.cpu_moe_q8() || hw.pcie_h2d_gbps <= 0 || hw.hbm_bw_gbps <= 0 ||
        layer.gate_scale.data || layer.up_scale.data ||
        !layer.cpu_gate_scale.bytes().empty() || !layer.cpu_up_scale.bytes().empty()) return 0;

    const int64_t hidden = layer.cfg.hidden_size, inter = layer.cfg.intermediate_size;
    const int64_t borrowed = layer.borrowed_gate_up_w.data ? layer.borrowed_gate_up_w.shape[0] : 0;
    const int64_t host_count = layer.expert_to_slot.empty()
        ? int64_t{layer.cfg.num_experts} - layer.cfg.gpu_resident_experts + borrowed : layer.cfg.num_experts;
    const auto gate_type = layer.cpu_gate_up_w.desc.dtype;
    const bool fp = cuda_ops::float_moe_projections(gate_type,
        layer.cpu_up_w.desc.ndim ? layer.cpu_up_w.desc.dtype : gate_type, layer.cpu_down_w.desc.dtype);
    if (moe_expert_options(layer).active() || inter > INT_MAX / 2 ||
        layer.cfg.top_k <= 0 || layer.cfg.top_k > layer.cfg.num_experts) return 0;
    const auto expert_bytes = [&](const HostTensor& weight, int64_t out, int64_t in) -> size_t {
        const auto& d = weight.desc;
        // MMQ reads whole codec and activation blocks. Output tiles may have tails.
        if (d.ndim != 3 || d.shape[0] != host_count || d.shape[1] != out || d.shape[2] != in ||
            host_count <= 0 || out <= 0 || out > INT_MAX || in <= 0 ||
            (!fp && !supports_cuda_mmq_prefill(d.dtype)) ||
            in % dtype_block_size(d.dtype) || in % dtype_block_size(DType::Q8_1) ||
            d.hadamard_block || d.hadamard_signs || weight.hadamard_signs || d.byte_offset || !d.is_contiguous() ||
            d.nbytes() > weight.bytes().size()) return 0;
        return detail::checked_align_up(d.nbytes() / host_count, size_t{256});
    };

    const bool split = layer.cpu_up_w.desc.ndim != 0;
    const auto gate = expert_bytes(layer.cpu_gate_up_w, split ? inter : 2 * inter, hidden);
    const auto up = split ? expert_bytes(layer.cpu_up_w, inter, hidden) : 0;
    const auto down = expert_bytes(layer.cpu_down_w, hidden, inter);
    return gate && down && (!split || up) ? gate + up + down : 0;
}

// Legacy scratch-arena staging cap, used when no elastic window is attached.
inline constexpr size_t kStreamedExpertLegacyBudget = 16 * 1024 * 1024;

// Bound both pinned memory and the temporary device weight window. The elastic
// MoE window (cuda_moe_window.h) lifts this cap for large-T prefill; callers
// without a window keep the conservative legacy budget.
inline int streamed_expert_capacity(const CudaSparseMoELayer& layer, size_t stride,
                                    size_t budget = kStreamedExpertLegacyBudget) {
    return stride && stride <= budget ? std::min<int>(static_cast<int>(layer.cpu_down_w.desc.shape[0]),
                                                       static_cast<int>(budget / stride)) : 0;
}

// On success, staging[expert] is the slot map for both GPU dispatch and CPU
// exclusion. Its host copy stays read-only until the next layer's input event.
inline bool stream_expert_groups(CudaContext& ctx, const CudaSparseMoELayer& layer,
    std::span<const int32_t> ids, int32_t* staging, size_t weight_stride, int capacity, int base_resident,
    int minimum_rows, const float* x, const int32_t* device_ids, const float* weights, float* output,
    bool add_to_output, MoeTraceWork* trace) {
    if (!capacity) return false;
    const int hidden = layer.cfg.hidden_size, inter = layer.cfg.intermediate_size;
    const int experts = layer.cfg.num_experts, top_k = layer.cfg.top_k;
    const int rows = static_cast<int>(ids.size() / top_k);
    const bool mapped = !layer.expert_to_slot.empty();
    const int host_first = mapped ? 0 : base_resident;
    const int host_count = static_cast<int>(layer.cpu_down_w.desc.shape[0]);
    const std::array<const HostTensor*, 3> host{&layer.cpu_gate_up_w, &layer.cpu_up_w, &layer.cpu_down_w};
    const auto* prepared = layer.cpu_prepared_w.get();
    const std::array<const CpuMoeRepackedMatrix*, 3> planes{prepared ? &prepared->gate : nullptr,
        prepared ? &prepared->up : nullptr, prepared ? &prepared->down : nullptr};
    const auto is_cold = [&](int expert) {
        return expert >= host_first && expert - host_first < host_count && expert < experts &&
               (mapped ? layer.expert_to_slot[expert] < 0 : expert >= layer.cfg.gpu_resident_experts);
    };
    std::vector<int> counts(experts);
    for (int expert : ids) if (is_cold(expert)) ++counts[expert];
    const auto& hw = ctx.cost_hardware();
    const auto cpu_ns = [&](int count) {
        const auto passes = cost_detail::ceil_div(count, cpu_moe_repack::kTileRows);
        double ns = 0;
        for (size_t i = 0; i < host.size(); ++i) {
            const auto& w = host[i]->desc;
            if (!w.ndim) continue;
            if (planes[i] && planes[i]->has_prefill_cost()) {
                ns += planes[i]->prefill_time_ns(count, static_cast<int>(w.shape[1]));
            } else if (hw.cpu_q4_gemv_gbps > 0.0) {
                ns += passes * double(w.nbytes() / host_count) / hw.cpu_q4_gemv_gbps;
            } else {
                return 0.0;
            }
        }
        return ns;
    };
    std::vector<std::pair<double, int>> candidates;
    for (int e = 0; e < experts; ++e) {
        if (counts[e] < minimum_rows) continue;
        const double flops = 6.0 * hidden * inter * counts[e];
        const auto savings = cpu_ns(counts[e]) - cold_expert_staging_ns(hw, weight_stride, flops);
        if (savings > 0.0) candidates.emplace_back(savings, e);
    }
    if (candidates.empty()) return false;
    if (candidates.size() > static_cast<size_t>(capacity)) {
        std::partial_sort(candidates.begin(), candidates.begin() + capacity, candidates.end(), std::greater{});
        candidates.resize(capacity);
    }
    const int slots = static_cast<int>(candidates.size());

    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();
    std::array<Tensor, 3> gpu{};
    std::array<size_t, 3> offsets{};
    size_t bytes = 0;
    for (size_t i = 0; i < host.size(); ++i) {
        const auto& w = host[i]->desc;
        if (!w.ndim) continue;
        gpu[i] = Tensor::make_contiguous({slots, w.shape[1], w.shape[2]}, w.dtype, Backend::CUDA);
        offsets[i] = bytes;
        bytes += detail::checked_align_up(gpu[i].nbytes(), size_t{256});
    }
    const auto fits = [&](size_t& cursor, size_t size) {
        cursor = detail::checked_align_up(cursor, size_t{256});
        if (cursor > arena.capacity() || size > arena.capacity() - cursor) return false;
        cursor += size;
        return true;
    };
    auto cursor = arena.used();
    const auto map_bytes = detail::checked_align_up(static_cast<size_t>(experts) * sizeof(int32_t), size_t{256});
    const auto output_bytes = static_cast<size_t>(rows) * hidden * sizeof(float);
    if (!fits(cursor, map_bytes + bytes) || (add_to_output && !fits(cursor, output_bytes))) return false;
    auto* device = static_cast<uint8_t*>(arena.alloc(map_bytes + bytes));
    auto* scratch_out = add_to_output ? static_cast<float*>(arena.alloc(output_bytes)) : output;
    if (!cuda_ops::moe_grouped_mmq_fits(arena, rows, hidden, inter, top_k, slots)) return false;
    for (size_t i = 0; i < gpu.size(); ++i)
        if (gpu[i].ndim) gpu[i].data = device + map_bytes + offsets[i];
    auto* pinned = reinterpret_cast<uint8_t*>(staging);
    std::fill_n(staging, map_bytes / sizeof(int32_t), -1);
    int64_t routes = 0;
    for (int slot = 0; slot < slots; ++slot) {
        const int expert = candidates[slot].second;
        staging[expert] = slot;
        routes += counts[expert];
        for (size_t i = 0; i < gpu.size(); ++i) {
            if (!gpu[i].ndim) continue;
            const auto unit = gpu[i].nbytes() / slots;
            std::memcpy(pinned + map_bytes + offsets[i] + slot * unit,
                host[i]->bytes().data() + static_cast<size_t>(expert - host_first) * unit, unit);
        }
    }
    const auto stream = ctx.stream();
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(device, pinned, map_bytes + bytes, cudaMemcpyHostToDevice, stream));
    if (trace) trace->pcie_h2d_bytes += map_bytes + bytes;
    if (!cuda_ops::moe_grouped_mmq_f32(x, device_ids, weights, reinterpret_cast<int32_t*>(device),
            gpu[0], gpu[1], gpu[2], scratch_out, rows, hidden, inter, top_k, experts, layer.geglu, arena, stream))
        throw std::logic_error("Preflighted streamed MoE workspace no longer fits");
    if (add_to_output) cuda_ops::add_residual_f32(output, scratch_out, output, rows * hidden, stream);
    if (trace) {
        trace->streamed_routes += routes;
        trace->gpu_bytes += bytes + (add_to_output ? 3 * output_bytes : 0) + routes *
            ((7LL * hidden + 4LL * inter) * sizeof(float) +
             2 * (row_nbytes(DType::Q8_1, hidden) + row_nbytes(DType::Q8_1, inter)));
    }
    return true;
}

}  // namespace fusionrt
#endif
