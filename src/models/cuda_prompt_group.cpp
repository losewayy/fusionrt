#include "cuda_prompt_group.h"

#include "cuda_prefill_progress.h"
#include "cuda_weights.h"
#include "cuda_ranked_moe.h"
#include "expert_store.h"
#include "../cuda/epilogue/gated_residual.h"
#include "../cuda/matmul/moe_router_fast.cuh"
#include "../cuda/matmul/moe_window_mmq.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <system_error>

namespace fusionrt {
namespace {
bool try_grouped_shared_expert(CudaContext& ctx, const CudaSparseMoELayer& layer,
                               const Tensor& input, Tensor& output, int rows) {
    const int h = layer.cfg.hidden_size, width = layer.cfg.shared_intermediate_size;
    const auto& gu = layer.shared_gate_up_w;
    const auto& dn = layer.shared_down_w;
    const auto& gate = layer.shared_gate_w;
    if (!ctx.aux_stream() || CudaPromptGroup::tile != 8 || rows % 8 || qwen4_prefill::short_rows(8) ||
        h != 2048 || width != 512 || !gu.data || !dn.data || gu.hadamard_block || dn.hadamard_block ||
        gu.dtype != DType::Q4_A || dn.dtype != DType::Q4_A || (gate.data && gate.dtype != DType::F32) ||
        ((reinterpret_cast<uintptr_t>(gu.data) | reinterpret_cast<uintptr_t>(dn.data) |
          reinterpret_cast<uintptr_t>(gate.data) | reinterpret_cast<uintptr_t>(input.data)) & 15u)) return false;

    auto& arena = ctx.scratch_arena();
    const auto stream = ctx.stream();
    const size_t quant_bytes = static_cast<size_t>(rows) * row_nbytes(DType::Q8_1, h);
    const size_t work_bytes = static_cast<size_t>(rows) * (h + 3 * width + 1) * sizeof(float);
    if (arena.capacity() - arena.used() < quant_bytes + work_bytes + 5 * 256) return false;
    output = cuda_scratch(ctx, {rows, h});
    auto release = arena.scoped_rewind();
    auto* q = arena.alloc(quant_bytes);
    auto values = cuda_scratch(ctx, {rows, 2 * width});
    auto act = cuda_scratch(ctx, {rows, width});
    // A grouped projection already precedes the auxiliary fork. Keep that
    // order on one stream and reuse the Q8_1 workspace for both GEMVs.
    cuda_ops::quantize_x_q8_1(input.ptr<float>(), nullptr, nullptr, nullptr, q, rows, h, 0.f, stream);
    cuda_ops::shared_q4a_groups8(q, gu.ptr(), values.ptr<float>(), rows, 2 * width, h, stream);
    cuda_ops::swiglu_interleaved_f32(values.ptr<float>(), act.ptr<float>(), rows, width, stream);
    Tensor gates;
    if (gate.data) {
        gates = cuda_scratch(ctx, {rows});
        cuda_ops::shared_gate_groups8(input.ptr<float>(), gate.ptr<float>(), gates.ptr<float>(), rows, h, stream);
    }
    cuda_ops::quantize_x_q8_1(act.ptr<float>(), nullptr, nullptr, nullptr, q, rows, width, 0.f, stream);
    cuda_ops::shared_q4a_groups8(q, dn.ptr(), output.ptr<float>(), rows, h, width, stream);
    if (gate.data)
        cuda_ops::apply_row_sigmoid_gate_f32(output.ptr<float>(), gates.ptr<float>(), rows, h, stream);
    FUSIONRT_CUDA_CHECK(cudaPeekAtLastError());
    return true;
}
}  // namespace

// Adjacent full tiles use the same single-term activation encoding. Pair
// their expert projections, leaving the router, shared path and partial
// tail at the original width. In particular, never promote a two-term tail.
int moe_detail::expert_projection_rows(CudaContext& ctx, const CudaSparseMoELayer& layer,
                                       int rows, int tile, bool use_fused, int route_pos) {
    constexpr int full = cuda_ops::nvfp4_sm120::kSingleTermRows;
    constexpr int wide = 2 * full;
    const auto& cfg = layer.cfg;
    const auto* pool = layer.global_pool.get();
    if (!use_fused || tile != full || rows <= wide || route_pos >= 0 || ctx.moe_timing ||
        !pool || !pool->shared_prefill || pool->prefetch || !pool->readonly_cache ||
        layer.pool_layer_index < 0 || !pool->prefill_covers_layer(layer.pool_layer_index) ||
        pool->prefill_restore_failed || cfg.gpu_resident_experts <= 0 || cfg.hidden_size != 2048 ||
        cfg.intermediate_size != 512 || cfg.top_k != 8 || cfg.num_experts != 256 ||
        layer.router_scale.data || layer.borrowed_gate_up_w.data) return tile;
    const bool native_nvfp4 = layer.gpu_gate_up_w.dtype == DType::NVFP4 &&
        layer.gpu_down_w.dtype == DType::NVFP4 &&
        (!layer.gpu_up_w.data || layer.gpu_up_w.dtype == DType::NVFP4) &&
        cuda_ops::native_fp4_moe(layer.gpu_gate_up_w.dtype);
    const bool planar_fp8 = layer.gpu_gate_up_w.dtype == DType::F8_E4M3_SCALED &&
        layer.gpu_up_w.data && layer.gpu_up_w.dtype == DType::F8_E4M3_SCALED &&
        layer.gpu_down_w.dtype == DType::F8_E4M3_SCALED &&
        layer.expert_store && layer.expert_store->mapped_layout() == MappedWeightLayout::ChannelFp8;
    if (!native_nvfp4 && !planar_fp8) return tile;
    const auto& arena = ctx.scratch_arena();
    const size_t room = arena.capacity() - arena.used();
    // Normalized input, projection, route ids/weights, logits and alignment.
    const size_t fixed = size_t{wide} * (2 * cfg.hidden_size + 2 * cfg.top_k + cfg.num_experts) *
                         sizeof(float) + 8 * 256;
    if (room <= fixed || !cuda_ops::moe_grouped_window_fits(
            layer.gpu_gate_up_w, layer.gpu_up_w, layer.gpu_down_w, wide, cfg.hidden_size,
            cfg.intermediate_size, cfg.top_k, cfg.num_experts,
            {layer.gate_scale.ptr<float>(), layer.up_scale.ptr<float>()}, room - fixed)) return tile;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    FUSIONRT_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &status));
    return status == cudaStreamCaptureStatusNone ? wide : tile;
}

void PromptReadAhead::start(const CudaModelWeights& weights) {
    const auto& layers = weights.moe_layers();
    try {
        sources_.reserve(layers.size());
        for (const auto& layer : layers) {
            if (!layer.expert_store) continue;
            const auto* pool = layer.global_pool.get();
            const int pl = layer.pool_layer_index;
            if (pool && pool->pin_l2_active() && pl >= 0) {
                std::vector<int32_t> unpinned = layer.expert_to_slot;
                bool any_unpinned = false;
                for (size_t e = 0; e < unpinned.size(); ++e) {
                    if (unpinned[e] >= 0) continue;
                    if (pool->pin_l2_has(pl, static_cast<int>(e))) {
                        unpinned[e] = 0;  // already locked in pinned L2 RAM; skip mmap read-ahead
                    } else {
                        any_unpinned = true;
                    }
                }
                if (any_unpinned) sources_.push_back({layer.expert_store, std::move(unpinned)});
            } else {
                sources_.push_back({layer.expert_store, layer.expert_to_slot});
            }
        }
        // Keep one read outstanding beyond the current file-backed layer.
        constexpr size_t depth = 2;
        for (size_t worker = 0; worker < std::min(depth, sources_.size()); ++worker) {
            readers_.emplace_back([this, worker](std::stop_token stop) {
                for (size_t i = worker; i < sources_.size() && !stop.stop_requested(); i += depth) {
                    const auto& entry = sources_[i];
                    entry.store->prefetch_cold(entry.locations);
                }
            });
        }
    } catch (const std::system_error&) {
        // Thread creation is optional. Ordinary mapped access stays valid.
    } catch (const std::bad_alloc&) {
        // Avoid creating more read-ahead work under host pressure.
    }
}

bool CudaPromptGroup::supported(CudaContext& ctx, const CudaModelWeights& weights) {
    const auto& pools = weights.moe_pools();
    const auto& layers = weights.moe_layers();
    const auto& trunk = weights.qwen4exp().layers;
    if (pools.empty() || layers.empty() || trunk.size() != layers.size() ||
        weights.streams_weights() || ctx.moe_timing || ctx.moe_route_trace ||
        ctx.kv_dtype() == DType::F32)
        return false;
    size_t covered = 0;
    for (const auto& pool : pools) {
        if (!pool || pool->layers.empty() || !ranked_moe::can_allocate(*pool, ctx) ||
            pool->prefetch || pool->prefill_active || pool->prefill_restore_failed) return false;
        covered += pool->layers.size();
    }
    if (covered != layers.size()) return false;
    cudaStreamCaptureStatus capture{};
    FUSIONRT_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone) return false;

    for (size_t i = 0; i < layers.size(); ++i) {
        const auto& layer = layers[i];
        const auto& cfg = layer.cfg;
        if (!layer.global_pool || std::find(pools.begin(), pools.end(), layer.global_pool) == pools.end())
            return false;
        const auto& pool = *layer.global_pool;
        const auto index = static_cast<size_t>(layer.pool_layer_index);
        if (index >= pool.layers.size() || pool.layers[index].layer != &layer ||
            pool.layers[index].model_moe_index != static_cast<int>(i) || trunk[i].moe_index != static_cast<int>(i) ||
            cfg.hidden_size != weights.config().dense.hidden_size || cfg.num_experts != pool.E ||
            cfg.top_k != 8 || cfg.gpu_resident_experts >= cfg.num_experts ||
            !layer.d_expert_to_slot.data || !layer.expert_store || !layer.expert_store->has_encoded_planes() ||
            layer.cpu_down_w.desc.shape[0] != cfg.num_experts ||
            layer.cpu_down_w.desc.shape[1] != cfg.hidden_size ||
            layer.cpu_down_w.desc.shape[2] != cfg.intermediate_size) return false;
        // Match the CPU rank-workspace bound, including a fully cold group.
        const size_t capacity = cfg.hidden_size == 2048 ? MappedRankWorkspace::bytes : (size_t{8} << 20);
        if (static_cast<size_t>(cfg.hidden_size) * width(cfg.hidden_size) * cfg.top_k * sizeof(float) > capacity)
            return false;
        // The plan checks pointers and geometry only; the real router tensors
        // are bound after this layer's logits have been computed.
        // FP8 has per-channel scales in its planes, so gate_scale may be empty.
        const float weight_probe = 1.f;
        if (!ranked_moe::plan(layer, pool, tile, layer.d_expert_to_slot.ptr<int32_t>(), &weight_probe))
            return false;
    }
    return true;
}

int CudaPromptGroup::chunk_rows(int available) {
    if (available < 2 * tile) return std::min(available, tile);
    return std::min(available, max_rows) / tile * tile;
}

CudaPromptGroup::CudaPromptGroup(CudaContext& ctx, const CudaModelWeights& weights, int rows,
                                 const std::atomic_bool* cancel)
    : weights_(weights), rows_(rows), cancel_(cancel), misses_(weights.moe_layers().size()) {
    if (rows < 2 * tile || rows > max_rows || rows % tile)
        throw std::logic_error("Invalid grouped prompt width");
    weights.finish_moe_async_step(ctx, true);
    for (const auto& pool : weights_.moe_pools()) {
        pool->drain_swaps(ctx.stream());
        if (pool->async_step_in_flight || pool->swap_in_flight || pool->prefill_active)
            throw std::logic_error("Grouped prompt requires a stable expert map");
    }
    routes_.resize(weights_.moe_layers().size() * rows * weights_.moe_layers().front().cfg.top_k);
}

// Preserve the provider's original observation/commit width. A wider commit
// could select a different projection kernel and change future proposals.
DraftObservation CudaPromptGroup::observe(CudaContext& ctx, DraftProvider& draft, int position) {
    auto frame = draft.observe(ctx, position, tile);
    if (frame.skip_rows || frame.features.shape[0] != tile || frame.features.dtype != DType::F32)
        throw std::logic_error("Incomplete grouped draft observation");
    first_tap_ = frame.features;
    frame.features = cuda_scratch(ctx, {rows_, first_tap_.shape[1]});
    return frame;
}

void CudaPromptGroup::commit(CudaContext& ctx, DraftProvider& draft, int position,
                             const DraftObservation& frame, std::span<const int32_t> tokens) {
    for (int row = 0; row < rows_; row += tile) {
        auto dst = first_tap_;
        if (row) {
            auto next = draft.observe(ctx, position + row, tile);
            if (next.skip_rows || next.features.dtype != first_tap_.dtype ||
                next.features.shape != first_tap_.shape)
                throw std::logic_error("Draft observation changed during grouped prompt");
            dst = next.features;
        }
        const auto src = frame.features.slice_dim0(row, tile);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst.ptr(), src.ptr(), src.nbytes(),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
        draft.commit(ctx, position + row, tile, tokens.subspan(row, tile));
    }
}

void CudaPromptGroup::forward(CudaContext& ctx, const CudaSparseMoELayer& layer, Tensor& x) {
    if (layers_done_ >= weights_.moe_layers().size() || &weights_.moe_layers()[layers_done_] != &layer ||
        x.shape[0] != rows_ || x.shape[1] != layer.cfg.hidden_size)
        throw std::logic_error("Grouped prompt layer order or activation shape changed");
    if (cancel_ && cancel_->load(std::memory_order_relaxed)) {
        ctx.synchronize();
        throw CudaPrefillCancelled{};
    }
    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();
    const auto stream = ctx.stream();
    const auto& cfg = layer.cfg;
    auto& pool = *layer.global_pool;
    const int h = cfg.hidden_size, k = cfg.top_k;
    const int routes = rows_ * k;
    const auto normalized = [&](const Tensor& scale) {
        auto result = cuda_scratch(ctx, {rows_, h});
        cuda_ops::rmsnorm_f32(x.ptr<float>(), scale.ptr<float>(), result.ptr<float>(),
                              rows_, h, cfg.rms_norm_eps, stream);
        return result;
    };
    const auto input = layer.norm_w.data ? normalized(layer.norm_w) : x;
    const auto router = layer.router_scale.data ? normalized(layer.router_scale) : input;
    auto ids = cuda_scratch(ctx, {rows_, k}, DType::I32);
    auto weights = cuda_scratch(ctx, {rows_, k});
    {
        auto release = arena.scoped_rewind();
        const bool pack = tile == 8 && !qwen4_prefill::short_rows(tile) &&
            (cfg.expert_groups <= 1 || cfg.expert_groups_used >= cfg.expert_groups) &&
            arena.capacity() - arena.used() >= static_cast<size_t>(rows_) * cfg.num_experts * sizeof(float) + 256;
        auto logits = cuda_scratch(ctx, {pack ? rows_ : tile, cfg.num_experts});
        const bool done = pack && cuda_ops::try_grouped_moe_router_f32(
            router.ptr<float>(), layer.router_w.ptr(), layer.router_w.dtype, logits.ptr<float>(),
            ids.ptr<int32_t>(), weights.ptr<float>(), rows_, cfg.num_experts, h, k, cfg.norm_topk_prob,
            layer.router_bias.ptr<float>(), cfg.sigmoid_router, cfg.expert_weights_scale, layer.down_scale.ptr<float>(), stream);
        if (!done) {
            auto slice = logits.slice_dim0(0, tile);
            for (int row = 0; row < rows_; row += tile) {
                auto id = ids.slice_dim0(row, tile);
                auto w = weights.slice_dim0(row, tile);
                moe_detail::route_moe(ctx, layer, router.slice_dim0(row, tile), slice, id, w, tile, 0.f);
            }
        }
    }

    // All transfers use the context stream. Its next input-ready event comes
    // after the preceding H2D, even when the next layer has a smaller packet.
    // No host writes before await; buffer growth synchronizes in CudaContext.
    const size_t elements = static_cast<size_t>(routes) * h;
    const size_t bytes = elements * sizeof(float);
    auto* features = ctx.moe_transfer_buffer(input.nbytes() + weights.nbytes() + ids.nbytes() + bytes);
    auto* scores = features + rows_ * h;
    auto* indices = reinterpret_cast<int32_t*>(scores + routes);
    auto* ranks = reinterpret_cast<float*>(indices + routes);
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(features, input.ptr(), input.nbytes(), cudaMemcpyDeviceToHost, stream));
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(scores, weights.ptr(), weights.nbytes(), cudaMemcpyDeviceToHost, stream));
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(indices, ids.ptr(), ids.nbytes(), cudaMemcpyDeviceToHost, stream));
    const auto ready = ctx.publish_moe_input_ready(stream);

    struct Part {
        cuda_ops::RankedMoe plan;
        float* resident;
        Tensor shared;
    };
    std::array<Part, max_rows / tile> parts{};
    float* grouped = nullptr;
    for (int row = 0; row < rows_; row += tile) {
        const auto in = input.slice_dim0(row, tile);
        const auto plan = ranked_moe::plan(layer, pool, tile, ids.ptr<int32_t>() + row * k,
                                           weights.ptr<float>() + row * k);
        if (!plan) throw std::logic_error("Grouped prompt lost ranked MoE layout");
        auto& part = parts[row / tile];
        part.plan = *plan;
        // The first plan addresses the full contiguous router packet. A
        // packed pair reuses one weight read without changing either dot.
        if (!row) {
            grouped = plan->project_group(arena, input.ptr<float>(), rows_, stream);
            if (grouped && (!cfg.has_shared_expert ||
                            try_grouped_shared_expert(ctx, layer, input, part.shared, rows_))) {
                part.plan.rows = rows_;
                part.resident = grouped;
                break;
            }
        }
        const bool aux = cfg.has_shared_expert && !qwen4_prefill::short_rows(tile) &&
            moe_detail::launch_shared_expert_async(ctx, layer, in, part.shared, tile, stream, ctx.aux_stream());
        part.resident = grouped ? grouped + row * k * h : plan->project(arena, in.ptr<float>(), stream);
        if (aux) {
            FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(stream, ctx.aux_join_event(), 0));
        } else if (cfg.has_shared_expert) {
            part.shared = cuda_scratch(ctx, {tile, h});
            moe_detail::run_shared_expert(ctx, layer, in, part.shared, tile, true, false);
        }
    }

    ctx.await_moe_input_ready(ready);
    ctx.submit_moe_gpu_work();
    constexpr auto mode = CpuMoeMode::ParallelQ8_1;
    auto mapped = layer.expert_store->cpu_mapped_nvfp4(mode);
    CpuMoeMappedFp8 fp8;
    if (mapped) {
        mapped.gate_up_chunk = cpu_moe_ranked_gate_up(mode);
    } else {
        fp8 = layer.expert_store->cpu_mapped_fp8(mode);
        fp8.gate_up_chunk = cpu_moe_ranked_fp8_gate_up(mode);
    }
    CpuMoeL2Slabs l2s{};
    const CpuMoeL2Slabs* l2_ptr = nullptr;
    if (layer.pool_layer_index >= 0 &&
        pool.fill_cpu_pinned_l2_slabs(layer.pool_layer_index,
                                       std::span<const int32_t>(indices, routes),
                                       layer.expert_to_slot.data(), {}, l2s, /*allow_partial=*/true)) {
        l2_ptr = &l2s;
    }
    const int misses = cpu_moe_accumulate_layer(&ctx.cpu_workers(), ctx.cpu_moe_workspace(),
        layer.cpu_gate_up_w, layer.cpu_up_w, layer.cpu_down_w, indices, scores,
        cfg.gpu_resident_experts, 0, rows_, k, features, ranks, mode, layer.geglu,
        layer.cpu_gate_scale.bytes().empty() ? nullptr : layer.cpu_gate_scale.data<float>(),
        layer.cpu_up_scale.bytes().empty() ? nullptr : layer.cpu_up_scale.data<float>(),
        layer.expert_to_slot.data(), layer.cpu_prepared_w.get(), nullptr, {}, l2_ptr,
        mapped, std::span<float>(ranks, elements), fp8);
    // The reduction reads only nonresident ranks. With a mapped transfer
    // buffer it can skip a full H2D packet. The next layer cannot overwrite
    // these ranks until its input event on this same stream has completed.
    float* cold = nullptr;
    void* alias = nullptr;
    if (cudaHostGetDevicePointer(&alias, features, 0) == cudaSuccess) {
        cold = static_cast<float*>(alias) + (ranks - features);
    } else {
        (void)cudaGetLastError();
        cold = static_cast<float*>(arena.alloc(bytes));
        if (misses) FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(cold, ranks, bytes, cudaMemcpyHostToDevice, stream));
    }
    for (int row = 0; row < rows_;) {
        const auto& part = parts[row / tile];
        part.plan.merge(part.resident, cold + row * k * h, part.shared.data ? part.shared.ptr<float>() : nullptr,
                        !layer.router_scale.data && layer.norm_w.data, x.ptr<float>() + row * h, stream);
        row += part.plan.rows;
    }
    std::copy_n(indices, routes, routes_.data() + layers_done_ * routes);
    misses_[layers_done_++] = misses;
    if (auto* counters = ctx.moe_route_counters) {
        counters->total += routes;
        counters->cpu += misses;
        counters->vram += routes - misses;
    }
}

void CudaPromptGroup::publish() {
    if (layers_done_ != weights_.moe_layers().size()) throw std::logic_error("Incomplete grouped prompt");
    // Each pool replays its own tile-major observations. Routes and misses
    // were recorded in model order, heat and recency use pool-local indices.
    const int k = weights_.moe_layers().front().cfg.top_k;
    for (const auto& owner : weights_.moe_pools()) {
        auto& pool = *owner;
        const size_t experts = static_cast<size_t>(pool.E);
        const auto count = pool.layers.size();
        if (pool.lifetime_counts.size() != count * experts)
            pool.lifetime_counts.assign(count * experts, 0.);
        for (int row = 0; row < rows_; row += tile) {
            pool.arena.observe_step_decay();
            ++pool.lifetime_observations;
            for (size_t i = 0; i < count; ++i) {
                const auto model = static_cast<size_t>(pool.layers[i].model_moe_index);
                const auto* ids = routes_.data() + (model * rows_ + row) * k;
                const std::span<const int32_t> batch(ids, tile * k);
                pool.arena.observe_layer_routes(static_cast<int>(i), batch);
                for (auto id : batch)
                    if (id >= 0 && id < pool.E)
                        pool.lifetime_counts[i * experts + static_cast<size_t>(id)] += 1.;
            }
        }
        pool.has_decoded_ = true;
        pool.decode_ticks += rows_;
        pool.window_routes += static_cast<int64_t>(count) * rows_ * k;
        for (const auto& ref : pool.layers) pool.window_misses += misses_[ref.model_moe_index];
    }
}

}  // namespace fusionrt
