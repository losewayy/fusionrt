#include "cuda_weights.h"
#include "cuda_memory_budget.h"
#include "model_loader.h"
#include "../core/cpu_moe_repack.h"
#include "../core/moe_residency.h"
#include "fusionrt/repack.h"
#include "fusionrt/cuda_kernels.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <utility>

namespace fusionrt {
using namespace model_io;

namespace {

DType cuda_matrix_dtype(const CostHardware& hw, const HostTensor& t, bool is_vocab_head) {
    const auto& desc = t.desc;
    if (desc.ndim != 2 || !std::in_range<int>(desc.shape[0]) || !std::in_range<int>(desc.shape[1])) {
        return desc.dtype;
    }
    const int rows = static_cast<int>(desc.shape[0]), cols = static_cast<int>(desc.shape[1]);
    // Q5 token lookups still consume the original GGUF layout.
    if (is_vocab_head && desc.dtype == DType::Q5_K) return desc.dtype;
    const bool allow_q6_a = desc.dtype == DType::Q6_K && should_repack_q6_a(hw, rows, cols, is_vocab_head);
    return repack::repacked_dtype_for(desc.dtype, rows, cols, allow_q6_a);
}

HostTensor repack_matrix_for_cuda(CpuWorkers& workers, const HostTensor& src, DType dtype) {
    auto dst = HostTensor::create({src.desc.shape[0], src.desc.shape[1]}, dtype);
    dst.desc.name = src.desc.name;
    const int block_cols = static_cast<int>(dtype_block_size(dtype));
    const size_t src_block_bytes = row_nbytes(src.desc.dtype, block_cols);
    const size_t dst_block_bytes = dtype_type_size(dtype);
    const auto* input = src.bytes().data();
    auto* output = dst.storage.data();
    std::atomic<bool> failed{false};
    workers.run(src.desc.numel() / block_cols, [&](int64_t first, int64_t last) {
        // Each worker sees a contiguous range of blocks, even across row boundaries.
        while (first < last) {
            const auto blocks = static_cast<int>(std::min<int64_t>(last - first, std::numeric_limits<int>::max()));
            if (!repack::repack_matrix_blocks(input + first * src_block_bytes, src.desc.dtype,
                                             output + first * dst_block_bytes, dtype, blocks, block_cols)) {
                failed.store(true, std::memory_order_relaxed);
                return;
            }
            first += blocks;
        }
    });
    if (failed.load(std::memory_order_relaxed)) throw std::logic_error("Expected a repacked CUDA matrix format");
    return dst;
}

Tensor upload_cuda_weight(CudaContext& ctx, CudaArena& arena, const HostTensor& src) {
    auto dst = arena.alloc_tensor({src.desc.shape.begin(), src.desc.shape.begin() + src.desc.ndim},
                                  src.desc.dtype, src.desc.name);
    ctx.upload_into(src, dst);
    dst.hadamard_block = src.desc.hadamard_block;
    dst.hadamard_head_dim = src.desc.hadamard_head_dim;
    dst.hadamard_key_heads = src.desc.hadamard_key_heads;
    if (src.hadamard_signs) {
        const auto& signs = *src.hadamard_signs;
        auto device = arena.alloc_tensor({static_cast<int64_t>(signs.size())}, DType::I8);
        const auto desc = Tensor::from_shape({static_cast<int64_t>(signs.size())}, DType::I8, Backend::CPU);
        const auto bytes = std::shared_ptr<const uint8_t>(src.hadamard_signs,
                                                        reinterpret_cast<const uint8_t*>(signs.data()));
        ctx.upload_into(HostTensor::mapped(desc, bytes, signs.size()), device);
        dst.hadamard_signs = device.ptr<int8_t>();
    }
    return dst;
}

size_t cuda_mxfp4_panel_bytes(const HostTensor& src) {
    const auto& d = src.desc;
    if (d.dtype != DType::MXFP4 || d.ndim != 2 || !std::in_range<int>(d.shape[0]) ||
        !std::in_range<int>(d.shape[1]) || !cuda_ops::mxfp4_native_enabled() || !cuda_ops::mxfp4_native_supported()) return 0;
    return cuda_ops::mxfp4_native_weight_bytes(static_cast<int>(d.shape[0]), static_cast<int>(d.shape[1]));
}

Tensor upload_cuda_matrix(CudaContext& ctx, CudaArena& arena, const HostTensor& src,
                          bool is_vocab_head = false, bool pack_native = false) {
    const auto dtype = cuda_matrix_dtype(ctx.cost_hardware(), src, is_vocab_head);
    auto dst = dtype == src.desc.dtype ? upload_cuda_weight(ctx, arena, src) :
                                       upload_cuda_weight(ctx, arena, repack_matrix_for_cuda(ctx.cpu_workers(), src, dtype));
    const auto panel_bytes = pack_native && !is_vocab_head ? cuda_mxfp4_panel_bytes(src) : 0;
    const auto aligned = detail::checked_align_up(arena.used(), size_t{256});
    if (panel_bytes && aligned <= arena.capacity() && panel_bytes <= arena.capacity() - aligned) {
        auto* packed = arena.alloc(panel_bytes);
        cuda_ops::pack_mxfp4_native_weights(dst.ptr(), packed, static_cast<int>(dst.shape[0]),
                                            static_cast<int>(dst.shape[1]), ctx.stream());
        dst.mxfp4_panel = packed;
    }
    return dst;
}

Tensor upload_cuda_ple_matrix(CudaContext& ctx, CudaArena& arena, const HostTensor& src) {
    if (src.desc.dtype == DType::F32) {
        const auto count = src.desc.numel();
        const auto* input = src.data<float>();
        const auto exactly_bf16 = [](float v) {
            const uint32_t bits = std::bit_cast<uint32_t>(v);
            return (bits & 0xffffu) == 0 && (bits & 0x7f800000u) != 0x7f800000u;
        };
        // Some exports store BF16 weights in F32 tensors. Narrow only losslessly.
        if (std::all_of(input, input + count, exactly_bf16)) {
            auto packed = HostTensor::create({src.desc.shape[0], src.desc.shape[1]}, DType::BF16);
            packed.desc.name = src.desc.name;
            convert_f32_to_bf16(input, packed.data<uint16_t>(), count);
            return upload_cuda_weight(ctx, arena, packed);
        }
    }
    return upload_cuda_matrix(ctx, arena, src);
}

DType mla_weight_dtype(DType source) {
    return source == DType::F32 ? DType::F32 : DType::F16;
}

void upload_mla_weights(CudaContext& ctx, CudaArena& arena, const LoadedLayerRaw& raw, CudaDenseGQALayer& layer) {
    auto upload_b = [&](const HostTensor& source, DType dtype) {
        if (source.desc.dtype == dtype) return upload_cuda_weight(ctx, arena, source);
        return upload_cuda_weight(ctx, arena, quantize_host_matrix(to_f32_host(source), dtype));
    };
    if (!raw.mla_kv_b.bytes().empty()) {
        const auto& d = layer.cfg;
        const int heads = d.num_attention_heads, rank = d.mla.latent_rank, dv = d.mla.value_dim;
        const int nope = d.head_dim - d.mla.rope_dims;
        const auto combined = to_f32_host(raw.mla_kv_b);
        auto k = HostTensor::create({heads, rank, nope}, DType::F32);
        auto v = HostTensor::create({heads, dv, rank}, DType::F32);
        for (int h = 0; h < heads; ++h) {
            const float* src = combined.data<float>() + static_cast<size_t>(h) * (nope + dv) * rank;
            float* dst = k.data<float>() + static_cast<size_t>(h) * rank * nope;
            for (int r = 0; r < rank; ++r)
                for (int i = 0; i < nope; ++i) dst[r * nope + i] = src[i * rank + r];
            std::copy_n(src + static_cast<size_t>(nope) * rank, static_cast<size_t>(dv) * rank,
                        v.data<float>() + static_cast<size_t>(h) * dv * rank);
        }
        const auto dtype = mla_weight_dtype(raw.mla_kv_b.desc.dtype);
        layer.mla_k_b = upload_b(k, dtype);
        layer.mla_v_b = upload_b(v, dtype);
    } else {
        layer.mla_k_b = upload_b(raw.mla_k_b, mla_weight_dtype(raw.mla_k_b.desc.dtype));
        layer.mla_v_b = upload_b(raw.mla_v_b, mla_weight_dtype(raw.mla_v_b.desc.dtype));
    }
}

template <size_t Count>
void upload_projections(CudaContext& ctx, CudaArena& arena, const std::array<const HostTensor*, Count>& sources,
                        const std::array<Tensor*, Count>& weights, std::array<Tensor, Count>& packs,
                        bool pack_native = false) {
    for (size_t begin = 0; begin < Count;) {
        size_t end = begin + 1;
        while (end < Count && sources[end]->desc.dtype == sources[begin]->desc.dtype &&
               same_weight_basis(*sources[end], *sources[begin])) ++end;
        if (end == begin + 1) {
            *weights[begin] = upload_cuda_matrix(ctx, arena, *sources[begin], false, pack_native);
        } else {
            std::vector<HostTensor> parts;
            for (size_t i = begin; i < end; ++i) parts.push_back(*sources[i]);
            packs[begin] = upload_cuda_matrix(ctx, arena, concat_rows_same_dtype(parts), false, pack_native);
            int64_t offset = 0;
            for (size_t i = begin; i < end; ++i) {
                const int64_t rows = sources[i]->desc.shape[0];
                *weights[i] = packs[begin].slice_dim0(offset, rows);
                offset += rows;
            }
        }
        begin = end;
    }
}

bool mapped_moe_slots(const MoEConfig& config) {
    return config.dynamic_cache || !config.route_profile.empty();
}

std::vector<MoeLayerHeat> load_moe_heat(std::span<const MoeLayerCost> costs, const MoEConfig& config) {
    const auto& path = config.route_profile;
    return moe_layer_heat(costs, std::filesystem::path(std::u8string(path.begin(), path.end())), config.dynamic_cache);
}

void upload_expert_weights(CudaContext& ctx, CudaArena& arena, CudaSparseMoELayer& layer,
    HostTensor& gate, HostTensor& up, HostTensor& down, std::span<const int32_t> ranking) {
    const int resident = layer.cfg.gpu_resident_experts, experts = layer.cfg.num_experts;
    const auto slots = ranking.empty() ? ranking : ranking.first(resident);
    if (!slots.empty()) {
        layer.expert_to_slot = moe_expert_to_slot(experts, slots);
        layer.d_expert_to_slot = arena.alloc_tensor({experts}, DType::I32);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(layer.d_expert_to_slot.ptr(), layer.expert_to_slot.data(),
            layer.d_expert_to_slot.nbytes(), cudaMemcpyHostToDevice, ctx.stream()));
        if (layer.cfg.dynamic_cache && resident < experts)
            layer.dynamic_cache = std::make_shared<MoeDynamicCache>(experts, slots);
    }
    const bool calibrate = layer.dynamic_cache && ctx.cost_hardware().pcie_h2d_gbps <= 0.0;
    using Clock = std::chrono::steady_clock;
    if (calibrate) ctx.synchronize();
    const auto start = calibrate ? Clock::now() : Clock::time_point{};
    size_t uploaded = 0;
    auto split = [&](HostTensor& weights, Tensor& gpu, HostTensor& cpu) {
        const auto bytes = weights.bytes();
        if (bytes.empty()) return;
        if (!resident) {
            cpu = std::move(weights);
            return;
        }
        const auto& shape = weights.desc.shape;
        gpu = arena.alloc_tensor({resident, shape[1], shape[2]}, weights.desc.dtype);
        if (slots.empty()) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(gpu.ptr(), bytes.data(), gpu.nbytes(),
                                                cudaMemcpyHostToDevice, ctx.stream()));
        } else {
            const size_t unit = bytes.size() / experts;
            for (int slot = 0; slot < resident; ++slot)
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(gpu.ptr<uint8_t>() + unit * slot, bytes.data() + unit * slots[slot],
                                                    unit, cudaMemcpyHostToDevice, ctx.stream()));
        }
        ctx.synchronize();
        uploaded += gpu.nbytes();
        if (resident < experts) {
            if (slots.empty()) cpu = weights.slice_dim0(resident, experts - resident);
            else cpu = std::move(weights);
        }
        weights = {};
    };
    split(gate, layer.gpu_gate_up_w, layer.cpu_gate_up_w);
    split(up, layer.gpu_up_w, layer.cpu_up_w);
    split(down, layer.gpu_down_w, layer.cpu_down_w);
    if (calibrate) {
        const double elapsed_ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
        if (elapsed_ns > 0.0) layer.measured_h2d_gbps = uploaded / elapsed_ns;
    }
    if (ctx.cpu_moe_q8() && resident < experts) {
        auto& workers = ctx.cpu_workers();
        constexpr auto policy = CpuMoeRepackPolicy::IfFaster;
        CpuMoePreparedWeights weights{cpu_moe_prepare_weight(workers, layer.cpu_gate_up_w, policy),
                                      cpu_moe_prepare_weight(workers, layer.cpu_up_w, policy),
                                      cpu_moe_prepare_weight(workers, layer.cpu_down_w, policy)};
        const auto prepared = [](const CpuMoeRepackedMatrix& p) { return p.data || p.has_prefill_cost(); };
        if (prepared(weights.gate) || prepared(weights.up) || prepared(weights.down))
            layer.cpu_prepared_w = std::make_shared<CpuMoePreparedWeights>(std::move(weights));
    }
}

}  // namespace

void CudaModelWeights::init_synthetic(CudaContext& ctx, uint64_t seed, const CudaLoadHooks& hooks) {
    mtp_ = {};
    gemma_inputs_ = {};
    hooks.release_sessions();
    if (streams_weights()) ctx.synchronize();
    stage_.init(ctx, {}, 0);
    gdn_stages_.clear();
    std::mt19937_64 rng(seed);
    int H = (cfg_.arch == "hybrid") ? cfg_.gdn.hidden_size
          : (cfg_.arch == "moe") ? cfg_.moe.hidden_size
          : cfg_.dense.hidden_size;

    tok_embeddings_ = ctx.upload(make_rand_f32({cfg_.vocab_size, H}, rng, 0.1f), true);
    final_norm_w_ = ctx.upload(make_ones_f32({H}), true);
    lm_head_w_ = ctx.upload(make_rand_f32({cfg_.vocab_size, H}, rng, 0.05f), true);
    hooks.allocate_workspace(ctx.weight_arena(), H, cfg_.vocab_size, cfg_.dense.max_seq_len);

    layer_kinds_.clear();
    layer_indices_.clear();
    dense_layers_.clear();
    gdn_layers_.clear();
    moe_layers_.clear();
    std::vector<MoeLayerCost> synthetic_costs(cfg_.num_layers);
    if (cfg_.arch == "moe")
        for (auto& cost : synthetic_costs) cost.experts = cfg_.moe.num_experts;
    const auto heat = load_moe_heat(synthetic_costs, cfg_.moe);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        int kind = 0;
        if (cfg_.arch == "hybrid") kind = ((l % 4) == 3) ? 0 : 1;
        else if (cfg_.arch == "moe") kind = 2;
        layer_kinds_.push_back(kind);

        if (kind == 0) {
            CudaDenseGQALayer L;
            L.cfg = cfg_.dense;
            L.cfg.hidden_size = H;
            int q_dim = L.cfg.num_attention_heads * L.cfg.head_dim;
            int kv_dim = L.cfg.num_key_value_heads * L.cfg.head_dim;
            int I = L.cfg.intermediate_size;
            DType wdt = L.cfg.weight_dtype;

            L.attn_norm_w = ctx.upload(make_ones_f32({H}), true);
            HostTensor hq = make_rand_f32({q_dim, H}, rng, 0.04f);
            HostTensor hk = make_rand_f32({kv_dim, H}, rng, 0.04f);
            HostTensor hv = make_rand_f32({kv_dim, H}, rng, 0.04f);
            const auto q = quantize_host_matrix(hq, wdt);
            const auto k = quantize_host_matrix(hk, wdt);
            const auto v = quantize_host_matrix(hv, wdt);
            upload_projections(ctx, ctx.weight_arena(), {&q, &k, &v}, {&L.q_proj, &L.k_proj, &L.v_proj}, L.projection_packs);
            if (L.cfg.qk_norm) {
                L.q_norm_w = ctx.upload(make_ones_f32({L.cfg.head_dim}), true);
                L.k_norm_w = ctx.upload(make_ones_f32({L.cfg.head_dim}), true);
            }
            L.o_proj = ctx.upload(quantize_host_matrix(make_rand_f32({H, q_dim}, rng, 0.04f), wdt), true);
            L.mlp_norm_w = ctx.upload(make_ones_f32({H}), true);
            L.gate_up_proj = ctx.upload(quantize_host_matrix(make_rand_f32({2 * I, H}, rng, 0.04f), wdt), true);
            L.down_proj = ctx.upload(quantize_host_matrix(make_rand_f32({H, I}, rng, 0.04f), wdt), true);

            layer_indices_.push_back(dense_layers_.size());
            dense_layers_.push_back(std::move(L));
        } else if (kind == 1) {
            CudaGatedDeltaNetLayer L;
            L.cfg = cfg_.gdn;
            L.cfg.hidden_size = H;
            int nk = L.cfg.num_k_heads, nv = L.cfg.num_v_heads, dk = L.cfg.head_k_dim, dv = L.cfg.head_v_dim;
            int conv_dim = 2 * nk * dk + nv * dv;
            int v_dim = nv * dv;
            int I = L.cfg.intermediate_size;
            DType wdt = L.cfg.weight_dtype;

            L.attn_norm_w = ctx.upload(make_ones_f32({H}), true);
            HostTensor hqkv = make_rand_f32({conv_dim, H}, rng, 0.04f);
            HostTensor hz = make_rand_f32({v_dim, H}, rng, 0.04f);
            HostTensor ha = make_rand_f32({nv, H}, rng, 0.04f);
            HostTensor hb = make_rand_f32({nv, H}, rng, 0.04f);
            const auto qkv = quantize_host_matrix(hqkv, wdt);
            const auto z = quantize_host_matrix(hz, wdt);
            const auto a = quantize_host_matrix(ha, wdt);
            const auto b = quantize_host_matrix(hb, wdt);
            upload_projections(ctx, ctx.weight_arena(), {&qkv, &z, &a, &b}, {&L.qkv_proj, &L.z_proj, &L.a_proj, &L.b_proj},
                               L.projection_packs);
            L.conv_w = ctx.upload(make_rand_f32({conv_dim, 4}, rng, 0.1f), true);
            L.conv_bias = ctx.upload(make_rand_f32({conv_dim}, rng, 0.01f), true);
            HostTensor hA = HostTensor::create({nv}, DType::F32);
            for (int i = 0; i < nv; ++i) hA.data<float>()[i] = -2.0f;
            L.A_log = ctx.upload(hA, true);
            L.dt_bias = ctx.upload(make_rand_f32({nv}, rng, 0.02f), true);
            L.norm_w = ctx.upload(make_ones_f32({dv}), true);
            L.o_proj = ctx.upload(quantize_host_matrix(make_rand_f32({H, v_dim}, rng, 0.04f), wdt), true);
            L.mlp_norm_w = ctx.upload(make_ones_f32({H}), true);
            L.gate_up_proj = ctx.upload(quantize_host_matrix(make_rand_f32({2 * I, H}, rng, 0.04f), wdt), true);
            L.down_proj = ctx.upload(quantize_host_matrix(make_rand_f32({H, I}, rng, 0.04f), wdt), true);

            layer_indices_.push_back(gdn_layers_.size());
            gdn_layers_.push_back(std::move(L));
        } else {
            CudaSparseMoELayer L;
            L.cfg = cfg_.moe;
            L.model_layer_index = l;
            L.cfg.hidden_size = H;
            int I = L.cfg.intermediate_size;
            int E = L.cfg.num_experts;
            const int configured = cfg_.gpu_experts.empty() ? L.cfg.gpu_resident_experts : cfg_.gpu_experts.at(l);
            const int gE = std::clamp(moe_gpu_experts_override_ < 0 ? configured : moe_gpu_experts_override_, 0, E);
            int cE = E - gE;
            L.cfg.gpu_resident_experts = gE;

            L.norm_w = ctx.upload(make_ones_f32({H}), true);
            L.router_w = ctx.upload(make_rand_f32({E, H}, rng, 0.1f), true);
            if (!heat.empty()) {
                auto gate = make_rand_f32({E, 2 * I, H}, rng, 0.04f);
                HostTensor up;
                auto down = make_rand_f32({E, H, I}, rng, 0.04f);
                upload_expert_weights(ctx, ctx.weight_arena(), L, gate, up, down, heat[l].ranked_experts);
            } else if (gE > 0) {
                L.gpu_gate_up_w = ctx.upload(make_rand_f32({gE, 2 * I, H}, rng, 0.04f), true);
                L.gpu_down_w = ctx.upload(make_rand_f32({gE, H, I}, rng, 0.04f), true);
            }
            if (heat.empty() && cE > 0) {
                L.cpu_gate_up_w = make_rand_f32({cE, 2 * I, H}, rng, 0.04f);
                L.cpu_down_w = make_rand_f32({cE, H, I}, rng, 0.04f);
            }
            if (L.cfg.has_shared_expert) {
                L.shared_gate_up_w = ctx.upload(make_rand_f32({2 * L.cfg.shared_intermediate_size, H}, rng, 0.04f), true);
                L.shared_down_w = ctx.upload(make_rand_f32({H, L.cfg.shared_intermediate_size}, rng, 0.04f), true);
            }

            layer_indices_.push_back(moe_layers_.size());
            moe_layers_.push_back(std::move(L));
        }
    }
    ctx.synchronize();
    rebuild_ir();
    hooks.start_sessions(ctx.kv_dtype(), 0);
}

static bool upload_raw_model_to_cuda(CudaContext& ctx, CudaArena& resident_arena, LoadedModelRaw& raw,
                                     HybridModelConfig& cfg_out,
                                     Tensor& tok_emb, Tensor& final_norm, Tensor& lm_head,
                                     GemmaLayerInputWeights<Tensor>& gemma_inputs,
                                     const CudaLoadHooks& hooks,
                                     std::vector<int>& layer_kinds, std::vector<size_t>& layer_indices,
                                     std::vector<CudaDenseGQALayer>& dense_layers,
                                     std::vector<CudaGatedDeltaNetLayer>& gdn_layers,
                                     std::vector<CudaSparseMoELayer>& moe_layers,
                                     const std::vector<std::vector<int32_t>>& ranked_experts, bool pack_native,
                                     CudaWeightStaging& stage, std::span<const size_t> trunk_bytes,
                                     std::vector<int>& gdn_stages) {
    cfg_out = raw.cfg;
    const Tensor rope_factors = raw.rope_factors.bytes().empty() ? Tensor{} :
        upload_cuda_weight(ctx, resident_arena, raw.rope_factors);
    int H = cfg_out.dense.hidden_size;
    const bool tied = raw.lm_head_w.bytes().empty();
    tok_emb = tied ? upload_cuda_matrix(ctx, resident_arena, raw.tok_embeddings, true) :
                    upload_cuda_weight(ctx, resident_arena, raw.tok_embeddings);
    final_norm = upload_cuda_weight(ctx, resident_arena, raw.final_norm_w);
    lm_head = tied ? tok_emb : upload_cuda_matrix(ctx, resident_arena, raw.lm_head_w, true);
    gemma_inputs = {};
    if (!raw.gemma_inputs.token_embeddings.bytes().empty()) {
        gemma_inputs.token_embeddings = upload_cuda_weight(ctx, resident_arena, raw.gemma_inputs.token_embeddings);
        gemma_inputs.projection = upload_cuda_matrix(ctx, resident_arena, raw.gemma_inputs.projection, false, pack_native);
        gemma_inputs.norm = upload_cuda_weight(ctx, resident_arena, raw.gemma_inputs.norm);
    }
    cfg_out.dense.weight_dtype = lm_head.dtype;
    hooks.allocate_workspace(resident_arena, H, cfg_out.vocab_size, cfg_out.dense.max_seq_len);

    layer_kinds.clear();
    layer_indices.clear();
    dense_layers.clear();
    gdn_layers.clear();
    moe_layers.clear();

    auto upload_moe = [&](LoadedLayerRaw& lr, CudaArena& arena) {
        CudaSparseMoELayer L;
        L.cfg = cfg_out.moe;
        L.cfg.has_shared_expert = lr.has_shared;
        L.cfg.num_experts = static_cast<int>(lr.router_w.desc.shape[0]);
        const auto layer_index = static_cast<size_t>(&lr - raw.layers.data());
        L.model_layer_index = static_cast<int>(layer_index);
        const int resident = cfg_out.gpu_experts[layer_index];
        L.cfg.gpu_resident_experts = resident;
        L.cfg.intermediate_size = static_cast<int>(lr.experts_down.desc.shape[2]);
        L.geglu = !lr.router_scale.bytes().empty();
        L.norm_w = upload_cuda_weight(ctx, arena, L.geglu ? lr.routed_norm :
                                      lr.mlp_norm.bytes().empty() ? lr.attn_norm : lr.mlp_norm);
        L.router_w = upload_cuda_weight(ctx, arena, lr.router_w);
        if (L.geglu) L.router_scale = upload_cuda_weight(ctx, arena, lr.router_scale);
        if (!lr.shared_gate.bytes().empty()) L.shared_gate_w = upload_cuda_weight(ctx, arena, lr.shared_gate);
        if (!lr.expert_gate_scale.bytes().empty()) L.gate_scale = upload_cuda_weight(ctx, arena, lr.expert_gate_scale);
        if (!lr.expert_up_scale.bytes().empty()) L.up_scale = upload_cuda_weight(ctx, arena, lr.expert_up_scale);
        if (!lr.expert_down_scale.bytes().empty()) L.down_scale = upload_cuda_weight(ctx, arena, lr.expert_down_scale);
        L.cpu_gate_scale = std::move(lr.expert_gate_scale);
        L.cpu_up_scale = std::move(lr.expert_up_scale);
        if (!lr.router_bias.bytes().empty()) L.router_bias = upload_cuda_weight(ctx, arena, lr.router_bias);
        // Expert slots are independently managed by the session, including while other layers run.
        upload_expert_weights(ctx, resident_arena, L, lr.experts_gate_up, lr.experts_up, lr.experts_down,
            ranked_experts.empty() ? std::span<const int32_t>{} : std::span<const int32_t>(ranked_experts[layer_index]));
        if (lr.has_shared) {
            L.cfg.shared_intermediate_size = static_cast<int>(lr.shared_down.desc.shape[1]);
            L.shared_gate_up_w = upload_cuda_weight(ctx, arena, lr.shared_gate_up);
            L.shared_down_w = upload_cuda_weight(ctx, arena, lr.shared_down);
        }
        moe_layers.push_back(std::move(L));
        return static_cast<int>(moe_layers.size() - 1);
    };

    for (size_t i = 0; i < raw.layers.size(); ++i) {
        auto& lr = raw.layers[i];
        const bool streamed = stage.streams_layer(i);
        auto& arena = streamed ? stage.arena(i) : resident_arena;
        if (streamed) {
            if (pack_native) throw std::logic_error("GPU-packed FP4 panels require resident weights");
            stage.begin_load_layer(ctx, i, trunk_bytes[i]);
        }
        auto matrix = [&](const HostTensor& src) { return upload_cuda_matrix(ctx, arena, src, false, pack_native); };
        layer_kinds.push_back(lr.kind);
        if (lr.kind == 0) {
            CudaDenseGQALayer L;
            L.cfg = cfg_out.dense;
            L.cfg.gated_q_attn = lr.gated_q_attn;
            const bool gemma4 = cfg_out.model_architecture == "gemma4";
            L.kv_source_layer = lr.kv_source_layer;
            L.sliding_window = lr.sliding_window;
            L.output_scale = lr.output_scale;
            L.geglu = L.v_norm = gemma4;
            if (gemma4) {
                L.attention_scale = 1.0f;
                L.cfg.num_attention_heads = lr.query_heads;
                L.cfg.num_key_value_heads = lr.kv_heads;
                L.cfg.head_dim = lr.head_dim;
                L.cfg.rope_theta = lr.rope_theta;
                L.cfg.partial_rotary_factor = static_cast<float>(lr.rotary_dims) / lr.head_dim;
                L.cfg.intermediate_size = static_cast<int>(lr.down.desc.shape[1]);
            }
            if (L.sliding_window == 0) L.rope_factors = rope_factors;
            L.attn_norm_w = upload_cuda_weight(ctx, arena, lr.attn_norm);
            if (!lr.attn_post_norm.bytes().empty()) L.attn_post_norm_w = upload_cuda_weight(ctx, arena, lr.attn_post_norm);
            if (!lr.ffn_post_norm.bytes().empty()) L.ffn_post_norm_w = upload_cuda_weight(ctx, arena, lr.ffn_post_norm);
            if (!lr.ple_gate.bytes().empty()) {
                L.ple_gate = upload_cuda_ple_matrix(ctx, arena, lr.ple_gate);
                L.ple_projection = upload_cuda_ple_matrix(ctx, arena, lr.ple_projection);
                L.ple_post_norm = upload_cuda_weight(ctx, arena, lr.ple_post_norm);
            }
            if (L.cfg.mla.latent_rank > 0) {
                L.q_proj = matrix(lr.q_proj);
                if (L.cfg.mla.query_rank > 0) {
                    L.mla_q_a = matrix(lr.mla_q_a);
                    L.mla_q_a_norm = upload_cuda_weight(ctx, arena, lr.mla_q_a_norm);
                }
                L.mla_kv_a = matrix(lr.mla_kv_a);
                L.mla_kv_a_norm = upload_cuda_weight(ctx, arena, lr.mla_kv_a_norm);
                upload_mla_weights(ctx, arena, lr, L);
            } else if (L.kv_source_layer >= 0) {
                L.q_proj = matrix(lr.q_proj);
            } else if (lr.v_proj.bytes().empty()) {
                std::array<Tensor, 2> packs;
                upload_projections(ctx, arena, {&lr.q_proj, &lr.k_proj}, {&L.q_proj, &L.k_proj}, packs, pack_native);
                std::move(packs.begin(), packs.end(), L.projection_packs.begin());
            } else {
                upload_projections(ctx, arena, {&lr.q_proj, &lr.k_proj, &lr.v_proj},
                                   {&L.q_proj, &L.k_proj, &L.v_proj}, L.projection_packs, pack_native);
            }
            if (!lr.q_bias.bytes().empty()) L.q_bias = upload_cuda_weight(ctx, arena, lr.q_bias);
            if (!lr.k_bias.bytes().empty()) L.k_bias = upload_cuda_weight(ctx, arena, lr.k_bias);
            if (!lr.v_bias.bytes().empty()) L.v_bias = upload_cuda_weight(ctx, arena, lr.v_bias);
            if (L.cfg.qk_norm && !lr.q_norm.bytes().empty()) {
                L.q_norm_w = upload_cuda_weight(ctx, arena, lr.q_norm);
                if (!lr.k_norm.bytes().empty()) L.k_norm_w = upload_cuda_weight(ctx, arena, lr.k_norm);
            }
            L.o_proj = matrix(lr.o_proj);
            if (!lr.router_w.bytes().empty()) {
                L.moe_index = upload_moe(lr, arena);
                if (!lr.dense_post_norm.bytes().empty()) {
                    L.dense_post_norm_w = upload_cuda_weight(ctx, arena, lr.dense_post_norm);
                    L.routed_post_norm_w = upload_cuda_weight(ctx, arena, lr.routed_post_norm);
                }
            }
            if (L.moe_index < 0 || L.dense_post_norm_w.data) {
                L.mlp_norm_w = upload_cuda_weight(ctx, arena, lr.mlp_norm);
                if (!lr.gate_up.bytes().empty()) {
                    L.gate_up_proj = matrix(lr.gate_up);
                } else {
                    L.gate_proj = matrix(lr.gate);
                    L.up_proj = matrix(lr.up);
                }
                L.down_proj = matrix(lr.down);
            }
            layer_indices.push_back(dense_layers.size());
            dense_layers.push_back(std::move(L));
        } else if (lr.kind == 1) {
            CudaGatedDeltaNetLayer L;
            L.cfg = cfg_out.gdn;
            L.attn_norm_w = upload_cuda_weight(ctx, arena, lr.attn_norm);
            if (cfg_out.block_diffusion.block_size) {
                // Preview needs QKV and Z without materializing the causal decay projections.
                std::array<Tensor, 2> qkv_z, ab;
                upload_projections(ctx, arena, {&lr.qkv_proj, &lr.z_proj}, {&L.qkv_proj, &L.z_proj}, qkv_z, pack_native);
                upload_projections(ctx, arena, {&lr.a_proj, &lr.b_proj}, {&L.a_proj, &L.b_proj}, ab, pack_native);
                L.projection_packs = {qkv_z[0], qkv_z[1], ab[0], ab[1]};
                L.preview = {upload_cuda_weight(ctx, arena, lr.preview.right_conv),
                             upload_cuda_weight(ctx, arena, lr.preview.logit_scale),
                             upload_cuda_weight(ctx, arena, lr.preview.history_bias),
                             upload_cuda_weight(ctx, arena, lr.preview.history_length)};
            } else {
                upload_projections(ctx, arena, {&lr.qkv_proj, &lr.z_proj, &lr.a_proj, &lr.b_proj},
                                   {&L.qkv_proj, &L.z_proj, &L.a_proj, &L.b_proj}, L.projection_packs, pack_native);
            }
            L.conv_w = upload_cuda_weight(ctx, arena, lr.conv_w);
            L.conv_bias = upload_cuda_weight(ctx, arena, lr.conv_bias);
            L.A_log = upload_cuda_weight(ctx, arena, lr.A_log);
            L.dt_bias = upload_cuda_weight(ctx, arena, lr.dt_bias);
            L.norm_w = upload_cuda_weight(ctx, arena, lr.gdn_norm_w);
            L.o_proj = matrix(lr.o_proj);
            if (!lr.router_w.bytes().empty()) {
                L.moe_index = upload_moe(lr, arena);
            } else {
                L.mlp_norm_w = upload_cuda_weight(ctx, arena, lr.mlp_norm);
                if (!lr.gate_up.bytes().empty()) {
                    L.gate_up_proj = matrix(lr.gate_up);
                } else {
                    L.gate_proj = matrix(lr.gate);
                    L.up_proj = matrix(lr.up);
                }
                L.down_proj = matrix(lr.down);
            }
            layer_indices.push_back(gdn_layers.size());
            gdn_layers.push_back(std::move(L));
            if (stage.capacity()) gdn_stages.push_back(streamed ? static_cast<int>(i) : -1);
        } else {
            layer_indices.push_back(upload_moe(lr, arena));
        }
        // Bind device addresses once and populate their identical host layout
        // directly. Only execution copies the completed image into the window.
        if (streamed) stage.end_load_layer(ctx, i);
    }
    return true;
}

static size_t cuda_model_arena_bytes(const LoadedModelRaw& raw, const CostHardware& hw,
                                     std::span<const int> placements = {}, bool pack_native = false,
                                     const fit_offload::Plan* fit = nullptr, std::span<size_t> trunk_bytes = {}) {
    size_t bytes = 0;
    auto reserve = [&](size_t n) { bytes += (n + 255) & ~size_t{255}; };
    auto weight = [&](const HostTensor& t, bool is_vocab_head = false) {
        if (t.bytes().empty()) return;
        const auto dtype = cuda_matrix_dtype(hw, t, is_vocab_head);
        reserve(t.desc.numel() / dtype_block_size(dtype) * dtype_type_size(dtype));
        if (pack_native && !is_vocab_head) reserve(cuda_mxfp4_panel_bytes(t));
        if (t.hadamard_signs) reserve(t.hadamard_signs->size());
    };
    if (raw.lm_head_w.bytes().empty()) weight(raw.tok_embeddings, true);
    else {
        reserve(raw.tok_embeddings.bytes().size());
        if (raw.tok_embeddings.hadamard_signs) reserve(raw.tok_embeddings.hadamard_signs->size());
    }
    reserve(raw.gemma_inputs.token_embeddings.bytes().size());
    for (const auto* t : {&raw.final_norm_w, &raw.rope_factors, &raw.gemma_inputs.projection, &raw.gemma_inputs.norm}) weight(*t);
    weight(raw.lm_head_w, true);
    const auto& d = raw.cfg.dense;
    reserve(sizeof(float) * static_cast<size_t>(d.hidden_size));
    reserve(sizeof(float) * static_cast<size_t>(raw.cfg.vocab_size));
    reserve(sizeof(int32_t) * (1 + static_cast<size_t>(d.max_seq_len)));
    reserve(sizeof(int32_t));
    reserve(sizeof(int32_t));
    reserve(sizeof(int32_t));
    if (raw.layers.size() > static_cast<size_t>(raw.cfg.num_layers)) {
        for (const auto* tensor : {&raw.mtp_projection, &raw.mtp_embedding, &raw.mtp_enorm, &raw.mtp_hnorm,
                                   &raw.mtp_head_norm}) weight(*tensor);
        weight(raw.mtp_head, true);
        reserve(static_cast<size_t>(d.hidden_size) * sizeof(float));
    }
    for (size_t i = 0; i < raw.layers.size(); ++i) {
        const auto& l = raw.layers[i];
        const auto before = bytes;
        for (const auto* t : {&l.attn_norm, &l.q_proj, &l.k_proj, &l.v_proj, &l.q_norm, &l.k_norm,
                             &l.q_bias, &l.k_bias, &l.v_bias, &l.o_proj, &l.mlp_norm, &l.gate_up,
                             &l.attn_post_norm, &l.ffn_post_norm,
                             &l.ple_gate, &l.ple_projection, &l.ple_post_norm,
                             &l.mla_q_a, &l.mla_q_a_norm, &l.mla_kv_a, &l.mla_kv_a_norm,
                             &l.gate, &l.up, &l.down, &l.z_proj, &l.a_proj, &l.b_proj,
                             &l.conv_w, &l.conv_bias, &l.A_log, &l.dt_bias, &l.gdn_norm_w,
                             &l.preview.right_conv, &l.preview.logit_scale, &l.preview.history_bias, &l.preview.history_length,
                             &l.router_w, &l.router_bias, &l.shared_gate_up, &l.shared_down, &l.shared_gate,
                             &l.router_scale, &l.routed_norm, &l.dense_post_norm, &l.routed_post_norm,
                             &l.expert_gate_scale, &l.expert_up_scale, &l.expert_down_scale}) {
            weight(*t);
        }
        if (d.mla.latent_rank > 0) {
            const auto split_bytes = [](const HostTensor& t) {
                return t.desc.numel() * dtype_type_size(mla_weight_dtype(t.desc.dtype));
            };
            if (l.mla_kv_b.bytes().empty()) {
                reserve(split_bytes(l.mla_k_b));
                reserve(split_bytes(l.mla_v_b));
            } else {
                const size_t unit = static_cast<size_t>(d.num_attention_heads) * d.mla.latent_rank *
                    dtype_type_size(mla_weight_dtype(l.mla_kv_b.desc.dtype));
                reserve(unit * (d.head_dim - d.mla.rope_dims));
                reserve(unit * d.mla.value_dim);
            }
        }
        if (l.kind == 1) weight(l.qkv_proj);
        if ((fit || !trunk_bytes.empty()) && l.kind != 2 && !l.router_w.bytes().empty() &&
            l.router_scale.bytes().empty() && l.mlp_norm.bytes().empty()) {
            // The attention/recurrent and expert block each upload this norm in this layout.
            weight(l.attn_norm);
        }
        if (i < trunk_bytes.size()) trunk_bytes[i] = bytes - before;
        if (fit && i >= fit->resident_layers && i < static_cast<size_t>(raw.cfg.num_layers)) bytes = before;
        for (const auto* t : {&l.experts_gate_up, &l.experts_up, &l.experts_down}) {
            if (t->bytes().empty()) continue;
            const auto experts = static_cast<size_t>(t->desc.shape[0]);
            const int resident = placements.empty() ? 0 : placements[i];
            reserve(t->bytes().size() / experts * resident);
        }
        if (!placements.empty() && placements[i] > 0 && mapped_moe_slots(raw.cfg.moe))
            reserve(l.router_w.desc.shape[0] * sizeof(int32_t));
    }
    return bytes;
}

static CudaPlacementCommitment place_cuda_experts(CudaContext& ctx, LoadedModelRaw& raw, int override_count,
                                 size_t requested_kv_bytes, int active_tokens, int slots,
                                 DType& dtype, bool owns_arena, size_t reclaim_bytes, MoePlacement& choice,
                                 size_t attached_device_bytes, size_t attached_resident_device_bytes,
                                 bool* pack_native, fit_offload::Plan* fit,
                                 std::span<size_t> trunk_bytes) {
    const auto& d = raw.cfg.dense;
    const auto requested_dtype = ctx.requested_kv_dtype();
    const bool mla = d.mla.latent_rank > 0;
    if (mla && requested_dtype && *requested_dtype != DType::F32 && *requested_dtype != DType::F16 &&
        *requested_dtype != DType::Q8_0)
        throw std::invalid_argument("CUDA MLA latent KV supports F32, F16 and Q8_0");
    dtype = mla ? requested_dtype.value_or(DType::F32) : ctx.kv_dtype();
    bool q8_compatible = true;
    size_t kv_page_bytes = 0, q8_page_bytes = 0, session_bytes = 0, recurrent_bytes = 0;
    const auto align = [](size_t bytes) { return (bytes + 255) & ~size_t{255}; };
    const size_t max_pages = 1 + (d.max_seq_len - 1) / kKvPageTokens;
    std::vector<MoeLayerCost> costs(raw.layers.size());
    int expert_layers = 0;
    for (size_t i = 0; i < raw.layers.size(); ++i) {
        const auto& layer = raw.layers[i];
        if (layer.kind == 0 && layer.kv_source_layer < 0) {
            const int heads = layer.kv_heads > 0 ? layer.kv_heads : d.num_key_value_heads;
            const int dim = mla ? d.mla.latent_width() : layer.head_dim > 0 ? layer.head_dim : d.head_dim;
            q8_compatible &= dim % 32 == 0;
            if (kv_key_dtype(dtype) == DType::Q8_0 && dim % 32)
                throw std::invalid_argument("Q8_0 KV requires an aligned head dimension or MLA latent width");
            kv_page_bytes += fit_offload::kv_page_bytes(dtype, kKvPageTokens, heads, dim, mla);
            if (q8_compatible)
                q8_page_bytes += fit_offload::kv_page_bytes(DType::Q8_0, kKvPageTokens, heads, dim, mla);
            session_bytes += align(max_pages * sizeof(uint8_t*));
        } else if (layer.kind == 1) {
            const auto& g = raw.cfg.gdn;
            const auto bytes = align(layer.conv_w.desc.shape[0] * 3 * sizeof(float)) +
                align(static_cast<size_t>(g.num_v_heads) * g.head_k_dim * g.head_v_dim * sizeof(float));
            session_bytes += bytes;
            recurrent_bytes += bytes;
        }
        if (layer.router_w.bytes().empty()) continue;
        auto& c = costs[i];
        c.experts = static_cast<int>(layer.router_w.desc.shape[0]);
        c.top_k = raw.cfg.moe.top_k;
        c.hidden = raw.cfg.moe.hidden_size;
        c.mapped_slots = mapped_moe_slots(raw.cfg.moe);
        c.expert_tensor_bytes = {layer.experts_gate_up.bytes().size() / c.experts, layer.experts_up.bytes().size() / c.experts,
                                 layer.experts_down.bytes().size() / c.experts};
        ++expert_layers;
    }

    if (active_tokens <= 0) active_tokens = d.max_seq_len;
    active_tokens = std::min(active_tokens, d.max_seq_len);
    const auto desired_pages = static_cast<size_t>(1 + (active_tokens - 1) / kKvPageTokens);
    auto bytes_for = [&](size_t page) { return fit_offload::kv_commitment(page, requested_kv_bytes, desired_pages); };
    if (kv_is_block_quantized(dtype) && !q8_compatible)
        throw std::invalid_argument(std::string(dtype_name(dtype)) + " KV requires head dimensions divisible by 32");
    size_t kv_bytes = bytes_for(kv_page_bytes);
    session_bytes *= static_cast<size_t>(slots);
    auto log_kv = [&] {
        if (kv_page_bytes && !kv_bytes)
            throw std::invalid_argument("KV budget requires one page of " + std::to_string(kv_page_bytes) +
                                        " bytes, but configured " + std::to_string(requested_kv_bytes) + " bytes");
        std::clog << "KV placement kv_dtype_requested=" << (requested_dtype ? dtype_name(*requested_dtype) : "auto")
              << " kv_dtype=" << dtype_name(dtype)
              << " committed_bytes=" << kv_bytes
              << " page_table_and_state_bytes=" << session_bytes << " slots=" << slots
              << " active_token_capacity=" << (kv_page_bytes == 0 ? static_cast<size_t>(d.max_seq_len) :
                  std::min(static_cast<size_t>(d.max_seq_len), kv_bytes / kv_page_bytes * kKvPageTokens)) << '\n';
    };

    raw.cfg.gpu_experts.assign(raw.layers.size(), 0);
    const auto memory = sample_cuda_memory(ctx, true);
    const size_t scratch = ctx.scratch_arena().capacity();
    const size_t profile_bytes = static_cast<size_t>(std::min(static_cast<double>(memory.total),
        ctx.device_profile().vram_total_mb * 1024.0 * 1024.0));
    // Scratch is already charged by both live samples. Only adjust it in a
    // separate, lower profile cap (which is a total, not a free-byte sample).
    const bool profile_capped = profile_bytes && profile_bytes < memory.total;
    const size_t profile_used = fit_offload::add(scratch, attached_resident_device_bytes);
    const size_t profile_limit = profile_capped
        ? profile_bytes - std::min(profile_bytes, profile_used) : memory.total;
    const auto headroom = memory.headroom(reclaim_bytes);
    auto static_reserve = memory.static_reserve(ctx.device_profile().elastic_vram);
    const auto model_budget_after_attachments = [&](size_t bytes) {
        const auto available = std::min(bytes, profile_limit);
        return available - std::min(available, attached_device_bytes);
    };
    auto effective = model_budget_after_attachments(headroom - std::min(headroom, static_reserve));
    // Runtime growth is already covered by the local cushion with live NVML,
    // but keep charging it within an independent, explicitly lower profile cap.
    const auto growth = memory.nvml_free && !profile_capped ? 0 : fit_offload::kRuntimeHeadroom;
    auto runtime_reserve = fit ? fit_offload::add(growth, recurrent_bytes) : 0;
    auto available = effective - std::min(effective, runtime_reserve);
    const auto log_memory = [&] {
        std::clog << " cuda_free_bytes=" << memory.free << " cuda_total_bytes=" << memory.total;
        if (memory.wddm)
            std::clog << " wddm_budget_bytes=" << memory.wddm->budget
                      << " wddm_current_usage_bytes=" << memory.wddm->usage;
        if (memory.nvml_free) std::clog << " nvml_free_bytes=" << *memory.nvml_free;
        std::clog << " wddm_residency_reserve_bytes=" << static_reserve
                  << " reclaimable_bytes=" << reclaim_bytes << " allocated_scratch_bytes=" << scratch
                  << " attached_device_bytes=" << attached_device_bytes
                  << " attached_resident_device_bytes=" << attached_resident_device_bytes
                  << " profile_limit_bytes=" << profile_limit << " effective_budget_bytes=" << effective
                  << " runtime_reserve_bytes=" << runtime_reserve << " usable_bytes=" << available;
    };
    const auto arena_remaining = owns_arena ? std::numeric_limits<size_t>::max() :
        ctx.weight_arena().capacity() - ctx.weight_arena().used();
    const size_t all_fixed = cuda_model_arena_bytes(raw, ctx.cost_hardware(), {}, false, nullptr, trunk_bytes);
    size_t fixed = all_fixed;
    if (!fit && fixed > arena_remaining) throw std::runtime_error("CUDA weight arena cannot fit mandatory model weights");
    size_t explicit_expert_bytes = 0;
    if (override_count >= 0) {
        for (size_t i = 0; i < costs.size(); ++i) {
            raw.cfg.gpu_experts[i] = std::min(override_count, costs[i].experts);
            explicit_expert_bytes += costs[i].gpu_bytes(raw.cfg.gpu_experts[i]);
        }
    }
    const auto q8_bytes = bytes_for(q8_page_bytes);
    auto select_q8 = [&] {
        dtype = DType::Q8_0;
        kv_bytes = q8_bytes;
        kv_page_bytes = q8_page_bytes;
    };
    if (fit) {
        int copy_engines = 0;
        FUSIONRT_CUDA_CHECK(cudaDeviceGetAttribute(&copy_engines, cudaDevAttrAsyncEngineCount, ctx.info().device_id));
        const auto shared = all_fixed - std::accumulate(trunk_bytes.begin(), trunk_bytes.end(), size_t{0});
        fit_offload::Budget budget{available, arena_remaining, fit_offload::add(shared, explicit_expert_bytes),
                                   session_bytes, kv_bytes, owns_arena};
        *fit = fit_offload::plan(budget, trunk_bytes, copy_engines > 0);
        // Do not override an explicit dtype (or shrink context). In auto mode try Q8_0
        // if it can keep more layers resident or reach the requested page count.
        const bool recovers_pages = kv_page_bytes && (!kv_bytes ||
            (q8_bytes && kv_bytes / kv_page_bytes < desired_pages && q8_bytes / q8_page_bytes >= desired_pages));
        if (!requested_dtype && q8_compatible && q8_bytes &&
            (!fit->fits || fit->resident_layers < trunk_bytes.size() || recovers_pages)) {
            budget.kv_bytes = q8_bytes;
            const auto q8 = fit_offload::plan(budget, trunk_bytes, copy_engines > 0);
            const bool gains_overlap = q8.resident_layers == fit->resident_layers && q8.slots[1] && !fit->slots[1];
            if ((!fit->fits && q8.minimum_device_bytes < fit->minimum_device_bytes) ||
                (q8.fits && (!fit->fits || q8.resident_layers > fit->resident_layers || gains_overlap || recovers_pages))) {
                *fit = q8;
                select_q8();
            }
        }
        bool tight_eager = false;
        if (!expert_layers && !profile_capped && fit->resident_layers < trunk_bytes.size()) {
            const size_t tight_available = model_budget_after_attachments(memory.tight_eager_headroom(reclaim_bytes));
            if (tight_available > available) {
                auto eager_budget = budget;
                eager_budget.device_bytes = tight_available;
                eager_budget.kv_bytes = kv_bytes;
                // The capture guard still requires the normal local margin plus
                // Graph headroom; optional checkpoints can be kept on the host.
                const auto full = [&](const fit_offload::Plan& p) {
                    return p.fits && p.resident_layers == trunk_bytes.size();
                };
                auto eager = fit_offload::plan(eager_budget, trunk_bytes, copy_engines > 0);
                if (!full(eager) && !requested_dtype && q8_compatible && q8_bytes && q8_bytes < kv_bytes) {
                    eager_budget.kv_bytes = q8_bytes;
                    eager = fit_offload::plan(eager_budget, trunk_bytes, copy_engines > 0);
                    if (full(eager)) select_q8();
                }
                if (full(eager)) {
                    *fit = eager;
                    tight_eager = true;
                    available = effective = tight_available;
                    static_reserve = fit_offload::kRuntimeHeadroom;
                    runtime_reserve = 0;
                }
            }
        }
        std::clog << "Fit budget";
        if (tight_eager) std::clog << " tight_eager_residency=true";
        log_memory();
        std::clog << '\n';
        if (!fit->fits) {
            log_kv();
            throw std::runtime_error(fit_offload::failure_message(budget, *fit));
        }
        fixed = fit->resident_weights - explicit_expert_bytes;
    }
    const size_t overhead = fit_offload::add(owns_arena ? fixed : 0,
        fit_offload::add(session_bytes, fit ? fit->window_bytes : 0));
    const auto arena_limit = owns_arena ? arena_remaining : arena_remaining - fixed;
    const size_t fixed_budget = fit_offload::add(overhead, owns_arena ? explicit_expert_bytes : 0);
    auto fits = [&](size_t bytes) { return fixed_budget <= available && bytes <= available - fixed_budget; };
    if (!fit && !requested_dtype && q8_compatible && q8_bytes && fits(q8_bytes) &&
        (!fits(kv_bytes) || !kv_bytes ||
         (kv_bytes / kv_page_bytes < desired_pages && q8_bytes / q8_page_bytes >= desired_pages))) {
        select_q8();
    }
    double dispatch_us = 0;
    const auto heat = load_moe_heat(costs, raw.cfg.moe);
    const bool balanced = raw.cfg.moe.dynamic_cache && raw.cfg.moe.route_profile.empty();
    // Reserve capture separately from the WDDM cushion: the live guard needs
    // that cushion to remain even after lazy runtime allocations and KV growth.
    const size_t graph_target = expert_layers && ctx.device_profile().recommend_cuda_graph ? memory.graph_reserve() : 0;
    const size_t graph_growth = fit_offload::kRuntimeHeadroom - (fit ? growth : 0);
    const auto budget_for = [&](size_t kv) {
        return cuda_moe_device_budget(available, fixed_budget, kv, graph_target, graph_growth);
    };
    if (expert_layers && override_count < 0) {
        auto& pool = ctx.cpu_workers();
        auto empty = [](int64_t, int64_t) {};
        pool.run(pool.count(), empty);
        const auto start = std::chrono::steady_clock::now();
        constexpr int trials = 32;
        for (int i = 0; i < trials; ++i) pool.run(pool.count(), empty);
        dispatch_us = 2.0 * std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / trials;
        if (owns_arena && (!fit || !fit->window_bytes) && !requested_dtype && dtype == DType::F16 &&
            q8_compatible && q8_bytes && kv_bytes) {
            const auto min_kv = std::min(kv_bytes, q8_bytes);
            const auto budget = budget_for(min_kv);
            if (budget.fits) {
                auto moe_fit = select_moe_kv_precision(costs, budget.expert_bytes + min_kv, arena_limit,
                    kv_bytes, q8_bytes, ctx.cost_hardware(), dispatch_us, heat, balanced);
                if (moe_fit.dtype == DType::Q8_0) select_q8();
                choice = std::move(moe_fit.experts);
            }
        }
    }
    log_kv();
    if (fit) {
        std::clog << "Fit placement gpu_resident_layers=" << fit->resident_layers << '/' << trunk_bytes.size()
                  << " host_streamed_layers=" << trunk_bytes.size() - fit->resident_layers
                  << " planned_host_weight_bytes=" << all_fixed - fixed
                  << " resident_shared_and_layer_bytes=" << fixed << " weight_window_bytes=" << fit->window_bytes
                  << " active_kv_bytes=" << kv_bytes << " active_kv_device=true"
                  << " required_device_bytes=" << fixed_budget + kv_bytes;
        std::clog << " staging_slots=" << (fit->slots[0] != 0) + (fit->slots[1] != 0);
        std::clog << '\n';
    }
    const auto budget = budget_for(kv_bytes);
    if (!budget.fits) throw std::runtime_error("Model mandatory weights, KV commitment, and session state need " +
        std::to_string(fit_offload::add(fixed_budget, kv_bytes)) + " VRAM bytes, but the current budget is " +
        std::to_string(available));
    auto consider_native_panels = [&](size_t margin) {
        if (!pack_native || !owns_arena || (fit && fit->window_bytes) ||
            !cuda_ops::mxfp4_native_enabled() || !cuda_ops::mxfp4_native_supported()) return;
        const auto additional = cuda_model_arena_bytes(raw, ctx.cost_hardware(), {}, true, fit) - fixed;
        *pack_native = additional > 0 && additional <= margin;
    };
    if (!expert_layers) {
        consider_native_panels(budget.expert_bytes);
        return {kv_bytes, 0};
    }
    // Explicit GPU slots were already charged in fixed_budget. Suballocating
    // an already resident arena uses its own limit, not additional device bytes.
    const size_t expert_budget = owns_arena ? budget.expert_bytes + explicit_expert_bytes : arena_limit;
    if (override_count < 0) {
        if (choice.gpu_experts.empty())
            choice = select_moe_placement(costs, expert_budget, ctx.cost_hardware(), dispatch_us, heat, balanced);
        raw.cfg.gpu_experts = std::move(choice.gpu_experts);
    } else {
        for (const auto& layer : heat) choice.ranked_experts.push_back(layer.ranked_experts);
    }

    size_t expert_gpu = 0, expert_cpu = 0;
    int full_layers = 0, boundary = -1, full_prefix = 0, experts_total = 0, experts_gpu = 0;
    for (size_t i = 0; i < costs.size(); ++i) {
        const auto& c = costs[i];
        if (!c.experts) continue;
        const int n = raw.cfg.gpu_experts[i];
        expert_gpu += c.gpu_bytes(n);
        expert_cpu += static_cast<size_t>(c.experts - n) *
            std::accumulate(c.expert_tensor_bytes.begin(), c.expert_tensor_bytes.end(), size_t{0});
        experts_total += c.experts;
        experts_gpu += n;
        if (n == c.experts) {
            ++full_layers;
            if (boundary < 0) ++full_prefix;
        } else if (boundary < 0) boundary = static_cast<int>(i);
    }
    if (expert_gpu > expert_budget) throw std::invalid_argument("Requested GPU expert placement needs " +
        std::to_string(expert_gpu) + " bytes, but the expert budget is " + std::to_string(expert_budget));
    consider_native_panels(expert_budget - expert_gpu);
    raw.cfg.moe.gpu_resident_experts = *std::max_element(raw.cfg.gpu_experts.begin(), raw.cfg.gpu_experts.end());
    std::clog << "MoE VRAM snapshot";
    log_memory();
    std::clog << " shared_bytes=" << fixed << " active_kv_bytes=" << kv_bytes
              << " graph_reserve_bytes=" << budget.graph_bytes
              << " graph_runtime_growth_bytes=" << budget.graph_growth_bytes
              << " expert_budget_bytes=" << expert_budget << " expert_gpu_bytes=" << expert_gpu
              << " expert_cpu_bytes=" << expert_cpu << " margin_bytes=" << expert_budget - expert_gpu << '\n';
    constexpr const char* names[] = {"uniform", "prefix", "prefix_boundary", "route_heat"};
    std::clog << "MoE placement gpu_resident_total=" << experts_gpu << " cpu_cold_total=" << experts_total - experts_gpu
              << " full_gpu_layers=" << full_layers << " full_gpu_prefix=" << full_prefix << " boundary_layer=" << boundary
              << " threads=" << ctx.cpu_workers().count() << " layout=" << (override_count < 0 ? names[choice.choice] : "explicit");
    if (override_count < 0) {
        const auto& hw = ctx.cost_hardware();
        std::clog << " uniform_us=" << choice.candidate_us[0] << " prefix_us=" << choice.candidate_us[1]
                  << " prefix_boundary_us=" << choice.candidate_us[2] << " cpu_dispatch_us=" << dispatch_us
                  << " cpu_gbps=" << hw.cpu_q4_gemv_gbps << " gpu_gbps=" << hw.hbm_bw_gbps;
        if (!heat.empty()) std::clog << " route_heat_us=" << choice.candidate_us[3];
    }
    std::clog << " gpu_experts=";
    for (size_t i = 0; i < raw.cfg.gpu_experts.size(); ++i) std::clog << (i ? "," : "") << raw.cfg.gpu_experts[i];
    std::clog << '\n';
    return {kv_bytes, budget.graph_bytes};
}

void CudaModelWeights::set_moe_gpu_experts(int count) {
    if (count < -1) throw std::invalid_argument("Expected --moe-gpu-experts >= -1");
    moe_gpu_experts_override_ = count;
}

CudaArena& CudaModelWeights::select_load_arena(CudaContext& ctx, bool private_weights, bool& resize) {
    auto& arena = ctx.weight_arena();
    const auto owner = ctx.weight_arena_owner_.lock();
    if (private_weights || (owner && owner != weight_arena_owner_) ||
        (arena.capacity() && ctx.owned_weight_end_ && *ctx.owned_weight_end_ != arena.used())) {
        resize = true;
        return gguf_weights_;
    }
    resize = arena.capacity() == 0 || ctx.owned_weight_end_.has_value();
    return arena;
}

bool CudaModelWeights::load_gguf(CudaContext& ctx, const std::string& path, std::string* err,
                            int max_seq_override, bool own_weights, CudaLoadSettings settings,
                            const CudaLoadHooks& hooks) {
    LoadedModelRaw raw;
    if (!parse_gguf_model_raw(path, max_seq_override, raw, err)) return false;
    if (load_mtp_ && raw.mtp_projection.bytes().empty()) {
        if (err) *err = "--spec-mtp requires a Qwen GGUF with an integrated NextN block";
        return false;
    }
    if (!load_mtp_) raw.layers.resize(raw.cfg.num_layers);
    bool resize = false;
    auto& weights = select_load_arena(ctx, own_weights, resize);
    const bool private_weights = &weights == &gguf_weights_;
    if (!private_weights) settings.releasable_session_bytes += gguf_weights_.capacity();
    raw.cfg.moe.route_profile = cfg_.moe.route_profile;
    raw.cfg.moe.dynamic_cache = cfg_.moe.dynamic_cache;
    DType kv_dtype;
    MoePlacement placement;
    bool pack_native = false;
    fit_offload::Plan fit;
    auto* plan = auto_fit_ ? &fit : nullptr;
    std::vector<size_t> trunk_bytes(plan ? raw.cfg.num_layers : 0);
    const auto budget = place_cuda_experts(ctx, raw, moe_gpu_experts_override_, settings.requested_kv_bytes,
        settings.commitment_tokens, settings.slots, kv_dtype, resize,
        settings.releasable_session_bytes + stage_.capacity() + (resize ? weights.capacity() : 0), placement,
        settings.attached_device_bytes, settings.attached_resident_device_bytes, &pack_native, plan, trunk_bytes);
    const size_t bytes = resize ? cuda_model_arena_bytes(raw, ctx.cost_hardware(), raw.cfg.gpu_experts, pack_native, plan) : 0;
    ctx.synchronize();
    hooks.release_sessions();
    stage_.init(ctx, {}, 0);
    gdn_stages_.clear();
    mtp_ = {};
    if (!private_weights) gguf_weights_.release();
    hooks.set_placement(kv_dtype, budget);
    if (resize) {
        if (weights.capacity() != bytes) weights.init(bytes);
        else weights.reset();
        if (!private_weights) {
            ctx.weight_arena_owner_ = weight_arena_owner_;
            ctx.owned_weight_end_ = weights.used();
        }
    }
    stage_.init(ctx, fit, raw.cfg.num_layers);
    if (stage_.capacity()) std::clog << "Fit streaming async_h2d=" << stage_.overlaps() << '\n';
    CudaContext::WeightUploadBatch uploads(ctx);
    if (!upload_raw_model_to_cuda(ctx, weights, raw, cfg_, tok_embeddings_, final_norm_w_, lm_head_w_, gemma_inputs_,
                                    hooks,
                                    layer_kinds_, layer_indices_, dense_layers_, gdn_layers_, moe_layers_,
                                    placement.ranked_experts, pack_native, stage_, trunk_bytes, gdn_stages_)) {
        return false;
    }
    if (load_mtp_) {
        mtp_.projection = upload_cuda_matrix(ctx, weights, raw.mtp_projection, false, pack_native);
        mtp_.projection_scale = raw.mtp_projection_scale;
        mtp_.head_scale = raw.mtp_head_scale;
        mtp_.enorm = upload_cuda_weight(ctx, weights, raw.mtp_enorm);
        mtp_.hnorm = upload_cuda_weight(ctx, weights, raw.mtp_hnorm);
        mtp_.embedding = raw.mtp_embedding.bytes().empty() ?
            tok_embeddings_ : upload_cuda_weight(ctx, weights, raw.mtp_embedding);
        mtp_.head = raw.mtp_head.bytes().empty() ? lm_head_w_ : upload_cuda_matrix(ctx, weights, raw.mtp_head, true);
        mtp_.head_norm = raw.mtp_head_norm.bytes().empty() ?
            final_norm_w_ : upload_cuda_weight(ctx, weights, raw.mtp_head_norm);
        hooks.allocate_mtp_seed(weights, cfg_.dense.hidden_size);
    }
    uploads.finish();
    rebuild_ir();
    const bool borrow = resize && moe_gpu_experts_override_ < 0 && budget.kv_bytes && !mapped_moe_slots(cfg_.moe);
    hooks.start_sessions(kv_dtype, borrow ? moe_layers_.size() : 0);
    if (!private_weights && resize) ctx.owned_weight_end_ = weights.used();
    return true;
}

bool CudaModelWeights::load_safetensors(CudaContext& ctx, const std::string& path, std::string* err, int max_seq_override,
                                    CudaLoadSettings settings, const CudaLoadHooks& hooks) {
    LoadedModelRaw raw;
    if (load_mtp_) {
        if (err) *err = "--spec-mtp requires a GGUF model";
        return false;
    }
    if (!parse_safetensors_model_raw(path, max_seq_override, raw, err)) return false;
    bool resize = false;
    auto& weights = select_load_arena(ctx, false, resize);
    const bool private_weights = &weights == &gguf_weights_;
    if (!private_weights) settings.releasable_session_bytes += gguf_weights_.capacity();
    raw.cfg.moe.route_profile = cfg_.moe.route_profile;
    raw.cfg.moe.dynamic_cache = cfg_.moe.dynamic_cache;
    DType kv_dtype;
    MoePlacement placement;
    fit_offload::Plan fit;
    auto* plan = auto_fit_ ? &fit : nullptr;
    std::vector<size_t> trunk_bytes(plan ? raw.cfg.num_layers : 0);
    const auto budget = place_cuda_experts(ctx, raw, moe_gpu_experts_override_, settings.requested_kv_bytes,
        settings.commitment_tokens, settings.slots, kv_dtype, resize,
        settings.releasable_session_bytes + stage_.capacity() + (resize ? weights.capacity() : 0), placement,
        settings.attached_device_bytes, settings.attached_resident_device_bytes, nullptr, plan, trunk_bytes);
    const size_t bytes = resize ? cuda_model_arena_bytes(raw, ctx.cost_hardware(), raw.cfg.gpu_experts, false, plan) : 0;
    ctx.synchronize();
    hooks.release_sessions();
    stage_.init(ctx, {}, 0);
    gdn_stages_.clear();
    mtp_ = {};
    if (!private_weights) gguf_weights_.release();
    hooks.set_placement(kv_dtype, budget);
    if (resize) {
        if (weights.capacity() != bytes) weights.init(bytes);
        else weights.reset();
        if (!private_weights) {
            ctx.weight_arena_owner_ = weight_arena_owner_;
            ctx.owned_weight_end_ = weights.used();
        }
    }
    stage_.init(ctx, fit, raw.cfg.num_layers);
    if (stage_.capacity()) std::clog << "Fit streaming async_h2d=" << stage_.overlaps() << '\n';
    CudaContext::WeightUploadBatch uploads(ctx);
    if (!upload_raw_model_to_cuda(ctx, weights, raw, cfg_, tok_embeddings_, final_norm_w_, lm_head_w_, gemma_inputs_,
                                    hooks,
                                    layer_kinds_, layer_indices_, dense_layers_, gdn_layers_, moe_layers_,
                                    placement.ranked_experts, false, stage_, trunk_bytes, gdn_stages_)) {
        return false;
    }
    uploads.finish();
    rebuild_ir();
    const bool borrow = resize && moe_gpu_experts_override_ < 0 && budget.kv_bytes && !mapped_moe_slots(cfg_.moe);
    hooks.start_sessions(kv_dtype, borrow ? moe_layers_.size() : 0);
    if (!private_weights && resize) ctx.owned_weight_end_ = weights.used();
    return true;
}

void CudaModelWeights::set_device_profile(CudaContext& ctx, const DeviceProfile& profile) {
    ctx.set_device_profile(profile);
    recommend_cuda_graph_ = ctx.device_profile().recommend_cuda_graph;
}

void CudaModelWeights::inspect_cuda(CudaContext& ctx, ModelMemory& result) const {
    result.persistent_bytes += gguf_weights_.capacity() ? gguf_weights_.used() : ctx.weight_arena().used();
    result.weight_stream_window_bytes = stage_.capacity();
    result.persistent_bytes += result.weight_stream_window_bytes;
    result.host_weight_bytes += stage_.host_bytes();
    std::unordered_set<const void*> counted;
    auto count = [&](std::initializer_list<const Tensor*> weights) {
        for (const auto* w : weights) {
            // Staged layers alias the same window, so by-dtype device weights report only resident bytes.
            if (stage_.aliases(w->data)) continue;
            if (w->data && counted.insert(w->ptr()).second) result.weight_bytes[w->dtype] += w->nbytes();
        }
    };
    count({&tok_embeddings_, &lm_head_w_, &final_norm_w_, &gemma_inputs_.token_embeddings,
           &gemma_inputs_.projection, &gemma_inputs_.norm});
    for (const auto& l : dense_layers_) {
        count({&l.attn_norm_w, &l.q_proj, &l.k_proj, &l.v_proj, &l.q_bias, &l.k_bias, &l.v_bias,
               &l.q_norm_w, &l.k_norm_w, &l.rope_factors, &l.o_proj, &l.mlp_norm_w,
               &l.gate_up_proj, &l.gate_proj, &l.up_proj, &l.down_proj, &l.attn_post_norm_w, &l.ffn_post_norm_w,
               &l.ple_gate, &l.ple_projection, &l.ple_post_norm,
               &l.mla_q_a, &l.mla_q_a_norm, &l.mla_kv_a, &l.mla_kv_a_norm, &l.mla_k_b, &l.mla_v_b});
    }
    for (const auto& l : gdn_layers_) {
        count({&l.attn_norm_w, &l.qkv_proj, &l.z_proj, &l.a_proj, &l.b_proj, &l.conv_w, &l.conv_bias,
               &l.A_log, &l.dt_bias, &l.norm_w, &l.o_proj, &l.mlp_norm_w, &l.gate_up_proj,
               &l.gate_proj, &l.up_proj, &l.down_proj});
    }
    for (const auto& l : moe_layers_) {
        if (l.cpu_prepared_w) {
            const auto& w = *l.cpu_prepared_w;
            result.host_weight_bytes += w.gate.bytes + w.up.bytes + w.down.bytes;
        }
        count({&l.norm_w, &l.router_w, &l.router_bias, &l.gpu_gate_up_w, &l.gpu_up_w, &l.gpu_down_w,
               &l.d_expert_to_slot, &l.shared_gate_up_w, &l.shared_down_w});
    }
}

}  // namespace fusionrt
#endif
