#include "cuda_ple_upload.h"
#include "fusionrt/cost_model.h"
#include "expert_store.h"
#include "cuda_weights.h"
#include "fusionrt/elastic_host_memory.h"
#include "cuda_ir.h"
#include "cuda_memory_budget.h"
#include "cuda_placement.h"
#include "cuda_weight_layout.h"
#include "cuda_moe_pool.h"
#include "cuda_moe_async_dispatcher.h"
#include "cuda_ranked_moe.h"
#include "cuda_moe_prefetch.h"
#include "cuda_expert_cache.h"
#include "cuda_moe_window.h"
#include "model_loader.h"
#include "cuda_mapped_load.h"
#include "cuda_dense_upload.h"
#include "../core/cpu_moe_repack.h"
#include "../core/moe_residency.h"
#include "../core/ngram_table.h"
#include "fusionrt/repack.h"
#include "fusionrt/cuda_kernels.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <utility>

namespace fusionrt {
using namespace model_io;

namespace {

// Large Safetensors MoE models benefit from storing eligible BF16 linears
// as Q8_A. Requires an untied lm_head so the token lookup table stays intact.
bool dense_q8_eligible(const LoadedModelRaw& raw) {
    if (raw.lm_head_w.bytes().empty()) return false;  // tied embeddings: skip
    int moe_layers = 0, experts = 0;
    for (const auto& layer : raw.layers) {
        if (layer.router_w.bytes().empty() || layer.router_w.desc.ndim < 1) continue;
        ++moe_layers;
        experts = std::max(experts, static_cast<int>(layer.router_w.desc.shape[0]));
    }
    return moe_layers >= 16 && experts >= 32;
}

// Sets the thread-local dense-compression policy for the duration of a load and
// restores it on every exit path.
struct DenseQ8Guard {
    explicit DenseQ8Guard(const LoadedModelRaw& raw) : prev_(cuda_dense_q8_compression()) {
        set_cuda_dense_q8_compression(prev_ || dense_q8_eligible(raw));
    }
    ~DenseQ8Guard() { set_cuda_dense_q8_compression(prev_); }
    DenseQ8Guard(const DenseQ8Guard&) = delete;
    DenseQ8Guard& operator=(const DenseQ8Guard&) = delete;
    bool prev_;
};

// Q2_0 block layout: fp16 scale followed by 16 bytes of 2-bit ternary quants
// (GGML ID 42, group 64). The codec reads (q + 1) & 3, so encode in that space.
void quantize_row_q2_0_host(const float* src, uint8_t* dst, int64_t cols) {
    constexpr int64_t block = 64;
    for (int64_t base = 0; base < cols; base += block) {
        float max_abs = 0.0f;
        for (int64_t i = 0; i < block; ++i) max_abs = std::max(max_abs, std::fabs(src[base + i]));
        const uint16_t scale_bits = fp32_to_fp16(max_abs);
        std::memcpy(dst, &scale_bits, sizeof(scale_bits));
        std::memset(dst + 2, 0, 16);
        const float scale = fp16_to_fp32(scale_bits);
        if (scale > 0.0f) {
            for (int64_t i = 0; i < block; ++i) {
                const long quant = std::lround(src[base + i] / scale);
                const uint8_t packed = static_cast<uint8_t>(std::clamp<long>(quant, -1, 1) + 1);
                dst[2 + i / 4] |= static_cast<uint8_t>(packed << (2 * (i % 4)));
            }
        }
        dst += 18;
    }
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

void quantize_cuda_rows(CpuWorkers& workers, const HostTensor& src, DType dtype, uint8_t* dst_bytes) {
    const int64_t rows = src.desc.shape[0];
    const int64_t cols = src.desc.shape[1];
    const size_t dst_row_bytes = row_nbytes(dtype, cols);
    const size_t src_row_bytes = row_nbytes(src.desc.dtype, cols);
    const auto* src_bytes = src.bytes().data();
    const DType src_dt = src.desc.dtype;
    workers.run(rows, [&](int64_t first, int64_t last) {
        std::vector<float> f32_buf(src_dt == DType::F32 ? 0 : static_cast<size_t>(cols));
        std::vector<BlockQ8_0> q8_tmp(dtype == DType::Q8_A ? static_cast<size_t>(cols / 32) : 0);
        std::vector<BlockQ4_0> q4_tmp(dtype == DType::Q4_A ? static_cast<size_t>(cols / 32) : 0);
        for (int64_t r = first; r < last; ++r) {
            const float* row = nullptr;
            if (src_dt == DType::F32) {
                row = reinterpret_cast<const float*>(src_bytes + static_cast<size_t>(r) * src_row_bytes);
            } else if (src_dt == DType::BF16) {
                convert_bf16_to_f32(
                    reinterpret_cast<const uint16_t*>(src_bytes + static_cast<size_t>(r) * src_row_bytes),
                    f32_buf.data(), cols);
                row = f32_buf.data();
            } else if (src_dt == DType::F16) {
                convert_f16_to_f32(
                    reinterpret_cast<const uint16_t*>(src_bytes + static_cast<size_t>(r) * src_row_bytes),
                    f32_buf.data(), cols);
                row = f32_buf.data();
            }
            uint8_t* out = dst_bytes + static_cast<size_t>(r) * dst_row_bytes;
            if (dtype == DType::Q6_A) {
                quantize_row_q6_a(row, reinterpret_cast<BlockQ6_A*>(out), cols);
            } else if (dtype == DType::Q8_A) {
                quantize_row_q8_0(row, q8_tmp.data(), cols);
                repack_q8_0_to_q8_a(q8_tmp.data(), reinterpret_cast<BlockQ8_A*>(out), cols);
            } else if (dtype == DType::Q8_0) {
                quantize_row_q8_0(row, reinterpret_cast<BlockQ8_0*>(out), cols);
            } else if (dtype == DType::Q4_A) {
                quantize_row_q4_0(row, q4_tmp.data(), cols);
                repack_q4_0_to_q4_a(q4_tmp.data(), reinterpret_cast<BlockQ4_A*>(out), cols);
            } else if (dtype == DType::Q4_0) {
                quantize_row_q4_0(row, reinterpret_cast<BlockQ4_0*>(out), cols);
            } else if (dtype == DType::Q2_K) {
                quantize_row_q2_k(row, reinterpret_cast<BlockQ2_K*>(out), cols);
            }
        }
    });
}

HostTensor quantize_matrix_for_cuda(CpuWorkers& workers, const HostTensor& src, DType dtype) {
    const int64_t rows = src.desc.shape[0];
    const int64_t cols = src.desc.shape[1];
    auto dst = HostTensor::create({rows, cols}, dtype);
    dst.desc.name = src.desc.name;
    quantize_cuda_rows(workers, src, dtype, dst.storage.data());
    return dst;
}

Tensor upload_dense_weight(CudaContext& ctx, CudaArena& arena, const HostTensor& src, DType type) {
#ifdef _WIN32
    if (resident_upload::use_device_quantization(ctx, src, type)) {
        auto dst = arena.alloc_tensor({src.desc.shape[0], src.desc.shape[1]}, type, src.desc.name);
        resident_upload::upload_dense_rows(ctx, src, type, dst.ptr<uint8_t>());
        return dst;
    }
#endif
    return upload_cuda_weight(ctx, arena, quantize_matrix_for_cuda(ctx.cpu_workers(), src, type));
}

Tensor upload_cuda_matrix(CudaContext& ctx, CudaArena& arena, const HostTensor& src,
                          bool is_vocab_head = false, bool pack_native = false, bool keep_q8 = false) {
    const auto dtype = cuda_matrix_dtype(ctx.cost_hardware(), src, is_vocab_head, keep_q8);
    Tensor dst;
    if (dtype == src.desc.dtype) {
        dst = upload_cuda_weight(ctx, arena, src);
    } else if ((src.desc.dtype == DType::BF16 || src.desc.dtype == DType::F16 || src.desc.dtype == DType::F32) &&
               (dtype == DType::Q8_A || dtype == DType::Q6_A || dtype == DType::Q8_0 || dtype == DType::Q4_A ||
                dtype == DType::Q4_0 || dtype == DType::Q2_K)) {
        // Compress streamed BF16 tiles on device when possible, or use the CPU row encoder.
        dst = upload_dense_weight(ctx, arena, src, dtype);
    } else {
        dst = upload_cuda_weight(ctx, arena, repack_matrix_for_cuda(ctx.cpu_workers(), src, dtype));
    }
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

void upload_mla_weights(CudaContext& ctx, CudaArena& arena, const model_io::LoadedMlaWeights& raw, CudaDenseGQALayer& layer) {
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
            // Quantization is row-local. Write compressed projection rows in their final
            // order without first copying the full uncompressed group into a temporary.
            const auto cols = parts.front().desc.shape[1];
            const bool compress = std::ranges::all_of(parts, [&](const HostTensor& p) {
                return p.desc.ndim == 2 && p.desc.shape[1] == cols && p.desc.dtype == DType::BF16 &&
                       cuda_matrix_dtype(ctx.cost_hardware(), p, false) == DType::Q4_A;
            });
            if (compress) {
                int64_t total = 0;
                for (const auto& p : parts) total += p.desc.shape[0];
#ifdef _WIN32
                if (std::ranges::all_of(parts, [&](const auto& p) {
                        return resident_upload::use_device_quantization(ctx, p, DType::Q4_A);
                    })) {
                    packs[begin] = arena.alloc_tensor({total, cols}, DType::Q4_A);
                    auto* out = packs[begin].template ptr<uint8_t>();
                    for (const auto& p : parts) {
                        resident_upload::upload_dense_rows(ctx, p, DType::Q4_A, out);
                        out += p.desc.shape[0] * row_nbytes(DType::Q4_A, cols);
                    }
                } else
#endif
                {
                    auto packed = HostTensor::create({total, cols}, DType::Q4_A);
                    auto* out = packed.storage.data();
                    for (const auto& p : parts) {
                        quantize_cuda_rows(ctx.cpu_workers(), p, DType::Q4_A, out);
                        out += p.desc.shape[0] * row_nbytes(DType::Q4_A, cols);
                    }
                    packs[begin] = upload_cuda_weight(ctx, arena, packed);
                }
            } else {
                packs[begin] = upload_cuda_matrix(ctx, arena, concat_rows_same_dtype(parts), false, pack_native);
            }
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

// A placement forecast is not a reservation. Each static pool rechecks the
// live floors after the embedding, workspace and any staging allocations.
struct L2HostBudget {
    bool enabled = false;
    int device = 0, ram_reserve_mib = 0, pin_l2_gib = 0;
    size_t cold_remaining = 0;
    size_t pinned_bytes = 0;
    size_t owned_bytes = 0;
    std::shared_ptr<PinL2HostBudget> pins = std::make_shared<PinL2HostBudget>();

    PinL2TierBudgets room() const {
        return pin_l2_static_room(pins->available(), ram_reserve_mib, pin_l2_gib,
                                  pins->pin_room(device), owned_bytes);
    }
    size_t exchange_room(size_t pinned) const {
        return pinned - std::min(pinned, cold_remaining);
    }
};

std::shared_ptr<uint8_t> alloc_pinned_host(size_t bytes) {
    void* ptr = nullptr;
    if (cuda_host_alloc(&ptr, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void)cudaGetLastError();
        if (cuda_host_alloc(&ptr, bytes, cudaHostAllocDefault) != cudaSuccess) {
            (void)cudaGetLastError();
            return {};
        }
    }
    return std::shared_ptr<uint8_t>(static_cast<uint8_t*>(ptr),
        [](uint8_t* p) { (void)cuda_host_free(p); });
}

void materialize_cold_expert(HostTensor& tensor, L2HostBudget& budget) {
    if (!budget.enabled || tensor.bytes().empty()) return;
    const auto source = tensor.bytes();
    const bool file_backed = tensor.is_file_backed();
    const auto room = budget.room();
    if (source.size() > room.total_bytes) return;
    const size_t charge = cuda_host_page_span(source.size());
    const bool can_pin = charge && charge <= room.pinned_bytes;
    if (!file_backed && !can_pin) return;  // already pageable
    const std::vector<int64_t> dims(tensor.desc.shape.begin(), tensor.desc.shape.begin() + tensor.desc.ndim);
    std::shared_ptr<uint8_t> pinned;
    if (can_pin) pinned = alloc_pinned_host(source.size());
    HostTensor owned;
    if (pinned) {
        std::memcpy(pinned.get(), source.data(), source.size());
        budget.pinned_bytes += source.size();
        owned = HostTensor::owned(dims, tensor.desc.dtype, std::move(pinned), source.size());
    } else {
        if (!file_backed) return;
        try {
            owned = HostTensor::create(dims, tensor.desc.dtype);
        } catch (const std::bad_alloc&) {
            return;  // The original mapped source remains valid.
        }
        std::memcpy(owned.storage.data(), source.data(), owned.storage.size());
    }
    budget.owned_bytes += source.size();
    owned.desc.name = tensor.desc.name;
    owned.hadamard_signs = std::move(tensor.hadamard_signs);
    tensor = std::move(owned);
}

void upload_expert_weights(CudaContext& ctx, CudaArena& arena, CudaSparseMoELayer& layer,
    HostTensor& gate, HostTensor& up, HostTensor& down, std::span<const int32_t> ranking,
    L2HostBudget* l2 = nullptr, CudaMoePool* pool = nullptr, int pool_layer = -1, int pool_slot_offset = 0,
    std::span<const int32_t> slot_assignment = {}, CudaExpertCache* readonly_cache = nullptr,
    bool resident_queued = false) {
    const int resident = layer.cfg.gpu_resident_experts, experts = layer.cfg.num_experts;
    if (!layer.expert_store) layer.expert_store = ExpertStore::from_mapped(gate, up, down);
    const bool encoded = layer.expert_store && layer.expert_store->has_encoded_planes();
    if (readonly_cache) {
        if (!layer.expert_store) throw std::logic_error("Missing immutable expert backing");
        readonly_cache->retain_source(layer.expert_store);
    }
    const auto slots = ranking.empty() ? ranking : ranking.first(resident);
    const bool pooled = pool && pool_layer >= 0;
    const bool disjoint = pooled && pool->disjoint_l2;
    if (pooled) {
        layer.expert_to_slot.assign(experts, -1);
        for (int s = 0; s < resident; ++s) {
            const int eid = slots.empty() ? s : slots[s];
            const int dst_s = slot_assignment.empty() ? (pool_slot_offset + s) : slot_assignment[static_cast<size_t>(s)];
            layer.expert_to_slot[eid] = dst_s;
        }
        layer.d_expert_to_slot = pool->d_slot_map.slice_dim0(static_cast<int64_t>(pool_layer) * experts, experts);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(layer.d_expert_to_slot.ptr(), layer.expert_to_slot.data(),
            layer.d_expert_to_slot.nbytes(), cudaMemcpyHostToDevice, ctx.stream()));
        layer.pool_layer_index = pool_layer;
    } else if (!slots.empty()) {
        layer.expert_to_slot = moe_expert_to_slot(experts, slots);
        layer.d_expert_to_slot = arena.alloc_tensor({experts}, DType::I32);
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(layer.d_expert_to_slot.ptr(), layer.expert_to_slot.data(),
            layer.d_expert_to_slot.nbytes(), cudaMemcpyHostToDevice, ctx.stream()));
        if (layer.cfg.dynamic_cache && resident < experts && !encoded) {
            layer.dynamic_cache = std::make_shared<MoeDynamicCache>(experts, slots);
            layer.dynamic_cache->set_adapt_interval(2);
        }
    }
    const bool calibrate = (pooled || layer.dynamic_cache) && ctx.cost_hardware().pcie_h2d_gbps <= 0.0;
    using Clock = std::chrono::steady_clock;
    if (calibrate) ctx.synchronize();
    const auto start = calibrate ? Clock::now() : Clock::time_point{};
    size_t uploaded = 0;
    auto split = [&](HostTensor& weights, Tensor& gpu, const Tensor& pool_gpu, HostTensor& cpu, size_t plane) {
        const auto bytes = weights.bytes();
        const size_t unit = layer.expert_store ? layer.expert_store->expert_bytes(plane) : bytes.size() / experts;
        if (!unit) return;
        if (!resident) {
            cpu = std::move(weights);
            return;
        }
        const auto& shape = weights.desc.shape;
        if (pooled || readonly_cache) {
            gpu = pooled ? pool_gpu.slice_dim0(0, pool->l1_slots)
                         : (layer.expert_store
                                ? Tensor::make_contiguous({resident, shape[1], shape[2]}, weights.desc.dtype,
                                                          Backend::CUDA, arena.alloc(static_cast<size_t>(resident) * unit, 256))
                                : arena.alloc_tensor({resident, shape[1], shape[2]}, weights.desc.dtype));
            if (!resident_queued) {
                std::vector<ExpertUpload> copies;
                if (readonly_cache) copies.reserve(static_cast<size_t>(resident));
                for (int slot = 0; slot < resident; ++slot) {
                    const int eid = slots.empty() ? slot : slots[slot];
                    const int dst_s = slot_assignment.empty() ? (pool_slot_offset + slot)
                                                              : slot_assignment[static_cast<size_t>(slot)];
                    auto* destination = gpu.ptr<uint8_t>() + unit * dst_s;
                    if (readonly_cache) {
                        copies.push_back({destination, layer.expert_store->expert(plane, eid)});
                    } else {
                        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(destination, bytes.data() + unit * eid, unit,
                                                           cudaMemcpyHostToDevice, ctx.stream()));
                    }
                }
                if (readonly_cache) readonly_cache->upload(copies, ctx.stream(), ExpertUploadPhase::Load);
            }
            uploaded += unit * static_cast<size_t>(resident);
        } else {
            gpu = arena.alloc_tensor({resident, shape[1], shape[2]}, weights.desc.dtype);
            if (slots.empty()) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(gpu.ptr(), bytes.data(), gpu.nbytes(),
                                                    cudaMemcpyHostToDevice, ctx.stream()));
            } else {
                for (int slot = 0; slot < resident; ++slot)
                    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(gpu.ptr<uint8_t>() + unit * slot, bytes.data() + unit * slots[slot],
                                                        unit, cudaMemcpyHostToDevice, ctx.stream()));
            }
            uploaded += gpu.nbytes();
        }
        // Read-only uploads use event-guarded staging slots. The enclosing
        // WeightUploadBatch drains the stream before the model is published.
        // Direct host sources and transfer calibration still need this fence.
        if (!readonly_cache || calibrate) ctx.synchronize();
        if (!disjoint) {
            if (encoded || resident < experts) {
                if (slots.empty() && !pooled && !encoded) cpu = weights.slice_dim0(resident, experts - resident);
                else cpu = std::move(weights);
            }
            weights = {};
        }
    };
    split(gate, layer.gpu_gate_up_w, pooled ? pool->gpu_gate_up_w : Tensor{}, layer.cpu_gate_up_w, 0);
    split(up, layer.gpu_up_w, pooled ? pool->gpu_up_w : Tensor{}, layer.cpu_up_w, 1);
    split(down, layer.gpu_down_w, pooled ? pool->gpu_down_w : Tensor{}, layer.cpu_down_w, 2);
    if (calibrate) {
        const double elapsed_ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
        if (elapsed_ns > 0.0) layer.measured_h2d_gbps = uploaded / elapsed_ns;
    }
    if (disjoint && resident < experts) {
        const auto g_b = gate.bytes(), u_b = up.bytes(), d_b = down.bytes();
        const size_t ug = g_b.empty() ? 0 : g_b.size() / experts;
        const size_t uu = u_b.empty() ? 0 : u_b.size() / experts;
        const size_t ud = d_b.empty() ? 0 : d_b.size() / experts;
        for (int eid = 0; eid < experts; ++eid) {
            if (layer.expert_to_slot[static_cast<size_t>(eid)] >= 0) continue;
            pool->assign_initial_l2(
                pool_layer, eid,
                ug ? g_b.data() + static_cast<size_t>(eid) * ug : nullptr,
                uu ? u_b.data() + static_cast<size_t>(eid) * uu : nullptr,
                ud ? d_b.data() + static_cast<size_t>(eid) * ud : nullptr);
        }
        auto keep_meta = [](HostTensor& src, HostTensor& dst) {
            dst = HostTensor{};
            dst.desc = src.desc;
            dst.desc.data = nullptr;
            dst.hadamard_signs = std::move(src.hadamard_signs);
            src = {};
        };
        keep_meta(gate, layer.cpu_gate_up_w);
        keep_meta(up, layer.cpu_up_w);
        keep_meta(down, layer.cpu_down_w);
        return;
    }
    // Materialize after the H2D calibration so the eager host copy is not
    // mistaken for PCIe upload bandwidth.
    if (l2 && l2->enabled && resident < experts) {
        materialize_cold_expert(layer.cpu_gate_up_w, *l2);
        materialize_cold_expert(layer.cpu_up_w, *l2);
        materialize_cold_expert(layer.cpu_down_w, *l2);
    }
    // The mapped codec is already consumable by the cold path. Do not
    // materialize a second model-sized CPU image for cache-enabled GGUF.
    if (!readonly_cache && ctx.cpu_moe_q8() && resident < experts) {
        auto& workers = ctx.cpu_workers();
        const auto prepare = [&](const HostTensor& w) {
            return cpu_moe_prepare_weight(workers, w, CpuMoeRepackPolicy::IfFaster, CpuMoeMode::ParallelQ8_1);
        };
        CpuMoePreparedWeights weights{prepare(layer.cpu_gate_up_w), prepare(layer.cpu_up_w), prepare(layer.cpu_down_w)};
        const auto prepared = [](const CpuMoeRepackedMatrix& p) { return p.data || p.has_prefill_cost(); };
        if (prepared(weights.gate) || prepared(weights.up) || prepared(weights.down))
            layer.cpu_prepared_w = std::make_shared<CpuMoePreparedWeights>(std::move(weights));
    }
}

}  // namespace

void CudaModelWeights::init_synthetic(CudaContext& ctx, uint64_t seed, const CudaLoadHooks& hooks) {
    ctx.synchronize();
    moe_prefetch_.reset();
    clear_warmup_pools();
    for (auto& pool : moe_pools_) pool->release_cuda_resources();
    moe_pools_.clear();
    global_expert_arena_.reset();
    moe_dispatch_.release();
    mtp_ = {};
    gemma_inputs_ = {};
    qwen4exp_ = {};
    deepseek_v4_ = {};
    hooks.release_sessions();
    // Synthetic models have no planned window; detach any window left over from
    // a previous model on a shared context so its dangling layers can never be
    // streamed or re-populated for these transient synthetic tensors.
    ctx.attach_moe_window(make_cuda_moe_window(ctx, {}));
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
    // Synthetic models never carry a placement-planned window (the CLI leaves it
    // null); skip registration so a stale window owned by another model on a
    // shared context is never re-pointed at these transient host tensors.
    placement_.reset();
}

static bool upload_raw_model_to_cuda(CudaContext& ctx, CudaArena& resident_arena, LoadedModelRaw& raw,
                                     HybridModelConfig& cfg_out,
                                     Tensor& tok_emb, Tensor& embedding_norm, Tensor& final_norm, Tensor& lm_head,
                                     GemmaLayerInputWeights<Tensor>& gemma_inputs,
                                     CudaQwen4ExpWeights& qwen4exp,
                                     CudaDeepseekV4Weights& deepseek_v4,
                                     const CudaLoadHooks& hooks,
                                     std::vector<int>& layer_kinds, std::vector<size_t>& layer_indices,
                                     std::vector<CudaDenseGQALayer>& dense_layers,
                                     std::vector<CudaGatedDeltaNetLayer>& gdn_layers,
                                     std::vector<CudaSparseMoELayer>& moe_layers,
                                     const std::vector<std::vector<int32_t>>& ranked_experts, bool pack_native,
                                     CudaWeightStaging& stage, std::span<const size_t> trunk_bytes,
                                     std::shared_ptr<CudaMoePrefetch>& out_prefetch,
                                     std::vector<int>& gdn_stages, L2HostBudget* l2 = nullptr,
                                     std::vector<std::shared_ptr<CudaMoePool>>* out_pools = nullptr,
                                     const GlobalExpertArena* heat_prior = nullptr,
                                     bool offload_tok_embeddings = false,
                                     std::shared_ptr<void>* out_mapped_tok_emb = nullptr,
                                     const std::shared_ptr<CudaExpertCache>& readonly_cache = {},
                                     bool gather_tok_embeddings = false,
                                     int vmm_elastic_min_slots = 0,
                                     size_t vmm_elastic_kv_floor_bytes = 0,
                                     std::span<const int> vmm_pool_min_slots = {},
                                     size_t reserved_pinned_host_bytes = 0,
                                     size_t reserved_active_host_bytes = 0) {
    cfg_out = raw.cfg;
    qwen4exp = {};
    deepseek_v4 = {};
    if (cfg_out.qwen4exp.has_ple()) {
        qwen4exp.ple_upload = std::make_shared<PinnedPleHost>();
    }
    const Tensor rope_factors = raw.rope_factors.bytes().empty() ? Tensor{} :
        upload_cuda_weight(ctx, resident_arena, raw.rope_factors);
    int H = cfg_out.dense.hidden_size;
    const bool tied = raw.lm_head_w.bytes().empty();
    if (gather_tok_embeddings) {
        qwen4exp.host_token_embeddings = std::move(raw.tok_embeddings);
        tok_emb = qwen4exp.host_token_embeddings.desc;
        tok_emb.backend = Backend::CUDA;
        tok_emb.data = nullptr;
    } else if (!tied && offload_tok_embeddings && out_mapped_tok_emb) {
        const auto bytes = raw.tok_embeddings.bytes().size();
        void* host_ptr = nullptr;
        void* dev_ptr = nullptr;
        if (cuda_host_alloc(&host_ptr, bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
            cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0) == cudaSuccess && dev_ptr) {
            std::memcpy(host_ptr, raw.tok_embeddings.bytes().data(), bytes);
            *out_mapped_tok_emb = std::shared_ptr<void>(host_ptr, [](void* p) {
                if (p) (void)cuda_host_free(p);
            });
            tok_emb = raw.tok_embeddings.desc;
            tok_emb.backend = Backend::CUDA;
            tok_emb.data = dev_ptr;
            tok_emb.byte_offset = 0;
        } else {
            if (host_ptr) (void)cuda_host_free(host_ptr);
            (void)cudaGetLastError();
            throw std::runtime_error("Failed to pin mapped host tok_embeddings");
        }
    } else {
        tok_emb = tied ? upload_cuda_matrix(ctx, resident_arena, raw.tok_embeddings, true) :
                        upload_cuda_weight(ctx, resident_arena, raw.tok_embeddings);
    }
    embedding_norm = raw.embedding_norm_w.bytes().empty() ? Tensor{} : upload_cuda_weight(ctx, resident_arena, raw.embedding_norm_w);
    final_norm = raw.final_norm_w.bytes().empty() ? Tensor{} : upload_cuda_weight(ctx, resident_arena, raw.final_norm_w);
    lm_head = tied ? tok_emb : upload_cuda_matrix(ctx, resident_arena, raw.lm_head_w, true);
    gemma_inputs = {};
    auto upload_hc_matrix = [&](CudaArena& target_arena, const HostTensor& src) {
        if (cfg_out.qwen4exp.hc8 && src.desc.ndim == 2 && (src.desc.shape[1] % 32 == 0) &&
            (src.desc.dtype == DType::F32 || src.desc.dtype == DType::F16 || src.desc.dtype == DType::BF16)) {
            return upload_dense_weight(ctx, target_arena, src, DType::Q8_A);
        }
        return upload_cuda_matrix(ctx, target_arena, src, false, pack_native, /*keep_q8=*/true);
    };
    if (cfg_out.qwen4exp.enabled()) {
        qwen4exp.output_hc_norm = upload_cuda_weight(ctx, resident_arena, raw.qwen4.output.norm);
        qwen4exp.output_hc_down = upload_hc_matrix(resident_arena, raw.qwen4.output.down);
        qwen4exp.output_hc_up = upload_hc_matrix(resident_arena, raw.qwen4.output.up);
        qwen4exp.layers.resize(raw.layers.size());
    }
    if (cfg_out.deepseek_v4.enabled()) {
        deepseek_v4.hc_head_fn = upload_cuda_matrix(ctx, resident_arena, raw.dsv4.hc_head_fn, false, pack_native);
        deepseek_v4.hc_head_base = upload_cuda_weight(ctx, resident_arena, raw.dsv4.hc_head_base);
        deepseek_v4.hc_head_scale = upload_cuda_weight(ctx, resident_arena, raw.dsv4.hc_head_scale);
        deepseek_v4.inv_freq_main = upload_cuda_weight(ctx, resident_arena, raw.dsv4.inv_freq_main);
        deepseek_v4.inv_freq_compress = upload_cuda_weight(ctx, resident_arena, raw.dsv4.inv_freq_compress);
        deepseek_v4.layers.resize(raw.layers.size());
    }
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

    // Build shared cross-layer L1 GPU pools partitioned by expert codec+geometry
    // equivalence class (one pool on homogeneous NVFP4; one per quant class on UD-Q4_K_M).
    std::vector<resident_upload::PoolAssign> pool_assign(raw.layers.size());
    std::vector<std::shared_ptr<CudaMoePool>> built_pools;
    std::shared_ptr<CudaMoePrefetch> prepared_prefetch;
    if (out_pools && cfg_out.moe.global_arena && mapped_moe_slots(cfg_out.moe) &&
        cfg_out.gpu_experts.size() >= static_cast<size_t>(cfg_out.num_layers) && !stage.capacity()) {
        auto buckets = cuda_moe_buckets(raw, cfg_out.gpu_experts);
        for (auto& b : buckets) {
            b.pool = std::make_shared<CudaMoePool>();
            int offset = 0, pl = 0;
            for (const auto layer : b.raw_layers) {
                pool_assign[layer] = {b.pool, pl++, offset, -1};
                offset += cfg_out.gpu_experts[layer];
            }
        }
        const auto prefetch_mode = moe_prefetch_mode();
        const int top_k = cfg_out.moe.top_k;
        const bool use_vmm_banks = vmm_elastic_min_slots > 0 && readonly_cache && !buckets.empty();
        if (!vmm_pool_min_slots.empty() && vmm_pool_min_slots.size() != buckets.size())
            throw std::logic_error("Elastic MoE pool layout changed after placement");
        const bool reserve_prefetch = !use_vmm_banks && top_k > 0 && top_k <= cuda_ops::kMoeAsyncMaxK &&
            cfg_out.moe.hidden_size > 0 && moe_prefetch_allowed(ctx, prefetch_mode, !!readonly_cache);
        constexpr int reserve = cuda_ops::kMoePrefetchSlots;
        const auto can_reserve = [&](const CudaMoeBucket& b) {
            const auto& p = *b.pool;
            const size_t unit = p.slot_weight_bytes();
            if (!reserve_prefetch || !unit || p.E >= UINT16_MAX / reserve ||
                p.l1_slots < static_cast<int>(p.layers.size()) + reserve) return false;
            if (readonly_cache) return true;
            return l2 && l2->enabled && l2->exchange_room(l2->room().pinned_bytes) / unit > reserve;
        };
        size_t pool_index = 0;
        for (auto& b : buckets) {
            auto& p = *b.pool;
            p.readonly_cache = readonly_cache;
            p.preserve_ranks = b.key.up1 > 0 && b.key.gu_dt == b.key.up_dt && b.key.gu_dt == b.key.d_dt &&
                ((cfg_out.qwen4exp.enabled() && b.key.gu_dt == DType::NVFP4) ||
                 (!b.key.geglu && b.key.gu_dt == DType::F8_E4M3_SCALED &&
                  b.key.unit_u > 0));
            p.E = b.key.E;
            p.l1_slots = b.total_slots;
            p.dtype_gate = b.key.gu_dt;
            p.dtype_up = b.key.up_dt;
            p.dtype_down = b.key.d_dt;
            if (use_vmm_banks) {
                // Without a KV loan only the WDDM pressure band may shrink.
                const int bucket_min_slots = vmm_pool_min_slots.empty() ? b.total_slots : vmm_pool_min_slots[pool_index++];
                if (!p.init_vmm_banks(ctx, b.total_slots, bucket_min_slots, vmm_elastic_kv_floor_bytes,
                                      b.key.gu1, b.key.gu2, b.key.gu_dt,
                                      b.key.up1, b.key.up2, b.key.up_dt,
                                      b.key.d1, b.key.d2, b.key.d_dt,
                                      b.key.unit_g, b.key.unit_u, b.key.unit_d)) {
                    throw std::runtime_error("Failed to initialize VMM elastic MoE banks");
                }
            } else {
                auto alloc_pool_plane = [&](int64_t d1, int64_t d2, DType dt, size_t unit_override, size_t& out_unit) {
                    if (unit_override > 0) {
                        out_unit = unit_override;
                        void* ptr = resident_arena.alloc(static_cast<size_t>(p.l1_slots) * unit_override, 256);
                        return Tensor::make_contiguous({p.l1_slots, d1, d2}, dt, Backend::CUDA, ptr);
                    }
                    Tensor t = resident_arena.alloc_tensor({p.l1_slots, d1, d2}, dt);
                    out_unit = t.nbytes() / static_cast<size_t>(p.l1_slots);
                    return t;
                };
                p.gpu_gate_up_w = alloc_pool_plane(b.key.gu1, b.key.gu2, b.key.gu_dt, b.key.unit_g, p.unit_gate);
                if (b.key.up1 > 0) {
                    p.gpu_up_w = alloc_pool_plane(b.key.up1, b.key.up2, b.key.up_dt, b.key.unit_u, p.unit_up);
                }
                p.gpu_down_w = alloc_pool_plane(b.key.d1, b.key.d2, b.key.d_dt, b.key.unit_d, p.unit_down);
            }
            p.d_slot_map = resident_arena.alloc_tensor({static_cast<int64_t>(b.raw_layers.size()) * p.E}, DType::I32);
            p.layers.resize(b.raw_layers.size());
        }
        const bool reserve_only = prefetch_mode == MoePrefetchMode::Reserve;
        if (!reserve_only && std::ranges::any_of(buckets, can_reserve)) {
            size_t staging_bytes = 0;
            if (readonly_cache) {
                for (const auto& b : buckets)
                    if (can_reserve(b)) staging_bytes = std::max(staging_bytes, b.pool->slot_weight_bytes());
            }
            prepared_prefetch = CudaMoePrefetch::prepare(ctx, raw.layers.size(), staging_bytes);
        }
        for (auto& b : buckets) {
            auto& p = *b.pool;
            const int cold = static_cast<int>(p.layers.size()) * p.E - p.l1_slots;
            const auto allocate_l2 = [&](int cold_slots, int min_spare) {
                const size_t unit = p.slot_weight_bytes();
                if (!l2 || !l2->enabled || cold_slots <= 0 || !unit) return false;
                // No pool may spend the next pool's cold budget on exchange
                // slots. Prefetch also turns some L1 residents into cold rows.
                const auto carved = static_cast<size_t>(cold_slots - cold);
                const auto room = l2->room();
                const size_t extra = l2->exchange_room(room.pinned_bytes) / unit;
                if (room.pinned_bytes / unit < static_cast<size_t>(cold_slots) || extra < carved) return false;
                const size_t wave = pin_l2_swap_slots(cold_slots, static_cast<size_t>(p.l1_slots) - carved,
                    p.layers.size(), CudaMoePool::kMaxStaticSwapMovesPerLayer, CudaMoePool::kMaxStaticSwapMoves);
                const int spare = static_cast<int>(std::min(extra - carved, wave));
                if (spare < min_spare || !p.init_disjoint_l2(cold_slots, spare, room.pinned_bytes)) return false;
                l2->cold_remaining -= std::min(l2->cold_remaining, static_cast<size_t>(cold) * unit);
                const size_t bytes = (static_cast<size_t>(cold_slots) + spare) * unit;
                l2->pinned_bytes += bytes;
                l2->owned_bytes += bytes;
                return true;
            };

            // Commit the carve-out only after every optional resource succeeds.
            // Until then, neither the resident mapping nor the L2 budget changes.
            if ((reserve_only || prepared_prefetch) && can_reserve(b) &&
                p.prepare_async_ring(ctx, static_cast<int>(p.layers.size()), cfg_out.moe.hidden_size, top_k)) {
                if (readonly_cache || allocate_l2(cold + reserve, 1)) {
                    p.prefetch_slots = reserve;
                    p.l1_slots -= reserve;
                } else {
                    p.release_cuda_resources();
                }
            }
            if (!p.disjoint_l2 && !readonly_cache) allocate_l2(cold, 0);

            GlobalExpertArena::Config ac{};
            ac.num_layers = static_cast<int>(b.raw_layers.size());
            ac.experts_per_layer = p.E;
            ac.l1_slots = p.l1_slots;
            ac.decay = 0.85;
            ac.swap_decay = 0.96;
            ac.adapt_every = 16;
            // Ring covers multiple full decode steps across all layers so hot decode
            // sightings are not flushed out by downstream layers before the next step.
            const int moe_top_k = std::max(1, cfg_out.moe.top_k);
            ac.recent_window = std::max(64, ac.num_layers * moe_top_k * 32);
            ac.recent_min = 2;
            ac.swap_margin = 1.25;
            p.arena = GlobalExpertArena(ac);
            // Interleave L1 slots across all pool layers by rank so ElasticSlotBorrower
            // borrows only the coldest ~15% from every layer instead of wiping tail layers.
            int max_res = 0;
            for (const size_t ridx : b.raw_layers) max_res = std::max(max_res, cfg_out.gpu_experts[ridx]);
            int next_slot = 0;
            for (size_t pl = 0; pl < b.raw_layers.size(); ++pl) {
                pool_assign[b.raw_layers[pl]].slot_assignment.reserve(
                    static_cast<size_t>(cfg_out.gpu_experts[b.raw_layers[pl]]));
            }
            // Keep at least one hot expert per layer; remove the least preferred
            // experts, not the physical tensor bytes, from ordinary residency.
            for (int r = 0; r < max_res && next_slot < p.l1_slots; ++r) {
                for (const size_t ridx : b.raw_layers) {
                    if (next_slot == p.l1_slots) break;
                    if (r < cfg_out.gpu_experts[ridx]) {
                        pool_assign[ridx].slot_assignment.push_back(next_slot++);
                    }
                }
            }
            built_pools.push_back(b.pool);
        }
        if (std::ranges::none_of(built_pools, [](const auto& p) { return p->prefetch_slots > 0; }))
            prepared_prefetch.reset();
        if (!built_pools.empty()) {
            std::clog << "MoE shared L1 pools: buckets=" << built_pools.size();
            for (const auto& p : built_pools)
                std::clog << " [layers=" << p->layers.size() << " l1_slots=" << p->l1_slots
                          << " prefetch_slots=" << p->prefetch_slots
                          << (p->disjoint_l2 ? " disjoint_l2=1" : "") << "]";
            std::clog << '\n';
        }
    }

    resident_upload::ResidentUpload uploads;
    if (readonly_cache && !stage.capacity())
        uploads.start(ctx, raw, built_pools, pool_assign, ranked_experts);
    resident_upload::MappedLoad mapped_load;
    if (uploads.queued() && built_pools.size() == 1)
        mapped_load.start(raw, *built_pools.front(), pool_assign, ranked_experts,
                          !gather_tok_embeddings && !offload_tok_embeddings);

    auto upload_moe = [&](LoadedLayerRaw& lr, CudaArena& arena) {
        CudaSparseMoELayer L;
        L.cfg = cfg_out.moe;
        L.cfg.has_shared_expert = lr.has_shared;
        L.cfg.num_experts = static_cast<int>(lr.router_w.desc.shape[0]);
        const auto layer_index = static_cast<size_t>(&lr - raw.layers.data());
        L.model_layer_index = static_cast<int>(layer_index);
        const auto& pa = pool_assign[layer_index];
        const int resident = pa.pool ? static_cast<int>(pa.slot_assignment.size()) : cfg_out.gpu_experts[layer_index];
        L.cfg.gpu_resident_experts = resident;
        L.cfg.intermediate_size = static_cast<int>(lr.experts_down.desc.shape[2]);
        L.geglu = !lr.router_scale.bytes().empty();
        const auto& moe_norm_src = L.geglu ? lr.routed_norm :
            lr.mlp_norm.bytes().empty() ? lr.attn_norm : lr.mlp_norm;
        if (!moe_norm_src.bytes().empty()) L.norm_w = upload_cuda_weight(ctx, arena, moe_norm_src);
        L.router_w = upload_cuda_weight(ctx, arena, lr.router_w);
        if (L.geglu) L.router_scale = upload_cuda_weight(ctx, arena, lr.router_scale);
        if (!lr.shared_gate.bytes().empty()) L.shared_gate_w = upload_cuda_weight(ctx, arena, lr.shared_gate);
        if (!lr.expert_gate_scale.bytes().empty()) L.gate_scale = upload_cuda_weight(ctx, arena, lr.expert_gate_scale);
        if (!lr.expert_up_scale.bytes().empty()) L.up_scale = upload_cuda_weight(ctx, arena, lr.expert_up_scale);
        if (!lr.expert_down_scale.bytes().empty()) L.down_scale = upload_cuda_weight(ctx, arena, lr.expert_down_scale);
        L.cpu_gate_scale = std::move(lr.expert_gate_scale);
        L.cpu_up_scale = std::move(lr.expert_up_scale);
        if (!lr.router_bias.bytes().empty()) L.router_bias = upload_cuda_weight(ctx, arena, lr.router_bias);
        if (!lr.router_logit_bias.bytes().empty()) L.router_logit_bias = upload_cuda_weight(ctx, arena, lr.router_logit_bias);
        if (!lr.experts_gate_up_bias.bytes().empty()) L.experts_gate_up_bias = upload_cuda_weight(ctx, arena, lr.experts_gate_up_bias);
        if (!lr.experts_down_bias.bytes().empty()) L.experts_down_bias = upload_cuda_weight(ctx, arena, lr.experts_down_bias);
        // Expert slots are independently managed by the session, including while other layers run.
        L.expert_store = std::move(lr.expert_store);
        upload_expert_weights(ctx, resident_arena, L, lr.experts_gate_up, lr.experts_up, lr.experts_down,
            ranked_experts.empty() ? std::span<const int32_t>{} : std::span<const int32_t>(ranked_experts[layer_index]),
            l2, pa.pool.get(), pa.pool_layer, pa.slot_offset, pa.slot_assignment, readonly_cache.get(),
            uploads.queued());
        L.global_pool = pa.pool;
        if (lr.has_shared) {
            L.cfg.shared_intermediate_size = static_cast<int>(lr.shared_down.desc.shape[1]);
            // Route the shared expert through upload_cuda_matrix so dense
            // compression (Fix 4) prices and uploads it consistently.
            L.shared_gate_up_w = upload_cuda_matrix(ctx, arena, lr.shared_gate_up, false, pack_native);
            L.shared_down_w = upload_cuda_matrix(ctx, arena, lr.shared_down, false, pack_native);
        }
        const int moe_idx = static_cast<int>(moe_layers.size());
        moe_layers.push_back(std::move(L));
        if (pa.pool) {
            pool_assign[layer_index].moe_index = moe_idx;
        }
        return moe_idx;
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
            L.kv_source_layer = lr.kv_source_layer;
            L.sliding_window = lr.sliding_window;
            L.output_scale = lr.output_scale;
            L.geglu = lr.geglu;
            L.v_norm = lr.v_norm;
            L.full_qk_norm = lr.full_qk_norm;
            L.cfg.qk_norm = !lr.q_norm.bytes().empty() && !lr.full_qk_norm;
            L.attention_scale = lr.attention_scale;
            L.irope_attn_scale = lr.irope_attn_scale;
            L.irope_floor_scale = lr.irope_floor_scale;
            if (lr.query_heads > 0) L.cfg.num_attention_heads = lr.query_heads;
            if (lr.kv_heads > 0) L.cfg.num_key_value_heads = lr.kv_heads;
            if (lr.head_dim > 0) L.cfg.head_dim = lr.head_dim;
            if (lr.rope_theta > 0.0f) L.cfg.rope_theta = lr.rope_theta;
            if (lr.no_rope) L.cfg.partial_rotary_factor = 0.0f;
            else if (lr.rotary_dims > 0) L.cfg.partial_rotary_factor = static_cast<float>(lr.rotary_dims) / L.cfg.head_dim;
            if (!lr.down.bytes().empty() && lr.down.desc.ndim == 2)
                L.cfg.intermediate_size = static_cast<int>(lr.down.desc.shape[1]);
            if (!lr.no_rope && (L.sliding_window == 0 || L.cfg.rope_theta == cfg_out.dense.rope_theta))
                L.rope_factors = rope_factors;
            if (!lr.attn_norm.bytes().empty()) L.attn_norm_w = upload_cuda_weight(ctx, arena, lr.attn_norm);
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
                L.dsa.n_heads = lr.dsa.n_heads;
                L.dsa.head_dim = lr.dsa.head_dim;
                L.dsa.rope_dims = lr.dsa.rope_dims;
                L.dsa.topk = lr.dsa.topk;
                L.dsa.rope_neox = lr.dsa.rope_neox;
                L.dsa.shared = lr.dsa.shared;
                if (!lr.dsa.wq_b.bytes().empty()) {
                    L.dsa.wq_b = matrix(lr.dsa.wq_b);
                    L.dsa.wk = matrix(lr.dsa.wk);
                    L.dsa.k_norm_w = upload_cuda_weight(ctx, arena, lr.dsa.k_norm_w);
                    if (!lr.dsa.k_norm_b.bytes().empty())
                        L.dsa.k_norm_b = upload_cuda_weight(ctx, arena, lr.dsa.k_norm_b);
                    L.dsa.weights_proj = matrix(lr.dsa.weights_proj);
                }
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
            if (!lr.o_bias.bytes().empty()) L.o_bias = upload_cuda_weight(ctx, arena, lr.o_bias);
            if (!lr.attn_sinks.bytes().empty()) L.attn_sinks = upload_cuda_weight(ctx, arena, lr.attn_sinks);
            if ((L.cfg.qk_norm || L.full_qk_norm) && !lr.q_norm.bytes().empty()) {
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
                if (!lr.mlp_norm.bytes().empty()) L.mlp_norm_w = upload_cuda_weight(ctx, arena, lr.mlp_norm);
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
            if (!lr.attn_norm.bytes().empty()) L.attn_norm_w = upload_cuda_weight(ctx, arena, lr.attn_norm);
            if (!lr.z_a_proj.bytes().empty() || !lr.a_a_proj.bytes().empty()) {
                L.qkv_proj = matrix(lr.qkv_proj);
                if (!lr.z_a_proj.bytes().empty()) L.z_a_proj = matrix(lr.z_a_proj);
                L.z_proj = matrix(lr.z_proj);
                if (!lr.a_a_proj.bytes().empty()) L.a_a_proj = matrix(lr.a_a_proj);
                L.a_proj = matrix(lr.a_proj);
                L.b_proj = matrix(lr.b_proj);
            } else if (cfg_out.block_diffusion.block_size) {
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
        if (cfg_out.qwen4exp.enabled()) {
            auto& q4l = qwen4exp.layers[i];
            q4l.kind = lr.kind;
            q4l.sub_index = layer_indices.back();
            q4l.moe_index = lr.kind == 0 ? dense_layers[q4l.sub_index].moe_index
                          : lr.kind == 1 ? gdn_layers[q4l.sub_index].moe_index
                          : static_cast<int>(q4l.sub_index);
            q4l.qsa_compress_ratio = lr.qwen4.indexer.compression_ratio;
            q4l.has_ple = lr.qwen4.ple.enabled;
            q4l.hc_attn_norm = upload_cuda_weight(ctx, arena, lr.qwen4.attention.norm);
            if (!lr.qwen4.attention.down_inject.bytes().empty()) q4l.hc_attn_down_inject = upload_hc_matrix(arena, lr.qwen4.attention.down_inject);
            if (!lr.qwen4.attention.down.bytes().empty()) q4l.hc_attn_down = upload_hc_matrix(arena, lr.qwen4.attention.down);
            q4l.hc_attn_up = upload_hc_matrix(arena, lr.qwen4.attention.up);
            if (!lr.qwen4.attention.inject.bytes().empty()) q4l.hc_attn_inject = upload_hc_matrix(arena, lr.qwen4.attention.inject);
            q4l.hc_ffn_norm = upload_cuda_weight(ctx, arena, lr.qwen4.feed_forward.norm);
            if (!lr.qwen4.feed_forward.down_inject.bytes().empty()) q4l.hc_ffn_down_inject = upload_hc_matrix(arena, lr.qwen4.feed_forward.down_inject);
            if (!lr.qwen4.feed_forward.down.bytes().empty()) q4l.hc_ffn_down = upload_hc_matrix(arena, lr.qwen4.feed_forward.down);
            q4l.hc_ffn_up = upload_hc_matrix(arena, lr.qwen4.feed_forward.up);
            if (!lr.qwen4.feed_forward.inject.bytes().empty()) q4l.hc_ffn_inject = upload_hc_matrix(arena, lr.qwen4.feed_forward.inject);
            if (!lr.qwen4.indexer.q_proj.bytes().empty()) {
                q4l.qsa_index = qwen4exp.qsa_layer_count++;
                q4l.indexer_q_proj = matrix(lr.qwen4.indexer.q_proj);
                q4l.indexer_q_norm = upload_cuda_weight(ctx, arena, lr.qwen4.indexer.q_norm);
                q4l.indexer_k_proj = matrix(lr.qwen4.indexer.k_proj);
                q4l.indexer_k_norm = upload_cuda_weight(ctx, arena, lr.qwen4.indexer.k_norm);
            }
            if (lr.qwen4.ple.enabled) {
                q4l.ple_key = matrix(lr.qwen4.ple.key);
                q4l.ple_value = matrix(lr.qwen4.ple.value);
                q4l.ple_norm_key = upload_cuda_weight(ctx, arena, lr.qwen4.ple.norm_key);
                q4l.ple_norm_query = upload_cuda_weight(ctx, arena, lr.qwen4.ple.norm_query);
                q4l.ple_norm_conv = upload_cuda_weight(ctx, arena, lr.qwen4.ple.norm_conv);
                q4l.ple_conv1d = upload_cuda_weight(ctx, arena, lr.qwen4.ple.conv1d);
            }
        }
        if (cfg_out.deepseek_v4.enabled()) {
            auto& d4l = deepseek_v4.layers[i];
            d4l.attn_kind = lr.dsv4.attn_kind;
            d4l.compress_rate = lr.dsv4.compress_rate;
            d4l.moe_index = static_cast<int>(layer_indices.back());
            d4l.is_hash_moe = lr.dsv4.is_hash_moe;
            if (!lr.dsv4.tid2eid.bytes().empty()) d4l.tid2eid = upload_cuda_weight(ctx, arena, lr.dsv4.tid2eid);
            d4l.attn_norm_w = upload_cuda_weight(ctx, arena, lr.attn_norm);
            d4l.mlp_norm_w = moe_layers[static_cast<size_t>(d4l.moe_index)].norm_w;
            d4l.attn_hc_fn = matrix(lr.dsv4.attn_hc_fn);
            d4l.attn_hc_base = upload_cuda_weight(ctx, arena, lr.dsv4.attn_hc_base);
            d4l.attn_hc_scale = upload_cuda_weight(ctx, arena, lr.dsv4.attn_hc_scale);
            d4l.ffn_hc_fn = matrix(lr.dsv4.ffn_hc_fn);
            d4l.ffn_hc_base = upload_cuda_weight(ctx, arena, lr.dsv4.ffn_hc_base);
            d4l.ffn_hc_scale = upload_cuda_weight(ctx, arena, lr.dsv4.ffn_hc_scale);
            d4l.q_a_proj = matrix(lr.dsv4.q_a_proj);
            d4l.q_a_norm = upload_cuda_weight(ctx, arena, lr.dsv4.q_a_norm);
            d4l.q_b_proj = matrix(lr.dsv4.q_b_proj);
            d4l.kv_proj = matrix(lr.dsv4.kv_proj);
            d4l.kv_norm = upload_cuda_weight(ctx, arena, lr.dsv4.kv_norm);
            d4l.o_a_proj = upload_cuda_weight(ctx, arena, lr.dsv4.o_a_proj);
            d4l.o_b_proj = matrix(lr.dsv4.o_b_proj);
            d4l.sinks = upload_cuda_weight(ctx, arena, lr.dsv4.sinks);
            if (!lr.dsv4.comp_kv_proj.bytes().empty()) {
                d4l.comp_kv_proj = matrix(lr.dsv4.comp_kv_proj);
                d4l.comp_gate_proj = matrix(lr.dsv4.comp_gate_proj);
                d4l.comp_pos_bias = upload_cuda_weight(ctx, arena, lr.dsv4.comp_pos_bias);
                d4l.comp_kv_norm = upload_cuda_weight(ctx, arena, lr.dsv4.comp_kv_norm);
            }
            if (!lr.dsv4.idx_kv_proj.bytes().empty()) {
                d4l.idx_kv_proj = matrix(lr.dsv4.idx_kv_proj);
                d4l.idx_gate_proj = matrix(lr.dsv4.idx_gate_proj);
                d4l.idx_pos_bias = upload_cuda_weight(ctx, arena, lr.dsv4.idx_pos_bias);
                d4l.idx_kv_norm = upload_cuda_weight(ctx, arena, lr.dsv4.idx_kv_norm);
                d4l.idx_q_b_proj = matrix(lr.dsv4.idx_q_b_proj);
                d4l.idx_weights_proj = matrix(lr.dsv4.idx_weights_proj);
            }
        }
        // Bind device addresses once and populate their identical host layout
        // directly. Only execution copies the completed image into the window.
        if (streamed) stage.end_load_layer(ctx, i);
        mapped_load.complete_layer(i);
    }
    // Propagate device or transfer errors before the model can be used.
    if (uploads.queued()) {
        uploads.finish();
        auto& pool = *built_pools.front();
        mapped_load.finish(pool, static_cast<size_t>(std::max(0, cfg_out.moe.ram_reserve_mib)) << 20);
        int slots = 0;
        for (const auto& bank : built_pools) slots += bank->l1_slots;
        std::clog << "MoE parallel upload: gpu_slots=" << slots
                  << " host_copy_begin=" << pool.host_copy_begin << '\n';
    }
    if (cfg_out.qwen4exp.enabled() && cfg_out.qwen4exp.has_ple()) {
        const auto& q4 = cfg_out.qwen4exp;
        Qwen4PleConfig pcfg;
        pcfg.path = q4.ngram_table_path;
        pcfg.data_offset = q4.ple_table_offset;
        pcfg.row_count = q4.ple_table_rows;
        pcfg.head_dim = q4.ple_head_dim;
        pcfg.ngram_size = q4.ple_ngram_size;
        pcfg.heads_per_ngram = q4.ple_heads_per_ngram;
        pcfg.eos_token_id = q4.ple_eos_token_id;
        pcfg.image_token_id = q4.ple_image_token_id;
        pcfg.scale = q4.ple_scale;
        pcfg.layer_multipliers = q4.ple_layer_multipliers;
        pcfg.head_offsets = q4.ple_head_offsets;
        pcfg.head_vocab_sizes = q4.ple_head_vocab_sizes;
        pcfg.ram_budget_bytes = q4.ngram_ram_budget_bytes;
        for (const auto& sh : q4.ple_table_shards) {
            pcfg.segments.push_back({sh.path, sh.data_offset, sh.row_start, sh.row_count});
        }
        if (q4.ple_table_dtype == DType::NVFP4) {
            if (raw.qwen4.ple_packed_views.size() != pcfg.segments.size())
                throw std::logic_error("Incomplete packed PLE table");
            for (size_t i = 0; i < pcfg.segments.size(); ++i)
                pcfg.segments[i].packed_rows = std::move(raw.qwen4.ple_packed_views[i]);
        } else if (!raw.qwen4.ple_table_views.empty()) {
            if (raw.qwen4.ple_table_views.size() != pcfg.segments.size())
                throw std::logic_error("Incomplete mapped PLE table");
            for (size_t i = 0; i < pcfg.segments.size(); ++i) {
                auto table = std::make_shared<const HostTensor>(std::move(raw.qwen4.ple_table_views[i]));
                if (!table->is_file_backed() || table->desc.dtype != q4.ple_table_dtype ||
                    table->desc.ndim != 2 || table->desc.shape[1] != pcfg.head_dim)
                    throw std::runtime_error("Invalid mapped PLE table geometry");
                const auto bytes = table->payload();
                pcfg.segments[i].mapped_rows = {std::move(table), bytes.data()};
                pcfg.segments[i].mapped_size = bytes.size();
            }
        }
        switch (q4.ple_table_dtype) {
            case DType::NVFP4: pcfg.format = NgramRowFormat::NVFP4; break;
            case DType::IQ4_NL: pcfg.format = NgramRowFormat::IQ4_NL; break;
            case DType::Q4_0: pcfg.format = NgramRowFormat::Q4_0; break;
            case DType::F8_E4M3: pcfg.format = NgramRowFormat::FP8_E4M3; break;
            case DType::F16: pcfg.format = NgramRowFormat::F16; break;
            case DType::BF16: pcfg.format = NgramRowFormat::BF16; break;
            case DType::F32: pcfg.format = NgramRowFormat::F32; break;
            default: throw std::runtime_error("Unsupported qwen4exp PLE table dtype");
        }
        qwen4exp.ple_table = std::make_shared<Qwen4PleTable>(pcfg);
        std::clog << "Qwen4Exp PLE table attached (rows=" << pcfg.row_count
                  << ", head_dim=" << pcfg.head_dim << ", format=" << ngram_row_format_name(pcfg.format)
                  << ", source=" << (raw.qwen4.ple_table_views.empty() && raw.qwen4.ple_packed_views.empty() ? "file" : "mmap")
                  << ", ram_lru_mib=" << (pcfg.ram_budget_bytes >> 20) << ")\n";
    }
    if (out_pools) {
        for (size_t i = 0; i < pool_assign.size(); ++i) {
            const auto& pa = pool_assign[i];
            if (!pa.pool || pa.pool_layer < 0 || pa.moe_index < 0) continue;
            auto* ml = &moe_layers[static_cast<size_t>(pa.moe_index)];
            auto& lr_slot = pa.pool->layers[static_cast<size_t>(pa.pool_layer)];
            lr_slot.layer = ml;
            lr_slot.model_moe_index = pa.moe_index;
            lr_slot.E = pa.pool->E;
        }
        auto shared_dispatcher = std::make_shared<CudaMoeAsyncDispatcher>();
        const int total_moe_layers = static_cast<int>(moe_layers.size());
        for (auto& p : built_pools) {
            p->async_dispatcher = shared_dispatcher;
            p->model_moe_layers = total_moe_layers;
            std::vector<int32_t> initial_gids(static_cast<size_t>(p->l1_slots), -1);
            for (size_t pl = 0; pl < p->layers.size(); ++pl) {
                const auto* ml = p->layers[pl].layer;
                if (!ml) continue;
                for (int e = 0; e < p->E; ++e) {
                    const int slot = ml->expert_to_slot[static_cast<size_t>(e)];
                    if (slot >= 0 && slot < p->l1_slots) {
                        initial_gids[static_cast<size_t>(slot)] =
                            GlobalExpertArena::global_id(static_cast<int>(pl), e, p->E);
                    }
                }
            }
            p->arena.set_resident(initial_gids);
            if (heat_prior && heat_prior->initialized()) {
                for (size_t pl = 0; pl < p->layers.size(); ++pl) {
                    const auto* ml = p->layers[pl].layer;
                    if (!ml) continue;
                    const int heat_layer = p->layers[pl].model_moe_index >= 0 &&
                        p->layers[pl].model_moe_index < heat_prior->num_layers()
                        ? p->layers[pl].model_moe_index : ml->model_layer_index;
                    if (heat_layer < 0 || heat_layer >= heat_prior->num_layers()) continue;
                    std::vector<double> layer_heat(static_cast<size_t>(p->E), 0.0);
                    for (int e = 0; e < p->E; ++e) {
                        const int32_t global_gid = GlobalExpertArena::global_id(heat_layer, e, p->E);
                        layer_heat[static_cast<size_t>(e)] = heat_prior->placement_heat(global_gid);
                    }
                    p->arena.set_heat(static_cast<int>(pl), layer_heat);
                }
                if (heat_prior->prior_episodes() > 0.0) {
                    p->arena.set_prior_episodes(heat_prior->prior_episodes());
                }
            }
            p->init_cuda_resources(ctx);
            // Chunk selection and archive keys consult this storage before the
            // first dispatch. Commit the arithmetic choice once, including fallback.
            if (p->preserve_ranks) {
                p->preserve_ranks = !p->disjoint_l2 &&
                    ranked_moe::can_allocate(*p, ctx) && p->ensure_async_ring(ctx) &&
                    p->async_ring->device_ranks() != nullptr;
            }
        }
        if (cfg_out.moe.pin_l2_gib != 0 && !built_pools.empty()) {
            // Partition one shared host-RAM budget across all mixed-quant MoE
            // pools so concurrent buckets cannot double-count avail - floor.
            (void)elastic_host::reclaim_if_pressured(/*force=*/true);
            const size_t avail = query_host_available_memory_bytes();
            // Separate non-pageable WDDM pinned budget from total pageable+pinned L2 budget:
            // - Pinned L2 (comfort_budget) reserves planned host KV/checkpoint/tier3 ceilings
            //   so WDDM non-local commit never saturates during 1M prefill/checkpointing.
            // - Pageable CPU-L2 (cold_extend_budget) deducts only permanently active host caches
            //   (e.g. PLE RAM LRU) so all cold experts fit in RAM with zero SSD spill on normal
            //   prompts, while still trimming dynamically under real host RAM pressure.
            const size_t avail_for_pinned = pin_l2_host_available_after_reservations(
                avail, reserved_pinned_host_bytes, 0, 0);
            const size_t avail_for_cold = pin_l2_host_available_after_reservations(
                avail, reserved_active_host_bytes, 0, 0);
            const size_t pinned_floor = compute_pin_l2_floor_bytes(cfg_out.moe.ram_reserve_mib);
            const size_t anon_floor = std::min(pinned_floor, compute_pageable_l2_floor_bytes(cfg_out.moe.ram_reserve_mib));
            size_t comfort_budget = (avail_for_pinned > pinned_floor) ? (avail_for_pinned - pinned_floor) : 0;
            size_t cold_extend_budget = (avail_for_cold > anon_floor) ? (avail_for_cold - anon_floor) : 0;
            if (reserved_pinned_host_bytes > 0 || reserved_active_host_bytes > 0) {
                std::clog << "MoE elastic pinned L2 host reservation deducted: pinned_reserved_mib="
                          << (reserved_pinned_host_bytes >> 20)
                          << " active_reserved_mib=" << (reserved_active_host_bytes >> 20)
                          << " avail_mib=" << (avail >> 20)
                          << " avail_for_pinned_mib=" << (avail_for_pinned >> 20)
                          << " avail_for_cold_mib=" << (avail_for_cold >> 20) << '\n';
            }
            const size_t user_cap = pin_l2_user_limit(cfg_out.moe.pin_l2_gib);
            comfort_budget = std::min(comfort_budget, user_cap);
            cold_extend_budget = std::min(cold_extend_budget, user_cap);
            const auto host_budget = l2 ? l2->pins : std::make_shared<PinL2HostBudget>();
            const auto nl = query_wddm_nonlocal_memory(ctx.info().device_id);
            // An unavailable WDDM sample only pauses pinning. Anonymous CPU
            // slabs keep their full coverage and can be registered later.
            host_budget->wddm = ctx.info().wddm || nl.has_value();
            const size_t shared_free = nl ? nl->budget - std::min(nl->budget, nl->usage)
                                          : host_budget->wddm ? 0 : std::numeric_limits<size_t>::max();
            const size_t raw_pin_cap = host_budget->net_pin_room(shared_free);
            // Deduct planned non-L2 pinned host reservations (e.g. CUDA prefix checkpoints)
            // directly from WDDM pin_cap so L2 never saturates WDDM non-local commit.
            const size_t extra_pin_reserve = reserved_pinned_host_bytes > reserved_active_host_bytes
                ? (reserved_pinned_host_bytes - reserved_active_host_bytes) : 0;
            const size_t pin_cap = raw_pin_cap > extra_pin_reserve ? (raw_pin_cap - extra_pin_reserve) : 0;
            const size_t n_pools = built_pools.size();
            std::vector<size_t> cold_demands(n_pools, 0);
            std::vector<size_t> tail_demands(n_pools, 0);
            std::vector<size_t> swap_waves(n_pools, 0);
            size_t total_cold = 0;
            size_t total_tail = 0;
            for (size_t bi = 0; bi < n_pools; ++bi) {
                const auto& p = built_pools[bi];
                const size_t unit = p->slot_weight_bytes();
                if (!p->readonly_cache || p->layers.empty() || p->E <= 0 || unit == 0) continue;
                const size_t total_exps = p->layers.size() * static_cast<size_t>(p->E);
                const size_t cold = total_exps > static_cast<size_t>(p->l1_slots)
                    ? (total_exps - static_cast<size_t>(p->l1_slots)) : 0;
                const size_t tail = static_cast<size_t>(p->l1_slots - p->pin_l2_begin());
                // A single batch can be in flight. Exchange space and replicas
                // compete for the same optional share, never for cold rows.
                const int moves = p->prefetch_slots ? 0 : p->rotation_budget(ctx.cost_hardware(), p->l1_slots);
                const int cap = moves > 0 ? moves : CudaMoePool::kMaxStaticSwapMoves;
                const int per_layer = moves > 0 ? std::max(1, cfg_out.moe.top_k / 2)
                                               : CudaMoePool::kMaxStaticSwapMovesPerLayer;
                swap_waves[bi] = pin_l2_swap_slots(cold, p->l1_slots, p->layers.size(), per_layer, cap);
                cold_demands[bi] = cold * unit;
                tail_demands[bi] = std::max(tail, swap_waves[bi]) * unit;
                total_cold += cold_demands[bi];
                total_tail += tail_demands[bi];
            }
            // Only dip into the lower pageable floor [anon_floor, pinned_floor] to
            // finish covering true cold experts (reaching 0% cold_mmap); never spend
            // below pinned_floor on redundant L1 borrow-cover tail backups.
            const size_t host_total_budget = std::max(comfort_budget, std::min(cold_extend_budget, total_cold));
            const size_t pinned_budget = std::min(pin_cap, comfort_budget);
            if (nl) {
                std::clog << "MoE WDDM non-local pinned budget: budget_mib=" << (nl->budget >> 20)
                          << " used_mib=" << (nl->usage >> 20)
                          << " cap_mib=" << (pin_cap >> 20)
                          << " pinned_mib=" << (pinned_budget >> 20)
                          << " host_total_mib=" << (host_total_budget >> 20) << '\n';
            }
            for (size_t bi = 0; bi < n_pools; ++bi) {
                const PinL2Share share{cold_demands[bi], tail_demands[bi], total_cold, total_tail,
                                       user_cap, swap_waves[bi]};
                // A transient lack of room at load time leaves an empty cache
                // eligible for refill; only the configured cap is permanent.
                if (share.bytes(user_cap) == 0) continue;
                built_pools[bi]->init_pinned_l2(ctx, cfg_out.moe.ram_reserve_mib,
                    share.bytes(pinned_budget), share.bytes(host_total_budget), share, host_budget);
            }
        }
        *out_pools = std::move(built_pools);
        out_prefetch = std::move(prepared_prefetch);
    }
    return true;
}

static void sync_loaded_moe_placement(CudaPlacementReport& report, const CudaModelWeights& weights) {
    if (weights.moe_pools().empty()) return;
    int resident = 0, cold = 0, l2_spare = 0, prefetch_capacity = 0, prefetch_enabled = 0;
    for (const auto& pool : weights.moe_pools()) {
        resident += pool->l1_slots;
        cold += pool->arena.l2_slots();
        l2_spare += static_cast<int>(pool->l2_free_slots.size());
        prefetch_capacity += pool->prefetch_slots;
        if (pool->prefetch) prefetch_enabled += pool->prefetch_slots;
    }
    for (const auto& layer : weights.moe_layers()) {
        if (layer.global_pool) continue;
        resident += layer.cfg.gpu_resident_experts;
        cold += layer.cfg.num_experts - layer.cfg.gpu_resident_experts;
    }
    report.gpu_resident_experts = resident;
    if (report.moe_global_arena) {
        report.l1_expert_slots = resident;
        report.l2_expert_slots = cold;
    }
    std::clog << "MoE loaded placement: l1_slots=" << resident << " l2_slots=" << cold
              << " pinned_l2_swap_slots=" << l2_spare << " prefetch_capacity=" << prefetch_capacity
              << " prefetch_enabled_slots=" << prefetch_enabled << '\n';
}

static HostTensor quantize_3d_host(CpuWorkers& workers, const HostTensor& src, DType target_dt) {
    if (src.bytes().empty() || src.desc.ndim != 3) return src;
    const DType dt = src.desc.dtype;
    if (dt != DType::BF16 && dt != DType::F16 && dt != DType::F32) return src;
    if (target_dt != DType::Q8_0 && target_dt != DType::Q4_0 && target_dt != DType::Q2_0) return src;
    const int64_t d0 = src.desc.shape[0], d1 = src.desc.shape[1], cols = src.desc.shape[2];
    const int64_t block = static_cast<int64_t>(dtype_block_size(target_dt));
    if (cols <= 0 || cols % block != 0) return src;
    auto dst = HostTensor::create({d0, d1, cols}, target_dt);
    dst.desc.name = src.desc.name;
    const int64_t total_rows = d0 * d1;
    const size_t src_row_bytes = row_nbytes(dt, cols);
    const size_t dst_row_bytes = row_nbytes(target_dt, cols);
    const uint8_t* src_base = src.bytes().data();
    uint8_t* dst_base = dst.storage.data();
    workers.run(total_rows, [&](int64_t first, int64_t last) {
        std::vector<float> buf(static_cast<size_t>(cols));
        for (int64_t r = first; r < last; ++r) {
            const uint8_t* s = src_base + static_cast<size_t>(r) * src_row_bytes;
            if (dt == DType::F32) std::memcpy(buf.data(), s, static_cast<size_t>(cols) * sizeof(float));
            else if (dt == DType::F16) convert_f16_to_f32(reinterpret_cast<const uint16_t*>(s), buf.data(), cols);
            else convert_bf16_to_f32(reinterpret_cast<const uint16_t*>(s), buf.data(), cols);
            uint8_t* out = dst_base + static_cast<size_t>(r) * dst_row_bytes;
            if (target_dt == DType::Q2_0)
                quantize_row_q2_0_host(buf.data(), out, cols);
            else if (target_dt == DType::Q4_0)
                quantize_row_q4_0(buf.data(), reinterpret_cast<BlockQ4_0*>(out), cols);
            else
                quantize_row_q8_0(buf.data(), reinterpret_cast<BlockQ8_0*>(out), cols);
        }
    });
    return dst;
}

static void encode_bf16_q4_0(const uint8_t* values, const uint8_t*, float, uint8_t* output,
                             size_t first, size_t count, size_t) noexcept {
    constexpr size_t elements = dtype_block_size(DType::Q4_0);
    constexpr size_t bf16_bytes = elements * sizeof(uint16_t);
    std::array<uint16_t, elements> bf16;
    std::array<float, elements> f32;
    BlockQ4_0 block;
    for (size_t b = first; b < first + count; ++b, output += sizeof(block)) {
        std::memcpy(bf16.data(), values + b * bf16_bytes, bf16_bytes);
        convert_bf16_to_f32(bf16.data(), f32.data(), elements);
        quantize_row_q4_0(f32.data(), &block, elements);
        std::memcpy(output, &block, sizeof(block));
    }
}

static void encode_bf16_q2_0(const uint8_t* values, const uint8_t*, float, uint8_t* output,
                             size_t first, size_t count, size_t) noexcept {
    constexpr size_t elements = dtype_block_size(DType::Q2_0);
    constexpr size_t bf16_bytes = elements * sizeof(uint16_t);
    constexpr size_t block_bytes = dtype_type_size(DType::Q2_0);
    std::array<uint16_t, elements> bf16;
    std::array<float, elements> f32;
    for (size_t b = first; b < first + count; ++b, output += block_bytes) {
        std::memcpy(bf16.data(), values + b * bf16_bytes, bf16_bytes);
        convert_bf16_to_f32(bf16.data(), f32.data(), elements);
        quantize_row_q2_0_host(f32.data(), output, elements);
    }
}

static void encode_bf16_q8_a(const uint8_t* values, const uint8_t*, float, uint8_t* output,
                             size_t first, size_t count, size_t) noexcept {
    constexpr size_t elements = dtype_block_size(DType::Q8_A);
    constexpr size_t bf16_bytes = elements * sizeof(uint16_t);
    std::array<uint16_t, elements> bf16;
    std::array<float, elements> f32;
    std::array<BlockQ8_0, elements / dtype_block_size(DType::Q8_0)> q8;
    BlockQ8_A block;
    for (size_t b = first; b < first + count; ++b, output += sizeof(block)) {
        std::memcpy(bf16.data(), values + b * bf16_bytes, bf16_bytes);
        convert_bf16_to_f32(bf16.data(), f32.data(), elements);
        quantize_row_q8_0(f32.data(), q8.data(), elements);
        repack_q8_0_to_q8_a(q8.data(), &block, elements);
        std::memcpy(output, &block, sizeof(block));
    }
}

static void map_bf16_experts_quant(model_io::LoadedMoeWeights& layer, DType target_dt) {
    if (layer.expert_store) return;
    const std::array sources{&layer.experts_gate_up, &layer.experts_up, &layer.experts_down};
    if (!ExpertStore::supports_mapped(*sources[0], *sources[1], *sources[2])) return;
    const auto block = static_cast<int64_t>(dtype_block_size(target_dt));
    using EncodeFn = decltype(&encode_bf16_q8_a);
    EncodeFn encoder = nullptr;
    if (target_dt == DType::Q2_0) encoder = encode_bf16_q2_0;
    else if (target_dt == DType::Q4_0) encoder = encode_bf16_q4_0;
    else if (target_dt == DType::Q8_A) encoder = encode_bf16_q8_a;
    else return;
    const auto experts = sources[0]->desc.shape[0];
    for (const auto* source : sources) {
        if (source->bytes().empty()) continue;
        const auto& d = source->desc;
        if (d.ndim != 3 || d.dtype != DType::BF16 || d.shape[0] != experts ||
            d.shape[2] < block || d.shape[2] % block || !d.is_contiguous() ||
            d.hadamard_block || source->hadamard_signs) return;
    }
    ExpertStore::EncodedPlanes planes;
    for (size_t p = 0; p < sources.size(); ++p) {
        const auto& source = *sources[p];
        if (source.bytes().empty()) continue;
        const auto rows = source.desc.shape[1], cols = source.desc.shape[2];
        const auto desc = Tensor::make_contiguous({rows, cols}, target_dt, Backend::CPU);
        planes[p].reserve(static_cast<size_t>(experts));
        for (int64_t e = 0; e < experts; ++e)
            planes[p].push_back({desc, source.slice_dim0(e, 1), {}, 1.f, encoder});
    }
    layer.expert_store = std::make_shared<const ExpertStore>(std::move(planes));
    for (size_t p = 0; p < sources.size(); ++p) {
        *sources[p] = {};
        sources[p]->desc = layer.expert_store->plane(p).desc;
    }
}

bool CudaModelWeights::NativeMtp::can_shortlist(const Tensor& h, int cols, int vocab) const {
    // The dynamic shortlist indexes the head by target token id. A sidecar
    // map can permute rows even when its vocabulary has the same size.
    if (!d2t_host.empty() || vocab <= 2 * kShortlistCap) return false;
    const char* disabled = std::getenv("FUSIONRT_MTP_NO_SHORTLIST");
    if (disabled && disabled[0] == '1') return false;
    if (!h.data || h.hadamard_block || cols <= 0 || cols % 32 != 0 ||
        (reinterpret_cast<uintptr_t>(h.ptr()) & 15u) != 0) return false;
    switch (h.dtype) {
        case DType::Q4_0: case DType::Q8_0: return true;
        case DType::Q4_K: case DType::Q4_KA: case DType::Q5_K: case DType::Q6_K:
        case DType::Q4_A: case DType::Q6_A: case DType::Q8_A: return cols % 256 == 0;
        default: return false;
    }
}

static void upload_mtp_weights(CudaContext& ctx, CudaArena& weights, const LoadedModelRaw& raw,
                               const HybridModelConfig& cfg, bool pack_native, int mtp_draft_head_mode,
                               const CudaLoadHooks& hooks, const Tensor& tok_embeddings,
                               const Tensor& final_norm_w, const Tensor& lm_head_w,
                               CudaQwen4ExpWeights& qwen4exp, CudaModelWeights::NativeMtp& mtp,
                               bool streams_weights) {
    mtp.projection = upload_cuda_matrix(ctx, weights, raw.mtp_projection, false, pack_native);
    mtp.projection_scale = raw.mtp_projection_scale;
    mtp.head_scale = raw.mtp_head_scale;
    mtp.enorm = upload_cuda_weight(ctx, weights, raw.mtp_enorm);
    mtp.hnorm = upload_cuda_weight(ctx, weights, raw.mtp_hnorm);
    mtp.embedding = raw.mtp_embedding.bytes().empty() ?
        tok_embeddings : upload_cuda_weight(ctx, weights, raw.mtp_embedding);
    mtp.head = raw.mtp_head.bytes().empty() ? lm_head_w : upload_cuda_matrix(ctx, weights, raw.mtp_head, true);
    mtp.head_norm = raw.mtp_head_norm.bytes().empty() ?
        final_norm_w : upload_cuda_weight(ctx, weights, raw.mtp_head_norm);
    mtp.d2t = {};
    mtp.d2t_host = raw.mtp_d2t;
    if (!raw.mtp_d2t.empty()) {
        HostTensor d2t_ht = HostTensor::create({static_cast<int64_t>(raw.mtp_d2t.size())}, DType::I32);
        std::memcpy(d2t_ht.storage.data(), raw.mtp_d2t.data(), raw.mtp_d2t.size() * sizeof(int32_t));
        mtp.d2t = upload_cuda_weight(ctx, weights, d2t_ht);
    }
    if (cfg.qwen4exp.enabled()) {
        qwen4exp.mtp_hc_head_norm = upload_cuda_weight(ctx, weights, raw.qwen4.draft_output.norm);
        qwen4exp.mtp_hc_head_down = upload_cuda_matrix(ctx, weights, raw.qwen4.draft_output.down, false, pack_native, /*keep_q8=*/true);
        qwen4exp.mtp_hc_head_up = upload_cuda_matrix(ctx, weights, raw.qwen4.draft_output.up, false, pack_native, /*keep_q8=*/true);
    }
    hooks.allocate_mtp_seed(weights, cfg.qwen4exp.enabled()
        ? cfg.qwen4exp.residual_streams * cfg.dense.hidden_size
        : cfg.dense.hidden_size);
    const bool shortlist_replaces_auto_q4 = mtp_draft_head_mode == 1 && !cfg.moe.mtp_draft_q2 &&
        mtp.can_shortlist(mtp.head, cfg.dense.hidden_size, cfg.vocab_size);
    if (mtp_draft_head_mode > 0 && !shortlist_replaces_auto_q4 && mtp.output_rows(cfg.vocab_size) == cfg.vocab_size) {
        const auto& head_raw = !raw.mtp_head.bytes().empty() ? raw.mtp_head :
                               !raw.lm_head_w.bytes().empty() ? raw.lm_head_w : raw.tok_embeddings;
        const auto head_dtype = head_raw.desc.dtype;
        const double bpw = 8.0 * dtype_type_size(head_dtype) / dtype_block_size(head_dtype);
        const int64_t rows = head_raw.desc.shape[0], cols = head_raw.desc.shape[1];
        const DType draft_dtype = cfg.moe.mtp_draft_q2 ? DType::Q2_0 : DType::Q4_0;
        const int64_t draft_block = static_cast<int64_t>(dtype_block_size(draft_dtype));
        const double draft_bpw = 8.0 * dtype_type_size(draft_dtype) / draft_block;
        const size_t draft_bytes = static_cast<size_t>(rows) *
            (static_cast<size_t>(cols) / static_cast<size_t>(draft_block)) * dtype_type_size(draft_dtype);
        const size_t aligned_used = detail::checked_align_up(weights.used(), size_t{256});
        const double min_bpw = cfg.moe.mtp_draft_q2 ? draft_bpw + 0.25 : 4.5;
        const bool supported_head_dtype = head_dtype == DType::F32 || head_dtype == DType::F16 ||
            head_dtype == DType::BF16 || head_dtype == DType::Q8_0 || head_dtype == DType::Q6_K ||
            head_dtype == DType::Q5_K || head_dtype == DType::Q4_K;
        const bool eligible = supported_head_dtype && cols > 0 && cols % draft_block == 0 && bpw > min_bpw &&
            (mtp_draft_head_mode == 2 || !streams_weights) &&
            aligned_used <= weights.capacity() && draft_bytes <= weights.capacity() - aligned_used;
        if (eligible) {
            HostTensor shape_probe;
            shape_probe.desc = Tensor::make_contiguous({rows, cols}, draft_dtype, Backend::CPU);
            const DType target_dtype = draft_dtype == DType::Q4_0
                ? cuda_matrix_dtype(ctx.cost_hardware(), shape_probe, /*is_vocab_head=*/true, /*keep_q8=*/false)
                : draft_dtype;
            const bool direct_q4_a = (draft_dtype == DType::Q4_0 && target_dtype == DType::Q4_A && cols % 256 == 0);
            const DType alloc_dtype = direct_q4_a ? DType::Q4_A : draft_dtype;
            auto draft = HostTensor::create({rows, cols}, alloc_dtype);
            const size_t src_row_bytes = row_nbytes(head_dtype, cols);
            const size_t dst_row_bytes = row_nbytes(alloc_dtype, cols);
            const int64_t nsa = cols / 256;
            auto& workers = ctx.cpu_workers();
            workers.run(rows, [&](int64_t first, int64_t last) {
                std::vector<float> buf(static_cast<size_t>(cols));
                std::vector<BlockQ4_0> q4_tmp(direct_q4_a ? static_cast<size_t>(cols / 32) : size_t{0});
                for (int64_t r = first; r < last; ++r) {
                    const auto* src = head_raw.bytes().data() + r * src_row_bytes;
                    switch (head_dtype) {
                        case DType::F32: std::memcpy(buf.data(), src, static_cast<size_t>(cols) * sizeof(float)); break;
                        case DType::F16: convert_f16_to_f32(reinterpret_cast<const uint16_t*>(src), buf.data(), cols); break;
                        case DType::BF16: convert_bf16_to_f32(reinterpret_cast<const uint16_t*>(src), buf.data(), cols); break;
                        case DType::Q8_0: dequantize_row_q8_0(reinterpret_cast<const BlockQ8_0*>(src), buf.data(), cols); break;
                        case DType::Q6_K: dequantize_row_q6_k(reinterpret_cast<const BlockQ6_K*>(src), buf.data(), cols); break;
                        case DType::Q5_K: dequantize_row_q5_k(reinterpret_cast<const BlockQ5_K*>(src), buf.data(), cols); break;
                        case DType::Q4_K: dequantize_row_q4_k(reinterpret_cast<const BlockQ4_K*>(src), buf.data(), cols); break;
                        default: return;
                    }
                    auto* dst = draft.storage.data() + r * dst_row_bytes;
                    if (draft_dtype == DType::Q2_0) {
                        quantize_row_q2_0_host(buf.data(), dst, cols);
                    } else if (direct_q4_a) {
                        quantize_row_q4_0(buf.data(), q4_tmp.data(), cols);
                        repack_q4_0_to_q4_a(q4_tmp.data(),
                                            reinterpret_cast<BlockQ4_A*>(draft.storage.data()) + r * nsa, cols);
                    } else {
                        quantize_row_q4_0(buf.data(), reinterpret_cast<BlockQ4_0*>(dst), cols);
                    }
                }
            });
            mtp.draft_head_q4 = (draft_dtype == DType::Q4_0 && !direct_q4_a)
                ? upload_cuda_matrix(ctx, weights, draft, /*is_vocab_head=*/true, /*pack_native=*/false)
                : upload_cuda_weight(ctx, weights, draft);
            std::clog << "MTP draft head " << dtype_name(alloc_dtype) << " quantized ("
                      << rows << "x" << cols << ", " << bpw << " -> " << draft_bpw << " bpw)\n";
        }
    }
}

void CudaModelWeights::set_moe_gpu_experts(int count) {
    if (count < -1) throw std::invalid_argument("Expected --moe-gpu-experts >= -1");
    moe_gpu_experts_override_ = count;
}

void CudaModelWeights::sync_moe_device_dispatch(CudaContext& ctx) {
    if (!global_expert_arena_ || !global_expert_arena_->initialized()) {
        moe_dispatch_.release();
        return;
    }
    const auto& arena = *global_expert_arena_;
    if (!moe_dispatch_.init(arena.total_experts(), arena.experts_per_layer(), cuda_ops::kMoeMaxTopK,
                            ctx.stream()))
        return;
    moe_dispatch_.sync_slot_map(arena.slot_map().data(), ctx.stream());
    // Pre-warm MMQ occupancy probes at load time so first prefill chunk avoids
    // ~180ms of lazy cudaFuncSetAttribute / module setup stalls.
    if (cfg_.qwen4exp.enabled()) {
        cuda_ops::prepare_mmq_capture(DType::Q8_A, false, false);
    }
}

int CudaModelWeights::layered_ple_width() const {
    return qwen4exp_.ple_table ? qwen4exp_.ple_table->config().output_dim() : 0;
}

#ifdef _WIN32
// Hint only the pages this prompt will actually read. Repeated tokens
// share one range and lookups still run in the original token order.
static void prefetch_embedding_rows(const HostTensor& table, std::span<const int32_t> tokens, size_t width) {
    if (table.desc.dtype != DType::F16 && table.desc.dtype != DType::BF16) return;
    const size_t stride = width * sizeof(uint16_t);
    const auto data = table.bytes();
    if (!stride || data.size() / stride != static_cast<size_t>(table.desc.shape[0])) return;
    std::vector<int32_t> ids(tokens.begin(), tokens.end());
    std::sort(ids.begin(), ids.end());
    std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
    for (auto it = ids.begin(), end = std::unique(ids.begin(), ids.end()); it != end; ++it) {
        if (*it < 0 || *it >= table.desc.shape[0]) return;
        auto* ptr = const_cast<uint8_t*>(data.data()) + static_cast<size_t>(*it) * stride;
        if (it != ids.begin() && *it - *(it - 1) == 1)
            ranges.back().NumberOfBytes += stride;
        else
            ranges.push_back({ptr, stride});
    }
    if (!ranges.empty()) (void)PrefetchVirtualMemory(GetCurrentProcess(), ranges.size(), ranges.data(), 0);
}
#endif

bool CudaModelWeights::upload_token_rows(CudaContext& ctx, std::span<const int32_t> tokens,
                                         float* dest, float scale) const {
    const auto& table = qwen4exp_.host_token_embeddings;
    if (!table.is_file_backed()) return false;
    const int width = static_cast<int>(table.desc.shape[1]);
    auto& staging = *qwen4exp_.ple_upload;
    const size_t limit = static_cast<size_t>(staging.chunk_rows(width));
#ifdef _WIN32
    if (tokens.size() > limit) prefetch_embedding_rows(table, tokens, static_cast<size_t>(width));
#endif
    for (size_t begin = 0; begin < tokens.size(); begin += limit) {
        const auto batch = tokens.subspan(begin, std::min(limit, tokens.size() - begin));
        float* const output = staging.acquire();
        for (size_t i = 0; i < batch.size(); ++i) {
            const int32_t token = batch[i];
            if (token < 0 || token >= table.desc.shape[0])
                throw std::out_of_range("Token ID exceeds the mmap embedding table");
            const auto row = table.slice_dim0(token, 1);
            float* const dst = output + i * width;
            if (table.desc.dtype == DType::BF16) convert_bf16_to_f32(row.data<uint16_t>(), dst, width);
            else if (table.desc.dtype == DType::F16) convert_f16_to_f32(row.data<uint16_t>(), dst, width);
            else {
                const auto decoded = to_f32_host(row);
                std::memcpy(dst, decoded.data<float>(), static_cast<size_t>(width) * sizeof(float));
            }
        }
        staging.upload(dest + begin * width, batch.size() * width, ctx.stream());
        if (scale != 1.f)
            cuda_ops::scale_f32(dest + begin * width, static_cast<int>(batch.size() * width), scale, ctx.stream());
    }
    return true;
}

CudaWarmupStatus CudaModelWeights::warmup_status() const {
    CudaWarmupStatus status;
    std::lock_guard lock(warmup_mu_);
    for (const auto& p : warmup_pools_) {
        if (!p || !p->pinned_l2.enabled()) continue;
        status.pinned_l2_enabled = true;
        status.pinned_l2_active = status.pinned_l2_active || p->pinned_l2.packing();
        // Background packing and trimming can change the count between reads.
        const int ready = p->pinned_l2.ready_slots();
        status.pinned_l2_slots += ready;
        status.pinned_l2_target_slots += p->pinned_l2.target_slots();
        status.pinned_l2_bytes += p->pinned_l2.bytes_for_slots(ready);
        status.pinned_l2_target_bytes += p->pinned_l2.target_bytes();
    }
    status.complete = !status.pinned_l2_active;
    return status;
}

void CudaModelWeights::set_foreground_active(bool active) noexcept {
    std::lock_guard lock(warmup_mu_);
    for (const auto& p : warmup_pools_) {
        if (!p) continue;
        if (active) p->pinned_l2.begin_foreground();
        else p->pinned_l2.end_foreground();
    }
}

void CudaModelWeights::sync_warmup_pools() {
    std::lock_guard lock(warmup_mu_);
    warmup_pools_ = moe_pools_;
}

void CudaModelWeights::clear_warmup_pools() {
    std::lock_guard lock(warmup_mu_);
    warmup_pools_.clear();
}

CudaModelWeights::~CudaModelWeights() {
    // Each layer shares its pool. Drain pending copies while all layer views
    // and their backing stores are still alive, including on direct teardown.
    moe_prefetch_.reset();
    clear_warmup_pools();
    for (auto& pool : moe_pools_) if (pool) pool->release_cuda_resources();
}

void CudaModelWeights::release(CudaContext& ctx) {
    ctx.synchronize();
    moe_prefetch_.reset();
    ctx.attach_moe_window({nullptr, +[](CudaMoeWindow*) {}});
    stage_.init(ctx, {}, 0);
    gdn_stages_.clear();
    moe_dispatch_.release();
    clear_warmup_pools();
    for (auto& pool : moe_pools_) pool->release_cuda_resources();
    moe_pools_.clear();
    global_expert_arena_.reset();
    qwen4exp_ = {};
    deepseek_v4_ = {};
    mtp_ = {};
    dense_layers_.clear();
    gdn_layers_.clear();
    moe_layers_.clear();
    layer_kinds_.clear();
    layer_indices_.clear();
    tok_embeddings_ = {};
    mapped_tok_embeddings_.reset();
    embedding_norm_w_ = {};
    final_norm_w_ = {};
    lm_head_w_ = {};
    gemma_inputs_ = {};
    raw_ir_graph_ = {};
    fused_ir_graph_ = {};
    preview_ir_graph_ = {};
    preview_fused_ir_graph_ = {};
    loop_plan_ = {};
    placement_.reset();
    gguf_weights_.release();
    if (ctx.weight_arena_owner_.lock() == weight_arena_owner_) {
        ctx.weight_arena().release();
        ctx.owned_weight_end_.reset();
        ctx.weight_arena_owner_.reset();
    }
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

bool CudaModelWeights::finalize_load(CudaContext& ctx, LoadedModelRaw& raw, bool own_weights, bool allow_pack_native,
                                     bool safetensors_mapped_reads, CudaLoadSettings settings,
                                     const CudaLoadHooks& hooks, CudaPlacementReport* preflight,
                                     void* win_mapped_reads) {
    bool resize = false;
    auto& weights = select_load_arena(ctx, own_weights, resize);
    const bool private_weights = &weights == &gguf_weights_;
    if (!private_weights) settings.releasable_session_bytes += gguf_weights_.capacity();
    checkpoint_paths_ = std::move(raw.checkpoint_paths);
    raw.cfg.moe.route_profile = cfg_.moe.route_profile;
    raw.cfg.moe.dynamic_cache = cfg_.moe.dynamic_cache;
    raw.cfg.moe.global_arena = cfg_.moe.global_arena;
    raw.cfg.moe.heat_profile = cfg_.moe.heat_profile;
    raw.cfg.moe.vram_reserve_mib = cfg_.moe.vram_reserve_mib;
    raw.cfg.moe.ram_reserve_mib = cfg_.moe.ram_reserve_mib;
    raw.cfg.moe.pin_l2_gib = cfg_.moe.pin_l2_gib;
    raw.cfg.moe.mtp_draft_q2 = cfg_.moe.mtp_draft_q2;
    raw.cfg.qwen4exp.hc8 = cfg_.qwen4exp.hc8;
    if (raw.cfg.qwen4exp.ngram_table_path.empty())
        raw.cfg.qwen4exp.ngram_table_path = cfg_.qwen4exp.ngram_table_path;
    raw.cfg.loop_spec = cfg_.loop_spec;
    if (loop_spec_.active()) {
        if (streams_weights())
            throw std::invalid_argument("Loop transformer does not support weight streaming");
        if (load_mtp_)
            throw std::invalid_argument("Loop transformer does not support native MTP");
        if (raw.cfg.deepseek_v4.enabled())
            throw std::invalid_argument("Loop transformer does not support deepseek_v4");
        std::vector<LoopLayerDesc> raw_descs;
        raw_descs.reserve(raw.layers.size());
        size_t d_idx = 0, g_idx = 0, q_idx = 0;
        for (const auto& lr : raw.layers) {
            LoopLayerDesc d;
            if (lr.kind == 0) {
                d.has_kv = true;
                d.dense_index = d_idx++;
                d.kv_source_layer = lr.kv_source_layer;
                d.has_shared_kv = lr.kv_source_layer >= 0;
            } else if (lr.kind == 1) {
                d.has_gdn = true;
                d.gdn_index = g_idx++;
            }
            if (raw.cfg.qwen4exp.enabled() && lr.kind == 0 && !lr.qwen4.indexer.q_proj.bytes().empty()) {
                d.has_qsa = true;
                d.qsa_index = q_idx++;
            }
            d.has_moe = !lr.router_w.bytes().empty();
            raw_descs.push_back(d);
        }
        loop_plan_ = LoopPlan::build(loop_spec_, raw_descs);
    } else {
        build_loop_plan();
    }
    DType kv_dtype;
    MoePlacement placement;
    bool pack_native = false;
    fit_offload::Plan fit;
    auto* plan = auto_fit_ ? &fit : nullptr;
    std::vector<size_t> trunk_bytes(plan ? raw.cfg.num_layers : 0);
    size_t prev_vmm_bytes = 0;
    for (const auto& p : moe_pools_) if (p) prev_vmm_bytes += p->elastic_vram_bytes();
    const auto weight_placement = plan_cuda_placement(ctx, raw, moe_gpu_experts_override_, settings, kv_dtype, resize,
        settings.releasable_session_bytes + stage_.capacity() + prev_vmm_bytes + (resize ? weights.capacity() : 0),
        placement, allow_pack_native ? &pack_native : nullptr, plan, trunk_bytes, preflight == nullptr);
    if (preflight) {
        *preflight = weight_placement.report;
        return true;
    }
    global_expert_arena_ = weight_placement.global_arena;
    const auto budget = weight_placement.commitment;
    L2HostBudget l2_host;
    if (moe_gpu_experts_override_ < 0 && weight_placement.report.moe_global_arena &&
        !weight_placement.readonly_expert_cache && raw.cfg.moe.pin_l2_gib != 0) {
        const auto& report = weight_placement.report;
        l2_host.enabled = true;
        l2_host.device = ctx.info().device_id;
        l2_host.pins->wddm = ctx.info().wddm;
        l2_host.ram_reserve_mib = raw.cfg.moe.ram_reserve_mib;
        l2_host.pin_l2_gib = raw.cfg.moe.pin_l2_gib;
        l2_host.cold_remaining = report.l2_pinned_bytes + report.l2_pageable_bytes + report.expert_ssd_spill_bytes;
    }
    const bool use_vmm_moe = weight_placement.elastic_vmm_min_slots > 0 && weight_placement.readonly_expert_cache;
    const size_t bytes = resize ? cuda_model_arena_bytes(raw, ctx.cost_hardware(), raw.cfg.gpu_experts, pack_native, plan, {},
        weight_placement.offload_tok_embeddings, use_vmm_moe, placement.ranked_experts) : 0;
    ctx.synchronize();
    hooks.release_sessions();
    stage_.init(ctx, {}, 0);
    gdn_stages_.clear();
    mtp_ = {};
    moe_prefetch_.reset();
    clear_warmup_pools();
    for (auto& pool : moe_pools_) pool->release_cuda_resources();
    moe_pools_.clear();
    mapped_tok_embeddings_.reset();
    if (!private_weights) gguf_weights_.release();
    hooks.set_placement(kv_dtype, budget);
    if (hooks.host_credit) {
        // Snapshot the placement after it has been applied. Workers may
        // outlive the session; only the shared atomic counters stay live.
        l2_host.pins->pending_pins = [usage = hooks.host_credit(), page = budget.kv_page_bytes,
            window = budget.active_kv_bytes, checkpoints = budget.host_pinned_bytes.value_or(budget.recurrent_bytes)] {
            const auto staging = CudaKvPool::cold_nvme_staging_bytes(page, usage.cold_nvme_budget());
            return usage.pending_pins(page, window, checkpoints, staging, cuda_host_page_span(page));
        };
    }
    if (resize) {
        if (weights.capacity() != bytes) weights.init(bytes);
        else weights.reset();
        if (!private_weights) {
            ctx.weight_arena_owner_ = weight_arena_owner_;
            ctx.owned_weight_end_ = weights.used();
        }
    }
    stage_.init(ctx, fit, raw.cfg.num_layers);
    if (loop_spec_.active() && streams_weights())
        throw std::invalid_argument("Loop transformer does not support weight streaming");
    if (stage_.capacity()) std::clog << "Fit streaming async_h2d=" << stage_.overlaps() << '\n';
    auto readonly_cache = weight_placement.readonly_expert_cache
        ? std::make_shared<CudaExpertCache>(ctx) : nullptr;
#ifdef _WIN32
    auto* reads = static_cast<io_detail::MappedReads*>(win_mapped_reads);
    if (reads && (!readonly_cache || stage_.capacity())) reads->disable();
    std::optional<io_detail::PackedWeights> packed;
    if (reads) packed.emplace(*reads);
#else
    (void)win_mapped_reads;
#endif
    // Reserve actually pinned host budgets (prefix checkpoint pin ceiling) plus
    // permanently active host caches (PLE RAM LRU) from pinned L2 / WDDM pin_cap.
    // Pageable host_kv_budget_bytes is NOT WDDM-pinned and only allocates on demand
    // (at which point ElasticPinnedL2 dynamically trims under real host pressure);
    // deducting it up front forced ~2,000+ experts into pageable staging and slowed
    // clean 16K prefill by ~1.2s without helping WDDM commit safety.
    const size_t planned_pinned_reserved = fit_offload::add(
        weight_placement.report.host_checkpoint_budget_bytes,
        weight_placement.report.tier3_ram_lru_bytes);
    const size_t planned_active_reserved = weight_placement.report.tier3_ram_lru_bytes;
    CudaContext::WeightUploadBatch uploads(ctx);
    if (upload_raw_model_to_cuda(ctx, weights, raw, cfg_, tok_embeddings_, embedding_norm_w_, final_norm_w_, lm_head_w_, gemma_inputs_,
                                    qwen4exp_, deepseek_v4_, hooks,
                                    layer_kinds_, layer_indices_, dense_layers_, gdn_layers_, moe_layers_,
                                    placement.ranked_experts, pack_native, stage_, trunk_bytes, moe_prefetch_, gdn_stages_,
                                    &l2_host, &moe_pools_, global_expert_arena_.get(),
                                    weight_placement.offload_tok_embeddings, &mapped_tok_embeddings_, readonly_cache,
                                    weight_placement.gather_tok_embeddings,
                                    use_vmm_moe ? weight_placement.elastic_vmm_min_slots : 0,
                                    use_vmm_moe ? weight_placement.elastic_kv_floor_bytes : 0,
                                    weight_placement.elastic_pool_min_slots,
                                    planned_pinned_reserved,
                                    planned_active_reserved)) {
        for (auto& pool : moe_pools_) pool->fprof_seeded = weight_placement.fprof_seeded;
        sync_warmup_pools();
    } else {
        return false;
    }
#ifdef _WIN32
    if (packed) packed->finish();
    if (reads) reads->disable();
#endif
    if (load_mtp_) {
        upload_mtp_weights(ctx, weights, raw, cfg_, pack_native, mtp_draft_head_mode_, hooks,
                           tok_embeddings_, final_norm_w_, lm_head_w_, qwen4exp_, mtp_, streams_weights());
    }
    if (loop_spec_.active() && has_native_mtp())
        throw std::invalid_argument("Loop transformer does not support native MTP");
    uploads.finish();
    if (moe_prefetch_) moe_prefetch_->attach(*this);
    rebuild_ir();
    if (l2_host.enabled)
        std::clog << "MoE L2 host complement copied_bytes=" << l2_host.owned_bytes
                  << " pinned_bytes=" << l2_host.pinned_bytes << '\n';
    const bool borrow = resize && moe_gpu_experts_override_ < 0 && budget.kv_bytes && !mapped_moe_slots(cfg_.moe);
    hooks.start_sessions(kv_dtype, borrow ? moe_layers_.size() : 0);
    if (!private_weights && resize) ctx.owned_weight_end_ = weights.used();
    placement_ = weight_placement.report;
    if (placement_->moe_global_arena && !weight_placement.readonly_expert_cache) {
        // Preflight is a forecast. A failed slab or explicit placement can
        // leave full planes, sliced cold rows, or no extra copies at all.
        placement_->l2_pinned_bytes = l2_host.pinned_bytes;
        placement_->l2_pageable_bytes = placement_->expert_ssd_spill_bytes = 0;
        for (const auto& layer : moe_layers_) {
            const auto cold = layer.cfg.num_experts - layer.cfg.gpu_resident_experts;
            for (const auto* plane : {&layer.cpu_gate_up_w, &layer.cpu_up_w, &layer.cpu_down_w}) {
                if (plane->is_file_backed() && plane->desc.shape[0] > 0)
                    placement_->expert_ssd_spill_bytes += plane->bytes().size() / plane->desc.shape[0] * cold;
                else if (!plane->is_pinned())
                    placement_->l2_pageable_bytes += plane->bytes().size();
            }
        }
    }
    sync_loaded_moe_placement(*placement_, *this);
    if (auto* w = ctx.moe_window(); w && w->enabled()) w->register_layers(ctx, moe_layers_);
    sync_moe_device_dispatch(ctx);
#ifdef _WIN32
    if (safetensors_mapped_reads && moe_pools_.size() == 1 && moe_pools_.front()->host_copy_begin >= 0) {
        if (elastic_host::host_memory_healthy() && query_host_available_memory_bytes()) return true;
        moe_pools_.front()->host_copy_begin = -1;
    }
#else
    (void)safetensors_mapped_reads;
#endif
    elastic_host::reclaim_if_pressured(/*force=*/true);
    return true;
}

bool CudaModelWeights::load_gguf(CudaContext& ctx, const std::string& path, std::string* err,
                            int max_seq_override, bool own_weights, CudaLoadSettings settings,
                            const CudaLoadHooks& hooks, CudaPlacementReport* preflight) {
    LoadedModelRaw raw;
    raw.cfg.qwen4exp.ngram_table_path = cfg_.qwen4exp.ngram_table_path;
    if (!parse_gguf_model_raw(path, max_seq_override, raw, err)) return false;
    if (!mtp_sidecar_path_.empty() && !attach_gguf_mtp_sidecar(mtp_sidecar_path_, raw, err)) return false;
    if (load_mtp_ && raw.mtp_projection.bytes().empty()) {
        if (err) *err = "--spec-mtp requires a Qwen GGUF with an integrated NextN block";
        return false;
    }
    if (!load_mtp_) raw.layers.resize(raw.cfg.num_layers);
    settings.mapped_expert_source = true;
    return finalize_load(ctx, raw, own_weights, /*allow_pack_native=*/true, /*safetensors_mapped_reads=*/false,
                         settings, hooks, preflight, nullptr);
}

bool CudaModelWeights::load_safetensors(CudaContext& ctx, const std::string& path, std::string* err, int max_seq_override,
                                    CudaLoadSettings settings, const CudaLoadHooks& hooks) {
    LoadedModelRaw raw;
#ifdef _WIN32
    io_detail::MappedReads reads;
#endif
    if (!parse_safetensors_model_raw(path, max_seq_override, raw, err, model_io::ExpertMapping::All, &ctx.cpu_workers())) return false;
    if (!mtp_sidecar_path_.empty() && !attach_gguf_mtp_sidecar(mtp_sidecar_path_, raw, err)) return false;
    if (load_mtp_ && raw.mtp_projection.bytes().empty()) {
        if (err) *err = "--spec-mtp requires a Safetensors model with MTP weights";
        return false;
    }
    if (!load_mtp_ && raw.layers.size() > static_cast<size_t>(raw.cfg.num_layers)) {
        raw.layers.resize(static_cast<size_t>(raw.cfg.num_layers));
    }
    settings.mapped_expert_source = std::ranges::any_of(raw.layers, [](const auto& l) { return bool(l.expert_store); });
    // Placement and upload must see the same runtime weight layouts.
    const DenseQ8Guard dense_guard(raw);
    if (load_mtp_ && cuda_dense_q8_compression()) {
        const DType mtp_expert_dt = cfg_.moe.mtp_draft_q2 ? DType::Q2_0 : DType::Q4_0;
        for (size_t li = static_cast<size_t>(raw.cfg.num_layers); li < raw.layers.size(); ++li) {
            auto& ml = raw.layers[li];
            if (settings.mapped_expert_source) {
                map_bf16_experts_quant(ml, mtp_expert_dt);
                if (!ml.expert_store && mtp_expert_dt != DType::Q4_0) map_bf16_experts_quant(ml, DType::Q4_0);
                if (!ml.expert_store) map_bf16_experts_quant(ml, DType::Q8_A);
            } else {
                ml.experts_gate_up = quantize_3d_host(ctx.cpu_workers(), ml.experts_gate_up, mtp_expert_dt);
                ml.experts_up = quantize_3d_host(ctx.cpu_workers(), ml.experts_up, mtp_expert_dt);
                ml.experts_down = quantize_3d_host(ctx.cpu_workers(), ml.experts_down, mtp_expert_dt);
            }
        }
    }
#ifdef _WIN32
    void* reads_ptr = &reads;
#else
    void* reads_ptr = nullptr;
#endif
    return finalize_load(ctx, raw, /*own_weights=*/false, /*allow_pack_native=*/false, /*safetensors_mapped_reads=*/true,
                         settings, hooks, nullptr, reads_ptr);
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
    if (qwen4exp_.host_token_embeddings.is_file_backed() || (mapped_tok_embeddings_ && tok_embeddings_.data)) {
        result.host_weight_bytes += tok_embeddings_.nbytes();
        count({&lm_head_w_, &embedding_norm_w_, &final_norm_w_, &gemma_inputs_.token_embeddings,
               &gemma_inputs_.projection, &gemma_inputs_.norm});
    } else {
        count({&tok_embeddings_, &lm_head_w_, &embedding_norm_w_, &final_norm_w_, &gemma_inputs_.token_embeddings,
               &gemma_inputs_.projection, &gemma_inputs_.norm});
    }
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
