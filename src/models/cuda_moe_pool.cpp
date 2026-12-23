#include "cuda_moe_pool.h"
#include "fusionrt/cost_model.h"
#include "cuda_memory_budget.h"
#include "cuda_dma_coalesce.h"
#include "cuda_moe_async_dispatcher.h"
#include "cuda_ranked_moe.h"
#include "fusionrt/elastic_host_memory.h"
#include "../core/elastic_working_set.h"
#include "cuda_moe_prefetch.h"
#include "cuda_shared_expert_prefill.h"
#include "cuda_weights.h"
#include "expert_store.h"
#include "cuda_profile.h"
#include "../core/cpu_moe.h"

#ifdef FUSIONRT_ENABLE_CUDA
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <system_error>

namespace fusionrt {

namespace {

std::shared_ptr<uint8_t> alloc_pinned_bytes(size_t bytes) {
    if (!bytes) return {};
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

const uint8_t* resolve_dev_ptr(const std::shared_ptr<uint8_t>& host) {
    if (!host) return nullptr;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    void* alias = nullptr;
    if (cudaHostGetDevicePointer(&alias, host.get(), 0) == cudaSuccess) {
        return static_cast<const uint8_t*>(alias);
    }
    (void)cudaGetLastError();
#endif
    return nullptr;
}

std::shared_ptr<int32_t> alloc_pinned_ints(size_t count) {
    if (!count) return {};
    void* ptr = nullptr;
    if (cuda_host_alloc(&ptr, count * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
        (void)cudaGetLastError();
        return {};
    }
    return std::shared_ptr<int32_t>(static_cast<int32_t*>(ptr),
                                    [](int32_t* p) { (void)cuda_host_free(p); });
}

bool append_l2_ram_upload(std::vector<ExpertUpload>& copies, const CudaMoePool& pool,
                          int pool_layer, int expert, int dst_slot, int capacity) {
    if (pool_layer < 0 || dst_slot < 0 || dst_slot >= capacity) return false;
    const int32_t l2_slot = pool.pinned_l2.slot_of(pool_layer, expert);
    if (l2_slot < 0 || pool.pinned_l2.is_slot_pinned(l2_slot)) return false;
    const std::array<const Tensor*, 3> planes{&pool.gpu_gate_up_w, &pool.gpu_up_w, &pool.gpu_down_w};
    const std::array<size_t, 3> strides{pool.unit_gate, pool.unit_up, pool.unit_down};
    std::array<const uint8_t*, 3> srcs{};
    for (size_t p = 0; p < planes.size(); ++p) {
        if (!strides[p]) continue;
        srcs[p] = pool.pinned_l2.ptr(pool_layer, expert, p, nullptr, /*require_pinned=*/false);
        if (!srcs[p]) return false;
    }
    for (size_t p = 0; p < planes.size(); ++p) {
        if (!strides[p]) continue;
        copies.push_back({
            const_cast<uint8_t*>(planes[p]->ptr<uint8_t>()) + static_cast<size_t>(dst_slot) * strides[p],
            PackedWeightSource{std::span<const uint8_t>{srcs[p], strides[p]}, /*file_backed=*/false},
        });
    }
    return true;
}

void copy_experts_to_pool_slots(const CudaSparseMoELayer& layer, int pool_layer, const CudaMoePool& pool,
                                std::span<const int32_t> expert_ids, int dst_slot_start,
                                cudaStream_t stream) {
    const int n = static_cast<int>(expert_ids.size());
    if (n <= 0) return;
    if (pool.readonly_cache) {
        std::vector<ExpertUpload> copies;
        copies.reserve(expert_ids.size() * 3);
        const int cap = pool.l1_slots + pool.prefetch_slots;
        for (int k = 0; k < n; ++k) {
            const int eid = expert_ids[static_cast<size_t>(k)];
            const int dst_slot = dst_slot_start + k;
            if (!pool.try_copy_expert_from_pinned_l2(pool_layer, eid, dst_slot, cap, stream) &&
                !append_l2_ram_upload(copies, pool, pool_layer, eid, dst_slot, cap)) {
                pool.append_readonly_upload(copies, layer, eid, dst_slot);
            }
        }
        if (!copies.empty()) pool.readonly_cache->upload(copies, stream, ExpertUploadPhase::Prefill);
        return;
    }

    thread_local std::vector<CopyOp> ops;
    ops.clear();

    if (pool.disjoint_l2 && pool_layer >= 0 && static_cast<size_t>(pool_layer) < pool.layers.size()) {
        const auto& e2l2 = pool.layers[static_cast<size_t>(pool_layer)].expert_to_l2_slot;
        auto emit_plane = [&](const Tensor& dst_t, size_t unit, int plane_idx) {
            if (!unit || !dst_t.data) return;
            uint8_t* dbase = dst_t.ptr<uint8_t>();
            const auto dst_id = static_cast<uint32_t>(plane_idx);
            for (int k = 0; k < n; ++k) {
                const int eid = expert_ids[static_cast<size_t>(k)];
                const int cur_s = layer.expert_to_slot[static_cast<size_t>(eid)];
                const uint8_t* src_h = nullptr;
                const uint8_t* src_d = nullptr;
                int32_t src_id = 0;
                if (cur_s >= pool.borrow_backup_begin) {
                    const size_t boff = static_cast<size_t>(cur_s - pool.borrow_backup_begin) * unit;
                    // Distinct negative allocation id per backup plane.
                    src_id = -(plane_idx + 1);
                    if (plane_idx == 0) {
                        src_h = pool.borrow_backup_gate.get() + boff;
                        src_d = pool.borrow_backup_gate_dev ? pool.borrow_backup_gate_dev + boff : nullptr;
                    } else if (plane_idx == 1) {
                        src_h = pool.borrow_backup_up.get() + boff;
                        src_d = pool.borrow_backup_up_dev ? pool.borrow_backup_up_dev + boff : nullptr;
                    } else {
                        src_h = pool.borrow_backup_down.get() + boff;
                        src_d = pool.borrow_backup_down_dev ? pool.borrow_backup_down_dev + boff : nullptr;
                    }
                } else {
                    const int32_t l2s = e2l2[static_cast<size_t>(eid)];
                    if (l2s < 0) continue;
                    const size_t slab = static_cast<size_t>(l2s / pool.l2_slab_slots);
                    const size_t off = static_cast<size_t>(l2s % pool.l2_slab_slots) * unit;
                    // Encode both slab and plane because each plane owns its own cudaHostAlloc buffer.
                    src_id = static_cast<int32_t>(slab * 3u + static_cast<size_t>(plane_idx));
                    const auto& sl = pool.l2_slabs[slab];
                    if (plane_idx == 0) {
                        src_h = sl.gate_host.get() + off;
                        src_d = sl.gate_dev ? sl.gate_dev + off : nullptr;
                    } else if (plane_idx == 1) {
                        src_h = sl.up_host.get() + off;
                        src_d = sl.up_dev ? sl.up_dev + off : nullptr;
                    } else {
                        src_h = sl.down_host.get() + off;
                        src_d = sl.down_dev ? sl.down_dev + off : nullptr;
                    }
                }
                append_coalesced(ops, dbase + static_cast<size_t>(dst_slot_start + k) * unit,
                                 src_h, src_d, unit, dst_id, src_id);
            }
        };
        emit_plane(pool.gpu_gate_up_w, pool.unit_gate, 0);
        emit_plane(pool.gpu_up_w, pool.unit_up, 1);
        emit_plane(pool.gpu_down_w, pool.unit_down, 2);
    } else {
        auto collect_plane = [&](const HostTensor& src, const Tensor& dst, size_t unit, int plane_idx) {
            if (!unit || !dst.data || src.bytes().empty()) return;
            const uint8_t* sbase = src.bytes().data();
            const uint8_t* sbase_dev = nullptr;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000 && !defined(_WIN32)
            if (src.is_pinned()) {
                void* alias = nullptr;
                if (cudaHostGetDevicePointer(&alias, const_cast<uint8_t*>(sbase), 0) == cudaSuccess) {
                    sbase_dev = static_cast<const uint8_t*>(alias);
                } else {
                    (void)cudaGetLastError();
                }
            }
#endif
            uint8_t* dbase = dst.ptr<uint8_t>();
            const auto dst_id = static_cast<uint32_t>(plane_idx);
            const auto src_id = static_cast<int32_t>(plane_idx);
            int run_begin = 0;
            while (run_begin < n) {
                int run_end = run_begin + 1;
                while (run_end < n && expert_ids[run_end] == expert_ids[run_end - 1] + 1) ++run_end;
                const size_t run_count = static_cast<size_t>(run_end - run_begin);
                const size_t src_off = static_cast<size_t>(expert_ids[run_begin]) * unit;
                append_coalesced(
                    ops,
                    dbase + static_cast<size_t>(dst_slot_start + run_begin) * unit,
                    sbase + src_off,
                    sbase_dev ? (sbase_dev + src_off) : nullptr,
                    run_count * unit,
                    dst_id,
                    src_id);
                run_begin = run_end;
            }
        };
        collect_plane(layer.cpu_gate_up_w, pool.gpu_gate_up_w, pool.unit_gate, 0);
        collect_plane(layer.cpu_up_w, pool.gpu_up_w, pool.unit_up, 1);
        collect_plane(layer.cpu_down_w, pool.gpu_down_w, pool.unit_down, 2);
    }

// On Windows WDDM CUDA 13, cudaMemcpyBatchAsync with UVA aliases falls back
// to a slow copy kernel instead of hardware PCIe DMA; keep coalesced cudaMemcpyAsync there.
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000 && !defined(_WIN32)
    constexpr size_t kBatchCap = 128;
    std::array<void*, kBatchCap> b_dst{};
    std::array<const void*, kBatchCap> b_src{};
    std::array<size_t, kBatchCap> b_sz{};
    cudaMemcpyAttributes attr{};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
#if CUDART_VERSION >= 13040
    attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;
#endif
    size_t i = 0;
    while (i < ops.size()) {
        if (!ops[i].src_dev) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(ops[i].dst, ops[i].src_host, ops[i].bytes,
                                                cudaMemcpyHostToDevice, stream));
            ++i;
            continue;
        }
        size_t cnt = 0;
        while (i + cnt < ops.size() && cnt < kBatchCap && ops[i + cnt].src_dev != nullptr) {
            b_dst[cnt] = ops[i + cnt].dst;
            b_src[cnt] = ops[i + cnt].src_dev;
            b_sz[cnt] = ops[i + cnt].bytes;
            ++cnt;
        }
        bool batched_ok = false;
        if (cnt > 1) {
            size_t attr_idx = 0;
            if (cudaMemcpyBatchAsync(b_dst.data(), b_src.data(), b_sz.data(), cnt,
                                     &attr, &attr_idx, 1, stream) == cudaSuccess) {
                batched_ok = true;
            } else {
                (void)cudaGetLastError();
            }
        }
        if (!batched_ok) {
            for (size_t k = 0; k < cnt; ++k) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(ops[i + k].dst, ops[i + k].src_host, ops[i + k].bytes,
                                                    cudaMemcpyHostToDevice, stream));
            }
        }
        i += cnt;
    }
#else
    for (const auto& op : ops) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(op.dst, op.src_host, op.bytes, cudaMemcpyHostToDevice, stream));
    }
#endif
}

void copy_single_expert_to_slot(const CudaSparseMoELayer& layer, CudaMoePool& pool,
                                int expert, int slot, uint8_t*& staging_cursor, cudaStream_t stream) {
    auto copy_one = [&](const HostTensor& src, const Tensor& dst, size_t unit) {
        if (!unit || !dst.data || src.bytes().empty()) return;
        const uint8_t* sptr = src.bytes().data() + static_cast<size_t>(expert) * unit;
        uint8_t* dptr = dst.ptr<uint8_t>() + static_cast<size_t>(slot) * unit;
        if (src.is_pinned()) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dptr, sptr, unit, cudaMemcpyHostToDevice, stream));
        } else if (staging_cursor) {
            std::memcpy(staging_cursor, sptr, unit);
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dptr, staging_cursor, unit, cudaMemcpyHostToDevice, stream));
            staging_cursor += unit;
        } else {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dptr, sptr, unit, cudaMemcpyHostToDevice, stream));
        }
    };
    copy_one(layer.cpu_gate_up_w, pool.gpu_gate_up_w, pool.unit_gate);
    copy_one(layer.cpu_up_w, pool.gpu_up_w, pool.unit_up);
    copy_one(layer.cpu_down_w, pool.gpu_down_w, pool.unit_down);
}

}  // namespace

CudaMoePool::~CudaMoePool() {
    release_cuda_resources();
}

void CudaMoePool::append_readonly_upload(std::vector<ExpertUpload>& copies, const CudaSparseMoELayer& layer,
                                          int expert, int slot) const {
    stage_readonly_upload(copies, layer, expert, slot, l1_slots + prefetch_slots);
}

void CudaMoePool::stage_readonly_upload(std::vector<ExpertUpload>& copies, const CudaSparseMoELayer& layer,
                                       int expert, int slot, int capacity) const {
    if (!layer.expert_store || slot < 0 || slot >= capacity)
        throw std::logic_error("Invalid readonly expert placement");
    const std::array<const Tensor*, 3> planes{&gpu_gate_up_w, &gpu_up_w, &gpu_down_w};
    const std::array strides{unit_gate, unit_up, unit_down};
    for (size_t plane = 0; plane < planes.size(); ++plane) {
        if (!strides[plane]) continue;
        const auto source = layer.expert_store->expert(plane, expert);
        if (source.size() != strides[plane]) throw std::logic_error("Expert layout changed while loading");
        copies.push_back({
            const_cast<uint8_t*>(planes[plane]->ptr<uint8_t>()) + static_cast<size_t>(slot) * strides[plane],
            source,
        });
    }
}

void CudaMoePool::upload_experts_tiered(std::span<const std::pair<int32_t, int32_t>> slot_gids,
                                        int capacity, cudaStream_t stream,
                                        ExpertUploadPhase phase,
                                        const CudaSharedExpertPrefill* shared) const {
    if (slot_gids.empty()) return;
    const std::array<const Tensor*, 3> planes{&gpu_gate_up_w, &gpu_up_w, &gpu_down_w};
    const std::array<size_t, 3> strides{unit_gate, unit_up, unit_down};
    std::array<PinnedL2Run, 3> l2_runs{};
    std::array<std::vector<ExpertUpload>, 3> by_plane;
    size_t l2_dma_calls = 0;
    bool hit_nvme_store = false;

    auto flush_l2_plane = [&](size_t p) {
        auto& run = l2_runs[p];
        if (!run.bytes) return;
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(run.dst, run.src, run.bytes,
                                            cudaMemcpyHostToDevice, stream));
        ++l2_dma_calls;
        run = {};
    };

    for (const auto& [slot, gid] : slot_gids) {
        if (gid < 0) continue;
        if (slot < 0 || slot >= capacity)
            throw std::logic_error("Invalid expert upload slot during tiered upload");
        int pl = -1, e = -1;
        GlobalExpertArena::split_id(gid, E, &pl, &e);
        if (pl < 0 || static_cast<size_t>(pl) >= layers.size() || !layers[static_cast<size_t>(pl)].layer || e < 0)
            throw std::logic_error("Unknown layer during tiered expert upload");
        const auto& layer = *layers[static_cast<size_t>(pl)].layer;
        const auto ready = shared ? shared->restored_planes(*this, slot, gid) : std::array<bool, 3>{};
        const int32_t l2_slot = pinned_l2.slot_of(pl, e);
        const bool l2_pinned = l2_slot >= 0 && pinned_l2.is_slot_pinned(l2_slot);
        const auto tier = select_expert_upload_tier(l2_slot >= 0, l2_pinned);

        for (size_t p = 0; p < 3; ++p) {
            if (!strides[p] || ready[p]) continue;
            uint8_t* dst = const_cast<uint8_t*>(planes[p]->ptr<uint8_t>()) + static_cast<size_t>(slot) * strides[p];
            if (tier == ExpertUploadTier::PinnedL2) {
                size_t slab_tail = 0;
                if (const uint8_t* src = pinned_l2.ptr(pl, e, p, &slab_tail, /*require_pinned=*/true)) {
                    auto& run = l2_runs[p];
                    if (run.can_extend(dst, src)) {
                        run.bytes += strides[p];
                        --run.remaining_slots;
                    } else {
                        flush_l2_plane(p);
                        run = {dst, src, strides[p], slab_tail};
                    }
                    continue;
                }
            } else if (tier == ExpertUploadTier::PageableL2) {
                if (const uint8_t* src = pinned_l2.ptr(pl, e, p, nullptr, /*require_pinned=*/false)) {
                    by_plane[p].push_back({dst, PackedWeightSource{
                        std::span<const uint8_t>{src, strides[p]}, /*file_backed=*/false}});
                    continue;
                }
            }
            if (readonly_cache && layer.expert_store) {
                const auto source = layer.expert_store->expert(p, e);
                if (source.size() != strides[p])
                    throw std::logic_error("Expert layout changed during tiered upload");
                by_plane[p].push_back({dst, source});
                hit_nvme_store = true;
            }
        }
    }

    for (size_t p = 0; p < 3; ++p) flush_l2_plane(p);
    if (!readonly_cache) return;
    std::vector<ExpertUpload> copies;
    copies.reserve(by_plane[0].size() + by_plane[1].size() + by_plane[2].size());
    for (auto& plane : by_plane) {
        copies.insert(copies.end(), plane.begin(), plane.end());
    }
    if (l2_dma_calls > 0 && !copies.empty()) {
        // Flush WDDM user-mode queue so pinned-L2 H2D overlaps host staging.
        const auto q_status = cudaStreamQuery(stream);
        if (q_status == cudaErrorNotReady) (void)cudaGetLastError();
        else FUSIONRT_CUDA_CHECK(q_status);
    }
    if (hit_nvme_store) {
        const_cast<ElasticPinnedL2&>(pinned_l2).note_foreground_storage_read();
    }
    if (!copies.empty()) {
        readonly_cache->upload(copies, stream, phase);
    }
}

void CudaMoePool::release_pinned_l2() {
    pinned_l2.release();
    pinned_l2_prefill_held_ = false;
    l2_last_check_ = 0;
    pin_l2_cpu_scratch_map_.clear();
    if (readonly_cache) readonly_cache->set_direct_io_overflow(false);
}

int CudaMoePool::rotation_budget(const CostHardware& hw, int eligible) const noexcept {
    const int raw = moe_rotation_budget(hw, CudaExpertCache::slot_bytes, slot_weight_bytes(), eligible);
    // The staging ring and link are shared. Use the same model-wide split
    // when reserving a return wave and issuing it.
    const auto count = static_cast<int>(layers.size());
    if (raw <= 0 || count <= 0 || model_moe_layers <= count) return raw;
    return std::max(1, static_cast<int>((static_cast<int64_t>(raw) * count +
                                       model_moe_layers / 2) / model_moe_layers));
}

void CudaMoePool::init_pinned_l2(CudaContext& ctx, int ram_reserve_mib,
                                 size_t pinned_cap_bytes, size_t total_cap_bytes,
                                 PinL2Share share, std::shared_ptr<PinL2HostBudget> budget) {
    release_pinned_l2();
    const size_t unit = slot_weight_bytes();
    const size_t effective_total = total_cap_bytes == 0 ? pinned_cap_bytes : total_cap_bytes;
    if (!readonly_cache || layers.empty() || E <= 0 || unit == 0 ||
        std::max(effective_total, share.bytes(share.user_cap)) < unit) return;

    device_id = ctx.info().device_id;
    std::vector<std::shared_ptr<const ExpertStore>> stores(layers.size());
    for (size_t pl = 0; pl < layers.size(); ++pl) {
        if (const auto* ml = layers[pl].layer) stores[pl] = ml->expert_store;
    }
    pinned_l2.start(device_id, static_cast<int>(layers.size()), E,
                    unit_gate, unit_up, unit_down, ram_reserve_mib,
                    std::move(stores), pin_l2_candidates(), pinned_cap_bytes, effective_total,
                    share, std::move(budget));
    readonly_cache->set_direct_io_overflow(pinned_l2.enabled());
}

std::vector<PinL2Candidate> CudaMoePool::pin_l2_candidates() {
    std::vector<PinL2Candidate> cands;
    cands.reserve(layers.size() * static_cast<size_t>(E));
    const int kv_begin = pin_l2_begin();
    const int borrow_cover = pin_l2_begin(pinned_l2.retained_slots());
    for (size_t pl = 0; pl < layers.size(); ++pl) {
        const auto* ml = layers[pl].layer;
        if (!ml || !ml->expert_store) continue;
        for (int e = 0; e < E; ++e) {
            const int l1_s = ml->expert_to_slot[static_cast<size_t>(e)];
            int tier = -1;
            if (l1_s < 0) {
                tier = 0;
            } else if (l1_s >= kv_begin && l1_s < l1_slots) {
                tier = 1;
            } else if (l1_s >= borrow_cover && l1_s < l1_slots) {
                tier = 2;
            }
            if (tier < 0) continue;
            const int32_t gid = GlobalExpertArena::global_id(static_cast<int>(pl), e, E);
            cands.push_back({static_cast<int>(pl), e, tier, l1_s, arena.placement_heat(gid)});
        }
    }
    return cands;
}

bool CudaMoePool::try_copy_expert_plane_from_pinned_l2(int pool_layer, int expert, size_t plane,
                                                       void* dst, cudaStream_t stream) const {
    if (!dst || pool_layer < 0) return false;
    const std::array<size_t, 3> strides{unit_gate, unit_up, unit_down};
    if (plane >= strides.size() || strides[plane] == 0) return true;
    const uint8_t* src = pin_l2_ptr(pool_layer, expert, plane, /*require_pinned=*/true);
    if (!src) return false;
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst, src, strides[plane], cudaMemcpyHostToDevice, stream));
    return true;
}

bool CudaMoePool::try_copy_expert_from_pinned_l2(int pool_layer, int expert, int dst_slot,
                                                 int capacity, cudaStream_t stream, int leased_slot) const {
    if (pool_layer < 0 || dst_slot < 0 || dst_slot >= capacity) return false;
    const int32_t slot = leased_slot >= 0 ? leased_slot : pinned_l2.slot_of(pool_layer, expert);
    if (!pinned_l2.is_slot_pinned(slot)) return false;
    // Resolve every plane before submitting any DMA. Never let a remap
    // turn a partially submitted copy into an unfenced prefetch drop.
    const auto* gate = pinned_l2.slot_ptr(slot, 0);
    const auto* up = pinned_l2.slot_ptr(slot, 1);
    const auto* down = pinned_l2.slot_ptr(slot, 2);
    if ((unit_gate && !gate) || (unit_up && !up) || (unit_down && !down)) return false;
    if (unit_gate > 0) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
            const_cast<uint8_t*>(gpu_gate_up_w.ptr<uint8_t>()) + static_cast<size_t>(dst_slot) * unit_gate,
            gate, unit_gate, cudaMemcpyHostToDevice, stream));
    }
    if (unit_up > 0) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
            const_cast<uint8_t*>(gpu_up_w.ptr<uint8_t>()) + static_cast<size_t>(dst_slot) * unit_up,
            up, unit_up, cudaMemcpyHostToDevice, stream));
    }
    if (unit_down > 0) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
            const_cast<uint8_t*>(gpu_down_w.ptr<uint8_t>()) + static_cast<size_t>(dst_slot) * unit_down,
            down, unit_down, cudaMemcpyHostToDevice, stream));
    }
    return true;
}

bool CudaMoePool::fill_cpu_pinned_l2_slabs(int pool_layer, std::span<const int32_t> routes,
                                           const int32_t* mapping, std::span<const int32_t> offloaded,
                                           CpuMoeL2Slabs& out, bool allow_partial) const {
    return pinned_l2.fill_cpu_slabs(pool_layer, routes, mapping, offloaded,
                                    pin_l2_cpu_scratch_map_, out, allow_partial);
}

bool CudaMoePool::init_disjoint_l2(int cold_slots, int spare_slots, size_t pin_room) {
    if (cold_slots <= 0 || slot_weight_bytes() == 0) return false;
    l2_slabs.clear();
    l2_gate_host_ptrs.clear();
    l2_up_host_ptrs.clear();
    l2_down_host_ptrs.clear();
    l2_to_expert.clear();
    l2_free_slots.clear();
    disjoint_l2 = false;
    l2_total_slots = 0;

    // Each plane is a separate CUDA allocation. In particular the last slab
    // can cost more locked pages than its logical weight bytes suggest.
    const auto pin = [&](size_t bytes) -> std::shared_ptr<uint8_t> {
        const auto charge = cuda_host_page_span(bytes);
        if (!charge || charge > pin_room) return {};
        pin_room -= charge;
        return alloc_pinned_bytes(bytes);
    };
    const int total_slots = cold_slots + std::max(0, spare_slots);
    l2_init_cursor = 0;
    const int num_slabs = (total_slots + l2_slab_slots - 1) / l2_slab_slots;
    std::vector<L2Slab> slabs;
    slabs.reserve(static_cast<size_t>(num_slabs));
    for (int s = 0; s < num_slabs; ++s) {
        const int cap = std::min(l2_slab_slots, total_slots - s * l2_slab_slots);
        L2Slab sl;
        sl.cap_slots = cap;
        sl.gate_host = pin(static_cast<size_t>(cap) * unit_gate);
        if (!sl.gate_host) return false;
        sl.gate_dev = resolve_dev_ptr(sl.gate_host);
        if (unit_up > 0) {
            sl.up_host = pin(static_cast<size_t>(cap) * unit_up);
            if (!sl.up_host) return false;
            sl.up_dev = resolve_dev_ptr(sl.up_host);
        }
        sl.down_host = pin(static_cast<size_t>(cap) * unit_down);
        if (!sl.down_host) return false;
        sl.down_dev = resolve_dev_ptr(sl.down_host);

        slabs.push_back(std::move(sl));
    }
    l2_slabs = std::move(slabs);
    l2_total_slots = total_slots;
    for (const auto& sl : l2_slabs) {
        l2_gate_host_ptrs.push_back(sl.gate_host.get());
        if (unit_up > 0) l2_up_host_ptrs.push_back(sl.up_host.get());
        l2_down_host_ptrs.push_back(sl.down_host.get());
    }
    l2_to_expert.assign(static_cast<size_t>(l2_total_slots), -1);
    l2_free_slots.reserve(static_cast<size_t>(std::max(0, spare_slots)));
    for (int k = l2_total_slots - 1; k >= cold_slots; --k) l2_free_slots.push_back(k);
    for (auto& lr : layers) lr.expert_to_l2_slot.assign(static_cast<size_t>(E), -1);
    disjoint_l2 = true;
    return true;
}

void CudaMoePool::assign_initial_l2(int pool_layer, int expert, const void* gate_src, const void* up_src, const void* down_src) {
    if (!disjoint_l2 || pool_layer < 0 || static_cast<size_t>(pool_layer) >= layers.size()) return;
    if (l2_init_cursor >= l2_total_slots) throw std::runtime_error("Disjoint L2 slab capacity exceeded");
    const int k = l2_init_cursor++;
    const size_t slab = static_cast<size_t>(k / l2_slab_slots);
    const size_t off = static_cast<size_t>(k % l2_slab_slots);
    auto& sl = l2_slabs[slab];
    if (gate_src && unit_gate > 0) std::memcpy(sl.gate_host.get() + off * unit_gate, gate_src, unit_gate);
    if (up_src && unit_up > 0) std::memcpy(sl.up_host.get() + off * unit_up, up_src, unit_up);
    if (down_src && unit_down > 0) std::memcpy(sl.down_host.get() + off * unit_down, down_src, unit_down);
    auto& lr = layers[static_cast<size_t>(pool_layer)];
    if (lr.expert_to_l2_slot.size() != static_cast<size_t>(E)) lr.expert_to_l2_slot.assign(static_cast<size_t>(E), -1);
    lr.expert_to_l2_slot[static_cast<size_t>(expert)] = k;
    l2_to_expert[static_cast<size_t>(k)] = GlobalExpertArena::global_id(pool_layer, expert, E);
}

bool CudaMoePool::fill_cpu_l2_slabs(int pool_layer, CpuMoeL2Slabs& out) const {
    if (!disjoint_l2 || pool_layer < 0 || static_cast<size_t>(pool_layer) >= layers.size()) return false;
    out.slab_slots = l2_slab_slots;
    out.unit_gate = unit_gate;
    out.unit_up = unit_up;
    out.unit_down = unit_down;
    out.gate_slabs = l2_gate_host_ptrs;
    out.up_slabs = l2_up_host_ptrs;
    out.down_slabs = l2_down_host_ptrs;
    out.expert_to_l2_slot = layers[static_cast<size_t>(pool_layer)].expert_to_l2_slot.data();
    out.num_experts = E;
    return true;
}

void CudaMoePool::await_inflight_evict_if_needed(int pool_layer, std::span<const int32_t> routed_ids) {
    if (!swap_d2h_inflight_.load(std::memory_order_acquire) || swap_inflight_evicts_.empty()) return;
    bool hit = false;
    for (const int32_t exp : routed_ids) {
        for (const int32_t ev_gid : swap_inflight_evicts_) {
            int el = -1, ee = -1;
            GlobalExpertArena::split_id(ev_gid, E, &el, &ee);
            if (el == pool_layer && ee == exp) { hit = true; break; }
        }
        if (hit) break;
    }
    if (!hit) return;
    while (swap_done_ev && cudaEventQuery(swap_done_ev) == cudaErrorNotReady) {
        (void)cudaGetLastError();
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }
    (void)cudaGetLastError();
    swap_d2h_inflight_.store(false, std::memory_order_release);
}

void CudaMoePool::init_cuda_resources(CudaContext& ctx) {
    if (device_id < 0) device_id = ctx.info().device_id;
    const auto guard = ctx.activate();
    FUSIONRT_CUDA_CHECK(cudaStreamCreateWithFlags(&swap_stream, cudaStreamNonBlocking));
    FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&swap_ready_ev, cudaEventDisableTiming));
    FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&swap_done_ev, cudaEventDisableTiming));
    for (int i = 0; i < 2; ++i) {
        FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&ring_upload_done[i], cudaEventDisableTiming));
        FUSIONRT_CUDA_CHECK(cudaEventCreateWithFlags(&ring_compute_done[i], cudaEventDisableTiming));
    }
    const size_t total_slots_map = layers.size() * static_cast<size_t>(E);
    // Evictions can be queued directly after a promotion. The preceding
    // promotion copy may still be reading the first half on the same stream.
    pinned_slot_maps = alloc_pinned_ints(2 * total_slots_map);
    if (pinned_slot_maps) {
        for (size_t i = 0; i < layers.size(); ++i) {
            std::memcpy(pinned_slot_maps.get() + i * static_cast<size_t>(E),
                        layers[i].layer->expert_to_slot.data(), static_cast<size_t>(E) * sizeof(int32_t));
        }
    }
    for (int p = 0; p < 2; ++p) prefill_pinned_maps[p] = alloc_pinned_ints(total_slots_map);
    const size_t batch_staging = slot_weight_bytes() * 4;
    if (!readonly_cache) pinned_swap_staging = alloc_pinned_bytes(batch_staging);
    pinned_swap_capacity = pinned_swap_staging ? batch_staging : 0;
    if (disjoint_l2 && l1_slots >= 4 && !layers.empty()) {
        const double ideal_frac = (layers.size() >= 3 && l1_slots > 2 * E + 32)
            ? std::clamp(static_cast<double>(2 * E + 16) / static_cast<double>(l1_slots), 0.15, 0.85)
            : 0.60;
        const int pre_cap = std::max(1, static_cast<int>(std::ceil(static_cast<double>(l1_slots) * ideal_frac)) + 8);
        auto alloc_backup = [&](size_t bytes) -> std::shared_ptr<uint8_t> {
            if (bytes == 0) return {};
            if (auto p = alloc_pinned_bytes(bytes)) return p;
            return std::shared_ptr<uint8_t>(new uint8_t[bytes], std::default_delete<uint8_t[]>());
        };
        borrow_backup_gate = alloc_backup(static_cast<size_t>(pre_cap) * unit_gate);
        borrow_backup_gate_dev = resolve_dev_ptr(borrow_backup_gate);
        if (unit_up > 0) {
            borrow_backup_up = alloc_backup(static_cast<size_t>(pre_cap) * unit_up);
            borrow_backup_up_dev = resolve_dev_ptr(borrow_backup_up);
        }
        borrow_backup_down = alloc_backup(static_cast<size_t>(pre_cap) * unit_down);
        borrow_backup_down_dev = resolve_dev_ptr(borrow_backup_down);
        if (borrow_backup_gate && (unit_up == 0 || borrow_backup_up) && borrow_backup_down) {
            borrow_backup_cap = pre_cap;
        } else {
            borrow_backup_gate.reset();
            borrow_backup_up.reset();
            borrow_backup_down.reset();
            borrow_backup_gate_dev = borrow_backup_up_dev = borrow_backup_down_dev = nullptr;
        }
    }
}

void CudaMoePool::release_cuda_resources() {
    stop_prefill_issuer();
    stop_async_worker();
    async_ring.reset();
    if (profile_async_wait) {
        std::clog << "MoE async wait: ar_ns=" << profiled_wait_ns[0] << " verify_ns=" << profiled_wait_ns[1]
                  << " ar_cpu_misses=" << profiled_cpu_misses[0] << " verify_cpu_misses=" << profiled_cpu_misses[1]
                  << " ar_pcie_hits=" << profiled_pcie_hits[0] << " verify_pcie_hits=" << profiled_pcie_hits[1] << '\n';
        profile_async_wait = false;
    }
    if (device_id < 0) {
        release_vmm_banks();
        return;
    }
    int prev = -1;
    (void)cudaGetDevice(&prev);
    (void)cudaSetDevice(device_id);
    if (swap_stream) {
        (void)cudaStreamSynchronize(swap_stream);
        (void)cudaStreamDestroy(swap_stream);
        swap_stream = nullptr;
    }
    release_vmm_banks();
    auto drop_ev = [](cudaEvent_t& ev) {
        if (ev) {
            (void)cudaEventDestroy(ev);
            ev = nullptr;
        }
    };
    drop_ev(swap_ready_ev);
    drop_ev(swap_done_ev);
    for (int i = 0; i < 2; ++i) {
        drop_ev(ring_upload_done[i]);
        drop_ev(ring_compute_done[i]);
    }
    if (prev >= 0 && prev != device_id) (void)cudaSetDevice(prev);
    release_pinned_l2();
    pinned_slot_maps.reset();
    pinned_swap_staging.reset();
    pinned_swap_capacity = 0;
    for (int p = 0; p < 2; ++p) prefill_pinned_maps[p].reset();
    prefill_route_counts_host.reset();
    prefill_route_counts_device = nullptr;
    prefill_pinned_idx.reset();
    borrow_backup_gate.reset();
    borrow_backup_up.reset();
    borrow_backup_down.reset();
    borrow_backup_gate_dev = borrow_backup_up_dev = borrow_backup_down_dev = nullptr;
    borrow_backup_cap = 0;
    device_id = -1;
}

namespace {

// The eviction map may follow a promotion whose DMA is still in flight.
// Stage them in separate halves. Most pools allocate a single device map;
// publish the affected span in one transfer, including unchanged rows.
void publish_rotations(CudaMoePool& pool, const std::vector<bool>& dirty, bool eviction, cudaStream_t stream) {
    const size_t width = static_cast<size_t>(pool.E);
    const size_t stride = width * sizeof(int32_t);
    const size_t count = pool.layers.size();
    size_t first = 0, end = count;
    while (first < end && !dirty[first]) ++first;
    if (first == end) return;
    while (!dirty[end - 1]) --end;
    auto* staging = pool.pinned_slot_maps.get();
    if (staging && eviction) staging += count * width;

    if (staging && pool.d_slot_map.data && pool.readonly_cache && !pool.disjoint_l2 &&
        !pool.prefetch && pool.d_slot_map.nbytes() == stride * count) {
        auto* device = pool.d_slot_map.ptr<int32_t>();
        size_t i = first;
        for (; i < end; ++i) {
            const auto* layer = pool.layers[i].layer;
            if (!layer || layer->d_expert_to_slot.ptr() != device + i * width ||
                layer->expert_to_slot.size() != width) break;
            std::memcpy(staging + i * width, layer->expert_to_slot.data(), stride);
        }
        if (i == end) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(device + first * width, staging + first * width,
                                                (end - first) * stride, cudaMemcpyHostToDevice, stream));
            return;
        }
    }
    for (size_t i = first; i < end; ++i) {
        if (!dirty[i]) continue;
        auto* layer = pool.layers[i].layer;
        if (staging) {
            auto* row = staging + i * width;
            std::memcpy(row, layer->expert_to_slot.data(), stride);
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(layer->d_expert_to_slot.ptr(), row, stride,
                                                cudaMemcpyHostToDevice, stream));
        } else {
            FUSIONRT_CUDA_CHECK(cudaMemcpy(layer->d_expert_to_slot.ptr(), layer->expert_to_slot.data(),
                                           stride, cudaMemcpyHostToDevice));
        }
    }
}

}  // namespace

void CudaMoePool::on_layer_step_begin(int pool_layer, cudaStream_t stream) {
    if (prefill_active) return;
    if (pool_layer == 0) {
        arena.observe_step_decay();
        ++decode_ticks;
        has_decoded_ = true;
    }
    if (!swap_in_flight) return;
    if (!decode_upload_submitted(false)) return;
    const cudaError_t q = cudaEventQuery(swap_done_ev);
    if (q == cudaErrorNotReady) {
        (void)cudaGetLastError();
        return;
    }
    if (q != cudaSuccess) FUSIONRT_CUDA_CHECK(q);

    swap_d2h_inflight_.store(false, std::memory_order_release);
    swap_inflight_evicts_.clear();

    std::vector<bool> dirty(layers.size(), false);
    std::vector<std::pair<int32_t, int32_t>> promotions;
    promotions.reserve(pending_commits.size());
    for (const auto& c : pending_commits)
        promotions.emplace_back(c.slot, GlobalExpertArena::global_id(c.pool_layer, c.expert, E));
    if (!arena.complete_swaps(promotions)) throw std::logic_error("Invalid MoE swap completion batch");
    for (const auto& c : pending_commits) {
        layers[static_cast<size_t>(c.pool_layer)].layer->expert_to_slot[c.expert] = c.slot;
        if (disjoint_l2 && c.src_l2_slot >= 0) {
            layers[static_cast<size_t>(c.pool_layer)].expert_to_l2_slot[c.expert] = -1;
            l2_to_expert[static_cast<size_t>(c.src_l2_slot)] = -1;
            l2_free_slots.push_back(c.src_l2_slot);
        } else if (!disjoint_l2 && c.dst_l2_slot >= 0) {
            pinned_l2.commit_swap(c.evict_layer, c.evict_expert, c.dst_l2_slot,
                                  c.pool_layer, c.expert, c.src_l2_slot);
        }
        dirty[static_cast<size_t>(c.pool_layer)] = true;
    }
    publish_rotations(*this, dirty, false, stream);
    pending_commits.clear();
    swap_in_flight = false;
}

void CudaMoePool::drain_swaps(cudaStream_t stream) {
    if (!swap_in_flight) return;
    decode_upload_submitted(true);
    if (swap_stream) FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(swap_stream));
    on_layer_step_begin(-1, stream);
}

void CudaMoePool::schedule_async_swaps(int pool_layer, std::span<const int32_t> recent_experts,
                                       cudaStream_t stream, bool force, int max_moves,
                                       double* out_host_ms, size_t* out_bytes, int* out_moves) {
    if (prefill_active || pool_layer < 0 || static_cast<size_t>(pool_layer) >= layers.size()) return;
    arena.observe_layer_routes(pool_layer, recent_experts);
    launch_swaps_for_layer(pool_layer, recent_experts, stream, force, max_moves, out_host_ms, out_bytes, out_moves);
}

void CudaMoePool::launch_swaps_for_layer(int pool_layer, std::span<const int32_t> recent_experts,
                                         cudaStream_t stream, bool force, int max_moves,
                                         double* out_host_ms, size_t* out_bytes, int* out_moves) {
    if (pool_layer < 0 || static_cast<size_t>(pool_layer) >= layers.size()) return;
    const std::array<std::pair<int, std::span<const int32_t>>, 1> single{{{pool_layer, recent_experts}}};
    launch_swaps_batch(single, stream, force, max_moves, max_moves, out_host_ms, out_bytes, out_moves);
}

void CudaMoePool::launch_swaps_batch(std::span<const std::pair<int, std::span<const int32_t>>> layer_routes,
                                     cudaStream_t stream, bool force, int total_budget, int per_layer_cap,
                                     double* out_host_ms, size_t* out_bytes, int* out_moves,
                                     bool cadence_checked) {
    if (prefill_active || layer_routes.empty() || total_budget <= 0 || per_layer_cap <= 0) return;
    // An eager layer can fall back inside an otherwise asynchronous traversal.
    // Defer its swap: the issuer can still take leases until the step closes.
    if (swap_in_flight || (prefetch && async_step_in_flight)) return;
    if (!force && !cadence_checked && (decode_ticks % arena.config().adapt_every != 0)) return;

    const auto t0 = out_host_ms ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const size_t per_slot = slot_weight_bytes();
    int unpinned_slots_left = (per_slot > 0 && pinned_swap_capacity > 0)
        ? static_cast<int>(pinned_swap_capacity / per_slot) : 0;
    const auto needs_legacy_staging = [&](int pl) {
        if (readonly_cache || disjoint_l2) return false;
        const auto* l = layers[static_cast<size_t>(pl)].layer;
        return !l->cpu_gate_up_w.is_pinned() ||
               (!l->cpu_up_w.bytes().empty() && !l->cpu_up_w.is_pinned()) ||
               !l->cpu_down_w.is_pinned();
    };

    std::vector<bool> dirty(layers.size(), false);
    pending_commits.clear();
    swap_inflight_evicts_.clear();
    // Any staged readonly_cache promotion pays host read + stage write + DMA read.
    // Charge that transfer cost in plan_batch_swaps for both AR and grouped verify
    // so high-hit-rate pools do not churn one-off cold experts.
    const bool staged = !force && cadence_checked && mapped_rotations();
    const int first_slot = mapped_rotations() ? rotation_first_slot() : restored_tail_begin_;
    const auto ops = arena.plan_batch_swaps(layer_routes, total_budget, per_layer_cap, async_swap_cursor,
                                            force, -1, first_slot, staged);
    for (const auto& op : ops) {
        if (disjoint_l2 && l2_free_slots.empty()) break;
        int n_layer = -1, n_exp = -1;
        GlobalExpertArena::split_id(op.promote_expert, E, &n_layer, &n_exp);
        if (n_layer < 0 || static_cast<size_t>(n_layer) >= layers.size()) continue;
        const bool stage_legacy = needs_legacy_staging(n_layer);
        if (stage_legacy && unpinned_slots_left <= 0) continue;
        int v_layer = -1, v_exp = -1;
        GlobalExpertArena::split_id(op.evict_expert, E, &v_layer, &v_exp);
        if (v_layer < 0 || v_exp < 0) continue;
        int src_l2 = -1, dst_l2 = -1;
        if (disjoint_l2) {
            src_l2 = layers[static_cast<size_t>(n_layer)].expert_to_l2_slot[static_cast<size_t>(n_exp)];
            if (src_l2 < 0 || src_l2 == prefetch_l2_lease.load(std::memory_order_acquire)) continue;
        }
        if (!arena.release_slot_for_swap(op.evict_slot, op.evict_expert)) continue;
        layers[static_cast<size_t>(v_layer)].layer->expert_to_slot[v_exp] = -1;
        if (disjoint_l2) {
            dst_l2 = l2_free_slots.back();
            l2_free_slots.pop_back();
            layers[static_cast<size_t>(v_layer)].expert_to_l2_slot[static_cast<size_t>(v_exp)] = dst_l2;
            l2_to_expert[static_cast<size_t>(dst_l2)] = op.evict_expert;
            swap_inflight_evicts_.push_back(op.evict_expert);
        } else if (readonly_cache && pinned_l2.active() && !pinned_l2.packing() &&
                   !pinned_l2.has(v_layer, v_exp)) {
            const int32_t src_s = pinned_l2.slot_of(n_layer, n_exp);
            // A late H2D prefetch may outlive the step. Keep its source
            // mapped; the L1 promotion itself can still proceed normally.
            if (src_s >= 0 && src_s != prefetch_l2_lease.load(std::memory_order_acquire)) {
                const int32_t dst_s = pinned_l2.acquire_swap_spare();
                if (dst_s >= 0) {
                    src_l2 = src_s;
                    dst_l2 = dst_s;
                }
            }
        }
        dirty[static_cast<size_t>(v_layer)] = true;
        pending_commits.push_back({n_layer, n_exp, op.evict_slot, v_layer, v_exp, src_l2, dst_l2});
        if (stage_legacy) --unpinned_slots_left;
    }
    if (pending_commits.empty()) return;

    // Phase 1: push victim invalidations (-1) onto compute stream BEFORE recording swap_ready_ev.
    // This ensures no subsequent layer in the same or next step reads a slot while DMA overwrites it.
    publish_rotations(*this, dirty, true, stream);
    FUSIONRT_CUDA_CHECK(cudaEventRecord(swap_ready_ev, stream));
    FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(swap_stream, swap_ready_ev, 0));

    if (disjoint_l2) {
        auto copy_l1_to_l2 = [&](int l1_s, int l2_k) {
            const auto& sl = l2_slabs[static_cast<size_t>(l2_k / l2_slab_slots)];
            const size_t loff = static_cast<size_t>(l2_k % l2_slab_slots);
            if (unit_gate > 0) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(sl.gate_host.get() + loff * unit_gate,
                                                    gpu_gate_up_w.ptr<uint8_t>() + static_cast<size_t>(l1_s) * unit_gate,
                                                    unit_gate, cudaMemcpyDeviceToHost, swap_stream));
            }
            if (unit_up > 0) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(sl.up_host.get() + loff * unit_up,
                                                    gpu_up_w.ptr<uint8_t>() + static_cast<size_t>(l1_s) * unit_up,
                                                    unit_up, cudaMemcpyDeviceToHost, swap_stream));
            }
            if (unit_down > 0) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(sl.down_host.get() + loff * unit_down,
                                                    gpu_down_w.ptr<uint8_t>() + static_cast<size_t>(l1_s) * unit_down,
                                                    unit_down, cudaMemcpyDeviceToHost, swap_stream));
            }
        };
        auto copy_l2_to_l1 = [&](int l2_k, int l1_s) {
            const auto& sl = l2_slabs[static_cast<size_t>(l2_k / l2_slab_slots)];
            const size_t loff = static_cast<size_t>(l2_k % l2_slab_slots);
            if (unit_gate > 0) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(gpu_gate_up_w.ptr<uint8_t>() + static_cast<size_t>(l1_s) * unit_gate,
                                                    sl.gate_host.get() + loff * unit_gate,
                                                    unit_gate, cudaMemcpyHostToDevice, swap_stream));
            }
            if (unit_up > 0) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(gpu_up_w.ptr<uint8_t>() + static_cast<size_t>(l1_s) * unit_up,
                                                    sl.up_host.get() + loff * unit_up,
                                                    unit_up, cudaMemcpyHostToDevice, swap_stream));
            }
            if (unit_down > 0) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(gpu_down_w.ptr<uint8_t>() + static_cast<size_t>(l1_s) * unit_down,
                                                    sl.down_host.get() + loff * unit_down,
                                                    unit_down, cudaMemcpyHostToDevice, swap_stream));
            }
        };
        for (const auto& c : pending_commits) copy_l1_to_l2(c.slot, c.dst_l2_slot);
        for (const auto& c : pending_commits) copy_l2_to_l1(c.src_l2_slot, c.slot);
        swap_d2h_inflight_.store(true, std::memory_order_release);
    } else if (readonly_cache) {
        ensure_prefill_issuer();
        {
            std::lock_guard lock(prefill_mu_);
            decode_upload_queued_ = true;
        }
        prefill_cv_.notify_all();
    } else {
        uint8_t* staging_cursor = pinned_swap_staging.get();
        for (const auto& c : pending_commits) {
            copy_single_expert_to_slot(*layers[static_cast<size_t>(c.pool_layer)].layer, *this,
                                       c.expert, c.slot, staging_cursor, swap_stream);
        }
    }
    if (!readonly_cache || disjoint_l2)
        FUSIONRT_CUDA_CHECK(cudaEventRecord(swap_done_ev, swap_stream));
    swap_in_flight = true;

    if (out_host_ms)
        *out_host_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (out_bytes) *out_bytes += pending_commits.size() * (per_slot + static_cast<size_t>(E) * sizeof(int32_t));
    if (out_moves) *out_moves += static_cast<int>(pending_commits.size());
}

namespace {

int full_prefill_borrow_slots(const CudaMoePool& pool, int windows) {
    const int layer_count = static_cast<int>(pool.layers.size());
    std::vector<int> missing(static_cast<size_t>(layer_count), pool.E);
    for (int slot = 0; slot < pool.l1_slots; ++slot) {
        const int gid = pool.arena.slot_expert(slot);
        if (gid < 0 || gid / pool.E >= layer_count) return 0;
        --missing[static_cast<size_t>(gid / pool.E)];
    }
    int worst = *std::ranges::max_element(missing);
    // Each borrowed hot slot becomes a cold expert for its owner. Choose the
    // first tail whose smaller window still holds every layer's complement.
    for (int borrowed = 1; borrowed < pool.l1_slots; ++borrowed) {
        const int gid = pool.arena.slot_expert(pool.l1_slots - borrowed);
        worst = std::max(worst, ++missing[static_cast<size_t>(gid / pool.E)]);
        if (borrowed / windows >= worst) return borrowed;
    }
    return 0;
}

}  // namespace

void CudaMoePool::begin_prefill(CudaContext& ctx, int total_tokens, CudaSharedExpertPrefill* shared) {
    if (prefill_restore_failed) throw std::runtime_error("Could not restore CUDA MoE residency; reload the model");
    if (prefill_active || (effective_l1_slots() < 4) || layers.empty() || !prefill_pinned_maps[0] || !prefill_pinned_maps[1])
        return;
    finish_async_step(ctx, ctx.stream(), true);
    if (prefetch) prefetch->drain_l2_source(*this);
    if (async_active_) {
        async_active_ = false;
        if (async_dispatcher) async_dispatcher->set_pool_active(this, false);
    }
    drain_swaps(ctx.stream());
    if (pinned_l2.enabled() && !swap_in_flight) {
        if (prefetch) prefetch->drain_l2_source(*this);
        pinned_l2.reclaim_quarantined_spares();
        (void)pinned_l2.trim_if_pressured(0, false);
    }
    if (has_decoded_ && arena.has_active_episode()) {
        arena.finish_episode();
    }
    if (shared && has_deferred_regrow()) {
        // Shared prefill borrows directly from unpopulated deferred VMM backing
        // [l1_slots, deferred_l1_slots) with zero clobber of live L1 experts.
        prefill_active = true;
        shared_prefill = shared;
        prefill_warmed = false;
        ring_cursor = 0;
        ring_queued_layer = -1;
        ring_queued_parity = -1;
        ring_compute_recorded = {false, false};
        prefill_recorded_batches.clear();
        if (!pinned_l2_prefill_held_) {
            pinned_l2.begin_foreground_prefill();
            pinned_l2_prefill_held_ = true;
        }
        if (readonly_cache) {
            const size_t counts = layers.size() * static_cast<size_t>(E);
            if (!prefill_route_counts_host) prefill_route_counts_host = alloc_pinned_ints(counts);
            if (prefill_route_counts_host) {
                const size_t bytes = counts * sizeof(int32_t);
                prefill_route_counts_device = static_cast<int32_t*>(ctx.scratch_arena().alloc(bytes));
                FUSIONRT_CUDA_CHECK(cudaMemsetAsync(prefill_route_counts_device, 0, bytes, ctx.stream()));
            }
        }
        return;
    }
    // Target ~2 full layers + 16 slots so both double-buffered rings hold 100% of any
    // layer's missing experts. Small buckets (e.g. 8 layers in mixed-quant GGUFs)
    // need up to ~80% of their slots to fit 2 * E cleanly without falling back to CPU.
    const double ideal_frac = (layers.size() >= 3 && l1_slots > 2 * E + 32)
        ? std::clamp(static_cast<double>(2 * E + 16) / static_cast<double>(l1_slots), 0.15, 0.85)
        : 0.60;
    borrower = ElasticSlotBorrower(arena, ElasticSlotBorrower::Config{
        // For a shared plan the executor has already admitted all grouped
        // tiles. The per-pool fallback still requires a full long prompt.
        .min_prefill_tokens = shared ? 1 : kMoePrefillLayerTileRows,
        .min_fraction = std::min(0.5, ideal_frac),
        .max_fraction = ideal_frac,
    });
    if (readonly_cache) {
        const int double_slots = full_prefill_borrow_slots(*this, 2);
        if (!borrower.enter_prefill_slots(total_tokens, double_slots, 2)) {
            int single_slots = full_prefill_borrow_slots(*this, 1);
            if (single_slots == 0 && has_elastic_vmm() && l1_slots < max_l1_slots && emergency_regrow_cb) {
                if (emergency_regrow_cb(ctx, /*graph=*/false)) {
                    const double grown_frac = (layers.size() >= 3 && l1_slots > 2 * E + 32)
                        ? std::clamp(static_cast<double>(2 * E + 16) / static_cast<double>(l1_slots), 0.15, 0.85)
                        : 0.60;
                    borrower = ElasticSlotBorrower(arena, ElasticSlotBorrower::Config{
                        .min_prefill_tokens = shared ? 1 : kMoePrefillLayerTileRows,
                        .min_fraction = std::min(0.5, grown_frac),
                        .max_fraction = grown_frac,
                    });
                    single_slots = full_prefill_borrow_slots(*this, 1);
                }
            }
            if (!borrower.enter_prefill_slots(total_tokens, single_slots, 1)) {
                std::clog << "MoE readonly prefill: no whole-layer window fits "
                          << "l1_slots=" << l1_slots << " layers=" << layers.size() << '\n';
                return;
            }
            if (!shared) {
                std::clog << "MoE readonly prefill: single-window GPU streaming "
                          << "l1_slots=" << l1_slots << " window_slots=" << single_slots
                          << " layers=" << layers.size() << '\n';
            }
        }
    } else if (!borrower.enter_prefill(total_tokens, ideal_frac)) {
        return;
    }

    const auto& plan = borrower.plan();
    const int windows = plan.window_count();
    ring_slots = plan.rings[0].slots();
    prefill_active = true;
    shared_prefill = shared;
    prefill_warmed = false;
    ring_cursor = 0;
    ring_queued_layer = -1;
    ring_queued_parity = -1;
    ring_compute_recorded = {false, false};
    prefill_recorded_batches.clear();
    if (!pinned_l2_prefill_held_) {
        pinned_l2.begin_foreground_prefill();
        pinned_l2_prefill_held_ = true;
    }

    if (disjoint_l2) {
        const int borrow_count = l1_slots - plan.borrow_begin;
        borrow_backup_begin = plan.borrow_begin;
        if (borrow_count > borrow_backup_cap) {
            borrow_backup_gate.reset();
            borrow_backup_up.reset();
            borrow_backup_down.reset();
            borrow_backup_gate_dev = borrow_backup_up_dev = borrow_backup_down_dev = nullptr;
            borrow_backup_cap = 0;
            auto alloc_backup = [&](size_t bytes) -> std::shared_ptr<uint8_t> {
                if (bytes == 0) return {};
                if (auto p = alloc_pinned_bytes(bytes)) return p;
                return std::shared_ptr<uint8_t>(new uint8_t[bytes], std::default_delete<uint8_t[]>());
            };
            borrow_backup_gate = alloc_backup(static_cast<size_t>(borrow_count) * unit_gate);
            borrow_backup_gate_dev = resolve_dev_ptr(borrow_backup_gate);
            if (unit_up > 0) {
                borrow_backup_up = alloc_backup(static_cast<size_t>(borrow_count) * unit_up);
                borrow_backup_up_dev = resolve_dev_ptr(borrow_backup_up);
            }
            borrow_backup_down = alloc_backup(static_cast<size_t>(borrow_count) * unit_down);
            borrow_backup_down_dev = resolve_dev_ptr(borrow_backup_down);
            if (!borrow_backup_gate || (unit_up > 0 && !borrow_backup_up) || !borrow_backup_down) {
                throw std::runtime_error("Disjoint L2 failed to allocate borrow_backup");
            }
            borrow_backup_cap = borrow_count;
        }
        borrow_saved_gids.resize(static_cast<size_t>(borrow_count));
        for (int b = 0; b < borrow_count; ++b) {
            borrow_saved_gids[static_cast<size_t>(b)] = arena.slot_expert(plan.borrow_begin + b);
        }
        // D2H back up the borrowed L1 tail into pinned host backup before ring DMAs overwrite it.
        const size_t cnt = static_cast<size_t>(borrow_count);
        if (unit_gate > 0) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                borrow_backup_gate.get(),
                gpu_gate_up_w.ptr<uint8_t>() + static_cast<size_t>(plan.borrow_begin) * unit_gate,
                cnt * unit_gate, cudaMemcpyDeviceToHost, swap_stream));
        }
        if (unit_up > 0) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                borrow_backup_up.get(),
                gpu_up_w.ptr<uint8_t>() + static_cast<size_t>(plan.borrow_begin) * unit_up,
                cnt * unit_up, cudaMemcpyDeviceToHost, swap_stream));
        }
        if (unit_down > 0) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                borrow_backup_down.get(),
                gpu_down_w.ptr<uint8_t>() + static_cast<size_t>(plan.borrow_begin) * unit_down,
                cnt * unit_down, cudaMemcpyDeviceToHost, swap_stream));
        }
    }

    const size_t n = layers.size();
    if (readonly_cache) {
        const size_t counts = n * static_cast<size_t>(E);
        if (!prefill_route_counts_host) prefill_route_counts_host = alloc_pinned_ints(counts);
        if (prefill_route_counts_host) {
            const size_t bytes = counts * sizeof(int32_t);
            prefill_route_counts_device = static_cast<int32_t*>(ctx.scratch_arena().alloc(bytes));
            FUSIONRT_CUDA_CHECK(cudaMemsetAsync(prefill_route_counts_device, 0, bytes, ctx.stream()));
        }
    } else if (!has_decoded_) {
        int max_k = 1;
        for (const auto& lr : layers) {
            if (lr.layer) max_k = std::max(max_k, lr.layer->cfg.top_k);
        }
        const size_t need_idx_cap = static_cast<size_t>(total_tokens) * n * static_cast<size_t>(max_k);
        if (prefill_pinned_idx_cap < need_idx_cap) {
            if (auto buf = alloc_pinned_ints(need_idx_cap)) {
                prefill_pinned_idx = std::move(buf);
                prefill_pinned_idx_cap = need_idx_cap;
            }
        }
    }
    // Keep the per-pool warm target and route histogram, not its upload
    // schedule, when the request uses windows shared across pools.
    if (shared_prefill) return;
    prefill_missing_experts.assign(n, {});
    prefill_layer_ok.assign(n, 0);

    prefill_covered_layers_.clear();
    for (size_t i = 0; i < n; ++i) {
        const auto& e2s = layers[i].layer->expert_to_slot;
        auto& missing = prefill_missing_experts[i];
        missing.reserve(static_cast<size_t>(E));
        for (int e = 0; e < E; ++e) {
            if (e2s[static_cast<size_t>(e)] < 0 || e2s[static_cast<size_t>(e)] >= plan.borrow_begin) {
                missing.push_back(e);
            }
        }
        if (static_cast<int>(missing.size()) <= ring_slots) {
            prefill_layer_ok[i] = 1;
            prefill_covered_layers_.push_back(static_cast<int>(i));
            for (int p = 0; p < windows; ++p) {
                if (!prefill_pinned_maps[p]) continue;
                int32_t* map = prefill_pinned_maps[p].get() + i * static_cast<size_t>(E);
                const int ring_begin = plan.rings[p].begin;
                for (int e = 0; e < E; ++e) {
                    const int cur = e2s[static_cast<size_t>(e)];
                    map[e] = (cur >= 0 && cur < plan.borrow_begin) ? cur : -1;
                }
                for (size_t k = 0; k < missing.size(); ++k) {
                    map[missing[k]] = ring_begin + static_cast<int>(k);
                }
            }
        }
    }
    if (readonly_cache && prefill_covered_layers_.size() != n)
        throw std::logic_error("MoE prefill window omitted a readonly layer");
    if (!prefill_covered_layers_.empty()) {
        ensure_prefill_issuer();
        const int cov_n = static_cast<int>(prefill_covered_layers_.size());
        {
            std::lock_guard<std::mutex> lk(prefill_mu_);
            prefill_jobs_.clear();
            prefill_job_head_ = 0;
            prefill_step_cursor_ = 0;
            prefill_step_submitted_ = -1;
            prefill_chunk_end_step_ = cov_n;
            prefill_issuer_err_.clear();
            prefill_step_enqueued_ = std::min(cov_n, windows);
            for (int step = 0; step < prefill_step_enqueued_; ++step) {
                prefill_jobs_.push_back({step, prefill_covered_layers_[static_cast<size_t>(step)], step});
            }
        }
        prefill_cv_.notify_all();
    }
}

void CudaMoePool::ensure_prefill_issuer() {
    if (prefill_issuer_.joinable()) return;
    prefill_issuer_stop_ = false;
    prefill_issuer_ = std::thread([this]() { prefill_issuer_loop(); });
}

void CudaMoePool::stop_prefill_issuer() {
    {
        std::lock_guard<std::mutex> lk(prefill_mu_);
        prefill_issuer_stop_ = true;
    }
    prefill_cv_.notify_all();
    if (prefill_issuer_.joinable()) prefill_issuer_.join();
}

bool CudaMoePool::decode_upload_submitted(bool wait) {
    if (!readonly_cache || disjoint_l2) return true;
    std::unique_lock lock(prefill_mu_);
    auto submitted = [&] { return !decode_upload_queued_ && !prefill_issuer_busy_; };
    if (wait) prefill_cv_.wait(lock, submitted);
    else if (!submitted()) return false;
    if (!prefill_issuer_err_.empty()) throw std::runtime_error(prefill_issuer_err_);
    return true;
}

void CudaMoePool::issue_decode_upload() {
    std::vector<ExpertUpload> copies;
    copies.reserve(pending_commits.size() * 3);
    // The issuer runs independently of verification. A global graph capture
    // forbids even querying our staging-slot events from this thread.
    const std::lock_guard submission(cuda_graph_submission_mutex());
    // Phase A: D2H save evicted L1 experts into exclusive pinned L2 spare slots
    // strictly BEFORE Phase B H2D overwrites those same L1 slots on swap_stream.
    for (const auto& c : pending_commits) {
        if (disjoint_l2 || c.dst_l2_slot < 0) continue;
        uint8_t* dst_g = unit_gate > 0 ? pinned_l2.writable_ptr(c.dst_l2_slot, 0) : nullptr;
        uint8_t* dst_u = unit_up > 0 ? pinned_l2.writable_ptr(c.dst_l2_slot, 1) : nullptr;
        uint8_t* dst_d = unit_down > 0 ? pinned_l2.writable_ptr(c.dst_l2_slot, 2) : nullptr;
        if ((unit_gate > 0 && !dst_g) || (unit_up > 0 && !dst_u) || (unit_down > 0 && !dst_d)) continue;
        if (unit_gate > 0) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                dst_g,
                gpu_gate_up_w.ptr<uint8_t>() + static_cast<size_t>(c.slot) * unit_gate,
                unit_gate, cudaMemcpyDeviceToHost, swap_stream));
        }
        if (unit_up > 0) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                dst_u,
                gpu_up_w.ptr<uint8_t>() + static_cast<size_t>(c.slot) * unit_up,
                unit_up, cudaMemcpyDeviceToHost, swap_stream));
        }
        if (unit_down > 0) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                dst_d,
                gpu_down_w.ptr<uint8_t>() + static_cast<size_t>(c.slot) * unit_down,
                unit_down, cudaMemcpyDeviceToHost, swap_stream));
        }
    }
    // Phase B: H2D promote new experts into c.slot.
    const int cap = l1_slots + prefetch_slots;
    bool hit_nvme = false;
    for (const auto& c : pending_commits) {
        if (!try_copy_expert_from_pinned_l2(c.pool_layer, c.expert, c.slot, cap, swap_stream) &&
            !append_l2_ram_upload(copies, *this, c.pool_layer, c.expert, c.slot, cap)) {
            append_readonly_upload(copies, *layers[static_cast<size_t>(c.pool_layer)].layer, c.expert, c.slot);
            hit_nvme = true;
        }
    }
    if (hit_nvme) pinned_l2.note_foreground_storage_read();
    if (!copies.empty()) readonly_cache->upload(copies, swap_stream, ExpertUploadPhase::Decode);
    FUSIONRT_CUDA_CHECK(cudaEventRecord(swap_done_ev, swap_stream));
}

void CudaMoePool::prefill_issuer_loop() {
    if (device_id >= 0) (void)cudaSetDevice(device_id);
    while (true) {
        std::array<int, 3> job{};
        bool decode = false;
        {
            std::unique_lock<std::mutex> lk(prefill_mu_);
            prefill_cv_.wait(lk, [&]() {
                return prefill_issuer_stop_ || decode_upload_queued_ || prefill_job_head_ < prefill_jobs_.size();
            });
            decode = std::exchange(decode_upload_queued_, false);
            if (!decode) {
                if (prefill_issuer_stop_ && prefill_job_head_ >= prefill_jobs_.size()) return;
                job = prefill_jobs_[prefill_job_head_++];
                if (prefill_job_head_ >= prefill_jobs_.size()) {
                    prefill_jobs_.clear();
                    prefill_job_head_ = 0;
                }
            }
            prefill_issuer_busy_ = true;
        }
        std::string err;
        try {
            if (decode) issue_decode_upload();
            else enqueue_prefill_ring(job[1], job[2]);
        } catch (const std::exception& ex) {
            err = ex.what();
        }
        {
            std::lock_guard<std::mutex> lk(prefill_mu_);
            if (!err.empty() && prefill_issuer_err_.empty()) prefill_issuer_err_ = std::move(err);
            if (!decode) prefill_step_submitted_ = std::max(prefill_step_submitted_, job[0]);
            prefill_issuer_busy_ = false;
        }
        prefill_cv_.notify_all();
    }
}

void CudaMoePool::enqueue_prefill_ring(int pool_layer, int parity) {
    if (!prefill_covers_layer(pool_layer)) return;
    static const bool pprof = []() {
        const char* e = std::getenv("FUSIONRT_PREFILL_PROFILE");
        return e && e[0] == '1';
    }();
    using Clock = std::chrono::steady_clock;
    const auto t0 = pprof ? Clock::now() : Clock::time_point{};
    const int ring_begin = borrower.plan().rings[parity].begin;
    if (ring_compute_recorded[parity]) {
        FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(swap_stream, ring_compute_done[parity], 0));
    }
    const auto t1 = pprof ? Clock::now() : Clock::time_point{};
    copy_experts_to_pool_slots(*layers[static_cast<size_t>(pool_layer)].layer, pool_layer, *this,
                               prefill_missing_experts[static_cast<size_t>(pool_layer)],
                               ring_begin, swap_stream);
    const auto t2 = pprof ? Clock::now() : Clock::time_point{};
    FUSIONRT_CUDA_CHECK(cudaEventRecord(ring_upload_done[parity], swap_stream));
    // Flush WDDM user-mode DMA queue so H2D overlaps immediately with compute stream.
    (void)cudaEventQuery(ring_upload_done[parity]);
    (void)cudaGetLastError();
    const auto t3 = pprof ? Clock::now() : Clock::time_point{};
    if (pprof) {
        const double total_ms = std::chrono::duration<double, std::milli>(t3 - t0).count();
        if (total_ms > 5.0 || pool_layer == 0 || pool_layer == 25 || pool_layer == 39) {
            std::fprintf(stderr, "[ENQ_RING L%d p=%d] total=%.2fms wait_ev=%.2f copy=%.2f rec_q=%.2f\n",
                         pool_layer, parity, total_ms,
                         std::chrono::duration<double, std::milli>(t1 - t0).count(),
                         std::chrono::duration<double, std::milli>(t2 - t1).count(),
                         std::chrono::duration<double, std::milli>(t3 - t2).count());
        }
    }
    ring_queued_layer = pool_layer;
    ring_queued_parity = parity;
}

bool CudaMoePool::prepare_prefill_layer(int pool_layer, cudaStream_t stream, int& out_parity,
                                        bool /*prefetch_next*/, bool has_more_chunks) {
    if (!prefill_covers_layer(pool_layer)) return false;
    static const bool pprof = []() {
        const char* e = std::getenv("FUSIONRT_PREFILL_PROFILE");
        return e && e[0] == '1';
    }();
    static double acc_enq_cpu = 0;
    if (pprof && pool_layer == 0) acc_enq_cpu = 0;
    const auto te0 = pprof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    const int cov_n = static_cast<int>(prefill_covered_layers_.size());
    int my_step = 0;
    int parity = 0;
    {
        std::unique_lock<std::mutex> lk(prefill_mu_);
        my_step = prefill_step_cursor_++;
        parity = my_step % borrower.plan().window_count();
        const int chunk_idx = cov_n > 0 ? (my_step / cov_n) : 0;
        const int target_end = (chunk_idx + (has_more_chunks ? 2 : 1)) * cov_n;
        prefill_chunk_end_step_ = std::max(prefill_chunk_end_step_, target_end);
        if (my_step >= prefill_step_enqueued_) {
            prefill_jobs_.push_back({my_step, pool_layer, parity});
            prefill_step_enqueued_ = my_step + 1;
            prefill_cv_.notify_one();
        }
        prefill_cv_.wait(lk, [&]() {
            return prefill_step_submitted_ >= my_step || !prefill_issuer_err_.empty();
        });
        if (!prefill_issuer_err_.empty()) {
            throw std::runtime_error(prefill_issuer_err_);
        }
    }
    ++ring_cursor;
    out_parity = parity;

    // Wait on swap_stream finishing this ring's upload on GPU.
    FUSIONRT_CUDA_CHECK(cudaStreamWaitEvent(stream, ring_upload_done[parity], 0));
    if (prefill_pinned_maps[parity]) {
        const int32_t* src_map = prefill_pinned_maps[parity].get() + static_cast<size_t>(pool_layer) * E;
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(layers[static_cast<size_t>(pool_layer)].layer->d_expert_to_slot.ptr(),
                                            src_map, static_cast<size_t>(E) * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, stream));
    }
    if (pprof) {
        acc_enq_cpu += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - te0).count();
        if (pool_layer == prefill_covered_layers_.back()) {
            std::fprintf(stderr, "[POOL_PREP] wait_issuer=%.2fms pinned_idx_cap=%zu\n",
                         acc_enq_cpu, prefill_pinned_idx_cap);
        }
    }
    return true;
}

void CudaMoePool::record_prefill_layer_done(int parity, cudaStream_t stream) {
    FUSIONRT_CUDA_CHECK(cudaEventRecord(ring_compute_done[parity], stream));
    ring_compute_recorded[parity] = true;
    const int cov_n = static_cast<int>(prefill_covered_layers_.size());
    if (cov_n <= 0) return;
    bool notify = false;
    {
        std::lock_guard<std::mutex> lk(prefill_mu_);
        if (prefill_step_enqueued_ < prefill_chunk_end_step_) {
            const int next_s = prefill_step_enqueued_++;
            const int next_layer = prefill_covered_layers_[static_cast<size_t>(next_s % cov_n)];
            const int window = next_s % borrower.plan().window_count();
            prefill_jobs_.push_back({next_s, next_layer, window});
            notify = true;
        }
    }
    if (notify) prefill_cv_.notify_one();
}

void CudaMoePool::record_prefill_routes_async(int pool_layer, const int32_t* d_topk_idx, int count_ints,
                                              cudaStream_t stream) {
    if (!prefill_active || (!readonly_cache && has_decoded_) || count_ints <= 0 || !d_topk_idx) return;
    if (readonly_cache) {
        if (prefill_route_counts_device) {
            cuda_ops::accumulate_moe_route_counts(d_topk_idx, count_ints,
                prefill_route_counts_device + static_cast<size_t>(pool_layer) * E, E, stream);
            prefill_warmed = true;
        }
        return;
    }
    size_t used_ints = 0;
    for (const auto& b : prefill_recorded_batches) used_ints += static_cast<size_t>(b.second);
    if (used_ints + static_cast<size_t>(count_ints) > prefill_pinned_idx_cap) {
        const size_t new_cap = std::max<size_t>(used_ints + static_cast<size_t>(count_ints),
                                                std::max<size_t>(1 << 18, prefill_pinned_idx_cap * 2));
        auto next_buf = alloc_pinned_ints(new_cap);
        if (!next_buf) return;
        if (prefill_pinned_idx && used_ints > 0) {
            FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::memcpy(next_buf.get(), prefill_pinned_idx.get(), used_ints * sizeof(int32_t));
        }
        prefill_pinned_idx = std::move(next_buf);
        prefill_pinned_idx_cap = new_cap;
    }
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(prefill_pinned_idx.get() + used_ints, d_topk_idx,
                                        static_cast<size_t>(count_ints) * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream));
    prefill_recorded_batches.emplace_back(pool_layer, count_ints);
    prefill_warmed = true;
}

void CudaMoePool::end_prefill(CudaContext& ctx, bool shared_phase_finish) {
    if (!prefill_active) return;
    auto* shared = std::exchange(shared_prefill, nullptr);
    if (shared) prefill_restore_failed = true;
    {
        std::unique_lock<std::mutex> lk(prefill_mu_);
        prefill_cv_.wait(lk, [&]() {
            return prefill_job_head_ >= prefill_jobs_.size() && !prefill_issuer_busy_;
        });
    }
    const auto stream = ctx.stream();
    const size_t layer_count = layers.size();
    if (prefill_route_counts_device) {
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(prefill_route_counts_host.get(), prefill_route_counts_device,
            layer_count * E * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    }
    FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (swap_stream) FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(swap_stream));

    if (prefill_warmed && !has_decoded_ && !fprof_seeded) {
        if (prefill_route_counts_device) {
            for (size_t layer = 0; layer < layer_count; ++layer) {
                arena.warm_prefill_counts(static_cast<int>(layer),
                    {prefill_route_counts_host.get() + layer * E, static_cast<size_t>(E)});
            }
        } else if (prefill_pinned_idx) {
            size_t offset = 0;
            for (const auto& [pl, cnt] : prefill_recorded_batches) {
                arena.warm_prefill_layer(pl, std::span<const int32_t>(prefill_pinned_idx.get() + offset,
                                                                      static_cast<size_t>(cnt)));
                offset += static_cast<size_t>(cnt);
            }
        }
        arena.normalize_prefill_heat(1.0);
    }
    if (!has_decoded_) {
        decode_ticks = 0;
        window_routes = 0;
        window_misses = 0;
        if (prefill_warmed && prefill_route_counts_device) {
            if (lifetime_counts.size() != layer_count * E) lifetime_counts.assign(layer_count * E, 0.0);
            for (size_t i = 0; i < layer_count * E; ++i) {
                lifetime_counts[i] += static_cast<double>(prefill_route_counts_host.get()[i]);
            }
            ++lifetime_observations;
        }
    }
    prefill_recorded_batches.clear();

    const bool had_route_counts = prefill_route_counts_device != nullptr && prefill_route_counts_host != nullptr;
    prefill_route_counts_device = nullptr;
    const auto leave = borrower.leave_prefill();
    const int borrow_begin = shared
        ? std::min(l1_slots, shared->retained_slots(*this))
        : leave.restored.begin;
    const size_t n = layers.size();

    const bool prompt_tail_refill = prefill_warmed && readonly_cache && had_route_counts &&
                                    borrow_begin < l1_slots && !fprof_seeded && has_decoded_;
    if (prompt_tail_refill) {
        int32_t peak_count = 0;
        const size_t total_gids = layer_count * static_cast<size_t>(E);
        for (size_t gid = 0; gid < total_gids; ++gid) {
            peak_count = std::max(peak_count, prefill_route_counts_host.get()[gid]);
        }
        if (peak_count > 0) {
            // Gently fold this prompt's routing histogram into arena heat (capped at 24 per expert)
            // so prompt-hot experts promoted into the already-dirty borrowed tail survive early decode
            // without overwhelming calibrated .fprof core residents.
            std::vector<int32_t> scaled(static_cast<size_t>(E), 0);
            for (size_t layer = 0; layer < layer_count; ++layer) {
                const int32_t* row = prefill_route_counts_host.get() + layer * static_cast<size_t>(E);
                for (int e = 0; e < E; ++e) {
                    if (row[e] > 0) {
                        scaled[static_cast<size_t>(e)] = std::max<int32_t>(
                            1, static_cast<int32_t>((int64_t{row[e]} * 24 + peak_count - 1) / peak_count));
                    } else {
                        scaled[static_cast<size_t>(e)] = 0;
                    }
                }
                arena.warm_prefill_counts(static_cast<int>(layer), scaled);
            }
        }
    }

    // Seed L1 with prompt top-K on cold starts; when .fprof or prior decode owns the hot core,
    // keep [0..borrow_begin) untouched and refill the already-dirty borrowed tail with this prompt's
    // hottest non-core experts at zero extra PCIe cost.
    std::vector<int32_t> target_resident(static_cast<size_t>(l1_slots), -1);
    std::vector<uint8_t> keep_slot(static_cast<size_t>(l1_slots), 0);
    if (prefill_warmed && !has_decoded_ && !fprof_seeded) {
        for (int s = 0; s < borrow_begin; ++s) {
            target_resident[static_cast<size_t>(s)] = arena.slot_expert(s);
            keep_slot[static_cast<size_t>(s)] = 1;
        }
        const auto ranked = arena.ranked_heat();
        int dst_s = borrow_begin;
        for (size_t i = 0; i < ranked.size() && dst_s < l1_slots; ++i) {
            const int32_t gid = ranked[i];
            const int32_t cur_slot = arena.l1_slot(gid);
            if (cur_slot >= 0 && cur_slot < borrow_begin) continue;
            target_resident[static_cast<size_t>(dst_s++)] = gid;
        }
    } else if (prompt_tail_refill) {
        const size_t total_gids = layer_count * static_cast<size_t>(E);
        std::vector<uint8_t> chosen(total_gids, 0);
        for (int s = 0; s < borrow_begin; ++s) {
            const int32_t gid = arena.slot_expert(s);
            target_resident[static_cast<size_t>(s)] = gid;
            keep_slot[static_cast<size_t>(s)] = 1;
            if (gid >= 0 && static_cast<size_t>(gid) < total_gids) chosen[static_cast<size_t>(gid)] = 1;
        }
        std::vector<int32_t> prompt_cands;
        prompt_cands.reserve(static_cast<size_t>(l1_slots - borrow_begin) * 2);
        const int32_t* counts = prefill_route_counts_host.get();
        for (size_t gid = 0; gid < total_gids; ++gid) {
            if (chosen[gid] || counts[gid] <= 0) continue;
            prompt_cands.push_back(static_cast<int32_t>(gid));
        }
        const size_t tail_need = static_cast<size_t>(l1_slots - borrow_begin);
        const size_t take = std::min(prompt_cands.size(), tail_need);
        if (take > 0) {
            std::partial_sort(prompt_cands.begin(), prompt_cands.begin() + static_cast<std::ptrdiff_t>(take),
                              prompt_cands.end(), [&](int32_t lhs, int32_t rhs) {
                                  if (counts[lhs] != counts[rhs]) return counts[lhs] > counts[rhs];
                                  const double hl = arena.placement_heat(lhs);
                                  const double hr = arena.placement_heat(rhs);
                                  if (hl != hr) return hl > hr;
                                  return lhs < rhs;
                              });
        }
        int dst_s = borrow_begin;
        for (size_t i = 0; i < take; ++i) {
            const int32_t gid = prompt_cands[i];
            target_resident[static_cast<size_t>(dst_s++)] = gid;
            chosen[static_cast<size_t>(gid)] = 1;
        }
        for (int s = borrow_begin; s < l1_slots && dst_s < l1_slots; ++s) {
            const int32_t gid = arena.slot_expert(s);
            if (gid >= 0 && static_cast<size_t>(gid) < total_gids && !chosen[static_cast<size_t>(gid)]) {
                target_resident[static_cast<size_t>(dst_s++)] = gid;
                chosen[static_cast<size_t>(gid)] = 1;
            }
        }
    } else {
        for (int s = 0; s < l1_slots; ++s) {
            target_resident[static_cast<size_t>(s)] = arena.slot_expert(s);
            if (s < borrow_begin) keep_slot[static_cast<size_t>(s)] = 1;
        }
    }

    if (shared) shared->reuse_resident(*this, target_resident, keep_slot, swap_stream);
    // Upload only slots that changed or were overwritten by the prefill rings, batched over swap_stream.
    if (disjoint_l2) {
        const size_t total_gids = n * static_cast<size_t>(E);
        const int borrow_count = static_cast<int>(borrow_saved_gids.size());
        std::vector<int32_t> gid_backup_idx(total_gids, -1);
        for (int b = 0; b < borrow_count; ++b) {
            const int32_t bg = borrow_saved_gids[static_cast<size_t>(b)];
            if (bg >= 0 && static_cast<size_t>(bg) < total_gids) gid_backup_idx[static_cast<size_t>(bg)] = b;
        }
        std::vector<uint8_t> in_target(total_gids, 0);
        for (int s = 0; s < l1_slots; ++s) {
            const int32_t tg = target_resident[static_cast<size_t>(s)];
            if (tg >= 0 && static_cast<size_t>(tg) < total_gids) in_target[static_cast<size_t>(tg)] = 1;
        }
        auto h2d_to_l1 = [&](const void* g_src, const void* u_src, const void* d_src, int dst_slot) {
            if (unit_gate > 0 && g_src) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                    gpu_gate_up_w.ptr<uint8_t>() + static_cast<size_t>(dst_slot) * unit_gate,
                    g_src, unit_gate, cudaMemcpyHostToDevice, swap_stream));
            }
            if (unit_up > 0 && u_src) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                    gpu_up_w.ptr<uint8_t>() + static_cast<size_t>(dst_slot) * unit_up,
                    u_src, unit_up, cudaMemcpyHostToDevice, swap_stream));
            }
            if (unit_down > 0 && d_src) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                    gpu_down_w.ptr<uint8_t>() + static_cast<size_t>(dst_slot) * unit_down,
                    d_src, unit_down, cudaMemcpyHostToDevice, swap_stream));
            }
        };
        auto d2h_l1_to_l2 = [&](int src_slot, int dst_l2) {
            const auto& sl = l2_slabs[static_cast<size_t>(dst_l2 / l2_slab_slots)];
            const size_t loff = static_cast<size_t>(dst_l2 % l2_slab_slots);
            if (unit_gate > 0) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                    sl.gate_host.get() + loff * unit_gate,
                    gpu_gate_up_w.ptr<uint8_t>() + static_cast<size_t>(src_slot) * unit_gate,
                    unit_gate, cudaMemcpyDeviceToHost, swap_stream));
            }
            if (unit_up > 0) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                    sl.up_host.get() + loff * unit_up,
                    gpu_up_w.ptr<uint8_t>() + static_cast<size_t>(src_slot) * unit_up,
                    unit_up, cudaMemcpyDeviceToHost, swap_stream));
            }
            if (unit_down > 0) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                    sl.down_host.get() + loff * unit_down,
                    gpu_down_w.ptr<uint8_t>() + static_cast<size_t>(src_slot) * unit_down,
                    unit_down, cudaMemcpyDeviceToHost, swap_stream));
            }
        };
        // Phase 1: Fill [borrow_begin .. l1_slots) first so promoted L2 slots become free.
        std::vector<int32_t> freed_l2;
        for (int s = borrow_begin; s < l1_slots; ++s) {
            const int32_t gid = target_resident[static_cast<size_t>(s)];
            if (gid < 0) continue;
            const int32_t b_idx = gid_backup_idx[static_cast<size_t>(gid)];
            if (b_idx >= 0) {
                const size_t bo = static_cast<size_t>(b_idx);
                h2d_to_l1(borrow_backup_gate.get() + bo * unit_gate,
                          unit_up > 0 ? borrow_backup_up.get() + bo * unit_up : nullptr,
                          borrow_backup_down.get() + bo * unit_down, s);
            } else {
                int nl = -1, ne = -1;
                GlobalExpertArena::split_id(gid, E, &nl, &ne);
                const int32_t l2s = layers[static_cast<size_t>(nl)].expert_to_l2_slot[static_cast<size_t>(ne)];
                if (l2s >= 0) {
                    const auto& sl = l2_slabs[static_cast<size_t>(l2s / l2_slab_slots)];
                    const size_t lo = static_cast<size_t>(l2s % l2_slab_slots);
                    h2d_to_l1(sl.gate_host.get() + lo * unit_gate,
                              unit_up > 0 ? sl.up_host.get() + lo * unit_up : nullptr,
                              sl.down_host.get() + lo * unit_down, s);
                    freed_l2.push_back(l2s);
                    layers[static_cast<size_t>(nl)].expert_to_l2_slot[static_cast<size_t>(ne)] = -1;
                    l2_to_expert[static_cast<size_t>(l2s)] = -1;
                }
            }
        }
        FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(swap_stream));
        // Evicted backup entries memcpy directly into freed_l2 slots (host->host, 0 GPU traffic).
        for (int b = 0; b < borrow_count; ++b) {
            const int32_t bg = borrow_saved_gids[static_cast<size_t>(b)];
            if (bg < 0 || in_target[static_cast<size_t>(bg)]) continue;
            int32_t dst_k = -1;
            bool from_pool_free = false;
            if (!freed_l2.empty()) {
                dst_k = freed_l2.back();
                freed_l2.pop_back();
            } else if (!l2_free_slots.empty()) {
                dst_k = l2_free_slots.back();
                l2_free_slots.pop_back();
                from_pool_free = true;
            }
            if (dst_k >= 0) {
                const auto& sl = l2_slabs[static_cast<size_t>(dst_k / l2_slab_slots)];
                const size_t lo = static_cast<size_t>(dst_k % l2_slab_slots);
                const size_t bo = static_cast<size_t>(b);
                if (unit_gate > 0) std::memcpy(sl.gate_host.get() + lo * unit_gate, borrow_backup_gate.get() + bo * unit_gate, unit_gate);
                if (unit_up > 0) std::memcpy(sl.up_host.get() + lo * unit_up, borrow_backup_up.get() + bo * unit_up, unit_up);
                if (unit_down > 0) std::memcpy(sl.down_host.get() + lo * unit_down, borrow_backup_down.get() + bo * unit_down, unit_down);
                int bl = -1, be = -1;
                GlobalExpertArena::split_id(bg, E, &bl, &be);
                layers[static_cast<size_t>(bl)].expert_to_l2_slot[static_cast<size_t>(be)] = dst_k;
                l2_to_expert[static_cast<size_t>(dst_k)] = bg;
                (void)from_pool_free;
            }
        }
        // Phase 2: Update any modified slots inside [0 .. borrow_begin).
        auto scratch_mark = ctx.scratch_arena().scoped_rewind();
        uint8_t* bounce_g = unit_gate > 0 ? static_cast<uint8_t*>(ctx.scratch_arena().alloc(unit_gate, 256)) : nullptr;
        uint8_t* bounce_u = unit_up > 0 ? static_cast<uint8_t*>(ctx.scratch_arena().alloc(unit_up, 256)) : nullptr;
        uint8_t* bounce_d = unit_down > 0 ? static_cast<uint8_t*>(ctx.scratch_arena().alloc(unit_down, 256)) : nullptr;
        for (int s = 0; s < borrow_begin; ++s) {
            if (keep_slot[static_cast<size_t>(s)]) continue;
            const int32_t old_gid = arena.slot_expert(s);
            const int32_t new_gid = target_resident[static_cast<size_t>(s)];
            if (new_gid < 0) continue;
            const int32_t b_idx = gid_backup_idx[static_cast<size_t>(new_gid)];
            int ol = -1, oe = -1;
            if (old_gid >= 0) GlobalExpertArena::split_id(old_gid, E, &ol, &oe);
            if (b_idx >= 0) {
                if (ol >= 0) {
                    int32_t dst_k = -1;
                    if (!freed_l2.empty()) {
                        dst_k = freed_l2.back();
                        freed_l2.pop_back();
                    } else if (!l2_free_slots.empty()) {
                        dst_k = l2_free_slots.back();
                        l2_free_slots.pop_back();
                    }
                    if (dst_k >= 0) {
                        d2h_l1_to_l2(s, dst_k);
                        layers[static_cast<size_t>(ol)].expert_to_l2_slot[static_cast<size_t>(oe)] = dst_k;
                        l2_to_expert[static_cast<size_t>(dst_k)] = old_gid;
                    }
                }
                const size_t bo = static_cast<size_t>(b_idx);
                h2d_to_l1(borrow_backup_gate.get() + bo * unit_gate,
                          unit_up > 0 ? borrow_backup_up.get() + bo * unit_up : nullptr,
                          borrow_backup_down.get() + bo * unit_down, s);
            } else {
                int nl = -1, ne = -1;
                GlobalExpertArena::split_id(new_gid, E, &nl, &ne);
                const int32_t l2s = layers[static_cast<size_t>(nl)].expert_to_l2_slot[static_cast<size_t>(ne)];
                if (l2s >= 0) {
                    const auto& sl = l2_slabs[static_cast<size_t>(l2s / l2_slab_slots)];
                    const size_t lo = static_cast<size_t>(l2s % l2_slab_slots);
                    if (ol >= 0 && bounce_g && bounce_d) {
                        if (unit_gate > 0) {
                            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                                bounce_g, gpu_gate_up_w.ptr<uint8_t>() + static_cast<size_t>(s) * unit_gate,
                                unit_gate, cudaMemcpyDeviceToDevice, swap_stream));
                        }
                        if (unit_up > 0 && bounce_u) {
                            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                                bounce_u, gpu_up_w.ptr<uint8_t>() + static_cast<size_t>(s) * unit_up,
                                unit_up, cudaMemcpyDeviceToDevice, swap_stream));
                        }
                        if (unit_down > 0) {
                            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                                bounce_d, gpu_down_w.ptr<uint8_t>() + static_cast<size_t>(s) * unit_down,
                                unit_down, cudaMemcpyDeviceToDevice, swap_stream));
                        }
                    }
                    h2d_to_l1(sl.gate_host.get() + lo * unit_gate,
                              unit_up > 0 ? sl.up_host.get() + lo * unit_up : nullptr,
                              sl.down_host.get() + lo * unit_down, s);
                    layers[static_cast<size_t>(nl)].expert_to_l2_slot[static_cast<size_t>(ne)] = -1;
                    if (ol >= 0 && bounce_g && bounce_d) {
                        if (unit_gate > 0) {
                            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                                sl.gate_host.get() + lo * unit_gate, bounce_g,
                                unit_gate, cudaMemcpyDeviceToHost, swap_stream));
                        }
                        if (unit_up > 0 && bounce_u) {
                            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                                sl.up_host.get() + lo * unit_up, bounce_u,
                                unit_up, cudaMemcpyDeviceToHost, swap_stream));
                        }
                        if (unit_down > 0) {
                            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(
                                sl.down_host.get() + lo * unit_down, bounce_d,
                                unit_down, cudaMemcpyDeviceToHost, swap_stream));
                        }
                        layers[static_cast<size_t>(ol)].expert_to_l2_slot[static_cast<size_t>(oe)] = l2s;
                        l2_to_expert[static_cast<size_t>(l2s)] = old_gid;
                    } else {
                        l2_to_expert[static_cast<size_t>(l2s)] = -1;
                        l2_free_slots.push_back(l2s);
                    }
                }
            }
        }
        borrow_backup_begin = l1_slots;
    } else if (readonly_cache) {
        std::vector<std::pair<int32_t, int32_t>> restore_pairs;
        restore_pairs.reserve(static_cast<size_t>(l1_slots));
        for (int s = 0; s < l1_slots; ++s) {
            if (keep_slot[static_cast<size_t>(s)]) continue;
            const int32_t gid = target_resident[static_cast<size_t>(s)];
            if (gid < 0) continue;
            restore_pairs.emplace_back(s, gid);
        }
        upload_experts_tiered(restore_pairs, l1_slots, swap_stream, ExpertUploadPhase::Restore, shared);
    } else {
        uint8_t* staging_cursor = nullptr;
        for (int s = 0; s < l1_slots; ++s) {
            if (keep_slot[static_cast<size_t>(s)]) continue;
            const int32_t gid = target_resident[static_cast<size_t>(s)];
            if (gid < 0) continue;
            int l = -1, e = -1;
            GlobalExpertArena::split_id(gid, E, &l, &e);
            if (l < 0 || e < 0) continue;
            const auto& layer = *layers[static_cast<size_t>(l)].layer;
            copy_single_expert_to_slot(layer, *this, e, s, staging_cursor, swap_stream);
        }
    }
    arena.set_resident(target_resident);
    for (size_t i = 0; i < n; ++i) {
        auto* layer = layers[i].layer;
        for (int e = 0; e < E; ++e) {
            layer->expert_to_slot[static_cast<size_t>(e)] =
                arena.l1_slot(GlobalExpertArena::global_id(static_cast<int>(i), e, E));
        }
        if (pinned_slot_maps) {
            int32_t* dst_h = pinned_slot_maps.get() + i * static_cast<size_t>(E);
            std::memcpy(dst_h, layer->expert_to_slot.data(), static_cast<size_t>(E) * sizeof(int32_t));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(layer->d_expert_to_slot.ptr(), dst_h,
                                                static_cast<size_t>(E) * sizeof(int32_t),
                                                cudaMemcpyHostToDevice, swap_stream));
        } else {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(layer->d_expert_to_slot.ptr(), layer->expert_to_slot.data(),
                                                static_cast<size_t>(E) * sizeof(int32_t),
                                                cudaMemcpyHostToDevice, swap_stream));
        }
    }
    // During a full sweep the borrowed range is rebuilt from host weights.
    // Evicting the untouched head can make a later CPU miss fault on disk
    // unless ElasticPinnedL2 is active to absorb recycled victims.
    restored_tail_begin_ = (readonly_cache && !disjoint_l2 && preserve_ranks && fprof_seeded &&
                            !pinned_l2.active() &&
                            borrow_begin > 0 && borrow_begin < l1_slots) ? borrow_begin : 0;
    // Shared plans expose each donor's true cutoff, including scratch/aux;
    // per-pool windows report the restored interval through the same path.
    pinned_l2.observe_tail(pin_l2_begin(borrow_begin));
    prefill_sync_pending_ = true;
    if (shared_phase_finish) return;
    finish_prefill_sync(ctx);
    elastic_host::reclaim_after_inference_phase();
    reclaim_after_prefill();
}

void CudaMoePool::reclaim_after_prefill() {
    maintain_pinned_l2(nullptr, true);
#ifdef _WIN32
    if (restored_tail_begin_ > 0 && host_copy_begin >= 0 && has_elastic_vmm() &&
        !prefetch && elastic_host::host_memory_healthy()) {
        restored_tail_begin_ = std::min(restored_tail_begin_, std::max(1, host_copy_begin));
    }
#endif
}

void CudaMoePool::finish_prefill_sync(CudaContext& ctx) {
    if (!prefill_sync_pending_) return;
    FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(swap_stream));
    prefill_sync_pending_ = false;
    prefill_restore_failed = false;
    prefill_active = false;
    prefill_warmed = false;
    if (pinned_l2_prefill_held_) {
        pinned_l2.end_foreground_prefill();
        pinned_l2_prefill_held_ = false;
    }
    if (!has_decoded_ && !fprof_seeded) decode_ticks = 0;
    ring_queued_layer = -1;
    ring_queued_parity = -1;
    if (!fprof_seeded && !has_decoded_) {
        promote_cold_start_from_prefill(ctx);
    }
}

void CudaMoePool::promote_cold_start_from_prefill(CudaContext& ctx) {
    (void)ctx;
    if (fprof_seeded || has_decoded_ || cold_start_promoted_ || lifetime_counts.empty()) return;
    cold_start_promoted_ = true;

    // Re-rank any remaining unpacked L2 candidates using first-prefill route heat
    // with zero TTFT stall or swap_in_flight contention; L1 promotion is already
    // handled smoothly by early_fast_tick during the opening decode steps.
    pinned_l2.reprioritize_unpacked(lifetime_counts);
}

bool CudaMoePool::ensure_async_ring(CudaContext& ctx) {
    if (async_ring && async_ring->ready()) return true;
    if (layers.empty() || !layers[0].layer || l1_slots <= 0 || !d_slot_map.data) return false;
    const int H = layers[0].layer->cfg.hidden_size;
    int max_k = layers[0].layer->cfg.top_k;
    for (const auto& lr : layers) {
        if (!lr.layer || lr.layer->cfg.hidden_size != H || lr.layer->cfg.top_k > cuda_ops::kMoeAsyncMaxK)
            return false;
        max_k = std::max(max_k, lr.layer->cfg.top_k);
    }
    return prepare_async_ring(ctx, static_cast<int>(layers.size()), H, max_k);
}

bool CudaMoePool::prepare_async_ring(CudaContext& ctx, int num_layers, int hidden, int top_k) {
    auto ring = std::make_unique<cuda_ops::MoeAsyncRingState>();
    const bool ranked = ranked_moe::can_allocate(*this, ctx);
    if (!ring->init(num_layers, hidden, top_k, ctx.stream(), ranked)) return false;
    async_worker_seq.assign(static_cast<size_t>(num_layers), 0u);
    async_consumed_seq.assign(static_cast<size_t>(num_layers), 0u);
    const auto* wait_profile = std::getenv("FUSIONRT_MOE_WAIT_PROFILE");
    profile_async_wait = wait_profile && std::string_view(wait_profile) == "1";
    async_ring = std::move(ring);
    async_cpu_workers_ = &ctx.cpu_workers();
    async_cpu_ws_ = &ctx.cpu_moe_workspace();
    async_cpu_q8_.store(ctx.cpu_moe_q8(), std::memory_order_release);
    async_active_ = false;
    device_id = ctx.info().device_id;
    if (!async_dispatcher) async_dispatcher = std::make_shared<CudaMoeAsyncDispatcher>();
    if (!async_dispatcher->attach(this, device_id)) {
        async_ring.reset();
        return false;
    }
    return true;
}

void CudaMoeAsyncStepScope::finish(bool sync_stream) const {
    std::exception_ptr failure;
    bool synced = false;
    for (const auto& pool : weights_.moe_pools()) {
        if (!pool || !pool->async_step_in_flight) continue;
        try {
            const bool need_sync = sync_stream && !synced;
            pool->finish_async_step(ctx_, ctx_.stream(), need_sync);
            if (need_sync) synced = true;
        } catch (...) {
            if (!failure) failure = std::current_exception();
        }
    }
    if (failure) std::rethrow_exception(failure);
}

CudaMoeAsyncStepScope::~CudaMoeAsyncStepScope() {
    try {
        finish(true);
    } catch (const std::exception& error) {
        std::clog << "MoE async step cleanup failed: " << error.what() << '\n';
    }
}

void CudaMoePool::stop_async_worker() {
    if (async_ring) async_ring->set_abort();
    async_active_ = false;
    if (async_dispatcher) async_dispatcher->detach(this);
}

void CudaMoePool::begin_async_step(CudaContext& ctx, cudaStream_t stream) {
    if (prefill_active || !async_ring || !async_ring->ready()) return;
    async_ring->check_worker();
    if (async_step_in_flight) finish_async_step(ctx, stream, true);
    // A transfer can finish while proposing a draft. Publish it before graph
    // replay only if both the issuer and the copy event have already completed.
    if (swap_in_flight && mapped_rotations() && pinned_slot_maps) on_layer_step_begin(-1, stream);
    async_cpu_workers_ = &ctx.cpu_workers();
    async_cpu_ws_ = &ctx.cpu_moe_workspace();
    async_cpu_q8_.store(ctx.cpu_moe_q8(), std::memory_order_release);
    if (!async_active_) {
        async_active_ = true;
        if (async_dispatcher) async_dispatcher->set_pool_active(this, true);
    }
    async_step_in_flight = true;
    // The final prefill tile can be consumed by the first decode step.
    // Attribute work at launch, without draining the ring at the phase boundary.
    async_step_spec_profile = ctx.spec_profile.enabled;
    if (prefetch) prefetch->begin(*this);
}

void CudaMoePool::maintain_pinned_l2(cudaStream_t stream, bool after_prefill) {
    if (!pinned_l2.enabled() || prefill_active || async_step_in_flight || async_active_) return;
    if (!after_prefill && !pin_l2_check_due(l2_last_check_, decode_ticks, arena.config().adapt_every)) return;
    l2_last_check_ = decode_ticks;
    if (!pinned_l2.maintenance_due(/*during_decode=*/!after_prefill)) {
        if (!swap_in_flight) pinned_l2.try_repin();
        return;
    }
    // finish_async_step(false) is also used by secondary pools and by
    // already-synchronized callers. Only fence when mutation is needed.
    if (!after_prefill) {
        FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(stream));
        drain_swaps(stream);
        if (swap_stream) FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(swap_stream));
    }
    if (swap_in_flight) return;
    if (prefetch) prefetch->drain_l2_source(*this);
    pinned_l2.reclaim_quarantined_spares();
    ElasticPinnedL2::TrimOutcome trim_outcome = ElasticPinnedL2::TrimOutcome::none;
    const size_t freed = pinned_l2.trim_if_pressured(0, false, &trim_outcome);
    if (!freed && trim_outcome == ElasticPinnedL2::TrimOutcome::none && !pinned_l2.packing()) {
        auto cands = pin_l2_candidates();
        if (!pinned_l2.refill(cands)) {
            (void)pinned_l2.replace_cold_with_hot(std::move(cands));
        }
    }
}

void CudaMoePool::finish_async_step(CudaContext& ctx, cudaStream_t stream, bool sync_stream) {
    if (!async_ring || !async_ring->ready()) {
        pinned_l2.reclaim_quarantined_spares(prefetch_l2_lease.load(std::memory_order_acquire));
        on_layer_step_begin(-1, stream);
        maintain_pinned_l2(stream, false);
        return;
    }
    if (!async_step_in_flight) {
        pinned_l2.reclaim_quarantined_spares(prefetch_l2_lease.load(std::memory_order_acquire));
        on_layer_step_begin(-1, stream);
        maintain_pinned_l2(stream, false);
        return;
    }
    const auto status = sync_stream ? cudaStreamSynchronize(stream) : cudaSuccess;
    if (prefetch) prefetch->finish(*this);
    async_step_in_flight = false;
    if (async_active_) {
        async_active_ = false;
        if (async_dispatcher) async_dispatcher->set_pool_active(this, false);
    }
    FUSIONRT_CUDA_CHECK(status);
    async_ring->check_worker();

    bool any_fired = false;
    int max_step_m = 1;
    const size_t L = layers.size();
    for (size_t l = 0; l < L; ++l) {
        const auto* m = async_ring->host_meta(static_cast<int>(l));
        if (m && m->seq > async_consumed_seq[l]) {
            any_fired = true;
            if (m->M > max_step_m) max_step_m = m->M;
        }
    }
    if (!any_fired) {
        pinned_l2.reclaim_quarantined_spares(prefetch_l2_lease.load(std::memory_order_acquire));
        on_layer_step_begin(-1, stream);
        maintain_pinned_l2(stream, false);
        return;
    }

    arena.observe_step_decay();
    const int64_t prev_ticks = decode_ticks;
    decode_ticks += max_step_m;
    has_decoded_ = true;

    // Record per-pool and per-width speculative profiling BEFORE on_layer_step_begin
    // publishes any completed swaps, so expert_to_slot matches the finished dispatch.
    CudaSpecPoolProfile* spec_pp = nullptr;
    if (async_step_spec_profile && ctx.spec_profile.enabled) {
        spec_pp = ctx.spec_profile.find_or_add_pool(
            this, dtype_gate, static_cast<int>(L), l1_slots, pinned_l2.ready_slots(), slot_weight_bytes());
        if (spec_pp) {
            const uint64_t unit = static_cast<uint64_t>(slot_weight_bytes());
            for (size_t l = 0; l < L; ++l) {
                const auto* m = async_ring->host_meta(static_cast<int>(l));
                if (!m || m->seq <= async_consumed_seq[l]) continue;
                const int M = m->M, K = m->K;
                const int routes = M * K;
                if (routes <= 0 || routes > cuda_ops::kMoeAsyncMaxM * cuda_ops::kMoeAsyncMaxK) continue;
                const int M_step = std::clamp<int>(M, 1, 9);
                const int cpu = m->miss_count;
                const int pcie = m->zc_count;
                const int vram = std::max(0, routes - cpu - pcie);
                const bool all_hot = (cpu + pcie == 0);
                const bool mask_valid = (prefetch != nullptr || m->keep_ranks != 0);
                const auto* slot_map = (layers[l].layer && !layers[l].layer->expert_to_slot.empty())
                    ? layers[l].layer->expert_to_slot.data() : nullptr;
                const size_t slot_map_size = layers[l].layer ? layers[l].layer->expert_to_slot.size() : 0;

                std::array<uint64_t, 16> seen_hot_stack{};
                std::array<uint64_t, 16> seen_cold_stack{};
                std::vector<uint64_t> seen_hot_heap;
                std::vector<uint64_t> seen_cold_heap;
                uint64_t* seen_hot = seen_hot_stack.data();
                uint64_t* seen_cold = seen_cold_stack.data();
                if (E > 1024) {
                    const size_t words = (static_cast<size_t>(E) + 63u) / 64u;
                    seen_hot_heap.assign(words, 0);
                    seen_cold_heap.assign(words, 0);
                    seen_hot = seen_hot_heap.data();
                    seen_cold = seen_cold_heap.data();
                }

                int64_t u_hot = 0, u_cold = 0, u_cold_l2 = 0, u_cold_mmap = 0;
                for (int r = 0; r < routes; ++r) {
                    const int32_t eid = m->routed_ids[r];
                    if (eid < 0 || eid >= E) continue;
                    const size_t word = static_cast<size_t>(eid) >> 6;
                    const uint64_t bit = uint64_t{1} << (static_cast<unsigned>(eid) & 63u);
                    if (!all_hot && m->zc_mask[r] != 0) continue;
                    bool is_cold = false;
                    if (!all_hot) {
                        if (mask_valid) {
                            is_cold = (m->miss_mask[r] != 0);
                        } else if (slot_map && static_cast<size_t>(eid) < slot_map_size) {
                            is_cold = (slot_map[static_cast<size_t>(eid)] < 0);
                        }
                    }
                    if (is_cold) {
                        if ((seen_cold[word] & bit) == 0) {
                            seen_cold[word] |= bit;
                            ++u_cold;
                            if (pin_l2_has(static_cast<int>(l), eid)) ++u_cold_l2;
                            else ++u_cold_mmap;
                        }
                    } else {
                        if ((seen_hot[word] & bit) == 0) {
                            seen_hot[word] |= bit;
                            ++u_hot;
                        }
                    }
                }

                const uint64_t c_uniq_bytes = static_cast<uint64_t>(u_cold) * unit;
                const uint64_t c_route_bytes = static_cast<uint64_t>(cpu) * unit;
                spec_pp->step_layers += 1;
                spec_pp->total_routes += routes;
                spec_pp->vram_routes += vram;
                spec_pp->pcie_routes += pcie;
                spec_pp->cpu_routes += cpu;
                spec_pp->unique_hot += u_hot;
                spec_pp->unique_cold += u_cold;
                spec_pp->unique_cold_l2 += u_cold_l2;
                spec_pp->unique_cold_mmap += u_cold_mmap;
                spec_pp->wait_ns += m->wait_ns;
                spec_pp->cpu_unique_bytes += c_uniq_bytes;
                spec_pp->cpu_route_bytes += c_route_bytes;

                auto& wp = ctx.spec_profile.widths[static_cast<size_t>(M_step)];
                wp.wait_ns += m->wait_ns;
                wp.total_routes += routes;
                wp.vram_routes += vram;
                wp.cpu_routes += cpu;
                wp.unique_hot += u_hot;
                wp.unique_cold += u_cold;
                wp.unique_cold_l2 += u_cold_l2;
                wp.unique_cold_mmap += u_cold_mmap;
                wp.cpu_unique_bytes += c_uniq_bytes;
            }
        }
    }

    pinned_l2.reclaim_quarantined_spares(prefetch_l2_lease.load(std::memory_order_acquire));
    on_layer_step_begin(-1, stream);
    maintain_pinned_l2(stream, false);

    auto& dp = decode_step_prof();
    auto* counters = ctx.moe_route_counters;
    std::vector<std::pair<int, std::span<const int32_t>>> missed_layers;

    for (size_t l = 0; l < L; ++l) {
        const auto* m = async_ring->host_meta(static_cast<int>(l));
        if (!m || m->seq <= async_consumed_seq[l]) continue;
        async_consumed_seq[l] = m->seq;
        const int M = m->M, K = m->K;
        const int routes = M * K;
        if (routes <= 0 || routes > cuda_ops::kMoeAsyncMaxM * cuda_ops::kMoeAsyncMaxK) continue;

        // The finished dispatch used the map before on_layer_step_begin
        // published any completed swaps. Count the misses it actually recorded.
        const int cpu = m->miss_count;
        const int pcie = m->zc_count;
        if (profile_async_wait) {
            const int mode = M > 1;
            profiled_wait_ns[mode] += m->wait_ns;
            profiled_cpu_misses[mode] += cpu;
            profiled_pcie_hits[mode] += pcie;
        }
        const int vram = std::max(0, routes - cpu - pcie);
        if (counters) {
            counters->total += routes;
            counters->vram += vram;
            counters->pcie += pcie;
            counters->cpu += cpu;
            if (M == 1 && (cpu + pcie) > 0) ++counters->decode_windows;
        }
        if (dp.active && M == 1) {
            dp.moe_vram_hits += vram;
            dp.moe_pcie_hits += pcie;
            dp.moe_cpu_misses += cpu;
        }
        const std::span<const int32_t> ids(m->routed_ids, static_cast<size_t>(routes));
        arena.observe_layer_routes(static_cast<int>(l), ids);
        if (lifetime_counts.size() != L * static_cast<size_t>(E)) {
            lifetime_counts.assign(L * static_cast<size_t>(E), 0.0);
        }
        const size_t base = l * static_cast<size_t>(E);
        for (const int32_t eid : ids) {
            if (eid >= 0 && eid < E) lifetime_counts[base + static_cast<size_t>(eid)] += 1.0;
        }
        if (cpu + pcie > 0) missed_layers.emplace_back(static_cast<int>(l), ids);
        window_routes += routes;
        window_misses += cpu + pcie;
    }
    ++lifetime_observations;

    const int adapt_every = std::max(1, arena.config().adapt_every);
    // When .fprof already seeded the hot expert core, avoid early-decode swap
    // storms (which previously fired every M=8 verify round, uploading >1 GB
    // through single-threaded pack_decode and evicting .fprof core residents).
    const int effective_adapt = fprof_seeded ? std::max(adapt_every * 4, 64) : adapt_every;
    const int fast_cadence = std::max(std::min(adapt_every, 4), max_step_m * 2);
    const bool early_fast_tick = !fprof_seeded && decode_ticks <= 32 &&
        (prev_ticks / fast_cadence != decode_ticks / fast_cadence);
    const bool can_rotate = mapped_rotations() &&
        (restored_tail_begin_ > 0 || pinned_l2.active() || elastic_host::host_memory_healthy());
    const int first_slot = rotation_first_slot();
    const int rotations = can_rotate ? rotation_budget(ctx.cost_hardware(), l1_slots - first_slot) : 0;
    // Staged multi-row windows pay for the copy in the heat comparison.
    // Reconsider them each window without queuing behind a busy issuer.
    const bool grouped = max_step_m > 1 && can_rotate;
    const bool regular_tick = rotations > 0
        ? grouped || lifetime_observations % std::max(1, arena.config().recent_min) == 0
        : prev_ticks / effective_adapt != decode_ticks / effective_adapt;
    if (swap_in_flight && !missed_layers.empty()) {
        static const bool pprof = []() {
            const char* e = std::getenv("FUSIONRT_PREFILL_PROFILE");
            return e && e[0] == '1';
        }();
        if (pprof && decode_ticks <= 8) {
            std::fprintf(stderr, "[SWAP_SKIP tick=%lld] swap_in_flight still busy!\n", static_cast<long long>(decode_ticks));
        }
    }
    if (!swap_in_flight && (regular_tick || early_fast_tick)) {
        const double miss_rate = window_routes > 0
            ? static_cast<double>(window_misses) / static_cast<double>(window_routes)
            : 0.0;
        const bool should_adapt = regular_tick || miss_rate > 0.20;
        if (should_adapt) {
            window_routes = 0;
            window_misses = 0;
        }
        if (should_adapt && !missed_layers.empty()) {
            const int total_budget = rotations > 0 ? rotations : fprof_seeded
                ? (miss_rate > 0.25 ? 12 : (miss_rate > 0.16 ? 8 : 4))
                : (!regular_tick ? 48
                   : (miss_rate > 0.20 ? kMaxStaticSwapMoves : (miss_rate > 0.12 ? 32 : (miss_rate > 0.07 ? 12 : 4))));
            const int per_layer = rotations > 0 ? std::max(1, layers.front().layer->cfg.top_k / 2) : fprof_seeded
                ? (miss_rate > 0.25 ? 2 : 1)
                : (!regular_tick ? 4
                   : (miss_rate > 0.20 ? kMaxStaticSwapMovesPerLayer : (miss_rate > 0.12 ? 4 : (miss_rate > 0.07 ? 2 : 1))));
            int dbg_moves = 0;
            size_t spec_swap_bytes = 0;
            const bool want_swap_bytes = dp.active || spec_pp != nullptr;
            launch_swaps_batch(missed_layers, stream, false, total_budget, per_layer,
                               dp.active ? &dp.moe_admit_host_ms : nullptr,
                               want_swap_bytes ? &spec_swap_bytes : nullptr,
                               &dbg_moves, /*cadence_checked=*/true);
            if (dp.active) {
                dp.moe_admit_bytes += spec_swap_bytes;
                dp.moe_admit_moves += dbg_moves;
            }
            if (spec_pp) spec_pp->swap_h2d_bytes += spec_swap_bytes;
            static const bool pprof = []() {
                const char* e = std::getenv("FUSIONRT_PREFILL_PROFILE");
                return e && e[0] == '1';
            }();
            if (pprof && (decode_ticks == 16 || decode_ticks == 32 || decode_ticks == 64 || decode_ticks == 128)) {
                std::fprintf(stderr, "[SWAP_STAT tick=%lld] miss=%.2f missed_layers=%zu moves=%d hit=%lld/%lld\n",
                             static_cast<long long>(decode_ticks), miss_rate, missed_layers.size(), dbg_moves,
                             counters ? static_cast<long long>(counters->vram) : -1LL,
                             counters ? static_cast<long long>(counters->total) : -1LL);
            }
        }
    }
}

bool CudaMoePool::poll_async_layer(int l) {
    if (l < 0 || static_cast<size_t>(l) >= layers.size() || !async_ring) return false;
    auto* m = async_ring->host_meta(l);
    const uint32_t w = *reinterpret_cast<const volatile uint32_t*>(&m->doorbell);
    const uint32_t next_seq = async_worker_seq[static_cast<size_t>(l)] + 1u;
    if ((w >> 1) < next_seq) return false;
    std::atomic_thread_fence(std::memory_order_acquire);
    const uint32_t seq = (w >> 1);
    const bool has_miss = (w & 1u) != 0u;
    if (has_miss) {
        const auto* layer = layers[static_cast<size_t>(l)].layer;
        const int gpu_E = layer->cfg.gpu_resident_experts;
        const int borrowed = layer->borrowed_gate_up_w.data
            ? static_cast<int>(layer->borrowed_gate_up_w.shape[0]) : 0;
        const int base = gpu_E - borrowed;
        const auto* mapping = layer->expert_to_slot.empty() ? nullptr : layer->expert_to_slot.data();
        std::array<int32_t, cuda_ops::kMoeAsyncMaxM * cuda_ops::kMoeAsyncMaxK> cold_ids;
        std::span<const int32_t> routes(m->routed_ids, static_cast<size_t>(m->M) * m->K);
        if (prefetch_slots) {
            for (size_t r = 0; r < routes.size(); ++r)
                cold_ids[r] = (m->miss_mask[r] && !m->zc_mask[r]) ? routes[r] : -1;
            routes = std::span(cold_ids).first(routes.size());
            mapping = nullptr;
        } else if (m->zc_count > 0) {
            for (size_t r = 0; r < routes.size(); ++r)
                cold_ids[r] = m->zc_mask[r] ? -1 : routes[r];
            routes = std::span(cold_ids).first(routes.size());
        }
        const int first_cold = prefetch_slots ? 0 : gpu_E;
        const auto cpu_mode = async_cpu_q8_.load(std::memory_order_acquire)
            ? CpuMoeMode::ParallelQ8_1 : CpuMoeMode::ParallelF32;
        CpuMoeL2Slabs l2s{};
        const CpuMoeL2Slabs* l2_ptr = nullptr;
        CpuMoeMappedNvfp4 mapped;
        CpuMoeMappedFp8 mapped_fp8;
        if (layer->expert_store && layer->expert_store->has_encoded_planes()) {
            mapped = layer->expert_store->cpu_mapped_nvfp4(cpu_mode);
            if (!mapped) mapped_fp8 = layer->expert_store->cpu_mapped_fp8(cpu_mode);
        }
        const bool can_partial_l2 = static_cast<bool>(mapped) || static_cast<bool>(mapped_fp8) || !layer->cpu_gate_up_w.bytes().empty();
        if (fill_cpu_pinned_l2_slabs(l, routes, mapping, {}, l2s, /*allow_partial=*/can_partial_l2)) {
            l2_ptr = &l2s;
        } else if (layer->expert_store && layer->expert_store->has_encoded_planes() && !mapped && !mapped_fp8) {
            layer->expert_store->stage_cold(async_cpu_workers_, *async_cpu_ws_,
                routes, first_cold, mapping, {}, l2s);
            l2_ptr = &l2s;
        } else if (disjoint_l2) {
            await_inflight_evict_if_needed(l, routes);
            if (fill_cpu_l2_slabs(l, l2s)) l2_ptr = &l2s;
        }
        if (m->keep_ranks) {
            if (mapped_fp8) mapped_fp8.gate_up_chunk = cpu_moe_ranked_fp8_gate_up(cpu_mode);
            else mapped.gate_up_chunk = cpu_moe_ranked_gate_up(cpu_mode);
            const bool ready = mapped_fp8 ? mapped_fp8.gate_up_chunk && mapped_fp8.down_chunk
                                          : mapped && mapped.gate_up_chunk && mapped.down_chunk;
            if (!ready || !async_cpu_workers_ || async_cpu_workers_->count() < 2)
                throw std::logic_error("Mapped expert execution changed during inference");
        }
        std::span<float> rank_output;
        if (m->keep_ranks && m->M > 1 && m->M <= 8 && m->K <= 8 && (mapped.rows || mapped_fp8.rows) &&
            layer->cpu_down_w.desc.shape[2] <= 16384) {
            if (!async_ring->host_ranks() || m->K > async_ring->max_k() ||
                m->M > cuda_ops::kMoeAsyncMaxM)
                throw std::logic_error("Invalid mapped MoE ring");
            rank_output = {async_ring->host_ranks(), static_cast<size_t>(m->M * m->K) * async_ring->hidden()};
        }
        (void)cpu_moe_accumulate_layer(
            async_cpu_workers_, *async_cpu_ws_,
            layer->cpu_gate_up_w, layer->cpu_up_w, layer->cpu_down_w,
            routes.data(), m->routed_weights, first_cold, (prefetch_slots || mapping) ? 0 : base,
            m->M, m->K, async_ring->host_x_in(l), async_ring->host_cpu_out(l),
            cpu_mode, layer->geglu,
            layer->cpu_gate_scale.bytes().empty() ? nullptr : layer->cpu_gate_scale.data<float>(),
            layer->cpu_up_scale.bytes().empty() ? nullptr : layer->cpu_up_scale.data<float>(),
            mapping, layer->cpu_prepared_w.get(), nullptr, {}, l2_ptr, mapped, rank_output, mapped_fp8);
        if (m->keep_ranks)
            ranked_moe::publish(*async_cpu_ws_, *m, *async_ring, !rank_output.empty());
        std::atomic_thread_fence(std::memory_order_release);
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
        _mm_sfence();
#endif
        *reinterpret_cast<volatile uint32_t*>(&m->done_seq) = seq;
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
        _mm_sfence();
#endif
    }
    async_worker_seq[static_cast<size_t>(l)] = seq;
    return true;
}

}  // namespace fusionrt
#endif
