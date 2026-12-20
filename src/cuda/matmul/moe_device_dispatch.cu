#include "moe_device_dispatch.cuh"
#include <stdexcept>
#include "fusionrt/cuda_host_memory.h"
#include "fusionrt/cuda_pdl.cuh"

#include <cuda_runtime.h>
#include <cuda/atomic>

#include <algorithm>

namespace fusionrt::cuda_ops {
namespace {

bool cuda_ok(cudaError_t status) {
    if (status == cudaSuccess) return true;
    cudaGetLastError();
    return false;
}

__global__ void moe_plan_device_kernel(const int32_t* __restrict__ d_routed_ids,
                                       const float* __restrict__ d_routed_weights,
                                       int layer, int experts_per_layer,
                                       const int32_t* __restrict__ d_slot_map,
                                       int T, int K,
                                       int32_t* __restrict__ d_hit_tokens,
                                       int32_t* __restrict__ d_hit_slots,
                                       float* __restrict__ d_hit_weights,
                                       int32_t* __restrict__ d_hit_count,
                                       int32_t* __restrict__ d_miss_tokens,
                                       int32_t* __restrict__ d_miss_experts,
                                       float* __restrict__ d_miss_weights,
                                       int32_t* __restrict__ d_miss_count,
                                       int32_t* __restrict__ d_has_miss) {
    // One block keeps the tiny verify windows (<= 8 * K routes) deterministic
    // with respect to the reset of the counters and the doorbell word.
    if (threadIdx.x == 0) {
        *d_hit_count = 0;
        *d_miss_count = 0;
        *d_has_miss = 0;
    }
    __syncthreads();

    const int routes = T * K;
    for (int route = threadIdx.x; route < routes; route += blockDim.x) {
        const int token = route / K;
        const int expert = d_routed_ids[route];
        const float weight = d_routed_weights[route];
        int slot = -1;
        if (expert >= 0 && expert < experts_per_layer)
            slot = d_slot_map[layer * experts_per_layer + expert];
        if (slot >= 0) {
            const int pos = atomicAdd(d_hit_count, 1);
            d_hit_tokens[pos] = token;
            d_hit_slots[pos] = slot;
            d_hit_weights[pos] = weight;
        } else {
            const int pos = atomicAdd(d_miss_count, 1);
            d_miss_tokens[pos] = token;
            d_miss_experts[pos] = expert;
            d_miss_weights[pos] = weight;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (*d_miss_count > 0) {
            __threadfence_system();
            *d_has_miss = 1;
            __threadfence_system();
        }
    }
}

__global__ void k_publish_prefetch_slot(uint64_t* ready, uint64_t publication) {
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(*ready).store(publication, cuda::memory_order_release);
}

__global__ void k_revoke_prefetch_slot(uint64_t* ready, uint64_t publication) {
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(*ready)
        .compare_exchange_strong(publication, uint64_t{0}, cuda::memory_order_release, cuda::memory_order_relaxed);
}

// The CPU only reads token rows with missing experts. Preserve row
// offsets so the host can consume its ranks directly from mapped memory.
__global__ void dispatch_rank_rows(int layer, int experts, const int32_t* slots,
                                   const int32_t* ids, const float* weights,
                                   const float4* input, int rows, uint32_t* sequence,
                                   int32_t* misses, MoeAsyncSlotMeta* meta, float4* host_input) {
    __shared__ unsigned ballots[2];
    const int t = threadIdx.x;
    if (t < 64) {
        bool cold = false;
        if (t < rows * 8) {
            const int id = ids[t];
            cold = id < 0 || id >= experts || slots[id] < 0;
            meta->routed_ids[t] = id;
            meta->routed_weights[t] = weights[t];
            meta->miss_mask[t] = cold;
            meta->zc_mask[t] = 0;
        }
        const unsigned bits = __ballot_sync(0xffffffffu, cold);
        if ((t & 31) == 0) ballots[t / 32] = bits;
    }
    __syncthreads();
    const unsigned lo = ballots[0], hi = ballots[1];
    const auto mask = (static_cast<unsigned long long>(hi) << 32) | lo;
    const int count = __popc(lo) + __popc(hi);
    uint32_t seq = 0;
    if (t == 0) {
        seq = sequence[layer] + 1u;
        sequence[layer] = seq;
        misses[layer] = count;
        meta->seq = seq;
        meta->M = rows;
        meta->K = 8;
        meta->keep_ranks = 1;
        meta->miss_count = count;
        meta->zc_count = 0;
    }
    // 512 lanes, one vector per lane, each active row written once.
    #pragma unroll
    for (int row = 0; row < 8; ++row) {
        if (mask & (0xffull << (8 * row))) {
            const int v = 512 * row + t;
            host_input[v] = input[v];
        }
    }
    // Publish all writing lanes before the host observes the new generation.
    __threadfence_system();
    __syncthreads();
    if (!t) {
        meta->doorbell = (seq << 1) | (count ? 1u : 0u);
        __threadfence_system();
    }
}

__global__ void k_moe_async_dispatch(int layer, int experts,
                                     const int32_t* __restrict__ d_slot_map,
                                     const int32_t* __restrict__ topk_ids,
                                     const float* __restrict__ topk_w,
                                     const float* __restrict__ x_norm,
                                     int M, int K, int H,
                                     uint32_t* __restrict__ d_layer_seq,
                                     int32_t* __restrict__ d_layer_miss,
                                     MoeAsyncSlotMeta* __restrict__ meta,
                                     float* __restrict__ dev_x_in,
                                     int32_t* __restrict__ resolved, int prefetch_base,
                                     const uint8_t* const* __restrict__ d_pin_gate_ptrs,
                                     MoeZcPlan* __restrict__ d_zc_plan,
                                     int zc_max_experts, bool keep_ranks) {
    __shared__ int s_miss;
    __shared__ int s_zc_routes;
    __shared__ uint32_t ready_route;
    __shared__ uint32_t hit_slots;
    __shared__ uint32_t seq;
    __shared__ int32_t s_ids[kMoeZcMaxRoutes];
    __shared__ uint8_t s_cold[kMoeZcMaxRoutes];
    const int tid = threadIdx.x;
    if (tid == 0) {
        s_miss = 0;
        s_zc_routes = 0;
        hit_slots = 0;
        seq = d_layer_seq[layer] + 1u;
        ready_route = 0;
        if (resolved) {
            const auto generation = cuda::atomic_ref<uint32_t, cuda::thread_scope_system>(meta->prefetch_generation)
                .load(cuda::memory_order_acquire);
            const auto ready = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(meta->prefetch_ready)
                .load(cuda::memory_order_acquire);
            if (generation != 0 && static_cast<uint32_t>(ready >> 32) == generation)
                ready_route = static_cast<uint32_t>(ready);
        }
    }
    __syncthreads();

    if (resolved) {
        for (int e = tid; e < experts; e += blockDim.x) {
            int32_t slot = d_slot_map[e];
            if (slot < 0 && static_cast<int>(ready_route / kMoePrefetchSlots) == e + 1)
                slot = prefetch_base + static_cast<int>(ready_route % kMoePrefetchSlots);
            resolved[e] = slot;
        }
        __syncthreads();
    }
    const int routes = M * K;
    for (int r = tid; r < routes; r += blockDim.x) {
        const int32_t id = topk_ids[r];
        const float w = topk_w[r];
        meta->routed_ids[r] = id;
        meta->routed_weights[r] = w;
        meta->zc_mask[r] = 0;
        const int32_t slot = (id >= 0 && id < experts) ? (resolved ? resolved[id] : d_slot_map[id]) : -1;
        if (resolved || keep_ranks) meta->miss_mask[r] = slot < 0;
        if (resolved) {
            if (slot >= prefetch_base) atomicOr(&hit_slots, 1u << (slot - prefetch_base));
        }
        if (r < kMoeZcMaxRoutes) {
            s_ids[r] = id;
            s_cold[r] = (slot < 0) ? 1u : 0u;
        }
        if (slot < 0) atomicAdd(&s_miss, 1);
    }
    __syncthreads();

    if (tid == 0) {
        int cpu_miss = s_miss;
        int zc_routes = 0;
        if (d_zc_plan != nullptr) {
            d_zc_plan->n_groups = 0;
            if (d_pin_gate_ptrs != nullptr && zc_max_experts > 0 && cpu_miss > 0 && routes <= kMoeZcMaxRoutes) {
                int32_t cold_e[kMoeZcMaxRoutes];
                int32_t cold_cnt[kMoeZcMaxRoutes];
                uint8_t cold_pin[kMoeZcMaxRoutes];
                int nd = 0;
                for (int r = 0; r < routes; ++r) {
                    if (!s_cold[r]) continue;
                    const int32_t e = s_ids[r];
                    if (e < 0 || e >= experts) continue;
                    int found = -1;
                    for (int j = 0; j < nd; ++j) {
                        if (cold_e[j] == e) { found = j; break; }
                    }
                    if (found >= 0) {
                        ++cold_cnt[found];
                    } else {
                        cold_e[nd] = e;
                        cold_cnt[nd] = 1;
                        cold_pin[nd] = (d_pin_gate_ptrs[e] != nullptr) ? 1u : 0u;
                        ++nd;
                    }
                }
                for (int i = 0; i < nd; ++i) {
                    int best = i;
                    for (int j = i + 1; j < nd; ++j) {
                        const bool better = (cold_pin[j] != cold_pin[best])
                            ? (cold_pin[j] > cold_pin[best])
                            : ((cold_cnt[j] != cold_cnt[best])
                                   ? (cold_cnt[j] > cold_cnt[best])
                                   : (cold_e[j] < cold_e[best]));
                        if (better) best = j;
                    }
                    if (best != i) {
                        const int32_t te = cold_e[i]; cold_e[i] = cold_e[best]; cold_e[best] = te;
                        const int32_t tc = cold_cnt[i]; cold_cnt[i] = cold_cnt[best]; cold_cnt[best] = tc;
                        const uint8_t tp = cold_pin[i]; cold_pin[i] = cold_pin[best]; cold_pin[best] = tp;
                    }
                }
                float cpu_us = 0.0f;
                for (int j = 0; j < nd; ++j) {
                    cpu_us += 50.0f + 18.0f * static_cast<float>(cold_cnt[j] - 1);
                }
                float gpu_us = 65.0f;
                int p_cnt = 0;
                const int max_p = zc_max_experts < kMoeZcMaxExperts ? zc_max_experts : kMoeZcMaxExperts;
                while (p_cnt < nd && p_cnt < max_p && cold_pin[p_cnt] &&
                       cold_cnt[p_cnt] >= 2 && (gpu_us + 200.0f) < cpu_us) {
                    cpu_us -= 50.0f + 18.0f * static_cast<float>(cold_cnt[p_cnt] - 1);
                    gpu_us += 200.0f;
                    ++p_cnt;
                }
                if (p_cnt > 0) {
                    for (int r = 0; r < routes; ++r) d_zc_plan->is_zc[r] = 0;
                    int pos = 0;
                    for (int g = 0; g < p_cnt; ++g) {
                        const int32_t e = cold_e[g];
                        d_zc_plan->group_expert[g] = e;
                        d_zc_plan->group_start[g] = pos;
                        for (int r = 0; r < routes; ++r) {
                            if (s_cold[r] && s_ids[r] == e) {
                                d_zc_plan->dst[pos] = r;
                                d_zc_plan->tok[pos] = r / K;
                                d_zc_plan->is_zc[r] = 1;
                                meta->zc_mask[r] = 1;
                                ++pos;
                            }
                        }
                    }
                    d_zc_plan->group_start[p_cnt] = pos;
                    d_zc_plan->n_groups = p_cnt;
                    zc_routes = pos;
                    cpu_miss -= pos;
                }
            }
        }
        s_miss = cpu_miss;
        s_zc_routes = zc_routes;
        d_layer_miss[layer] = cpu_miss;
        meta->M = M;
        meta->K = K;
        meta->keep_ranks = keep_ranks;
        meta->miss_count = cpu_miss;
        meta->zc_count = zc_routes;
        if (resolved) meta->prefetch_hit_slots = hit_slots;
    }
    __syncthreads();

    const int miss = s_miss;
    if (miss > 0) {
        const int total = M * H;
        if ((total & 3) == 0 &&
            (reinterpret_cast<uintptr_t>(x_norm) & 15) == 0 &&
            (reinterpret_cast<uintptr_t>(dev_x_in) & 15) == 0) {
            const int vecs = total >> 2;
            const auto* src4 = reinterpret_cast<const float4*>(x_norm);
            auto* dst4 = reinterpret_cast<float4*>(dev_x_in);
            for (int i = tid; i < vecs; i += blockDim.x) dst4[i] = src4[i];
        } else {
            for (int i = tid; i < total; i += blockDim.x) dev_x_in[i] = x_norm[i];
        }
    }
    // The host also consumes all-resident routes. Each publishing lane fences
    // its own mapped writes, including the activation packet before a CPU miss.
    if (resolved) __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        d_layer_seq[layer] = seq;
        meta->seq = seq;
        if (miss > 0 || resolved || s_zc_routes > 0) {
            __threadfence_system();
            meta->doorbell = (seq << 1) | (miss > 0 ? 1u : 0u);
            __threadfence_system();
        } else {
            meta->doorbell = (seq << 1);
        }
    }
}

__device__ uint64_t moe_global_time_ns() {
    uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

template<bool Profile>
__global__ void k_moe_async_wait_done(int layer,
                                      const uint32_t* __restrict__ d_layer_seq,
                                      const int32_t* __restrict__ d_layer_miss,
                                      MoeAsyncSlotMeta* __restrict__ meta,
                                      const uint32_t* __restrict__ dev_abort) {
    // Allow dependent merge kernel to launch and pre-load resident/shared outputs while waiting.
    pdl_launch_dependents();
    if (d_layer_miss[layer] == 0) {
        if constexpr (Profile) meta->wait_ns = 0;
        return;
    }
    uint64_t start = 0;
    if constexpr (Profile) start = moe_global_time_ns();
    const uint32_t seq = d_layer_seq[layer];
    while (meta->done_seq < seq && *(const volatile uint32_t*)dev_abort == 0u) {
#if __CUDA_ARCH__ >= 700
        __nanosleep(64);
#endif
    }
    if constexpr (Profile) meta->wait_ns = moe_global_time_ns() - start;
    __threadfence_system();
}

__global__ void k_moe_async_merge_out(int layer,
                                      const int32_t* __restrict__ d_layer_miss,
                                      const float* __restrict__ moe_out,
                                      const float* __restrict__ shared_out,
                                      const float* __restrict__ dev_cpu_out,
                                      float* __restrict__ x_in_out,
                                      int total_elems,
                                      bool has_gpu_out,
                                      bool add_residual) {
    pdl_launch_dependents();
    const int idx0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    if ((total_elems & 3) == 0 &&
        (!has_gpu_out || (reinterpret_cast<uintptr_t>(moe_out) & 15) == 0) &&
        (!shared_out || (reinterpret_cast<uintptr_t>(shared_out) & 15) == 0) &&
        (reinterpret_cast<uintptr_t>(dev_cpu_out) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(x_in_out) & 15) == 0) {
        const int vecs = total_elems >> 2;
        const auto* g4 = has_gpu_out ? reinterpret_cast<const float4*>(moe_out) : nullptr;
        const auto* s4 = shared_out ? reinterpret_cast<const float4*>(shared_out) : nullptr;
        const auto* c4 = reinterpret_cast<const float4*>(dev_cpu_out);
        auto* out4 = reinterpret_cast<float4*>(x_in_out);
        if (idx0 < vecs && idx0 + stride >= vecs) {
            // Fast single-iteration decode path: pre-load GPU/shared/residual before pdl_wait().
            float4 v = g4 ? g4[idx0] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (s4) {
                const float4 sv = s4[idx0];
                v.x += sv.x; v.y += sv.y; v.z += sv.z; v.w += sv.w;
            }
            // Load early, but combine both expert sums before adding the
            // residual, just like the vector loop and scalar fallback.
            const float4 prev = add_residual ? out4[idx0] : make_float4(0.f, 0.f, 0.f, 0.f);
            pdl_wait();
            if (d_layer_miss[layer] > 0) {
                const float4 cv = c4[idx0];
                v.x += cv.x; v.y += cv.y; v.z += cv.z; v.w += cv.w;
            }
            if (add_residual) {
                v.x += prev.x; v.y += prev.y; v.z += prev.z; v.w += prev.w;
            }
            out4[idx0] = v;
            return;
        }
        pdl_wait();
        const bool has_miss = d_layer_miss[layer] > 0;
        for (int i = idx0; i < vecs; i += stride) {
            float4 v = g4 ? g4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (s4) {
                const float4 sv = s4[i];
                v.x += sv.x; v.y += sv.y; v.z += sv.z; v.w += sv.w;
            }
            if (has_miss) {
                const float4 cv = c4[i];
                v.x += cv.x; v.y += cv.y; v.z += cv.z; v.w += cv.w;
            }
            if (add_residual) {
                const float4 prev = out4[i];
                v.x += prev.x; v.y += prev.y; v.z += prev.z; v.w += prev.w;
            }
            out4[i] = v;
        }
        return;
    }
    pdl_wait();
    const bool has_miss = d_layer_miss[layer] > 0;
    for (int i = idx0; i < total_elems; i += stride) {
        float v = has_gpu_out ? moe_out[i] : 0.0f;
        if (shared_out) v += shared_out[i];
        if (has_miss) v += dev_cpu_out[i];
        if (add_residual) x_in_out[i] += v;
        else x_in_out[i] = v;
    }
}

}  // namespace

MoeDeviceDispatchState::~MoeDeviceDispatchState() {
    release();
}

void MoeDeviceDispatchState::release() {
    if (d_slot_map_) cudaFree(d_slot_map_);
    if (d_hit_tokens_) cudaFree(d_hit_tokens_);
    if (d_hit_slots_) cudaFree(d_hit_slots_);
    if (d_hit_weights_) cudaFree(d_hit_weights_);
    if (d_miss_tokens_) cudaFree(d_miss_tokens_);
    if (d_miss_experts_) cudaFree(d_miss_experts_);
    if (d_miss_weights_) cudaFree(d_miss_weights_);
    if (d_hit_count_) cudaFree(d_hit_count_);
    if (d_miss_count_) cudaFree(d_miss_count_);
    if (host_bell_) cuda_host_free(host_bell_);
    d_slot_map_ = nullptr;
    d_hit_tokens_ = nullptr;
    d_hit_slots_ = nullptr;
    d_hit_weights_ = nullptr;
    d_miss_tokens_ = nullptr;
    d_miss_experts_ = nullptr;
    d_miss_weights_ = nullptr;
    d_hit_count_ = nullptr;
    d_miss_count_ = nullptr;
    host_bell_ = nullptr;
    device_bell_ = nullptr;
    ready_ = false;
}

bool MoeDeviceDispatchState::init(int total_experts, int experts_per_layer, int max_top_k,
                                  cudaStream_t stream) {
    if (total_experts <= 0 || experts_per_layer <= 0 || max_top_k <= 0 || max_top_k > kMoeMaxTopK)
        return false;
    if (ready_ && total_experts_ == total_experts && experts_per_layer_ == experts_per_layer &&
        max_top_k_ == max_top_k)
        return true;
    release();

    total_experts_ = total_experts;
    experts_per_layer_ = experts_per_layer;
    max_top_k_ = max_top_k;
    window_stride_ = kMoeVerifyWindows * max_top_k_;
    const size_t routes = static_cast<size_t>(window_stride_) * kMoeVerifyWindows;

    const bool alloc_ok =
        cuda_ok(cudaMalloc(&d_slot_map_, static_cast<size_t>(total_experts_) * sizeof(int32_t))) &&
        cuda_ok(cudaMalloc(&d_hit_tokens_, routes * sizeof(int32_t))) &&
        cuda_ok(cudaMalloc(&d_hit_slots_, routes * sizeof(int32_t))) &&
        cuda_ok(cudaMalloc(&d_hit_weights_, routes * sizeof(float))) &&
        cuda_ok(cudaMalloc(&d_miss_tokens_, routes * sizeof(int32_t))) &&
        cuda_ok(cudaMalloc(&d_miss_experts_, routes * sizeof(int32_t))) &&
        cuda_ok(cudaMalloc(&d_miss_weights_, routes * sizeof(float))) &&
        cuda_ok(cudaMalloc(&d_hit_count_, kMoeVerifyWindows * sizeof(int32_t))) &&
        cuda_ok(cudaMalloc(&d_miss_count_, kMoeVerifyWindows * sizeof(int32_t)));
    if (alloc_ok) {
        void* host = nullptr;
        void* device = nullptr;
        if (cuda_ok(cuda_host_alloc(&host, sizeof(MoeDoorbell), cudaHostAllocMapped | cudaHostAllocPortable)) &&
            cuda_ok(cudaHostGetDevicePointer(&device, host, 0))) {
            host_bell_ = static_cast<MoeDoorbell*>(host);
            device_bell_ = static_cast<MoeDoorbell*>(device);
        } else {
            if (host) cuda_host_free(host);
            release();
            return false;
        }
    } else {
        release();
        return false;
    }
    host_bell_->has_miss = 0;
    host_bell_->reserved = 0;
    host_bell_->device_epoch = 0;
    host_bell_->host_ack = 0;
    std::fill_n(host_hit_count_, kMoeVerifyWindows, 0);
    std::fill_n(host_miss_count_, kMoeVerifyWindows, 0);
    std::fill_n(counts_fetched_, kMoeVerifyWindows, false);
    if (cuda_ok(cudaMemsetAsync(d_hit_count_, 0, kMoeVerifyWindows * sizeof(int32_t), stream)) &&
        cuda_ok(cudaMemsetAsync(d_miss_count_, 0, kMoeVerifyWindows * sizeof(int32_t), stream)) &&
        cuda_ok(cudaMemsetAsync(d_slot_map_, 0xff,
                                static_cast<size_t>(total_experts_) * sizeof(int32_t), stream))) {
        ready_ = true;
        return true;
    }
    release();
    return false;
}

bool MoeDeviceDispatchState::sync_slot_map(const int32_t* host_slot_map, cudaStream_t stream) {
    if (!ready_ || !host_slot_map) return false;
    return cuda_ok(cudaMemcpyAsync(d_slot_map_, host_slot_map,
                                   static_cast<size_t>(total_experts_) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
}

bool MoeDeviceDispatchState::launch(int layer, const int32_t* d_routed_ids,
                                    const float* d_routed_weights, int T, int K,
                                    cudaStream_t stream) {
    if (!ready_ || !d_routed_ids || !d_routed_weights || layer < 0 ||
        T < 1 || T > kMoeVerifyWindows || K < 1 || K > max_top_k_)
        return false;
    const int window = T - 1;
    const int offset = window_offset(T);
    const int routes = T * K;
    const int threads = std::min(256, std::max(32, (routes + 31) / 32 * 32));
    counts_fetched_[window] = false;
    host_bell_->device_epoch++;
    moe_plan_device_kernel<<<1, threads, 0, stream>>>(
        d_routed_ids, d_routed_weights, layer, experts_per_layer_, d_slot_map_, T, K,
        d_hit_tokens_ + offset, d_hit_slots_ + offset, d_hit_weights_ + offset,
        d_hit_count_ + window, d_miss_tokens_ + offset, d_miss_experts_ + offset,
        d_miss_weights_ + offset, d_miss_count_ + window, &device_bell_->has_miss);
    return cuda_ok(cudaPeekAtLastError());
}

const int32_t* MoeDeviceDispatchState::hit_tokens(int T) const {
    return ready_ ? d_hit_tokens_ + window_offset(T) : nullptr;
}
const int32_t* MoeDeviceDispatchState::hit_slots(int T) const {
    return ready_ ? d_hit_slots_ + window_offset(T) : nullptr;
}
const float* MoeDeviceDispatchState::hit_weights(int T) const {
    return ready_ ? d_hit_weights_ + window_offset(T) : nullptr;
}
const int32_t* MoeDeviceDispatchState::miss_tokens(int T) const {
    return ready_ ? d_miss_tokens_ + window_offset(T) : nullptr;
}
const int32_t* MoeDeviceDispatchState::miss_experts(int T) const {
    return ready_ ? d_miss_experts_ + window_offset(T) : nullptr;
}
const float* MoeDeviceDispatchState::miss_weights(int T) const {
    return ready_ ? d_miss_weights_ + window_offset(T) : nullptr;
}
const int32_t* MoeDeviceDispatchState::d_hit_count(int T) const {
    return ready_ ? d_hit_count_ + (T - 1) : nullptr;
}
const int32_t* MoeDeviceDispatchState::d_miss_count(int T) const {
    return ready_ ? d_miss_count_ + (T - 1) : nullptr;
}
int32_t* MoeDeviceDispatchState::d_has_miss() {
    return ready_ ? &device_bell_->has_miss : nullptr;
}

bool MoeDeviceDispatchState::fetch_counts(int T, cudaStream_t stream) {
    if (!ready_ || T < 1 || T > kMoeVerifyWindows) return false;
    const int window = T - 1;
    // This runs only when the doorbell rings, so a host join is acceptable here.
    if (!cuda_ok(cudaStreamSynchronize(stream)) ||
        !cuda_ok(cudaMemcpy(host_hit_count_ + window, d_hit_count_ + window, sizeof(int32_t),
                            cudaMemcpyDeviceToHost)) ||
        !cuda_ok(cudaMemcpy(host_miss_count_ + window, d_miss_count_ + window, sizeof(int32_t),
                            cudaMemcpyDeviceToHost)))
        return false;
    counts_fetched_[window] = true;
    return true;
}

int32_t MoeDeviceDispatchState::host_hit_count(int T) const {
    return counts_fetched(T) ? host_hit_count_[T - 1] : -1;
}
int32_t MoeDeviceDispatchState::host_miss_count(int T) const {
    return counts_fetched(T) ? host_miss_count_[T - 1] : -1;
}
bool MoeDeviceDispatchState::counts_fetched(int T) const {
    return ready_ && T >= 1 && T <= kMoeVerifyWindows && counts_fetched_[T - 1];
}

bool MoeDeviceDispatchState::zero_doorbell_fast_path(int T, cudaStream_t stream) {
    if (!ready_ || T < 1 || T > kMoeVerifyWindows) return false;
    if (!cuda_ok(cudaStreamSynchronize(stream))) return false;
    return host_bell_->has_miss == 0;
}

MoeAsyncRingState::~MoeAsyncRingState() {
    release();
}

void MoeAsyncRingState::set_abort() {
    if (host_abort_) *(volatile uint32_t*)host_abort_ = 1u;
}

void MoeAsyncRingState::check_worker() const {
    if (failed_.load(std::memory_order_acquire))
        throw std::runtime_error("MoE CPU worker failed; rebuild the inference session");
}

void MoeAsyncRingState::release() {
    set_abort();
    if (host_meta_) cuda_host_free(host_meta_);
    if (host_x_in_) cuda_host_free(host_x_in_);
    if (host_cpu_out_) cuda_host_free(host_cpu_out_);
    if (host_abort_) cuda_host_free(host_abort_);
    if (d_layer_seq_) cudaFree(d_layer_seq_);
    if (d_layer_miss_) cudaFree(d_layer_miss_);
    host_meta_ = dev_meta_ = nullptr;
    host_x_in_ = dev_x_in_ = nullptr;
    host_cpu_out_ = dev_cpu_out_ = nullptr;
    host_abort_ = dev_abort_ = nullptr;
    d_layer_seq_ = nullptr;
    d_layer_miss_ = nullptr;
    ready_ = false;
    ranked_ = false;
    failed_.store(false, std::memory_order_relaxed);
}

bool MoeAsyncRingState::init(int num_layers, int hidden, int max_k, cudaStream_t stream, bool keep_ranks) {
    if (num_layers <= 0 || hidden <= 0 || max_k <= 0 || max_k > kMoeAsyncMaxK) return false;
    if (ready_ && num_layers_ == num_layers && hidden_ == hidden && max_k_ == max_k && ranked_ == keep_ranks) return true;
    release();
    num_layers_ = num_layers;
    hidden_ = hidden;
    max_k_ = max_k;

    const size_t meta_bytes = static_cast<size_t>(num_layers_) * sizeof(MoeAsyncSlotMeta);
    const size_t stride = static_cast<size_t>(hidden_) * kMoeAsyncMaxM * sizeof(float);
    const size_t output_slots = static_cast<size_t>(num_layers_) + (keep_ranks ? max_k_ : 0);
    if (output_slots > SIZE_MAX / stride) return false;
    const size_t vec_bytes = static_cast<size_t>(num_layers_) * stride;
    const size_t output_bytes = output_slots * stride;
    auto alloc_mapped = [](void** h, void** d, size_t bytes) {
        return cuda_ok(cuda_host_alloc(h, bytes, cudaHostAllocMapped | cudaHostAllocPortable)) &&
               cuda_ok(cudaHostGetDevicePointer(d, *h, 0));
    };
    void *hm = nullptr, *dm = nullptr, *hx = nullptr, *dx = nullptr, *ho = nullptr, *d_o = nullptr, *ha = nullptr, *da = nullptr;
    if (!alloc_mapped(&hm, &dm, meta_bytes) ||
        !alloc_mapped(&hx, &dx, vec_bytes) ||
        !alloc_mapped(&ho, &d_o, output_bytes) ||
        !alloc_mapped(&ha, &da, sizeof(uint32_t)) ||
        !cuda_ok(cudaMalloc(&d_layer_seq_, static_cast<size_t>(num_layers_) * sizeof(uint32_t))) ||
        !cuda_ok(cudaMalloc(&d_layer_miss_, static_cast<size_t>(num_layers_) * sizeof(int32_t)))) {
        if (hm) cuda_host_free(hm);
        if (hx) cuda_host_free(hx);
        if (ho) cuda_host_free(ho);
        if (ha) cuda_host_free(ha);
        release();
        return false;
    }
    host_meta_ = static_cast<MoeAsyncSlotMeta*>(hm);
    dev_meta_ = static_cast<MoeAsyncSlotMeta*>(dm);
    host_x_in_ = static_cast<float*>(hx);
    dev_x_in_ = static_cast<float*>(dx);
    host_cpu_out_ = static_cast<float*>(ho);
    dev_cpu_out_ = static_cast<float*>(d_o);
    host_abort_ = static_cast<uint32_t*>(ha);
    dev_abort_ = static_cast<uint32_t*>(da);

    std::fill_n(reinterpret_cast<uint8_t*>(host_meta_), meta_bytes, uint8_t{0});
    std::fill_n(host_x_in_, vec_bytes / sizeof(float), 0.0f);
    std::fill_n(host_cpu_out_, output_bytes / sizeof(float), 0.0f);
    ranked_ = keep_ranks;
    *host_abort_ = 0u;
    if (!cuda_ok(cudaMemsetAsync(d_layer_seq_, 0, static_cast<size_t>(num_layers_) * sizeof(uint32_t), stream)) ||
        !cuda_ok(cudaMemsetAsync(d_layer_miss_, 0, static_cast<size_t>(num_layers_) * sizeof(int32_t), stream))) {
        release();
        return false;
    }
    ready_ = true;
    return true;
}

void MoeAsyncRingState::launch_dispatch(int layer, int experts, const int32_t* d_slot_map,
                                      const int32_t* topk_ids, const float* topk_w, const float* x_norm,
                                      int M, int K, cudaStream_t stream, int32_t* resolved, int prefetch_base,
                                      const uint8_t* const* d_pin_gate_ptrs,
                                      MoeZcPlan* d_zc_plan, int zc_max_experts, bool keep_ranks) {
    const size_t x_off = static_cast<size_t>(layer) * kMoeAsyncMaxM * static_cast<size_t>(hidden_);
    if (keep_ranks && ranked_ && !resolved && !d_zc_plan &&
        M >= 2 && M <= 8 && K == 8 && hidden_ == 2048 &&
        ((reinterpret_cast<uintptr_t>(x_norm) | reinterpret_cast<uintptr_t>(dev_x_in_ + x_off)) & 15u) == 0) {
        dispatch_rank_rows<<<1, 512, 0, stream>>>(
            layer, experts, d_slot_map, topk_ids, topk_w,
            reinterpret_cast<const float4*>(x_norm), M, d_layer_seq_, d_layer_miss_,
            dev_meta_ + layer, reinterpret_cast<float4*>(dev_x_in_ + x_off));
        return;
    }
    k_moe_async_dispatch<<<1, 256, 0, stream>>>(
        layer, experts, d_slot_map, topk_ids, topk_w, x_norm, M, K, hidden_,
        d_layer_seq_, d_layer_miss_, dev_meta_ + layer, dev_x_in_ + x_off, resolved, prefetch_base,
        d_pin_gate_ptrs, d_zc_plan, zc_max_experts, keep_ranks && ranked_);
}

void MoeAsyncRingState::publish_prefetch(int layer, uint32_t generation, uint16_t route, cudaStream_t stream) {
    k_publish_prefetch_slot<<<1, 1, 0, stream>>>(
        &dev_meta_[layer].prefetch_ready, (static_cast<uint64_t>(generation) << 32) | route);
}

void MoeAsyncRingState::revoke_prefetch(int layer, uint32_t generation, uint16_t route, cudaStream_t stream) {
    k_revoke_prefetch_slot<<<1, 1, 0, stream>>>(
        &dev_meta_[layer].prefetch_ready, (static_cast<uint64_t>(generation) << 32) | route);
}

void MoeAsyncRingState::launch_wait_done(int layer, cudaStream_t stream, bool profile) {
    if (profile)
        k_moe_async_wait_done<true><<<1, 1, 0, stream>>>(
            layer, d_layer_seq_, d_layer_miss_, dev_meta_ + layer, dev_abort_);
    else
        k_moe_async_wait_done<false><<<1, 1, 0, stream>>>(
            layer, d_layer_seq_, d_layer_miss_, dev_meta_ + layer, dev_abort_);
}

void MoeAsyncRingState::launch_merge_out(int layer, const float* moe_out, float* x_in_out,
                                       int total_elems, bool has_gpu_out, bool add_residual, cudaStream_t stream,
                                       const float* shared_out, bool pdl_dependent) {
    const size_t x_off = static_cast<size_t>(layer) * kMoeAsyncMaxM * static_cast<size_t>(hidden_);
    const int threads = 256;
    const int blocks = std::min(128, std::max(1, (total_elems + threads * 4 - 1) / (threads * 4)));
    PdlScope pdl(pdl_dependent, /*first_plain=*/false);
    launch_pdl(k_moe_async_merge_out, dim3(static_cast<unsigned>(blocks)), dim3(threads), 0, stream,
               layer, d_layer_miss_, moe_out, shared_out, dev_cpu_out_ + x_off, x_in_out,
               total_elems, has_gpu_out, add_residual);
}

}  // namespace fusionrt::cuda_ops
