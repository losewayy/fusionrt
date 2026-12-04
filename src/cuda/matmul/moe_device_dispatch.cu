#include "moe_device_dispatch.cuh"

#include <cuda_runtime.h>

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
    if (host_bell_) cudaFreeHost(host_bell_);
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
        if (cuda_ok(cudaHostAlloc(&host, sizeof(MoeDoorbell), cudaHostAllocMapped | cudaHostAllocPortable)) &&
            cuda_ok(cudaHostGetDevicePointer(&device, host, 0))) {
            host_bell_ = static_cast<MoeDoorbell*>(host);
            device_bell_ = static_cast<MoeDoorbell*>(device);
        } else {
            if (host) cudaFreeHost(host);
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

}  // namespace fusionrt::cuda_ops
