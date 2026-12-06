#pragma once

#include "cuda_tile_copy.h"
#include "fit_offload.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include <cstring>
#include <utility>

namespace fusionrt {

class CudaWeightStaging {
public:
    ~CudaWeightStaging() { clear(); }

    void init(CudaContext& ctx, const fit_offload::Plan& plan, size_t layers) {
        clear();
        if (!plan.window_bytes) return;
        context_ = ctx.driver_context();
        resident_ = plan.resident_layers;
        host_.resize(layers);
        for (size_t i = 0; i < slots_.size(); ++i)
            if (plan.slots[i]) slots_[i].init(plan.slots[i]);
        if (slots_[1].capacity()) {
            const auto status = cuda_host_alloc(reinterpret_cast<void**>(&pinned_), capacity());
            if (status == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();
                return;  // Ordered copies still work with the already-bound device slots.
            }
            FUSIONRT_CUDA_CHECK(status);
            copy_.emplace().start(ctx.stream());
        }
    }

    size_t capacity() const { return slots_[0].capacity() + slots_[1].capacity(); }
    bool overlaps() const { return copy_.has_value(); }
    bool has_layer(size_t layer) const { return layer < host_.size() && !host_[layer].empty(); }
    bool streams_layer(size_t layer) const { return resident_ <= layer && layer < host_.size(); }
    CudaArena& arena(size_t layer) { return slots_[slot(layer)]; }
    size_t host_bytes() const {
        size_t bytes = 0;
        for (const auto& layer : host_) bytes += layer.size();
        return bytes;
    }
    bool aliases(const void* data) const {
        for (const auto& arena : slots_)
            if (reinterpret_cast<uintptr_t>(data) - reinterpret_cast<uintptr_t>(arena.base()) < arena.capacity())
                return true;
        return false;
    }

    void begin_load_layer(CudaContext& ctx, size_t layer, size_t planned_bytes) {
        auto& slot = arena(layer);
        slot.reset();
        auto& host = host_.at(layer);
        host.resize(planned_bytes);
        ctx.weight_upload_batch_->set_layer_mirror(&slot, host);
    }

    void end_load_layer(CudaContext& ctx, size_t layer) {
        ctx.weight_upload_batch_->set_layer_mirror(nullptr);
        auto& image = host_.at(layer);
        const auto used = arena(layer).used();
        if (used > image.size()) throw std::logic_error("Streamed CUDA layer exceeds its planned host layout");
        image.resize(used);
    }

    // One enqueue pass on the model's compute stream. A prefetched slot is
    // not consumed until the copy event, and is not overwritten until the
    // last kernel that can read it has been queued.
    class Pass {
    public:
        Pass(const CudaWeightStaging* staging, cudaStream_t stream) : staging_(staging), stream_(stream) {}
        Pass(const Pass&) = delete;
        Pass& operator=(const Pass&) = delete;
        ~Pass() {
            if (active_ >= 0 && staging_->copy_)
                staging_->copy_->release_on_error(staging_->slot(active_), stream_);
        }

        bool overlaps() const { return staging_ && staging_->overlaps(); }

        void prefetch(int layer) {
            if (layer < 0 || !overlaps() || pending_ == layer) return;
            if (active_ >= 0 && staging_->slot(active_) == staging_->slot(layer)) return;
            if (pending_ >= 0) throw std::logic_error("Invalid CUDA weight prefetch order");
            staging_->upload(layer, stream_);
            pending_ = layer;
        }

        void enter(int layer) {
            if (active_ == layer) return;
            finish();
            if (layer < 0) return;
            if (!staging_) throw std::logic_error("Missing CUDA model for weight streaming");
            if (overlaps()) {
                prefetch(layer);
                staging_->copy_->wait_for_weights(staging_->slot(layer), stream_);
                pending_ = -1;
            } else {
                staging_->upload(layer, stream_);
            }
            active_ = layer;
        }

        void finish() {
            if (active_ >= 0 && staging_->copy_)
                staging_->copy_->release(staging_->slot(active_), stream_);
            active_ = -1;
        }

    private:
        const CudaWeightStaging* staging_;
        cudaStream_t stream_;
        int active_ = -1, pending_ = -1;
    };

private:
    int slot(size_t layer) const {
        return static_cast<int>(fit_offload::slot_for(layer, resident_, slots_[1].capacity() != 0));
    }

    void upload(size_t layer, cudaStream_t compute) const {
        const auto& host = host_.at(layer);
        const int index = slot(layer);
        const auto& arena = slots_[index];
        if (!copy_) {
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(arena.base(), host.data(), host.size(), cudaMemcpyHostToDevice, compute));
            return;
        }
        const bool rewrite = pinned_layers_[index] != layer;
        const auto stream = copy_->acquire(index, compute, rewrite);
        auto* bounce = pinned_ + (index ? slots_[0].capacity() : 0);
        if (rewrite) {
            // Common for a short tail: a slot can keep its immutable host
            // payload, avoiding a host copy and a wait on the previous DMA.
            std::memcpy(bounce, host.data(), host.size());
            pinned_layers_[index] = layer;
        }
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(arena.base(), bounce, host.size(), cudaMemcpyHostToDevice, stream));
        copy_->submitted(index);
    }

    void clear() {
        if (context_) {
            const CudaDeviceGuard guard(context_, std::nothrow);
            copy_.reset(); // Drain copies before freeing host buffers or their device destinations.
            if (pinned_) (void)cuda_host_free(std::exchange(pinned_, nullptr));
            for (auto& arena : slots_) arena.release();
            context_ = nullptr;
        }
        host_.clear();
        pinned_layers_.fill(std::numeric_limits<size_t>::max());
    }

    CUcontext context_ = nullptr;
    std::array<CudaArena, 2> slots_;
    std::vector<std::vector<uint8_t>> host_;
    std::optional<CudaTileCopy> copy_;
    uint8_t* pinned_ = nullptr;
    mutable std::array<size_t, 2> pinned_layers_{};
    size_t resident_ = 0;
};

}  // namespace fusionrt
#endif
