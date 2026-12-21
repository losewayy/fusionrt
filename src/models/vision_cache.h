#pragma once

#include "fusionrt/vision.h"
#include "../core/elastic_working_set.h"

#ifdef FUSIONRT_ENABLE_CUDA
namespace fusionrt {

// One host-side slot per image in the most recent multimodal request. The
// server clears these before unloading the encoder. Exact RGB comparison also
// protects against a different attachment with the same size or placeholder.
class CachedVisionImage {
public:
    bool matches_encoder(const VisionEncoder& encoder) const noexcept {
        return encoder_ == &encoder && !features_.empty();
    }

    bool matches(const VisionEncoder& encoder, const Image& image) const {
        return matches_encoder(encoder) && source_.width == image.width &&
               source_.height == image.height && source_.rgb == image.rgb;
    }

    std::optional<uint64_t> content_hash() const noexcept { return content_hash_; }

    size_t estimated_bytes() const noexcept {
        size_t total = source_.rgb.size();
        for (const auto& host : features_) total += host.bytes().size();
        return total;
    }

    std::optional<uint64_t> remember(CudaContext& ctx, const VisionEncoder& encoder, const Image& image,
                                     const VisionEmbedding& result) {
        *this = {};
        if (!result.storage || !elastic_host::can_cache_transient(image.rgb.size() + result.storage->used()))
            return std::nullopt;
        try {
            CachedVisionImage slot;
            slot.source_ = image;
            const size_t count = size_t{1} + result.deepstack.size();
            slot.features_.reserve(count);
            std::vector<std::pair<const void*, size_t>> sources;
            sources.reserve(count);
            auto prepare = [&](const Tensor& t) {
                const auto bytes = t.contiguous_bytes();
                if (t.backend != Backend::CUDA || (bytes && !t.data))
                    throw std::invalid_argument("Invalid CUDA download source");
                const auto dims = t.dimensions();
                HostTensor ht = HostTensor::create({dims.begin(), dims.end()}, t.dtype);
                ht.desc.name = t.name;
                slot.features_.push_back(std::move(ht));
                sources.emplace_back(t.ptr(), bytes);
            };
            prepare(result.rows);
            for (const Tensor& layer : result.deepstack) prepare(layer);
            const auto device = ctx.activate();
            bool pending_sync = false;
            struct SyncGuard {
                CudaContext& ctx;
                bool& pending;
                ~SyncGuard() {
                    if (pending) (void)cudaStreamSynchronize(ctx.stream());
                }
            } guard{ctx, pending_sync};
            for (size_t i = 0; i < slot.features_.size(); ++i) {
                if (!sources[i].second) continue;
                pending_sync = true;
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(slot.features_[i].storage.data(), sources[i].first,
                                                    sources[i].second, cudaMemcpyDeviceToHost, ctx.stream()));
            }
            if (pending_sync) {
                ctx.synchronize();
                pending_sync = false;
            }
            uint64_t hash = kVisionFeatureHashSeed;
            for (const auto& host : slot.features_) hash = mix_vision_feature_bytes(hash, host.bytes());
            slot.content_hash_ = hash;
            slot.encoder_ = &encoder;
            *this = std::move(slot);
            return content_hash_;
        } catch (const std::bad_alloc&) {
            // Inference already succeeded. The next turn can encode again.
            return std::nullopt;
        }
    }

    void restore(CudaContext& ctx, VisionEmbedding& result) const {
        const auto device = ctx.activate();
        const auto upload = [&](const HostTensor& source, const Tensor& target) {
            if (source.storage.empty()) return;
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(target.ptr(), source.storage.data(), source.storage.size(),
                                                cudaMemcpyHostToDevice, ctx.stream()));
        };
        upload(features_.front(), result.rows);
        for (size_t i = 1; i < features_.size(); ++i) {
            auto& t = result.deepstack.emplace_back(result.storage->alloc_tensor(
                {result.rows.shape[0], result.rows.shape[1]}, DType::F32));
            upload(features_[i], t);
        }
        ctx.synchronize();
        result.reused = true;
        result.content_hash = content_hash_;
    }

private:
    const VisionEncoder* encoder_ = nullptr;
    Image source_;
    std::vector<HostTensor> features_;
    std::optional<uint64_t> content_hash_{};
};

// Match before dropping old slots: a shortened or reordered request can
// still need the last attachment. Move each hit once, without copying RGB
// or DeepStack buffers. Returns a mask marking slots already strictly verified
// against (encoder, *images[i]). The model independently checks KV prefix order.
inline std::vector<uint8_t> align_vision_cache(std::vector<CachedVisionImage>& cache,
                                               const VisionEncoder& encoder,
                                               std::span<const Image* const> images) {
    std::vector<uint8_t> matched(images.size(), 0);
    if (cache.empty() || (cache.size() == 1 && images.size() == 1)) {
        cache.resize(images.size());
        return matched;
    }
    std::vector<CachedVisionImage> next(images.size());
    for (size_t i = 0; i < images.size(); ++i) {
        if (!images[i]) continue;
        for (auto& previous : cache) {
            if (!previous.matches(encoder, *images[i])) continue;
            std::swap(next[i], previous);
            matched[i] = 1;
            break;
        }
        if (matched[i]) continue;
        for (size_t j = 0; j < i; ++j) {
            if (!matched[j] || !next[j].matches(encoder, *images[i])) continue;
            if (!elastic_host::can_cache_transient(next[j].estimated_bytes())) break;
            try {
                next[i] = next[j];
                matched[i] = 1;
            } catch (const std::bad_alloc&) {
                next[i] = {};
            }
            break;
        }
    }
    cache.swap(next);
    return matched;
}

}  // namespace fusionrt
#endif
