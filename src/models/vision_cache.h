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
    bool matches(const VisionEncoder& encoder, const Image& image) const {
        return encoder_ == &encoder && source_.width == image.width &&
               source_.height == image.height && source_.rgb == image.rgb;
    }

    void remember(CudaContext& ctx, const VisionEncoder& encoder, const Image& image,
                  const VisionEmbedding& result) {
        *this = {};
        if (!elastic_host::can_cache_transient(image.rgb.size() + result.storage->used())) return;
        try {
            CachedVisionImage slot;
            slot.source_ = image;
            slot.features_.push_back(ctx.download(result.rows));
            for (const Tensor& layer : result.deepstack) slot.features_.push_back(ctx.download(layer));
            slot.encoder_ = &encoder;
            *this = std::move(slot);
        } catch (const std::bad_alloc&) {
            // Inference already succeeded. The next turn can encode again.
        }
    }

    void restore(CudaContext& ctx, VisionEmbedding& result) const {
        const auto upload = [&](const HostTensor& source, const Tensor& target) {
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
    }

private:
    const VisionEncoder* encoder_ = nullptr;
    Image source_;
    std::vector<HostTensor> features_;
};

}  // namespace fusionrt
#endif
