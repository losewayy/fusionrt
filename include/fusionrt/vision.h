#pragma once

#include <functional>
#include "fusionrt/gguf.h"
#include "fusionrt/image.h"
#include "fusionrt/models.h"
#include "fusionrt/tokenizer.h"

namespace fusionrt {

struct VisionInfo {
    std::string architecture, projector;
    int patch_size = 0, image_size = 0, hidden_size = 0, heads = 0, layers = 0;
    int output_size = 0, spatial_merge = 1;

    int64_t min_pixels = 0, max_pixels = 0;

    std::pair<int, int> patch_grid(const Image& image) const;
    static VisionInfo from_gguf(const GgufFile& file);
};

// Without an embedding callback, size the prompt from immutable metadata only.
std::vector<int32_t> vision_prompt_tokens(const VisionInfo& info, const BpeTokenizer& tokenizer,
    std::string_view text, std::span<const Image* const> images, std::span<const size_t> offsets,
    int context = 0, const std::function<size_t(size_t, int, int)>& embed = {});

bool has_embedded_safetensors_vision(const std::string& path);

#ifdef FUSIONRT_ENABLE_CUDA
class SafetensorsCheckpoint;
class CachedVisionImage;

struct VisionEmbedding {
    std::unique_ptr<CudaArena> storage;
    Tensor rows;
    int grid_width = 0, grid_height = 0;
    std::vector<Tensor> deepstack;
    bool reused = false;
};

class VisionEncoder {
public:
    class WeightPlan {
    public:
        const VisionInfo& info() const { return info_; }
        size_t bytes() const { return bytes_; }

    private:
        friend class VisionEncoder;
        std::array<float, 3> mean_{}, stddev_{};
        std::shared_ptr<const SafetensorsCheckpoint> checkpoint_;
        std::shared_ptr<const GgufFile> gguf_;
        VisionInfo info_;
        size_t bytes_ = 0;
    };

    static bool has_embedded_vision(const std::string& path);
    static WeightPlan plan_weights(const std::string& path);
    static size_t planned_weight_bytes(const std::string& path);
    VisionEncoder(CudaContext& ctx, const std::string& path, int text_hidden_size,
                  size_t planned_device_bytes = 0, size_t generation_reserve_bytes = 0);
    VisionEncoder(CudaContext& ctx, const WeightPlan& plan, int text_hidden_size,
                  size_t generation_reserve_bytes = 0);
    // Stream vision weights layer-by-layer through CudaContext::scratch_arena() on demand
    // (0 bytes permanent VRAM, zero model reload and zero prefix-cache eviction on image input).
    static std::unique_ptr<VisionEncoder> create_streamed(CudaContext& ctx, const WeightPlan& plan,
                                                          int text_hidden_size);
    ~VisionEncoder();
    VisionEmbedding encode(CudaContext& ctx, const Image& image, int max_tokens,
                           size_t generation_reserve_bytes = 0, CachedVisionImage* cache = nullptr) const;
    const VisionInfo& info() const;
    bool is_streamed() const;

private:
    VisionEncoder(CudaContext& ctx, const WeightPlan& plan, int text_hidden_size,
                  size_t planned_device_bytes, size_t generation_reserve_bytes, bool streamed = false);
    struct Weights;
    std::unique_ptr<Weights> weights_;
};

struct VisionPrompt {
    std::vector<int32_t> tokens;
    std::vector<VisionEmbedding> images;
    std::vector<InputEmbedding> inputs_embeds;
};

VisionPrompt encode_vision_prompt(CudaContext& ctx, const VisionEncoder& encoder, const BpeTokenizer& tokenizer,
                                   std::string_view text, std::span<const Image* const> images, int context,
                                   size_t generation_reserve_bytes = 0, FusionModel* owner = nullptr);
VisionPrompt encode_vision_prompt(CudaContext& ctx, const VisionEncoder& encoder, const BpeTokenizer& tokenizer,
                                   std::string_view text, std::span<const Image* const> images,
                                   std::span<const size_t> offsets, int context, size_t generation_reserve_bytes = 0,
                                   std::span<CachedVisionImage> cache = {}, FusionModel* owner = nullptr);
#endif

#ifdef FUSIONRT_ENABLE_VULKAN
class VkContext;

class VulkanVisionEncoder {
public:
    VulkanVisionEncoder(VkContext& ctx, const std::string& path, int text_hidden_size);
    ~VulkanVisionEncoder();
    HostTensor encode(VkContext& ctx, const Image& image, int max_tokens) const;
    const VisionInfo& info() const;

private:
    struct Weights;
    std::unique_ptr<Weights> weights_;
};

struct VulkanVisionPrompt {
    std::vector<int32_t> tokens;
    std::vector<InputEmbedding> inputs_embeds;
};

VulkanVisionPrompt encode_vision_prompt_vulkan(VkContext& ctx, const VulkanVisionEncoder& encoder,
    const BpeTokenizer& tokenizer, std::string_view text, std::span<const Image* const> images,
    std::span<const size_t> offsets, int context);

inline VulkanVisionPrompt encode_vision_prompt_vulkan(VkContext& ctx, const VulkanVisionEncoder& encoder,
    const BpeTokenizer& tokenizer, std::string_view text, std::span<const Image* const> images, int context) {
    std::vector<size_t> offsets;
    for (size_t pos = text.find(image_placeholder); pos != text.npos;
         pos = text.find(image_placeholder, pos + image_placeholder.size())) offsets.push_back(pos);
    return encode_vision_prompt_vulkan(ctx, encoder, tokenizer, text, images, offsets, context);
}
#endif

}  // namespace fusionrt
