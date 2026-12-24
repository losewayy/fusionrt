#pragma once

#include "fusionrt/models.h"
#include "fusionrt/tokenizer.h"
#include "fusionrt/image.h"
#include <functional>
#include <optional>
#include <stop_token>
#include <string_view>

namespace fusionrt {

enum class ServeLifecycleState { Ready, Sleeping, Unloaded };

inline const char* lifecycle_state_name(ServeLifecycleState state) {
    switch (state) {
        case ServeLifecycleState::Ready: return "ready";
        case ServeLifecycleState::Sleeping: return "sleeping";
        case ServeLifecycleState::Unloaded: return "unloaded";
    }
    return "unknown";
}

struct ServeIdlePolicy {
    double sleep_seconds = 0.0;
    double unload_seconds = 0.0;
};

struct ServeBehaviorDefaults {
    std::optional<float> temperature, top_p, min_p, repeat_penalty, presence_penalty;
    std::optional<int> top_k;
    std::string reasoning_effort;
    std::optional<bool> enable_thinking;
    // Identical consecutive token loop guard (0 disables).
    int max_identical_token_run = 256;

    bool has_sampling_override() const {
        return temperature || top_p || min_p || repeat_penalty || presence_penalty || top_k;
    }
};

struct ServeSpeculation {
    int ngram = 0;
    FusionModel* draft = nullptr;
    int draft_tokens = 4;
    bool mtp = false;
    float p_min = 0.1f;
    bool auto_draft_tokens = false;
    std::shared_ptr<const SamDraftIndex> spec_corpus;
    std::string dflash2_checkpoint;
    std::optional<bool> adaptive_draft = std::nullopt;
    std::optional<bool> dflash2_pin_graph = std::nullopt;

    const char* mode() const {
        return !dflash2_checkpoint.empty() ? "dflash2" : mtp ? "mtp" : draft ? "draft" : ngram > 0 ? "ngram" : "none";
    }
    bool enabled() const { return !dflash2_checkpoint.empty() || mtp || draft || ngram > 0; }

    // Feature drafts see the image-conditioned target activations. A separate
    // text model and token lookup only see placeholders.
    static bool supports_images(bool native_mtp, std::string_view dflash2) {
        return native_mtp || !dflash2.empty();
    }
    bool supports_images() const { return supports_images(mtp, dflash2_checkpoint); }

    GenerationOptions for_inputs(std::span<const InputEmbedding> embeds) const {
        GenerationOptions options;
        options.inputs_embeds = embeds;
        options.spec_mtp = mtp;
        if (embeds.empty() || supports_images()) {
            options.draft_tokens = draft_tokens;
            options.auto_draft_tokens = auto_draft_tokens;
            options.spec_p_min = p_min;
            options.dflash2_checkpoint = dflash2_checkpoint;
            options.adaptive_draft = adaptive_draft;
            options.dflash2_pin_graph = dflash2_pin_graph;
        }
        if (embeds.empty()) {
            options.spec_ngram = ngram;
            if (ngram > 0 || mtp || !dflash2_checkpoint.empty()) options.spec_corpus = spec_corpus;
            options.draft_model = draft;
        }
        return options;
    }
};

#ifdef FUSIONRT_ENABLE_CUDA
struct VisionInfo;
class VisionEncoder;
struct CudaServeLifecycle {
    ServeIdlePolicy idle;
    std::function<void()> on_load;
    std::function<void()> on_unload;
    std::function<void()> on_turn_complete;
    std::function<const VisionEncoder*()> vision;
    std::function<FusionModel*()> draft;
    std::function<bool()> has_vision;
    int dashboard_port = 0;
    ServeBehaviorDefaults behavior;
    const VisionInfo* vision_info = nullptr;
};
void serve_http(CudaContext& ctx, FusionModel& model, const BpeTokenizer& tokenizer,
                const std::string& model_name, const std::string& host, int port, std::optional<bool> graph,
                const VisionEncoder* vision = nullptr, std::span<const Image> preset_images = {},
                ServeSpeculation speculation = {}, std::stop_token shutdown = {}, bool block_diffusion = false,
                CudaServeLifecycle lifecycle = {});
#endif

#ifdef FUSIONRT_ENABLE_VULKAN
class VkContext;
class VulkanVisionEncoder;
void serve_http(VkContext& ctx, FusionModel& model, const BpeTokenizer& tokenizer,
                const std::string& model_name, const std::string& host, int port,
                const VulkanVisionEncoder* vision = nullptr, std::span<const Image> preset_images = {},
                ServeSpeculation speculation = {}, std::stop_token shutdown = {}, int dashboard_port = 0,
                ServeBehaviorDefaults behavior = {});
#endif

}  // namespace fusionrt
