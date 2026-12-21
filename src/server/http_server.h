#pragma once

#include "fusionrt/server.h"
#include "fusionrt/vision.h"
#include "fusionrt/json.h"

namespace fusionrt::http {

struct ServePrompt {
    std::vector<int32_t> tokens;
    std::vector<InputEmbedding> inputs_embeds;
#ifdef FUSIONRT_ENABLE_CUDA
    std::vector<VisionEmbedding> cuda_images;
#endif
};

// Internal seam shared by the production backends and the GPU-free HTTP tests.
struct ServeBackend {
    const char* backend_name;
    std::string device_name;
    int max_context;
    std::function<int()> active_max_context;
    int diffusion_block = 0;
    int slots = 1;
    std::function<void(const std::vector<int32_t>&, int, GenerationStats&, const GenerationOptions&)> generate;
    std::function<GenerationStep(const std::vector<int32_t>&, int, GenerationStats&, GenerationOptions)> begin;
    std::function<void(std::span<GenerationBatchItem* const>)> decode_round;
    std::function<ServePrompt(std::string_view, std::span<const Image* const>, std::span<const size_t>, int)> encode_vision;
    std::optional<VisionInfo> vision_info;
    std::function<void(int)> validate_capacity;
    std::function<void()> reset_state;
    std::function<JsonObject()> health;
    std::function<void(JsonObject&)> live_health_overlay;
    std::function<JsonObject()> request_warmup;
    std::function<void()> on_turn_complete;
    std::function<bool()> ensure_loaded;
    std::function<bool()> sleep_idle;
    std::function<bool()> unload_idle;
    std::function<ServeLifecycleState()> lifecycle_state;
    std::function<ServeSpeculation()> active_speculation;
    std::function<int()> resident_experts;
    int dashboard_port = 0;
    ServeBehaviorDefaults behavior;
};

void serve_backend_http(const ServeBackend&, const HybridModelConfig&, const BpeTokenizer&, const std::string& model,
                        const std::string& host, int port, std::span<const Image> preset_images,
                        const ServeSpeculation&, std::stop_token shutdown, const std::function<void(int)>& on_listen = {},
                        ServeIdlePolicy idle = {});

#ifdef FUSIONRT_ENABLE_CUDA
void serve_cuda_http(CudaContext&, FusionModel&, const BpeTokenizer&, const std::string& model_name,
                     const std::string& host, int port, std::optional<bool> graph, const VisionEncoder*,
                     std::span<const Image> preset_images, ServeSpeculation, std::stop_token shutdown,
                     bool block_diffusion, CudaServeLifecycle, const std::function<void(int)>& on_listen);
#endif

}  // namespace fusionrt::http
