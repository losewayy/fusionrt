#pragma once

#ifdef FUSIONRT_ENABLE_CUDA
#include "test_temp_directory.h"
#include "../src/core/global_expert_arena.h"
#include "fusionrt/models.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fusionrt::test {

inline void test_static_moe_heat(CudaContext& ctx, const std::string& path, int layers, int experts,
                                 const std::vector<int32_t>& prompt, const std::vector<int32_t>& expected) {
    if (expected.size() != prompt.size() + 8) throw std::runtime_error("Incomplete static MoE reference");
    const TestTempDirectory dir("static-heat");
    const auto profile = dir.dir / "prior.fprof";
    const auto utf8 = profile.u8string();
    HybridModelConfig ranked;
    ranked.moe.heat_profile.assign(utf8.begin(), utf8.end());
    const auto load = [&](const HybridModelConfig& config, int resident, bool mapped) {
        FusionModel model(config);
        model.set_moe_gpu_experts(resident);
        std::string error;
        if (!model.load_gguf(ctx, path, &error, 64, true)) throw std::runtime_error(error);
        const auto report = model.cuda_placement();
        if (!report || report->gpu_resident_experts != layers * resident ||
            model.moe_layers().size() != static_cast<size_t>(layers))
            throw std::runtime_error("Static MoE heat changed resident counts");
        for (const auto& layer : model.moe_layers()) {
            if (layer.global_pool || layer.dynamic_cache || layer.cfg.dynamic_cache)
                throw std::runtime_error("A heat prior must not turn on dynamic placement");
            if (!mapped) {
                if (!layer.expert_to_slot.empty() || layer.d_expert_to_slot.data)
                    throw std::runtime_error("Unexpected static MoE slot map");
                continue;
            }
            if (layer.expert_to_slot.size() != static_cast<size_t>(experts) || layer.expert_to_slot.back() != 0 ||
                layer.d_expert_to_slot.nbytes() != experts * sizeof(int32_t))
                throw std::runtime_error("Static heat prior did not rank the hottest expert first");
            const auto device_map = ctx.download(layer.d_expert_to_slot);
            if (!std::equal(layer.expert_to_slot.begin(), layer.expert_to_slot.end(), device_map.data<int32_t>()))
                throw std::runtime_error("Static MoE slot map differs between CPU and GPU");
        }
        if (model.generate_cuda(ctx, prompt, 8, true, true) != expected)
            throw std::runtime_error("Static heat prior changed greedy tokens");
        return report->required_device_bytes;
    };
    const auto partial_bytes = load({}, 2, false);
    if (load(ranked, 2, false) != partial_bytes)
        throw std::runtime_error("Missing heat prior changed static MoE budget");

    {
        std::ofstream invalid(profile);
        invalid << "invalid heat prior";
        if (!invalid) throw std::runtime_error("Cannot write invalid heat fixture");
    }
    if (load(ranked, 2, false) != partial_bytes)
        throw std::runtime_error("Malformed heat prior changed static MoE budget");

    GlobalExpertArena::Config cfg{};
    cfg.num_layers = layers;
    cfg.experts_per_layer = experts;
    cfg.l1_slots = 2 * layers;
    GlobalExpertArena prior(cfg);
    std::vector<double> heat(experts);
    heat.back() = 1.0;
    for (int i = 0; i < layers; ++i) prior.set_heat(i, heat);
    if (!prior.save_fprof(profile)) throw std::runtime_error("Cannot create MoE heat fixture");
    const auto map_bytes = (experts * sizeof(int32_t) + 255) & ~size_t{255};
    for (const int resident : {0, 2, experts}) {
        const auto plain = resident == 2 ? partial_bytes : load({}, resident, false);
        const auto with_heat = load(ranked, resident, resident != 0);
        if (with_heat != plain + (resident ? layers * map_bytes : 0))
            throw std::runtime_error("Static MoE budget must include exactly the uploaded slot maps");
    }
}

}  // namespace fusionrt::test
#endif
