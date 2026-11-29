#pragma once

#include <cstdint>
#include <span>

namespace fusionrt {

struct DiffusionCandidate {
    int32_t token = -1;
    float confidence = 0.0f;
};

struct DiffusionTransfer {
    int confident = 0;
    bool fallback = false;
};

// Filled slots are immutable. If no pending candidate clears the threshold, take
// the most confident unresolved slot (first position wins ties).
DiffusionTransfer transfer_diffusion_candidates(std::span<int32_t> block, int32_t mask,
                                                std::span<const DiffusionCandidate>, float threshold);
float diffusion_candidate_probability(std::span<const float> logits, int32_t candidate, float peak);

}  // namespace fusionrt
