#include "block_diffusion.h"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace fusionrt {

DiffusionTransfer transfer_diffusion_candidates(std::span<int32_t> block, int32_t mask,
                                                std::span<const DiffusionCandidate> candidates, float threshold) {
    if (block.size() != candidates.size() || !(threshold >= 0 && threshold <= 1))
        throw std::invalid_argument("Invalid block diffusion candidates");

    size_t best = block.size();
    for (size_t i = 0; i < block.size(); ++i) {
        if (block[i] != mask) continue;
        const auto& c = candidates[i];
        if (c.token < 0 || c.token == mask || !(c.confidence >= 0 && c.confidence <= 1))
            throw std::invalid_argument("Invalid pending block diffusion candidate");
        if (best == block.size() || c.confidence > candidates[best].confidence) best = i;
    }

    DiffusionTransfer transfer;
    for (size_t i = 0; i < block.size(); ++i) {
        if (block[i] != mask || candidates[i].confidence <= threshold) continue;
        block[i] = candidates[i].token;
        ++transfer.confident;
    }
    if (!transfer.confident && best != block.size()) {
        block[best] = candidates[best].token;
        transfer.fallback = true;
    }
    return transfer;
}

float diffusion_candidate_probability(std::span<const float> logits, int32_t candidate, float peak) {
    const float score = logits[candidate];
    if (peak == std::numeric_limits<float>::infinity()) {
        int infinities = 0;
        for (const float logit : logits) infinities += logit == peak;
        return score == peak ? 1.0f / infinities : 0.0f;
    }
    float total = 0.0f;
    for (const float logit : logits)
        if (!std::isnan(logit)) total += std::exp(logit - peak);
    return std::exp(score - peak) / total;
}

}  // namespace fusionrt
