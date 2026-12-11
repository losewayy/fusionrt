#pragma once

#include "dflash2_weights.h"
#include "draft_provider.h"

namespace fusionrt {

// Every row represents a noisy position of the same draft block. It provides the
// target head's top-k candidates and the draft's projected state at that position.
struct DFlash2Candidates {
    std::span<const int32_t> ids;
    std::span<const float> unary;
    std::span<const float> projected;
};

std::vector<DraftToken> select_dflash2_path(const DFlash2Weights&, DFlash2Candidates,
                                           int32_t anchor, float temperature, std::mt19937_64&);

}  // namespace fusionrt
