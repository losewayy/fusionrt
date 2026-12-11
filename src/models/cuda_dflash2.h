#pragma once

#include "dflash2_weights.h"
#include "draft_provider.h"

namespace fusionrt {

class CudaModelWeights;

size_t dflash2_attachment_bytes(const std::string& checkpoint);
std::unique_ptr<DraftProvider> create_dflash2_provider(CudaContext&, DFlash2Weights,
                                                       const CudaModelWeights& target);

}  // namespace fusionrt
