#pragma once

#include <algorithm>

#include "dflash2_weights.h"
#include "draft_provider.h"

namespace fusionrt {

class CudaModelWeights;

// Compute updated DFlash 2 context ring start after committing rows at [position, new_frontier).
// Only advance ring_start to (position + skipped_rows) when rows were actually skipped; on normal
// decode commits (skipped_rows == 0), preserve the existing context window back to new_frontier - window.
inline int advance_dflash2_ring_start(int ring_start, int position, int skipped_rows, int new_frontier, int window) {
    if (skipped_rows > 0) {
        ring_start = std::max(ring_start, position + skipped_rows);
    }
    return std::max(ring_start, new_frontier - window);
}

size_t dflash2_attachment_bytes(const std::string& checkpoint);
std::unique_ptr<DraftProvider> create_dflash2_provider(CudaContext&, DFlash2Weights,
                                                       const CudaModelWeights& target);

}  // namespace fusionrt
