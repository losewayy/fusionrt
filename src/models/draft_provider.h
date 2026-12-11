#pragma once

#include "fusionrt/sampler.h"
#include "fusionrt/tensor.h"

namespace fusionrt {

class CudaContext;

struct DraftToken {
    int32_t id;
    // Actual conditional proposal probabilities, sorted by token ID for verification.
    Sampler::Distribution probabilities;
};

struct DraftObservation {
    std::span<const int> after_layers;
    Tensor features; // [rows, taps * hidden]; provider-owned frame, overwritten each round.
    int skip_rows = 0;
};

// Persistent or request-local draft state. The verifier chooses the committed frontier.
class DraftProvider {
public:
    virtual ~DraftProvider() = default;
    virtual int proposal_capacity() const = 0;
    // Align draft frontier with a cached target prefix; returns true if exact
    // sliding-window conditioning KV was preserved, false if soft-reanchored.
    virtual bool rewind_to(std::span<const int32_t> prefix_tokens) = 0;
    virtual DraftObservation observe(CudaContext&, int position, int rows) = 0;
    virtual void commit(CudaContext&, int position, int rows, std::span<const int32_t> tokens = {}) = 0;
    virtual std::vector<DraftToken> propose(CudaContext&, int32_t anchor, int position,
                                           int limit, float temperature, std::mt19937_64&) = 0;
};

}  // namespace fusionrt
