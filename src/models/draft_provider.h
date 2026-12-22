#pragma once

#include "fusionrt/sampler.h"
#include "fusionrt/tensor.h"
#include <functional>

namespace fusionrt {

class CudaContext;
struct CudaPrefixImage;
struct DraftPhaseProfile;

// Optional independent work on the target stream. A provider may submit it
// once on the calling thread during propose(); the caller drains any remainder.
struct DraftCommit {
    size_t scratch_bytes = 0;
    std::function<void()> submit;
};

struct DraftToken {
    int32_t id;
    // Actual conditional proposal probabilities, sorted by token ID for verification.
    Sampler::Distribution probabilities;
    float confidence = 1.f;  // Shortlist posterior (unscaled T=1), not the greedy sampling probability.
    // Optional pre-softmax top-k candidate scores/ids for online draft temperature calibration.
    std::vector<float> topk_vals;
    std::vector<int32_t> topk_ids;
    // True only for width predictors independent of all draws in this block.
    bool pre_sample_confidence = false;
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
    virtual int window_size() const { return 0; }
    virtual int visible_window_tokens() const = 0;
    // Align draft frontier with a cached target prefix; returns true if exact
    // sliding-window conditioning KV was preserved, false if soft-reanchored.
    virtual bool rewind_to(std::span<const int32_t> prefix_tokens,
                           std::span<const CudaPrefixImage> images = {}) = 0;
    // Advance frontier past prefill tokens that lie strictly outside window_size().
    virtual void skip_prefill(int position, int rows, std::span<const int32_t> tokens = {}) {
        (void)position;
        (void)rows;
        (void)tokens;
    }
    virtual DraftObservation observe(CudaContext&, int position, int rows) = 0;
    virtual void commit(CudaContext&, int position, int rows, std::span<const int32_t> tokens = {}) = 0;
    virtual std::vector<DraftToken> propose(CudaContext&, int32_t anchor, int position,
                                           int limit, float temperature, std::mt19937_64&,
                                           const DraftCommit* pending = nullptr,
                                           int top_k = 0, float top_p = 1.0f,
                                           float min_p = 0.0f, float presence_penalty = 0.0f,
                                           const uint8_t* presence_mask = nullptr,
                                           float repeat_penalty = 1.0f,
                                           std::span<const int32_t> repeat_history = {},
                                           DraftPhaseProfile* phases = nullptr) = 0;
};

}  // namespace fusionrt
