#pragma once

#include "fusionrt/sampler.h"

namespace fusionrt {

class CpuWorkers;

// An empty map means one logit per target token. Negative entries are unused shortlist slots.
Sampler::Distribution distribution_for_rows(const float* logits, int vocab, std::span<const int32_t> row_ids,
                                          const std::vector<int32_t>& history, std::span<const int32_t> proposed,
                                          const SamplingParams& params);

// Row i conditions on history followed by the first i proposals. Only
// distribution preparation is independent; the verifier owns all RNG draws.
std::vector<Sampler::Distribution> verification_distributions(
    CpuWorkers& workers, std::span<const float> logits, int vocab, const std::vector<int32_t>& history,
    std::span<const int32_t> proposed, const SamplingParams& params, int32_t forced_bonus = -1);

// Rows have already been adjusted for history. Draws follow input order.
std::vector<int32_t> sample_independent_rows(CpuWorkers&, std::span<const float* const> rows,
                                              int vocab, const SamplingParams&, std::mt19937_64&);

}  // namespace fusionrt
