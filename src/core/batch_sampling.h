#pragma once

#include "fusionrt/sampler.h"

namespace fusionrt {

class CpuWorkers;

// Rows have already been adjusted for history. Draws follow input order.
std::vector<int32_t> sample_independent_rows(CpuWorkers&, std::span<const float* const> rows,
                                              int vocab, const SamplingParams&, std::mt19937_64&);

}  // namespace fusionrt
