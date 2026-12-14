#include "dflash2_selector.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace fusionrt {

std::vector<DraftToken> select_dflash2_path(const DFlash2Weights& weights, DFlash2Candidates candidates,
                                           int32_t anchor, float temperature, std::mt19937_64& rng) {
    const auto& g = weights.geometry;
    if (g.selector_top_k <= 0 || g.selector_rank <= 0)
        throw std::invalid_argument("Invalid DFlash 2 selector geometry");
    const size_t k = g.selector_top_k;
    const size_t rank = g.selector_rank;
    const size_t rows = candidates.ids.size() / k;
    if (anchor < 0 || anchor >= g.vocab || rows >= static_cast<size_t>(g.width) ||
        rows * k != candidates.ids.size() || candidates.unary.size() != rows * k ||
        candidates.projected.size() != rows * rank || !std::isfinite(temperature) || temperature < 0)
        throw std::invalid_argument("Invalid DFlash 2 candidate frame");

    const auto* predecessor = weights.predecessor_codebook.data<uint16_t>();
    const auto* successor = weights.successor_codebook.data<uint16_t>();
    std::vector<float> previous(rank);
    std::vector<DraftToken> result;
    result.reserve(rows);
    for (size_t row = 0; row < rows; ++row) {
        const auto* a = predecessor + static_cast<size_t>(anchor) * rank;
        const auto projected = candidates.projected.subspan(row * rank, rank);
        for (size_t i = 0; i < rank; ++i) previous[i] = bf16_to_fp32(a[i]) * projected[i];

        Sampler::Distribution distribution;
        distribution.reserve(k);
        for (size_t col = 0; col < k; ++col) {
            const size_t offset = row * k + col;
            const int32_t id = candidates.ids[offset];
            if (id < 0 || id >= g.vocab) throw std::runtime_error("DFlash 2 produced an invalid candidate ID");
            const auto* b = successor + static_cast<size_t>(id) * rank;
            float score = 0.0f;
            for (size_t i = 0; i < rank; ++i) score += previous[i] * bf16_to_fp32(b[i]);
            score += candidates.unary[offset];
            if (!std::isfinite(score)) throw std::runtime_error("DFlash 2 produced a nonfinite candidate score");
            distribution.emplace_back(score, id);
        }

        const auto best = std::max_element(distribution.begin(), distribution.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        if (temperature == 0) {
            double mass = 0.0;
            for (const auto& candidate : distribution) mass += std::exp(candidate.first - best->first);
            anchor = best->second;
            result.push_back({anchor, {{1.0, anchor}}, static_cast<float>(1.0 / mass)});
            continue;
        }

        const double best_score = best->first;
        double total = 0.0;
        for (auto& [probability, id] : distribution) {
            probability = std::exp((probability - best_score) / temperature);
            total += probability;
        }
        for (auto& [probability, id] : distribution) probability /= total;
        anchor = Sampler::draw(distribution, rng);
        std::sort(distribution.begin(), distribution.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
        result.push_back({anchor, std::move(distribution), static_cast<float>(1.0 / total)});
    }
    return result;
}

}  // namespace fusionrt
