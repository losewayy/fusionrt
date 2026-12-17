#include "moe_prefetch.h"

#include <algorithm>
#include <fstream>
#include <sstream>

namespace fusionrt {

MoePrefetchPredictor::MoePrefetchPredictor(std::span<const int> experts, uint64_t model_key)
    : experts_(experts.begin(), experts.end()), edges_(experts.size()), model_key_(model_key) {
    // Allocate distance-1 edges across all layers before distance-2 edges so
    // deep layers on large-expert models are never starved of prefetch tables.
    size_t available_rows = (16u << 20) / sizeof(Row);
    for (size_t edge = 0; edge < 2; ++edge) {
        for (size_t layer = 0; layer + edge + 1 < experts.size(); ++layer) {
            const int count = experts[layer];
            const int target = experts[layer + edge + 1];
            if (count <= 0 || target <= 0 || target >= UINT16_MAX ||
                static_cast<size_t>(count) > available_rows) continue;
            edges_[layer][edge].resize(count);
            available_rows -= count;
        }
    }
}

void MoePrefetchPredictor::observe(int target, int distance, std::span<const int32_t> from,
                                   std::span<const int32_t> to, int rows, int from_k, int to_k) {
    const int source = target - distance;
    if (source < 0 || distance < 1 || distance > 2 || target >= static_cast<int>(experts_.size()) ||
        rows <= 0 || from_k <= 0 || to_k <= 0 || from.size() != static_cast<size_t>(rows) * from_k ||
        to.size() != static_cast<size_t>(rows) * to_k) return;
    auto& edge = edges_[source][distance - 1];
    for (int row = 0; row < rows; ++row) {
        for (const int id : from.subspan(static_cast<size_t>(row) * from_k, from_k)) {
            if (id < 0 || static_cast<size_t>(id) >= edge.size()) continue;
            auto& counts = edge[id];
            if (counts.samples == 256) {
                counts.samples /= 2;
                for (auto& entry : counts.entries) entry.count /= 2;
            }
            ++counts.samples;
            for (const int expert : to.subspan(static_cast<size_t>(row) * to_k, to_k)) {
                if (expert < 0 || expert >= experts_[target]) continue;
                auto* least = &counts.entries.front();
                auto* match = static_cast<Entry*>(nullptr);
                for (auto& entry : counts.entries) {
                    if (entry.expert == expert) {
                        match = &entry;
                        break;
                    }
                    if (entry.count < least->count) least = &entry;
                }
                if (match) {
                    ++match->count;
                } else if (!least->count) {
                    *least = {static_cast<uint16_t>(expert), 1};
                } else {
                    // Misra–Gries counts underestimate support rather than inventing confidence.
                    for (auto& entry : counts.entries) --entry.count;
                }
            }
        }
    }
}

int MoePrefetchPredictor::predict(int source, int distance, std::span<const int32_t> routes,
                                  std::span<const int32_t> resident, std::span<Candidate> out) const {
    if (source < 0 || distance < 1 || distance > 2 ||
        source + distance >= static_cast<int>(experts_.size()) || out.empty()) return 0;
    const auto& edge = edges_[source][distance - 1];
    int size = 0;
    for (const int id : routes) {
        if (id < 0 || static_cast<size_t>(id) >= edge.size()) continue;
        const auto& row = edge[id];
        if (row.samples < 4) continue;
        for (const auto& entry : row.entries) {
            if (entry.count < 3 || entry.expert >= resident.size() || resident[entry.expert] >= 0) continue;
            const float confidence = static_cast<float>(entry.count) / (row.samples + 2);
            auto candidates = out.first(size);
            const auto existing = std::ranges::find(candidates, entry.expert, &Candidate::expert);
            if (existing != candidates.end()) {
                existing->confidence = std::max(existing->confidence, confidence);
            } else if (static_cast<size_t>(size) < out.size()) {
                out[size++] = {entry.expert, confidence};
            } else {
                const auto lowest = std::ranges::min_element(candidates, {}, &Candidate::confidence);
                if (confidence > lowest->confidence) *lowest = {entry.expert, confidence};
            }
        }
    }
    std::ranges::sort(out.first(size), std::greater{}, &Candidate::confidence);
    return size;
}

std::string MoePrefetchPredictor::fprof_section() const {
    std::ostringstream rows;
    rows << "prefetch-v1 " << model_key_ << ' ' << experts_.size() << '\n';
    for (size_t source = 0; source < edges_.size(); ++source) {
        for (size_t edge = 0; edge < 2; ++edge) {
            for (size_t id = 0; id < edges_[source][edge].size(); ++id) {
                const auto& row = edges_[source][edge][id];
                if (!row.samples) continue;
                rows << "prefetch-row " << source << ' ' << edge << ' ' << id << ' ' << row.samples;
                for (const auto& entry : row.entries) {
                    if (entry.count) rows << ' ' << entry.expert << ' ' << entry.count;
                }
                rows << '\n';
            }
        }
    }
    return std::move(rows).str();
}

bool MoePrefetchPredictor::load(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    std::string line;
    if (!std::getline(input, line) || !line.starts_with("FUSIONRT-FPROF ")) return false;
    MoePrefetchPredictor next(experts_, model_key_);
    bool found = false;
    while (std::getline(input, line)) {
        std::istringstream row(line);
        std::string key;
        row >> key;
        if (key == "heat") break;
        if (key == "prefetch-v1") {
            uint64_t model = 0;
            size_t layers = 0;
            if (found || !(row >> model >> layers) || model != model_key_ || layers != experts_.size()) return false;
            found = true;
        } else if (key == "prefetch-row") {
            size_t source = 0, edge = 0, expert = 0;
            unsigned samples = 0;
            if (!found || !(row >> source >> edge >> expert >> samples) || source >= edges_.size() || edge >= 2 ||
                expert >= next.edges_[source][edge].size() || !samples || samples > 256) return false;
            auto& value = next.edges_[source][edge][expert];
            if (value.samples) return false;
            value.samples = static_cast<uint16_t>(samples);
            size_t entries = 0;
            unsigned id = 0, count = 0;
            while (row >> id) {
                if (!(row >> count) || entries == value.entries.size() || id >= static_cast<unsigned>(experts_[source + edge + 1]) ||
                    !count || count > samples) return false;
                value.entries[entries++] = {static_cast<uint16_t>(id), static_cast<uint16_t>(count)};
            }
            if (!row.eof()) return false;
        }
    }
    if (found) edges_.swap(next.edges_);
    return found;
}

}  // namespace fusionrt
