#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace fusionrt {

// Bounded, row-aligned routing co-occurrence. Layer indices are in trunk order.
class MoePrefetchPredictor {
public:
    struct Candidate {
        int expert = -1;
        float confidence = 0;
    };

    MoePrefetchPredictor(std::span<const int> experts, uint64_t model_key);
    void observe(int target, int distance, std::span<const int32_t> from,
                 std::span<const int32_t> to, int rows, int from_k, int to_k);
    int predict(int source, int distance, std::span<const int32_t> routes,
                std::span<const int32_t> resident, std::span<Candidate> out) const;
    bool load(const std::filesystem::path& path);
    std::string fprof_section() const;

private:
    static constexpr int entries_per_row = 24;
    struct Entry {
        uint16_t expert = UINT16_MAX;
        uint16_t count = 0;
    };
    struct Row {
        uint16_t samples = 0;
        std::array<Entry, entries_per_row> entries{};
    };
    std::vector<int> experts_;
    std::vector<std::array<std::vector<Row>, 2>> edges_;
    uint64_t model_key_ = 0;
};

}  // namespace fusionrt
