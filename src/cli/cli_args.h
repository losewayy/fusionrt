#pragma once

#include "../core/spec_cost.h"

#include <charconv>
#include <cmath>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fusionrt::cli {

template <typename T = int>
T parse_integer(std::string_view option, std::string_view value) {
    T number{};
    const auto* end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, number);
    if (result.ec != std::errc{} || result.ptr != end)
        throw std::invalid_argument("Invalid integer for " + std::string(option));
    return number;
}

// Placement stores the user's unit count in an int. A reserve must also
// be representable in bytes; actual availability is checked at placement.
template <size_t BytesPerUnit>
int parse_memory_units(std::string_view option, std::string_view value) {
    static_assert(BytesPerUnit > 0);
    const int units = parse_integer(option, value);
    if (units < 0 || static_cast<size_t>(units) > std::numeric_limits<size_t>::max() / BytesPerUnit)
        throw std::invalid_argument("Invalid memory size for " + std::string(option));
    return units;
}

struct SpeculativeArgs {
    int ngram = 0;
    bool ngram_set = false;
    std::vector<std::filesystem::path> corpus_paths;
    std::string draft_path;
    std::string mtp_model;
    int draft_tokens = 4;
    bool draft_tokens_set = false;
    bool mtp = false;
    float p_min = 0.1f;
    bool p_min_set = false;

    bool parse(std::string_view option, std::string_view value) {
        if (option == "--spec-ngram") {
            ngram = parse_integer(option, value);
            ngram_set = true;
        }
        else if (option == "--draft-model") draft_path = value;
        else if (option == "--mtp-model") { mtp_model = value; mtp = true; }
        else if (option == "--draft-tokens") {
            if (value == "auto") draft_tokens = 0;
            else {
                draft_tokens = parse_integer(option, value);
                if (draft_tokens <= 0) throw std::invalid_argument("Expected --draft-tokens > 0 or auto");
            }
            draft_tokens_set = true;
        } else if (option == "--spec-p-min") {
            const auto* end = value.data() + value.size();
            const auto result = std::from_chars(value.data(), end, p_min);
            if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(p_min) || p_min < 0 || p_min > 1)
                throw std::invalid_argument("--spec-p-min must be a number in [0, 1]");
            p_min_set = true;
        } else return false;
        return true;
    }

    bool enabled() const { return ngram > 0 || !draft_path.empty() || mtp; }

    void add_corpus(std::string_view value) {
        if (value.empty()) throw std::invalid_argument("Expected --spec-corpus <file-or-dir>");
        corpus_paths.emplace_back(std::u8string(value.begin(), value.end()));
    }

    void validate(bool has_target) const {
        if (p_min_set && !mtp) throw std::invalid_argument("--spec-p-min requires --spec-mtp");
        if (ngram < 0 || ngram > SamDraftGate::max_draft)
            throw std::invalid_argument("Expected --spec-ngram in [0, " +
                                        std::to_string(SamDraftGate::max_draft) + "] (0 disables SAM)");
        if (draft_tokens < 0 || (draft_tokens == 0 && !mtp) || (draft_tokens_set && draft_path.empty() && !mtp))
            throw std::invalid_argument("Expected --draft-tokens > 0 with --draft-model or --spec-mtp (auto requires --spec-mtp)");
        if (mtp && (!has_target || ngram > 0 || !draft_path.empty()))
            throw std::invalid_argument("--spec-mtp requires a target model and excludes --spec-ngram and --draft-model");
        if (!draft_path.empty()) {
            auto ext = std::filesystem::path(std::u8string(draft_path.begin(), draft_path.end())).extension().u8string();
            std::string ext_lower(ext.begin(), ext.end());
            for (char& c : ext_lower) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (!has_target || ngram > 0 || ext_lower != ".gguf")
                throw std::invalid_argument("--draft-model requires a GGUF draft, a target model, and no --spec-ngram");
        }
    }
};

}  // namespace fusionrt::cli
