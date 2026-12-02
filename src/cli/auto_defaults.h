#pragma once

#include "fusionrt/gguf.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace fusionrt::cli {

inline std::string to_lower_ascii(std::string_view input) {
    std::string out(input.size(), '\0');
    std::transform(input.begin(), input.end(), out.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return out;
}

inline std::filesystem::path utf8_fs_path(std::string_view path) {
    return std::filesystem::path(std::u8string(path.begin(), path.end()));
}

inline std::string fs_path_to_utf8(const std::filesystem::path& path) {
    const auto u8 = path.u8string();
    return std::string(u8.begin(), u8.end());
}

// Discover a default hardware profile when --profile is omitted and FUSIONRT_DEVICE_PROFILE is unset.
inline std::string discover_default_profile(const char* argv0 = nullptr) {
    if (const char* env = std::getenv("FUSIONRT_DEVICE_PROFILE"); env && *env) return {};
    std::error_code ec;
    std::vector<std::filesystem::path> candidates;
    candidates.emplace_back("device_profile.json");
    if (argv0 && *argv0) {
        const auto exe_dir = utf8_fs_path(argv0).parent_path();
        if (!exe_dir.empty()) candidates.push_back(exe_dir / "device_profile.json");
    }
    const char* home = std::getenv("USERPROFILE");
    if (!home || !*home) home = std::getenv("HOME");
    if (home && *home) {
        candidates.push_back(utf8_fs_path(home) / ".fusionrt" / "device_profile.json");
    }
    for (const auto& candidate : candidates) {
        if (std::filesystem::is_regular_file(candidate, ec) && !ec) {
            return fs_path_to_utf8(candidate);
        }
        ec.clear();
    }
    return {};
}

// Peek GGUF header metadata to check whether the checkpoint embeds native MTP / NextN weights.
inline bool gguf_has_native_mtp(const std::string& model_path) {
    if (model_path.empty() || utf8_fs_path(model_path).extension() != ".gguf") return false;
    GgufFile header;
    std::string err;
    if (!header.load(model_path, &err, false)) return false;
    const auto arch = header.get_string("general.architecture", "");
    if (arch != "qwen35" && arch != "qwen35moe") return false;
    const auto prefix = arch + ".";
    const auto layers = header.get_int(prefix + "block_count", 0);
    const auto mtp_layers = header.get_int(prefix + "nextn_predict_layers", 0);
    const auto trunk_layers = layers - mtp_layers;
    if (trunk_layers <= 0 || mtp_layers <= 0) return false;
    const std::string eh_key = "blk." + std::to_string(trunk_layers) + ".nextn.eh_proj.weight";
    return header.find_tensor(eh_key) != nullptr;
}

inline int mmproj_precision_rank(std::string_view lower_name) {
    if (lower_name.find("f16") != std::string_view::npos && lower_name.find("bf16") == std::string_view::npos) return 0;
    if (lower_name.find("bf16") != std::string_view::npos) return 1;
    if (lower_name.find("q8_0") != std::string_view::npos) return 2;
    if (lower_name.find("f32") != std::string_view::npos) return 3;
    return 4;
}

// Discover a companion mmproj GGUF in the same directory as the target model.
inline std::string discover_auto_mmproj(const std::string& model_path) {
    if (model_path.empty()) return {};
    const auto model_fs = utf8_fs_path(model_path);
    if (model_fs.extension() != ".gguf") return {};
    const auto dir = model_fs.parent_path();
    std::error_code ec;
    if (dir.empty() || !std::filesystem::is_directory(dir, ec) || ec) return {};

    struct Candidate {
        int rank;
        std::string name_lower;
        std::string utf8_path;
    };
    std::vector<Candidate> found;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec) || ec) {
            ec.clear();
            continue;
        }
        const auto& p = entry.path();
        if (to_lower_ascii(fs_path_to_utf8(p.extension())) != ".gguf") continue;
        const auto fname_lower = to_lower_ascii(fs_path_to_utf8(p.filename()));
        if (fname_lower.find("mmproj") == std::string::npos) continue;
        const auto full_utf8 = fs_path_to_utf8(p);
        GgufFile header;
        std::string err;
        if (!header.load(full_utf8, &err, false)) continue;
        if (!header.find_tensor("v.patch_embd.weight")) continue;
        found.push_back({mmproj_precision_rank(fname_lower), fname_lower, full_utf8});
    }
    if (found.empty()) return {};
    std::sort(found.begin(), found.end(), [](const Candidate& a, const Candidate& b) {
        if (a.rank != b.rank) return a.rank < b.rank;
        return a.name_lower < b.name_lower;
    });
    return found.front().utf8_path;
}

}  // namespace fusionrt::cli
