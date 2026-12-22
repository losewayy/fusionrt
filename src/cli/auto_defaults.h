#pragma once

#include "fusionrt/vision.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <iostream>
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

inline std::string find_device_profile(const std::vector<std::filesystem::path>& dirs, Backend backend) {
    const auto specific = std::string("device_profile.") + backend_name(backend) + ".json";
    for (const auto& dir : dirs) {
        for (const auto* name : {specific.c_str(), "device_profile.json"}) {
            std::error_code ec;
            const auto candidate = dir / name;
            if (std::filesystem::is_regular_file(candidate, ec)) return fs_path_to_utf8(candidate);
        }
    }
    return {};
}

inline std::string discover_default_profile(const char* argv0, Backend backend) {
    std::vector<std::filesystem::path> dirs{std::filesystem::path{}};
    if (argv0 && *argv0) {
        const auto exe_dir = utf8_fs_path(argv0).parent_path();
        if (!exe_dir.empty()) dirs.push_back(exe_dir);
    }
    const char* home = std::getenv("USERPROFILE");
    if (!home || !*home) home = std::getenv("HOME");
    if (home && *home) dirs.push_back(utf8_fs_path(home) / ".fusionrt");
    return find_device_profile(dirs, backend);
}

inline int mmproj_precision_rank(std::string_view lower_name) {
    if (lower_name.find("f16") != std::string_view::npos && lower_name.find("bf16") == std::string_view::npos) return 0;
    if (lower_name.find("bf16") != std::string_view::npos) return 1;
    if (lower_name.find("q8_0") != std::string_view::npos) return 2;
    if (lower_name.find("f32") != std::string_view::npos) return 3;
    return 4;
}

inline std::string normalized_model_name(std::string_view name) {
    std::string normalized;
    bool delimiter = false;
    for (const unsigned char ch : name) {
        if (std::isalnum(ch)) {
            if (delimiter && !normalized.empty()) normalized.push_back('-');
            normalized.push_back(static_cast<char>(std::tolower(ch)));
            delimiter = false;
        } else {
            delimiter = true;
        }
    }
    return normalized;
}

// Auto-attachment needs a matching identity and output width. Directory position
// and precision only break ties between projectors for that model.
inline std::string discover_auto_mmproj(const std::string& model_path) {
    if (model_path.empty()) return {};
    const auto model_fs = utf8_fs_path(model_path);
    if (to_lower_ascii(fs_path_to_utf8(model_fs.extension())) != ".gguf") return {};
    const auto dir = model_fs.has_parent_path() ? model_fs.parent_path() : std::filesystem::path(".");
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec) || ec) return {};

    struct Candidate {
        int rank;
        std::string utf8_path;
    };
    std::vector<Candidate> found;
    bool read_model = false;
    int64_t model_width = 0;
    std::string model_name, source_repo;
    for (auto it = std::filesystem::directory_iterator(dir, ec);
         !ec && it != std::filesystem::directory_iterator{}; it.increment(ec)) {
        const auto& entry = *it;
        if (!entry.is_regular_file(ec) || ec) {
            ec.clear();
            continue;
        }
        const auto& p = entry.path();
        if (to_lower_ascii(fs_path_to_utf8(p.extension())) != ".gguf") continue;
        const auto fname_lower = to_lower_ascii(fs_path_to_utf8(p.filename()));
        if (fname_lower.find("mmproj") == std::string::npos) continue;
        if (!read_model) {
            GgufFile model;
            if (!model.load(model_path, nullptr, false)) return {};
            const auto arch = model.get_string("general.architecture");
            model_width = model.get_int(arch + ".embedding_length");
            model_name = normalized_model_name(model.get_string("general.name"));
            source_repo = to_lower_ascii(model.get_string("general.base_model.0.repo_url"));
            if (model_width <= 0 || (model_name.empty() && source_repo.empty())) return {};
            read_model = true;
        }
        const auto full_utf8 = fs_path_to_utf8(p);
        GgufFile header;
        if (!header.load(full_utf8, nullptr, false)) continue;
        if (!header.find_tensor("v.patch_embd.weight")) continue;
        const auto candidate_name = normalized_model_name(header.get_string("general.name"));
        const auto candidate_repo = to_lower_ascii(header.get_string("general.base_model.0.repo_url"));
        if (!source_repo.empty() && !candidate_repo.empty() && source_repo != candidate_repo) continue;
        const auto stem = normalized_model_name(fs_path_to_utf8(p.stem()));
        const auto named_suffix = model_name + "-mmproj";
        const auto named_prefix = "mmproj-" + model_name;
        const auto matches_stem = [&](std::string_view name) {
            if (stem == name) return true;
            if (!stem.starts_with(std::string(name) + "-")) return false;
            const auto suffix = std::string_view(stem).substr(name.size() + 1);
            return suffix == "f16" || suffix == "bf16" || suffix == "q8-0" || suffix == "f32";
        };
        const bool named = !model_name.empty() &&
            (candidate_name == model_name || matches_stem(named_suffix) || matches_stem(named_prefix));
        if (!named && (source_repo.empty() || candidate_repo != source_repo)) continue;
        try {
            if (VisionInfo::from_gguf(header).output_size != model_width) continue;
        } catch (const std::invalid_argument&) {
            continue;
        }
        found.push_back({mmproj_precision_rank(fname_lower), full_utf8});
    }
    if (found.empty()) return {};
    const auto best = std::min_element(found.begin(), found.end(), [](const Candidate& a, const Candidate& b) {
        return a.rank < b.rank;
    });
    if (std::count_if(found.begin(), found.end(), [&](const Candidate& c) { return c.rank == best->rank; }) > 1) {
        std::clog << "auto-config: several matching mmproj files have the same precision; use --mmproj to select one\n";
        return {};
    }
    return best->utf8_path;
}

// Stable per-model cache path for learned MoE heat profiles under ~/.fusionrt/fprof/.
inline std::string default_fprof_cache_path(const std::string& model_path) {
    if (model_path.empty()) return {};
    const char* home = std::getenv("USERPROFILE");
    if (!home || !*home) home = std::getenv("HOME");
    if (!home || !*home) return {};
    std::error_code ec;
    const auto p = utf8_fs_path(model_path);
    const bool is_dir = std::filesystem::is_directory(p, ec) && !ec;
    const auto stem_raw = is_dir ? fs_path_to_utf8(p.filename().empty() ? p.parent_path().filename() : p.filename())
                                 : fs_path_to_utf8(p.stem());
    const auto key = normalized_model_name(stem_raw);
    if (key.empty()) return {};
    return fs_path_to_utf8(utf8_fs_path(home) / ".fusionrt" / "fprof" / (key + ".fprof"));
}

// Auto-discover an existing MoE heat profile (.fprof) for `model_path` when --moe-fprof is omitted:
//   1. Exact sibling `<model_stem>.fprof` (or an unambiguous single `*.fprof` inside a Safetensors model dir).
//   2. User-level learned cache `~/.fusionrt/fprof/<normalized_model_key>.fprof`.
inline std::string discover_default_fprof(const std::string& model_path) {
    if (model_path.empty()) return {};
    std::error_code ec;
    const auto p = utf8_fs_path(model_path);
    const bool is_dir = std::filesystem::is_directory(p, ec) && !ec;
    ec.clear();
    if (is_dir) {
        const auto dir_name = fs_path_to_utf8(p.filename().empty() ? p.parent_path().filename() : p.filename());
        if (!dir_name.empty()) {
            const auto exact = p / (dir_name + ".fprof");
            if (std::filesystem::is_regular_file(exact, ec) && !ec) return fs_path_to_utf8(exact);
            ec.clear();
        }
        std::vector<std::filesystem::path> found;
        for (auto it = std::filesystem::directory_iterator(p, ec);
             !ec && it != std::filesystem::directory_iterator{}; it.increment(ec)) {
            if (!it->is_regular_file(ec) || ec) { ec.clear(); continue; }
            if (to_lower_ascii(fs_path_to_utf8(it->path().extension())) == ".fprof") {
                found.push_back(it->path());
            }
        }
        if (found.size() == 1) return fs_path_to_utf8(found.front());
    } else {
        auto sibling = p;
        sibling.replace_extension(".fprof");
        if (std::filesystem::is_regular_file(sibling, ec) && !ec) return fs_path_to_utf8(sibling);
        ec.clear();
    }
    const auto cached = default_fprof_cache_path(model_path);
    if (!cached.empty() && std::filesystem::is_regular_file(utf8_fs_path(cached), ec) && !ec) {
        return cached;
    }
    return {};
}

}  // namespace fusionrt::cli
