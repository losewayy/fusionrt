#pragma once

#include "auto_defaults.h"
#include "fusionrt/json.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fusionrt::cli {

struct PresetEntry {
    std::string name;
    std::string command;
    std::string description;
    std::vector<std::string> args;
};

struct PresetCatalog {
    std::string source_path;
    std::vector<PresetEntry> entries;
};

inline std::string canonical_preset_command(std::string_view cmd) {
    if (cmd == "generate") return "run";
    return std::string(cmd);
}

inline std::string default_user_presets_path() {
    const char* home = std::getenv("USERPROFILE");
    if (!home || !*home) home = std::getenv("HOME");
    if (!home || !*home) return {};
    return fs_path_to_utf8(utf8_fs_path(home) / ".fusionrt" / "presets.json");
}

inline std::string find_presets_file(const std::vector<std::filesystem::path>& dirs) {
    for (const auto& dir : dirs) {
        std::error_code ec;
        const auto candidate = dir.empty() ? std::filesystem::path("presets.json") : (dir / "presets.json");
        if (std::filesystem::is_regular_file(candidate, ec) && !ec) {
            return fs_path_to_utf8(candidate);
        }
    }
    return {};
}

inline std::string discover_default_presets_file(const char* argv0) {
    if (const char* env = std::getenv("FUSIONRT_PRESETS_FILE"); env && *env) {
        return std::string(env);
    }
    std::vector<std::filesystem::path> dirs{std::filesystem::path{}};
    if (argv0 && *argv0) {
        const auto exe_dir = utf8_fs_path(argv0).parent_path();
        if (!exe_dir.empty()) dirs.push_back(exe_dir);
    }
    const char* home = std::getenv("USERPROFILE");
    if (!home || !*home) home = std::getenv("HOME");
    if (home && *home) dirs.push_back(utf8_fs_path(home) / ".fusionrt");
    return find_presets_file(dirs);
}

inline PresetCatalog load_presets_file(const std::string& path) {
    std::ifstream in(utf8_fs_path(path), std::ios::binary);
    if (!in) throw std::runtime_error("Unable to open presets file: " + path);
    std::ostringstream buffer;
    buffer << in.rdbuf();
    const auto root = JsonValue::parse(buffer.str());
    if (!root.is_object()) {
        throw std::invalid_argument("Presets file must contain a JSON object mapping preset names to definitions: " + path);
    }
    PresetCatalog catalog;
    catalog.source_path = path;
    for (const auto& [name, value] : root.as_object()) {
        if (name.empty()) throw std::invalid_argument("Preset name must not be empty");
        PresetEntry entry;
        entry.name = name;
        const JsonArray* raw_args = nullptr;
        if (value.is_array()) {
            raw_args = &value.as_array();
        } else if (value.is_object()) {
            const auto& obj = value.as_object();
            const auto args_it = obj.find("args");
            if (args_it == obj.end() || !args_it->second.is_array()) {
                throw std::invalid_argument("Preset '" + name + "' must define an \"args\" array of strings");
            }
            raw_args = &args_it->second.as_array();
            if (const auto cmd_it = obj.find("command"); cmd_it != obj.end()) {
                if (!cmd_it->second.is_string()) {
                    throw std::invalid_argument("Preset '" + name + "' field \"command\" must be a string");
                }
                entry.command = canonical_preset_command(cmd_it->second.as_string());
            }
            if (const auto desc_it = obj.find("description"); desc_it != obj.end()) {
                if (!desc_it->second.is_string()) {
                    throw std::invalid_argument("Preset '" + name + "' field \"description\" must be a string");
                }
                entry.description = desc_it->second.as_string();
            }
        } else {
            throw std::invalid_argument("Preset '" + name + "' must be an array of argument strings or an object");
        }
        entry.args.reserve(raw_args->size());
        for (const auto& item : *raw_args) {
            if (!item.is_string()) {
                throw std::invalid_argument("Preset '" + name + "' arguments must all be strings");
            }
            const auto& token = item.as_string();
            if (token == "--preset" || token == "--preset-file") {
                throw std::invalid_argument("Preset '" + name + "' cannot nest " + token);
            }
            entry.args.push_back(token);
        }
        catalog.entries.push_back(std::move(entry));
    }
    std::sort(catalog.entries.begin(), catalog.entries.end(),
              [](const PresetEntry& a, const PresetEntry& b) { return a.name < b.name; });
    return catalog;
}

inline std::optional<std::vector<std::string>> expand_preset_args(
    const std::vector<std::string>& raw_argv,
    std::string* log_message = nullptr,
    const std::vector<std::filesystem::path>* search_dirs_override = nullptr) {
    if (raw_argv.size() < 2) return std::nullopt;
    std::string preset_name;
    std::string preset_file;
    std::vector<std::string> remaining;
    remaining.reserve(raw_argv.size());
    for (size_t i = 2; i < raw_argv.size(); ++i) {
        const auto& arg = raw_argv[i];
        if (arg == "--preset") {
            if (!preset_name.empty()) throw std::invalid_argument("Duplicate --preset option");
            if (i + 1 >= raw_argv.size() || raw_argv[i + 1].empty()) {
                throw std::invalid_argument("Missing preset name for --preset");
            }
            preset_name = raw_argv[++i];
        } else if (arg == "--preset-file") {
            if (!preset_file.empty()) throw std::invalid_argument("Duplicate --preset-file option");
            if (i + 1 >= raw_argv.size() || raw_argv[i + 1].empty()) {
                throw std::invalid_argument("Missing path for --preset-file");
            }
            preset_file = raw_argv[++i];
        } else {
            remaining.push_back(arg);
        }
    }
    if (preset_name.empty()) {
        if (!preset_file.empty()) {
            throw std::invalid_argument("--preset-file requires --preset <name>");
        }
        return std::nullopt;
    }
    if (preset_file.empty()) {
        preset_file = search_dirs_override
            ? find_presets_file(*search_dirs_override)
            : discover_default_presets_file(raw_argv[0].c_str());
        if (preset_file.empty()) {
            const auto hint = default_user_presets_path();
            throw std::runtime_error(
                "No presets.json found (pass --preset-file PATH or create " +
                (hint.empty() ? std::string("~/.fusionrt/presets.json") : hint) + ")");
        }
    }
    const auto catalog = load_presets_file(preset_file);
    const auto it = std::find_if(catalog.entries.begin(), catalog.entries.end(),
                                 [&](const PresetEntry& e) { return e.name == preset_name; });
    if (it == catalog.entries.end()) {
        std::string names;
        for (const auto& entry : catalog.entries) {
            if (!names.empty()) names += ", ";
            names += entry.name;
        }
        throw std::invalid_argument(
            "Unknown preset '" + preset_name + "' in " + catalog.source_path +
            (names.empty() ? " (file defines no presets)" : (" (available: " + names + ")")));
    }
    const auto invoked_cmd = canonical_preset_command(raw_argv[1]);
    if (!it->command.empty() && it->command != invoked_cmd) {
        throw std::invalid_argument(
            "Preset '" + preset_name + "' is restricted to command '" + it->command +
            "', not '" + raw_argv[1] + "'");
    }
    std::vector<std::string> expanded;
    expanded.reserve(2 + it->args.size() + remaining.size());
    expanded.push_back(raw_argv[0]);
    expanded.push_back(raw_argv[1]);
    expanded.insert(expanded.end(), it->args.begin(), it->args.end());
    expanded.insert(expanded.end(), remaining.begin(), remaining.end());
    if (log_message) {
        *log_message = "preset: loaded '" + preset_name + "' from " + catalog.source_path +
                       " (" + std::to_string(it->args.size()) + " args)";
    }
    return expanded;
}

}  // namespace fusionrt::cli
