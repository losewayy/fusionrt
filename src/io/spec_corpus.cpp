#include "spec_corpus.h"

#include "../core/sam_draft.h"
#include "fusionrt/tokenizer.h"

#include <algorithm>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string_view>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace fusionrt {
namespace {

constexpr size_t file_limit = 1 << 20;
constexpr size_t text_limit = 16 << 20;
constexpr size_t scan_limit = 16384;
constexpr size_t file_token_limit = 64 << 10;
constexpr size_t corpus_token_limit = 512 << 10;

bool ignored(const std::filesystem::path& path) {
    auto name = path.filename().u8string();
    std::transform(name.begin(), name.end(), name.begin(), [](char8_t c) {
        return static_cast<char8_t>(c >= u8'A' && c <= u8'Z' ? c + (u8'a' - u8'A') : c);
    });
    return name == u8".git" || name == u8"build" || name == u8"node_modules" || name == u8".venv" || name == u8"__pycache__";
}

bool is_link(const std::filesystem::path& path, std::error_code& error) {
    if (std::filesystem::is_symlink(std::filesystem::symlink_status(path, error)) || error) return true;
#ifdef _WIN32
    const auto attrs = GetFileAttributesW(path.c_str());
    return attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
#else
    return false;
#endif
}

bool safe_path(const std::filesystem::path& absolute, std::error_code& error) {
    auto prefix = absolute.root_path();
    if (is_link(prefix, error)) return false;
    for (const auto& part : absolute.relative_path()) {
        if (part.empty() || part == ".") continue;
        if (part == "..") {
            if (prefix != prefix.root_path()) prefix = prefix.parent_path();
            continue;
        }
        prefix /= part;
        if (ignored(part) || is_link(prefix, error)) return false;
    }
    return true;
}

bool plain_text(std::string_view bytes) {
    for (size_t i = 0; i < bytes.size();) {
        const auto lead = static_cast<unsigned char>(bytes[i++]);
        if (lead < 0x80) {
            if ((lead < 0x20 && lead != '\t' && lead != '\n' && lead != '\r' && lead != '\f') || lead == 0x7f)
                return false;
            continue;
        }
        const int count = lead < 0xc2 ? 0 : lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : lead <= 0xf4 ? 3 : 0;
        if (!count || static_cast<size_t>(count) > bytes.size() - i) return false;
        const auto second = static_cast<unsigned char>(bytes[i]);
        if ((lead == 0xe0 && second < 0xa0) || (lead == 0xed && second >= 0xa0) ||
            (lead == 0xf0 && second < 0x90) || (lead == 0xf4 && second >= 0x90)) return false;
        for (int j = 0; j < count; ++j)
            if ((static_cast<unsigned char>(bytes[i++]) & 0xc0) != 0x80) return false;
    }
    return true;
}

}  // namespace

std::shared_ptr<const SamDraftIndex> load_spec_corpus(std::span<const std::filesystem::path> roots,
                                                     const BpeTokenizer& tokenizer, int vocab_size) {
    if (roots.empty()) return {};
    std::set<std::filesystem::path> files;
    size_t scan_remaining = scan_limit;
    for (const auto& root : roots) {
        if (scan_remaining == 0) break;
        --scan_remaining;
        std::error_code error;
        // Check the original components before normalization can erase link/.. .
        const auto path = root.is_absolute() ? root : std::filesystem::current_path() / root;
        if (!path.is_absolute() || !safe_path(path, error)) {
            if (!error) continue;
            throw std::invalid_argument("Inaccessible --spec-corpus path: " + root.string());
        }
        const auto normalized = path.lexically_normal();
        const std::filesystem::directory_entry entry(normalized, error);
        if (error || !entry.exists(error)) throw std::invalid_argument("Missing --spec-corpus path: " + root.string());
        if (entry.is_regular_file(error)) {
            files.insert(normalized);
            continue;
        }
        using Iterator = std::filesystem::recursive_directory_iterator;
        for (Iterator it(normalized, std::filesystem::directory_options::skip_permission_denied, error), end;
             it != end && !error && scan_remaining; it.increment(error)) {
            --scan_remaining;
            std::error_code entry_error;
            if (ignored(it->path()) || is_link(it->path(), entry_error)) {
                it.disable_recursion_pending();
                continue;
            }
            if (it->is_regular_file(entry_error)) files.insert(it->path());
        }
    }

    auto result = std::make_shared<SamDraftIndex>();
    size_t remaining = text_limit;
    for (const auto& path : files) {
        if (!remaining || result->size() >= corpus_token_limit) break;
        std::error_code error;
        if (!safe_path(path, error) || !std::filesystem::is_regular_file(path, error)) continue;
        const auto bytes = std::filesystem::file_size(path, error);
        if (error || bytes == 0 || bytes > file_limit || bytes > remaining) continue;
        std::ifstream in(path, std::ios::binary);
        std::string text(static_cast<size_t>(bytes), '\0');
        remaining -= text.size();
        if (!in.read(text.data(), text.size()) || !plain_text(text)) continue;
        if (text.starts_with("\xef\xbb\xbf")) text.erase(0, 3);
        const auto tokens = tokenizer.encode(text, false);
        const size_t separator_count = result->size() ? 1 : 0;
        if (tokens.empty() || tokens.size() > file_token_limit ||
            tokens.size() + separator_count > corpus_token_limit - result->size()) continue;
        if (std::any_of(tokens.begin(), tokens.end(), [vocab_size](auto token) { return token < 0 || token >= vocab_size; }))
            throw std::invalid_argument("--spec-corpus tokenizer does not match target vocabulary");
        if (result->size()) result->append_separator();
        result->append(tokens);
    }
    result->finalize_corpus();
    return result;
}

}  // namespace fusionrt
