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

bool ignored(const std::filesystem::path& path) {
    auto name = path.filename().u8string();
    std::transform(name.begin(), name.end(), name.begin(), [](char8_t c) {
        return static_cast<char8_t>(c >= u8'A' && c <= u8'Z' ? c + (u8'a' - u8'A') : c);
    });
    return name == u8".git" || name == u8"build" || name == u8"node_modules" || name == u8".venv" || name == u8"__pycache__";
}

bool is_link(const std::filesystem::directory_entry& entry) {
    std::error_code error;
    if (entry.is_symlink(error) || error) return true;
#ifdef _WIN32
    const auto attrs = GetFileAttributesW(entry.path().c_str());
    return attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
#else
    return false;
#endif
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
    for (const auto& root : roots) {
        std::error_code error;
        const std::filesystem::directory_entry entry(root, error);
        if (error || !entry.exists(error)) throw std::invalid_argument("Missing --spec-corpus path: " + root.string());
        const auto normalized = root.lexically_normal();
        if (is_link(entry) || std::any_of(normalized.begin(), normalized.end(), ignored)) continue;
        if (entry.is_regular_file(error)) {
            files.insert(std::filesystem::canonical(root));
            continue;
        }
        using Iterator = std::filesystem::recursive_directory_iterator;
        for (Iterator it(root, std::filesystem::directory_options::skip_permission_denied, error), end;
             it != end && !error; it.increment(error)) {
            if (is_link(*it) || ignored(it->path())) {
                it.disable_recursion_pending();
                continue;
            }
            if (!it->is_regular_file(error) || error) { error.clear(); continue; }
            auto path = std::filesystem::canonical(it->path(), error);
            if (!error) files.insert(std::move(path));
            error.clear();
        }
    }

    auto result = std::make_shared<SamDraftIndex>();
    size_t remaining = text_limit;
    for (const auto& path : files) {
        if (!remaining) break;
        std::error_code error;
        const auto bytes = std::filesystem::file_size(path, error);
        if (error || bytes == 0 || bytes > file_limit || bytes > remaining) continue;
        std::ifstream in(path, std::ios::binary);
        std::string text(static_cast<size_t>(bytes), '\0');
        if (!in.read(text.data(), text.size()) || !plain_text(text)) continue;
        remaining -= text.size();
        if (text.starts_with("\xef\xbb\xbf")) text.erase(0, 3);
        const auto tokens = tokenizer.encode(text, false);
        if (tokens.empty()) continue;
        if (std::any_of(tokens.begin(), tokens.end(), [vocab_size](auto token) { return token < 0 || token >= vocab_size; }))
            throw std::invalid_argument("--spec-corpus tokenizer does not match target vocabulary");
        if (result->size()) result->append_separator();
        result->append(tokens);
    }
    return result;
}

}  // namespace fusionrt
