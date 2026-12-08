#pragma once

#include <array>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace fusionrt::cuda_jit {

using Digest = std::array<unsigned char, 32>;
Digest sha256(std::span<const unsigned char> bytes);
Digest sha256(std::string_view text);
std::string hex(const Digest&);

enum class ImageKind : unsigned char { cubin = 1, ptx = 2 };
struct Image {
    ImageKind kind;
    std::vector<unsigned char> bytes;
};

std::filesystem::path default_cache_dir();
std::optional<Image> read_artifact(const std::filesystem::path&, const Digest&, ImageKind);
void write_artifact(const std::filesystem::path&, const Digest&, const Image&);

} // namespace fusionrt::cuda_jit
