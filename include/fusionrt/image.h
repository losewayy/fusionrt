#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace fusionrt {

inline constexpr std::string_view image_placeholder = "<image>";

// Existing decoder safety envelope for untrusted raster input. Keep the
// source intact inside this envelope; only the model chooses its resize.
inline constexpr int max_image_side = 16384;
inline constexpr int64_t max_image_pixels = 32LL * 1024 * 1024;
inline constexpr bool valid_image_dimensions(int64_t width, int64_t height) noexcept {
    return width > 0 && height > 0 && width <= max_image_side && height <= max_image_side &&
           width * height <= max_image_pixels;
}

struct Image {
    int width = 0, height = 0;
    std::vector<uint8_t> rgb;
};

Image decode_image(std::span<const uint8_t> bytes);
Image decode_image_base64(std::string_view payload);
Image decode_image_data_uri(std::string_view uri);
Image load_image(const std::string& path);

}  // namespace fusionrt
