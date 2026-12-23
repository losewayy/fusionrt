#pragma once

#include "fusionrt/gguf.h"
#include "fusionrt/vision.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

namespace fusionrt::vision_preprocess {

inline const GgufTensorInfo* projection(const GgufFile& g) {
    for (const auto* name : {"mm.2.weight", "mm.input_projection.weight", "mm.0.weight", "mm.proj.weight"}) {
        if (const auto* t = g.find_tensor(name)) return t;
    }
    return nullptr;
}

inline bool gemma4_projector(std::string_view type) { return type == "gemma4" || type == "gemma4v"; }

// Gemma 4 E2B (output_size 1536) and E4B (2560) use causal vision attention; larger Gemma 4 variants are bidirectional.
inline bool gemma4_bidirectional_vision(std::string_view projector, int output_size) {
    return gemma4_projector(projector) && output_size != 1536 && output_size != 2560;
}

template<class Sample>
inline float bilinear(float x, float y, int w, int h, Sample sample) {
    x = std::clamp(x, 0.0f, static_cast<float>(w - 1));
    y = std::clamp(y, 0.0f, static_cast<float>(h - 1));
    const int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
    const int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
    return std::lerp(std::lerp(sample(x0, y0), sample(x1, y0), x - x0),
                     std::lerp(sample(x0, y1), sample(x1, y1), x - x0), y - y0);
}

// Pillow bicubic coefficients, with antialiasing when downsampling and RGB8 rounding per pass.
inline Image resize_cubic_axis(const Image& src, int out, bool horizontal) {
    const int width = horizontal ? out : src.width;
    const int height = horizontal ? src.height : out;
    Image dst{width, height, std::vector<uint8_t>(static_cast<size_t>(width) * height * 3)};
    const int in = horizontal ? src.width : src.height;
    const int lines = horizontal ? src.height : src.width;
    const size_t src_step = horizontal ? 3 : static_cast<size_t>(src.width) * 3;
    const size_t dst_step = horizontal ? 3 : static_cast<size_t>(dst.width) * 3;
    const size_t src_line = horizontal ? static_cast<size_t>(src.width) * 3 : 3;
    const size_t dst_line = horizontal ? static_cast<size_t>(dst.width) * 3 : 3;
    constexpr int precision = 22;
    const double scale = static_cast<double>(in) / out;
    const double support = std::max(1.0, scale);
    std::vector<double> weights(static_cast<size_t>(std::ceil(4 * support)) + 1);
    std::vector<int> fixed(weights.size());
    for (int i = 0; i < out; ++i) {
        const double center = (i + 0.5) * scale;
        const int begin = std::max(0, static_cast<int>(center - 2 * support + 0.5));
        const int end = std::min(in, static_cast<int>(center + 2 * support + 0.5));
        double sum = 0;
        for (int j = begin; j < end; ++j) {
            const double x = std::abs(j + 0.5 - center) / support;
            const double weight = x < 1 ? ((1.5 * x - 2.5) * x * x + 1) :
                                  x < 2 ? ((-0.5 * x + 2.5) * x - 4) * x + 2 : 0;
            weights[j - begin] = weight;
            sum += weight;
        }
        for (int j = 0; j < end - begin; ++j)
            fixed[j] = static_cast<int>(std::lround(weights[j] / sum * (1 << precision)));
        for (int line = 0; line < lines; ++line) {
            const auto* pixel = src.rgb.data() + line * src_line + begin * src_step;
            std::array<int, 3> rgb{1 << (precision - 1), 1 << (precision - 1), 1 << (precision - 1)};
            for (int j = 0; j < end - begin; ++j)
                for (int c = 0; c < 3; ++c) rgb[c] += pixel[j * src_step + c] * fixed[j];
            auto* target = dst.rgb.data() + line * dst_line + i * dst_step;
            for (int c = 0; c < 3; ++c) target[c] = static_cast<uint8_t>(std::clamp(rgb[c] >> precision, 0, 255));
        }
    }
    return dst;
}

inline Image resize_bicubic(const Image& src, int width, int height) {
    if (src.width == width) return resize_cubic_axis(src, height, false);
    auto horizontal = resize_cubic_axis(src, width, true);
    return src.height == height ? std::move(horizontal) : resize_cubic_axis(horizontal, height, false);
}

}  // namespace fusionrt::vision_preprocess
