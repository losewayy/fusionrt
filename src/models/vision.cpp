#include "fusionrt/vision.h"

#include "fusionrt/json.h"
#include "fusionrt/safetensors.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

#ifdef FUSIONRT_ENABLE_CUDA
#include "cuda_dispatch.h"
#include "../cuda/sequence/dense_attention.h"
#include "cuda_memory_budget.h"
#include "model_loader.h"
#include "vision_workspace.h"
#include "vision_cache.h"
#include "fusionrt/cuda_kernels.h"
#include "../core/elastic_working_set.h"
#endif

namespace fusionrt {
namespace {

const GgufTensorInfo* projection(const GgufFile& g) {
    for (const auto* name : {"mm.2.weight", "mm.input_projection.weight", "mm.0.weight", "mm.proj.weight"}) {
        if (const auto* t = g.find_tensor(name)) return t;
    }
    return nullptr;
}

bool qwen_projector(std::string_view type) { return type.starts_with("qwen"); }

// Both Qwen processor formats describe an area in pixels, before spatial
// merging. Older Qwen3-VL exports may omit the limits: retain the historical
// eight-cell minimum and preserve input resolution within decoder bounds.
void configure_qwen_pixels(VisionInfo& info, std::optional<int64_t> minimum,
                           std::optional<int64_t> maximum) {
    const int64_t cell = int64_t(info.patch_size) * info.spatial_merge;
    const int64_t area = cell * cell;
    info.max_pixels = maximum.value_or(max_image_pixels);
    info.min_pixels = minimum.value_or(std::min(8 * area, info.max_pixels / area * area));
    if (info.min_pixels <= 0 || info.min_pixels > max_image_pixels ||
        info.max_pixels < info.min_pixels ||
        (info.min_pixels + area - 1) / area > info.max_pixels / area)
        throw std::invalid_argument("Invalid Qwen image pixel budget: no supported whole merge cell grid");
}
bool gemma4_projector(std::string_view type) { return type == "gemma4" || type == "gemma4v"; }
bool gemma3_projection(const VisionInfo& g, const GgufTensorInfo& t) {
    return (g.projector == "gemma3" || g.projector == "gemma") &&
           t.name == "mm.input_projection.weight" && t.shape[0] == g.hidden_size;
}

std::filesystem::path vision_source_dir(const std::string& path) {
    const std::filesystem::path p(std::u8string(path.begin(), path.end()));
    std::error_code ec;
    return std::filesystem::is_directory(p, ec) ? p : p.parent_path();
}

bool is_safetensors_vision_source(const std::string& path) {
    const std::filesystem::path p(std::u8string(path.begin(), path.end()));
    std::error_code ec;
    if (std::filesystem::is_directory(p, ec)) return true;
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext != ".gguf";
}

bool load_safetensors_vision_info(const std::string& path, VisionInfo& info) {
    const auto dir = vision_source_dir(path);
    std::ifstream cf(dir / "config.json");
    if (!cf) return false;
    std::ostringstream cs;
    cs << cf.rdbuf();
    const JsonValue root = JsonValue::parse(cs.str());
    if (!root.is_object() || !root.as_object().contains("vision_config") ||
        !root.as_object().at("vision_config").is_object()) return false;
    const auto& vc = root.as_object().at("vision_config").as_object();
    if (!vc.contains("model_type") || !vc.at("model_type").is_string()) return false;
    const auto& mtype = vc.at("model_type").as_string();
    if (!qwen_projector(mtype)) return false;
    auto req_int = [&](const char* key, int def, int lo, int hi) {
        int64_t v = def;
        if (vc.contains(key) && vc.at(key).is_int()) v = vc.at(key).as_int();
        if (v < lo || v > hi) throw std::invalid_argument(std::string("Invalid Safetensors vision_config: ") + key);
        return static_cast<int>(v);
    };
    info = {};
    info.architecture = mtype;
    info.projector = "qwen3vl_merger";
    info.patch_size = req_int("patch_size", 16, 1, 64);
    info.spatial_merge = req_int("spatial_merge_size", 2, 1, 8);
    info.hidden_size = req_int("hidden_size", 0, 1, 8192);
    info.heads = req_int("num_heads", 0, 1, 128);
    info.layers = req_int("depth", 0, 1, 128);
    info.output_size = req_int("out_hidden_size", 0, 1, 32768);
    info.image_size = 448;
    if (info.hidden_size % info.heads || info.hidden_size / info.heads > 1024)
        throw std::invalid_argument("Invalid Safetensors vision head dimensions");

    return true;
}

constexpr char safetensors_patch_name[] = "model.visual.patch_embed.proj.weight";

const SafetensorsEntry* find_safetensors_patch(const SafetensorsCheckpoint& checkpoint, const VisionInfo& info) {
    const auto* patch = checkpoint.find_tensor(safetensors_patch_name);
    const std::array<int64_t, 5> shape{info.hidden_size, 3, 2, info.patch_size, info.patch_size};
    if (!patch || !std::ranges::equal(patch->shape, shape) ||
        (patch->dtype != DType::F32 && patch->dtype != DType::F16 && patch->dtype != DType::BF16)) return nullptr;
    return patch;
}

}  // namespace

bool has_embedded_safetensors_vision(const std::string& path) try {
    VisionInfo info;
    if (path.empty() || !is_safetensors_vision_source(path) || !load_safetensors_vision_info(path, info)) return false;
    SafetensorsCheckpoint checkpoint;
    return checkpoint.load(path) && find_safetensors_patch(checkpoint, info);
} catch (const std::exception&) {
    return false;
}

VisionInfo VisionInfo::from_gguf(const GgufFile& g) {
    VisionInfo v;
    v.architecture = g.get_string("general.architecture");
    v.projector = g.get_string("clip.vision.projector_type",
        g.get_string("clip.projector_type", v.architecture == "clip" ? "mlp" : v.architecture));
    if (v.architecture != "clip" && !qwen_projector(v.architecture) && !v.architecture.starts_with("gemma"))
        throw std::invalid_argument("Unsupported vision GGUF architecture: " + v.architecture);
    const auto* patch = g.find_tensor("v.patch_embd.weight");
    const auto* out = projection(g);
    if (!patch || patch->shape.size() < 2 || !out || out->shape.size() != 2)
        throw std::invalid_argument("Vision GGUF requires a patch embedding and a projector");
    const std::string prefix = "clip.vision.";
    auto get = [&](const char* key, int64_t def, int lo, int hi) {
        const auto val = g.get_int(prefix + key, g.get_int(v.architecture + "." + key, def));
        if (val < lo || val > hi) throw std::invalid_argument(std::string("Invalid vision geometry: ") + key);
        return static_cast<int>(val);
    };
    v.patch_size = get("patch_size", patch->shape.size() == 4 ? patch->shape[3] : 0, 1, 64);
    v.image_size = get("image_size", 448, v.patch_size, max_image_side);
    v.hidden_size = get("embedding_length", patch->shape[0], 1, 8192);
    v.heads = get("attention.head_count", 1, 1, 128);
    v.layers = get("block_count", 0, 0, 128);
    const auto default_merge = qwen_projector(v.projector) ? 2 : gemma4_projector(v.projector) ? 3 :
                               v.projector == "gemma3" || v.projector == "gemma" ? 4 : 1;
    v.spatial_merge = get("spatial_merge_size", g.get_int(prefix + "projector.scale_factor", default_merge), 1, 8);
    const auto output = out->shape[gemma3_projection(v, *out) ? 1 : 0];
    if (output <= 0 || output > 32768 || v.hidden_size % v.heads || v.hidden_size / v.heads > 1024)
        throw std::invalid_argument("Invalid vision head or projector dimensions");
    v.output_size = static_cast<int>(output);
    if (qwen_projector(v.projector)) {
        auto area = [&](const std::string& key) -> std::optional<int64_t> {
            if (!g.metadata().contains(prefix + key)) return std::nullopt;
            return g.get_int(prefix + key, -1);
        };
        auto lo = area("image_min_pixels"), hi = area("image_max_pixels");
        // Older fixed-size projectors without area metadata use image_size.
        if (v.projector == "qwen3vl_merger" || lo || hi) configure_qwen_pixels(v, lo, hi);
    }
    return v;
}

static constexpr int gemma4_max_image_tokens = 1120;

// Resize on whole merge cells. Qwen3-VL uses nearest-even rounding for the initial grid.
std::pair<int, int> VisionInfo::patch_grid(const Image& image) const {
    if (!valid_image_dimensions(image.width, image.height) ||
        image.rgb.size() != static_cast<size_t>(image.width) * image.height * 3)
        throw std::invalid_argument("Invalid RGB image");
    if (patch_size <= 0 || patch_size > 64 || spatial_merge <= 0 || spatial_merge > 8)
        throw std::invalid_argument("Invalid vision grid");
    const bool gemma4 = gemma4_projector(projector);
    const int merge = spatial_merge, cell = patch_size * merge;
    const auto checked_grid = [&](int nx, int ny) {
        const int64_t width = int64_t(nx) * cell, height = int64_t(ny) * cell;
        if (!valid_image_dimensions(width, height) ||
            ((gemma4 || max_pixels) && width * image.height > max_image_pixels))
            throw std::invalid_argument("Vision resize exceeds the decoded raster safety limits");
        const int64_t patches = int64_t(nx) * ny * merge * merge;
        // Both backends use signed element offsets for packed QKV and
        // residual kernels (including a possible class row and CTA rounding).
        constexpr int64_t last = std::numeric_limits<int>::max() - 255;
        if ((patches + 1) * 3 * std::max(0, hidden_size) > last ||
            int64_t(nx) * ny * std::max(0, output_size) > last)
            throw std::invalid_argument("Vision image tensors exceed the backend's 32-bit element range");
        return std::pair{nx * merge, ny * merge};
    };
    int64_t minimum = min_pixels, maximum = max_pixels;
    if (!gemma4 && !maximum) {
        if (image_size < 0 || image_size > max_image_side)
            throw std::invalid_argument("Invalid fixed vision image size");
        const int limit = std::max(1, image_size / cell), side = std::max(image.width, image.height);
        if (!qwen_projector(projector)) return checked_grid(limit, limit);
        return checked_grid(std::max(1, (image.width * limit + side / 2) / side),
                            std::max(1, (image.height * limit + side / 2) / side));
    }
    auto round = [&](int axis) {
        const int lower = axis / cell, twice = 2 * (axis % cell);
        return std::max(1, lower + (twice > cell || (twice == cell && (gemma4 || lower % 2))));
    };
    int nx = round(image.width), ny = round(image.height);
    const int64_t cell_area = int64_t(cell) * cell;
    const int64_t aligned = int64_t(nx) * ny * cell_area;
    if (gemma4) {
        minimum = 70 * cell_area;
        maximum = gemma4_max_image_tokens * cell_area;
    }
    if (minimum < 0 || minimum > max_image_pixels || maximum < std::max(cell_area, minimum))
        throw std::invalid_argument("Invalid vision pixel limits");
    if (aligned < minimum || aligned > maximum) {
        const bool shrink = aligned > maximum;
        const auto target = shrink ? maximum : minimum;
        const double w = double(image.width) / cell, h = double(image.height) / cell;
        const double scale = gemma4 ? std::sqrt(double(target / cell_area) / (w * h)) :
                                     std::sqrt(double(target) / (int64_t(image.width) * image.height));
        auto adjust = [&](int side) {
            const double count = gemma4 ? (double(side) / cell) * scale : side * scale / cell;
            return std::max(1, static_cast<int>(shrink ? std::floor(count) : std::ceil(count)));
        };
        nx = adjust(image.width);
        ny = adjust(image.height);
    }
    // A very thin panorama can round up to one full cell on its short
    // side. Apply the pixel limits to the actual aligned grid as well.
    const auto min_cells = std::max<int64_t>(1, (minimum + cell_area - 1) / cell_area);
    const auto max_cells = maximum / cell_area;
    int& longer = nx >= ny ? nx : ny;
    const int shorter = std::min(nx, ny);
    const auto lo = (min_cells + shorter - 1) / shorter, hi = max_cells / shorter;
    if (lo > hi) throw std::invalid_argument("Image aspect ratio cannot satisfy the model's merge cell limits");
    longer = static_cast<int>(std::clamp<int64_t>(longer, lo, hi));
    return checked_grid(nx, ny);
}

static size_t plan_vision_prompt(const VisionInfo& info, const BpeTokenizer& tokenizer,
    std::string_view text, std::span<const Image* const> images, std::span<const size_t> offsets,
    int context, const std::function<size_t(size_t, int, int)>& embed, std::vector<int32_t>* tokens) {
    if (offsets.size() != images.size()) throw std::invalid_argument("Image placeholder count does not match images");
    if (embed && context <= 0) throw std::invalid_argument("Invalid vision prompt context");
    size_t total = 0;
    struct ImageRange { size_t first, count; };
    std::vector<ImageRange> pending;
    auto advance = [&](size_t amount) {
        if (amount > std::numeric_limits<size_t>::max() - total)
            throw std::invalid_argument("Vision prompt size overflow");
        total += amount;
        if (context > 0 && total >= static_cast<size_t>(context)) throw prompt_context_error(total, context);
    };
    const bool qwen = qwen_projector(info.projector);
    const bool gemma = info.projector.starts_with("gemma");
    const bool gemma4 = gemma4_projector(info.projector);
    const int32_t start = tokenizer.token_id(qwen ? "<|vision_start|>" : gemma4 ? "<|image>" : gemma ? "<start_of_image>" : "");
    const int32_t end = tokenizer.token_id(qwen ? "<|vision_end|>" : gemma4 ? "<image|>" : gemma ? "<end_of_image>" : "");
    if (gemma4 && !images.empty() && (start < 0 || end < 0))
        throw std::invalid_argument("Gemma 4 tokenizer must provide <|image> and <image|>");
    // Gemma 4 uses the padding token for per-layer input lookups on projected image rows.
    const int32_t pad = std::max(0, tokenizer.token_id(qwen ? "<|image_pad|>" : "<pad>"));
    auto append = [&](std::string_view chunk, bool bos) {
        const auto ids = tokenizer.encode(std::string(chunk), bos);
        advance(ids.size());
        if (tokens) tokens->insert(tokens->end(), ids.begin(), ids.end());
    };
    size_t consumed = 0;
    for (size_t i = 0; i < images.size(); ++i) {
        const auto place = offsets[i];
        if (place < consumed || place >= text.size() || !text.substr(place).starts_with(image_placeholder) || !images[i])
            throw std::invalid_argument("Invalid image placeholder position");
        append(text.substr(consumed, place - consumed), i == 0);
        const auto [gx, gy] = info.patch_grid(*images[i]);
        const size_t count = static_cast<size_t>(gx / info.spatial_merge) * (gy / info.spatial_merge);
        advance(start >= 0);
        if (embed) pending.push_back({total, count});
        advance(count + (end >= 0));
        if (tokens) {
            if (start >= 0) tokens->push_back(start);
            tokens->insert(tokens->end(), count, pad);
            if (end >= 0) tokens->push_back(end);
        }
        consumed = place + image_placeholder.size();
    }
    append(text.substr(consumed), images.empty());
    // Validate every image, delimiter and text suffix before launching even
    // the first encoder. The counting endpoint never allocates padding.
    for (size_t i = 0; i < pending.size(); ++i) {
        const int pos = static_cast<int>(pending[i].first);
        if (embed(i, pos, context - pos - (end >= 0)) != pending[i].count)
            throw std::logic_error("Vision encoder row count differs from the planned image grid");
    }
    return total;
}

size_t vision_prompt_token_count(const VisionInfo& info, const BpeTokenizer& tokenizer,
    std::string_view text, std::span<const Image* const> images, std::span<const size_t> offsets) {
    return plan_vision_prompt(info, tokenizer, text, images, offsets, 0, {}, nullptr);
}

std::vector<int32_t> vision_prompt_tokens(const VisionInfo& info, const BpeTokenizer& tokenizer,
    std::string_view text, std::span<const Image* const> images, std::span<const size_t> offsets,
    int context, const std::function<size_t(size_t, int, int)>& embed) {
    std::vector<int32_t> tokens;
    plan_vision_prompt(info, tokenizer, text, images, offsets, context, embed, &tokens);
    return tokens;
}

#ifdef FUSIONRT_ENABLE_CUDA
namespace {

struct VisionTensor {
    Tensor dev;
    HostTensor host;

    bool present() const { return dev.data != nullptr || !host.bytes().empty(); }
    int64_t dim(size_t i) const { return dev.data ? dev.shape[i] : host.desc.shape[i]; }
    Tensor resolve(CudaContext& ctx) const {
        return dev.data ? dev : ctx.upload(host, false);
    }
};

struct Affine {
    VisionTensor weight, bias;
    std::array<float, 2> input_range{-INFINITY, INFINITY}, output_range{-INFINITY, INFINITY};
    bool clamp_input = false, clamp_output = false;
};

struct VisionBlock {
    Affine attn_norm, qkv, q, k, v, o, q_norm, k_norm, attn_post;
    Affine ffn_norm, up, gate, down, ffn_post;
    Affine deepstack_norm, deepstack_up, deepstack_down;
};

float lerp(float a, float b, float t) { return a + (b - a) * t; }

template<class Sample>
float bilinear(float x, float y, int w, int h, Sample sample) {
    x = std::clamp(x, 0.0f, static_cast<float>(w - 1));
    y = std::clamp(y, 0.0f, static_cast<float>(h - 1));
    const int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
    const int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
    return lerp(lerp(sample(x0, y0), sample(x1, y0), x - x0),
                lerp(sample(x0, y1), sample(x1, y1), x - x0), y - y0);
}

// Pillow bicubic coefficients, with antialiasing when downsampling and RGB8 rounding per pass.
void resize_cubic_axis(const Image& src, Image& dst, bool horizontal) {
    const int in = horizontal ? src.width : src.height;
    const int out = horizontal ? dst.width : dst.height;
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
}

Image resize_gemma4_image(const Image& src, int width, int height) {
    Image result{width, height, std::vector<uint8_t>(static_cast<size_t>(width) * height * 3)};
    if (src.width == width) {
        resize_cubic_axis(src, result, false);
    } else if (src.height == height) {
        resize_cubic_axis(src, result, true);
    } else {
        Image horizontal{width, src.height, std::vector<uint8_t>(static_cast<size_t>(width) * src.height * 3)};
        resize_cubic_axis(src, horizontal, true);
        resize_cubic_axis(horizontal, result, false);
    }
    return result;
}

void copy_rows(CudaContext& ctx, float* dst, const float* src, size_t size) {
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(dst, src, size * sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream()));
}

GgufFile load_mmproj_header(const std::string& path) {
    GgufFile file;
    std::string error;
    if (!file.load(path, &error, false)) throw std::invalid_argument("Cannot load mmproj: " + error);
    return file;
}

void load_safetensors_vision_preprocessor(const std::string& path, VisionInfo& info,
                                          std::array<float, 3>& mean, std::array<float, 3>& stddev) {
    const auto dir = vision_source_dir(path);
    mean = {0.5f, 0.5f, 0.5f};
    stddev = {0.5f, 0.5f, 0.5f};
    configure_qwen_pixels(info, {}, {});
    auto config = dir / "preprocessor_config.json";
    if (!std::filesystem::exists(config)) {
        config = dir / "processor_config.json";
        if (!std::filesystem::exists(config)) return;
    }
    std::ifstream input(config);
    if (!input) throw std::invalid_argument("Cannot read vision processor configuration");
    std::ostringstream content;
    content << input.rdbuf();
    const JsonValue root = JsonValue::parse(content.str());
    if (!root.is_object()) throw std::invalid_argument("Invalid vision processor configuration");
    const auto& outer = root.as_object();
    const auto& po = outer.contains("image_processor") && outer.at("image_processor").is_object()
        ? outer.at("image_processor").as_object() : outer;
    auto integer = [](const JsonObject& obj, const char* key) -> std::optional<int64_t> {
        auto it = obj.find(key);
        if (it == obj.end() || it->second.is_null()) return {};
        if (!it->second.is_int() || it->second.as_int() <= 0)
            throw std::invalid_argument(std::string("Invalid vision processor field: ") + key);
        return it->second.as_int();
    };
    if (integer(po, "patch_size").value_or(info.patch_size) != info.patch_size ||
        integer(po, "merge_size").value_or(info.spatial_merge) != info.spatial_merge ||
        integer(po, "spatial_merge_size").value_or(info.spatial_merge) != info.spatial_merge)
        throw std::invalid_argument("Vision processor patch/merge dimensions disagree with vision_config");
    auto lo = integer(po, "min_pixels"), hi = integer(po, "max_pixels");
    if (po.contains("size") && po.at("size").is_object()) {
        const auto& size = po.at("size").as_object();
        if (!lo) lo = integer(size, "shortest_edge");
        if (!hi) hi = integer(size, "longest_edge");
    }
    configure_qwen_pixels(info, lo, hi);
    auto load_rgb = [&](const char* key, std::array<float, 3>& dst) {
        if (!po.contains(key) || !po.at(key).is_array()) return;
        const auto& arr = po.at(key).as_array();
        if (arr.size() != 3) return;
        for (size_t i = 0; i < 3; ++i) {
            dst[i] = static_cast<float>(arr[i].as_double(dst[i]));
            if (!std::isfinite(dst[i])) throw std::invalid_argument("Invalid vision normalization values");
        }
    };
    load_rgb("image_mean", mean);
    load_rgb("image_std", stddev);
    if (std::ranges::any_of(stddev, [](float x) { return x <= 0; }))
        throw std::invalid_argument("Vision image_std must be positive");
}

size_t mmproj_arena_bytes(const GgufFile& file, const VisionInfo& g) {
    const bool gemma4 = gemma4_projector(g.projector);
    if (!qwen_projector(g.projector) && !gemma4 && g.projector != "gemma" && g.projector != "gemma3" &&
        g.projector != "mlp" && g.projector != "clip")
        throw std::invalid_argument("Unsupported mmproj projector: " + g.projector);

    const int hd = g.hidden_size / g.heads;
    size_t bytes = 256 + (gemma4 ? detail::checked_align_up(static_cast<size_t>(hd) * sizeof(float), size_t{256}) : 0);
    for (const auto& t : file.tensors()) {
        if ((!t.name.starts_with("v.") && !t.name.starts_with("mm.")) || t.name == "v.position_embd.weight") continue;
        if (t.name.starts_with("mm.a.")) continue;
        if (t.name.starts_with("v.deepstack.") && g.projector != "qwen3vl_merger")
            throw std::invalid_argument("Unsupported mmproj extension tensor: " + t.name);
        if (t.shape.size() == 1 && static_cast<uint64_t>(t.shape[0]) > std::numeric_limits<size_t>::max() / sizeof(float))
            throw std::invalid_argument("Vision weights are too large");
        const size_t n = t.shape.size() == 1 ? static_cast<size_t>(t.shape[0]) * sizeof(float) : t.nbytes;
        bytes = fit_offload::add(bytes, detail::checked_align_up(n, size_t{256}));
    }
    return bytes;
}

struct VisionMemoryShortfall : std::runtime_error {
    VisionMemoryShortfall(std::string message, size_t bytes)
        : std::runtime_error(std::move(message)), deficit(bytes) {}
    size_t deficit;
};

size_t require_vision_memory(CudaContext& ctx, size_t bytes, size_t generation_reserve_bytes,
                           const char* allocation, bool tight_budget = false) {
    const auto memory = sample_cuda_memory(ctx, true);
    const size_t headroom = memory.headroom();
    const size_t margin = memory.static_reserve(ctx.device_profile().elastic_vram);
    const auto profile_headroom = memory.profile_headroom(ctx.device_profile().vram_total_mb);
    // Planned vision weights and transient per-request image embeddings use live
    // physical headroom minus the runtime cushion rather than permanent WDDM
    // placement margin, while still honoring profile caps and generation reserve.
    size_t available = tight_budget && memory.nvml_free && !profile_headroom
        ? memory.tight_eager_headroom()
        : headroom - std::min(headroom, margin);
    if (profile_headroom) available = std::min(available, *profile_headroom);
    const size_t usable = available - std::min(available, generation_reserve_bytes);
    if (bytes <= usable) return usable;
    // When usable is saturated at zero, the shortage also includes any
    // outstanding reserve and WDDM debt. Return that space before retrying.
    const size_t cushion = tight_budget && memory.nvml_free && !profile_headroom
        ? fit_offload::kRuntimeHeadroom : margin;
    const auto need = fit_offload::add(bytes, generation_reserve_bytes);
    const auto room = memory.room_for(fit_offload::add(need, cushion));
    throw VisionMemoryShortfall(std::string(allocation) + " needs " + std::to_string(bytes) +
                                " device bytes, but the live budget after reserving generation memory is " +
                                std::to_string(usable), std::max(room.yield_bytes, need - available));
}

}  // namespace

struct VisionEncoder::Weights {
    VisionInfo info;
    CudaArena arena;
    std::shared_ptr<const SafetensorsCheckpoint> checkpoint;
    std::shared_ptr<const GgufFile> gguf;
    Affine patch, temporal, pre_norm, post_norm, projector, projector_down, projector_norm;
    VisionTensor cls, v_norm, std_bias, std_scale, soft_norm;
    HostTensor position;
    std::vector<VisionBlock> layers;
    std::array<float, 3> mean{}, stddev{1,1,1};
    float eps = 1e-6f, theta = 0;
    int window = 0, window_pattern = 0, deepstack_layers = 0;
#ifdef _WIN32
    // Non-owning views of streamed file-backed weights. The checkpoint or
    // GGUF above and the host tensors retain their mappings for this lifetime.
    std::vector<std::span<const uint8_t>> streamed_views;
#endif
    bool streamed = false;
    bool qwen = false, gemma = false, gemma4 = false, rms = false, gelu = true, quick = false;
};

namespace {

struct SafetensorsVisionLayout {
    struct Upload { const SafetensorsEntry* source; VisionTensor* target; };
    const SafetensorsEntry* patch;
    std::vector<Upload> uploads;
};

SafetensorsVisionLayout bind_safetensors_vision_weights(const SafetensorsCheckpoint& sf, auto& w) {
    const auto& g = w.info;
    const auto* patch = find_safetensors_patch(sf, g);
    if (!patch) throw std::invalid_argument("Unsupported or missing Safetensors patch_embed.proj.weight");
    SafetensorsVisionLayout layout{patch, {}};
    const auto bind = [&](VisionTensor& target, const std::string& name, std::vector<int64_t> shape, bool required) {
        const auto* source = sf.find_tensor(name);
        if (!source) {
            if (required) throw std::invalid_argument("Missing Safetensors vision tensor: " + name);
            return false;
        }
        if (source->shape != shape || source->dtype == DType::I32)
            throw std::invalid_argument("Invalid Safetensors vision tensor shape or dtype: " + name);
        layout.uploads.push_back({source, &target});
        return true;
    };
    const auto affine = [&](Affine& target, const std::string& base, int64_t rows, int64_t cols, bool required = true) {
        if (bind(target.weight, base + ".weight", cols ? std::vector<int64_t>{rows, cols} : std::vector<int64_t>{rows}, required))
            bind(target.bias, base + ".bias", {rows}, false);
    };

    const int H = g.hidden_size;
    bind(w.patch.bias, "model.visual.patch_embed.proj.bias", {H}, false);
    w.layers.resize(g.layers);  // Keep upload targets stable while binding each layer.
    for (int i = 0; i < g.layers; ++i) {
        auto& layer = w.layers[i];
        const std::string b = "model.visual.blocks." + std::to_string(i) + ".";
        affine(layer.attn_norm, b + "norm1", H, 0);
        affine(layer.qkv, b + "attn.qkv", 3 * H, H);
        affine(layer.o, b + "attn.proj", H, H);
        affine(layer.ffn_norm, b + "norm2", H, 0);
        const auto* fc1 = sf.find_tensor(b + "mlp.linear_fc1.weight");
        if (!fc1 || fc1->shape.size() != 2 || fc1->shape[0] <= 0 || fc1->shape[0] > 32768)
            throw std::invalid_argument("Invalid Safetensors vision FFN width");
        const auto I = fc1->shape[0];
        affine(layer.up, b + "mlp.linear_fc1", I, H);
        affine(layer.down, b + "mlp.linear_fc2", H, I);
    }
    affine(w.post_norm, "model.visual.merger.norm", H, 0, false);
    const auto* m2 = sf.find_tensor("model.visual.merger.linear_fc2.weight");
    if (!m2 || m2->shape.size() != 2 || m2->shape[0] != g.output_size || m2->shape[1] <= 0 || m2->shape[1] > 32768)
        throw std::invalid_argument("Invalid Safetensors vision merger projection");
    const int merged = H * g.spatial_merge * g.spatial_merge;
    const auto mid = m2->shape[1];
    affine(w.projector, "model.visual.merger.linear_fc1", mid, merged);
    affine(w.projector_down, "model.visual.merger.linear_fc2", g.output_size, mid);
    return layout;
}

size_t safetensors_vision_arena_bytes(const SafetensorsVisionLayout& layout) {
    size_t bytes = 0;
    const auto add_tensor = [&](size_t n) {
        bytes = fit_offload::add(detail::checked_align_up(bytes, size_t{256}), n);
    };
    const size_t patch_half = (layout.patch->end - layout.patch->begin) / 2;
    add_tensor(patch_half);
    add_tensor(patch_half);
    for (const auto& [source, target] : layout.uploads) {
        // Vectors are uploaded as F32; matrices keep their checkpoint dtype.
        add_tensor(source->shape.size() == 1 ? static_cast<size_t>(source->shape[0]) * sizeof(float)
                                              : static_cast<size_t>(source->end - source->begin));
    }
    return bytes;
}

}  // namespace

bool VisionEncoder::has_embedded_vision(const std::string& path) {
    return has_embedded_safetensors_vision(path);
}

VisionEncoder::WeightPlan VisionEncoder::plan_weights(const std::string& path) {
    WeightPlan plan;
    if (path.empty()) return plan;
    if (is_safetensors_vision_source(path)) {
        Weights weights;
        if (!load_safetensors_vision_info(path, weights.info))
            throw std::invalid_argument("Safetensors checkpoint has no supported vision_config");
        auto checkpoint = std::make_shared<SafetensorsCheckpoint>();
        std::string err;
        if (!checkpoint->load(path, &err)) throw std::invalid_argument("Cannot load Safetensors vision weights: " + err);
        plan.bytes_ = safetensors_vision_arena_bytes(bind_safetensors_vision_weights(*checkpoint, weights));
        plan.info_ = std::move(weights.info);
        load_safetensors_vision_preprocessor(path, plan.info_, plan.mean_, plan.stddev_);
        plan.checkpoint_ = std::move(checkpoint);
    } else {
        plan.gguf_ = std::make_shared<GgufFile>(load_mmproj_header(path));
        plan.info_ = VisionInfo::from_gguf(*plan.gguf_);
        plan.bytes_ = mmproj_arena_bytes(*plan.gguf_, plan.info_);
    }
    return plan;
}

size_t VisionEncoder::planned_weight_bytes(const std::string& path) { return plan_weights(path).bytes(); }

VisionEncoder::VisionEncoder(CudaContext& ctx, const std::string& path, int text_hidden_size,
                             size_t planned_device_bytes, size_t generation_reserve_bytes)
    : VisionEncoder(ctx, plan_weights(path), text_hidden_size, planned_device_bytes, generation_reserve_bytes, false) {}

VisionEncoder::VisionEncoder(CudaContext& ctx, const WeightPlan& plan, int text_hidden_size,
                             size_t generation_reserve_bytes)
    : VisionEncoder(ctx, plan, text_hidden_size, plan.bytes(), generation_reserve_bytes, false) {}

std::unique_ptr<VisionEncoder> VisionEncoder::create_streamed(CudaContext& ctx, const WeightPlan& plan,
                                                              int text_hidden_size) {
    return std::unique_ptr<VisionEncoder>(new VisionEncoder(ctx, plan, text_hidden_size, 0, 0, true));
}

VisionEncoder::VisionEncoder(CudaContext& ctx, const WeightPlan& plan, int text_hidden_size,
                             size_t planned_device_bytes, size_t generation_reserve_bytes, bool streamed)
    : weights_(std::make_unique<Weights>()) {
    const auto device = ctx.activate();
    auto& w = *weights_;
    w.streamed = streamed;
    std::optional<CudaContext::WeightUploadBatch> load_batch;
    if (!streamed) load_batch.emplace(ctx);
    auto store = [&](VisionTensor& dst, HostTensor src, std::vector<int64_t> shape, const std::string& name) {
        if (streamed) {
            src.desc.name = name;
            src.desc.ndim = static_cast<int>(shape.size());
            for (int i = 0; i < 4; ++i) src.desc.shape[i] = i < src.desc.ndim ? shape[static_cast<size_t>(i)] : 1;
            src.desc.recompute_contiguous_strides();
#ifdef _WIN32
            if (src.is_file_backed() && !src.is_pinned()) w.streamed_views.push_back(src.bytes());
#endif
            dst.host = std::move(src);
        } else {
            dst.dev = w.arena.alloc_tensor(std::move(shape), src.desc.dtype, name);
            ctx.upload_into(src, dst.dev);
        }
    };
    if (plan.checkpoint_) {
        w.info = plan.info_;
        w.mean = plan.mean_;
        w.stddev = plan.stddev_;
        const auto& g = w.info;
        if (text_hidden_size != g.output_size)
            throw std::invalid_argument("Embedded vision output width does not match the text model");
        w.qwen = true;
        w.rms = false;
        w.gelu = true;
        w.quick = false;
        w.eps = 1e-6f;
        w.theta = 10000.0f;

        const auto& sf = *plan.checkpoint_;
        const auto layout = bind_safetensors_vision_weights(sf, w);
        const size_t bytes = safetensors_vision_arena_bytes(layout);
        if (!streamed) {
            if (planned_device_bytes && planned_device_bytes != bytes)
                throw std::runtime_error("Vision device size changed after placement planning");
            require_vision_memory(ctx, bytes, generation_reserve_bytes, "vision", planned_device_bytes != 0);
            w.arena.init(bytes);
        } else {
            w.checkpoint = plan.checkpoint_;
        }

        const int H = g.hidden_size, P = g.patch_size;
        const auto patch_dtype = layout.patch->dtype;
        const auto patch_weights = sf.view_tensor_bytes(layout.patch->name);
        {
            const size_t elem = dtype_type_size(patch_dtype);
            const size_t spatial = static_cast<size_t>(P) * P * elem;
            auto t0 = HostTensor::create({H, 3 * P * P}, patch_dtype);
            auto t1 = HostTensor::create({H, 3 * P * P}, patch_dtype);
            const uint8_t* src_b = patch_weights.data();
            for (int h = 0; h < H; ++h) {
                for (int c = 0; c < 3; ++c) {
                    const size_t dst_off = (static_cast<size_t>(h) * 3 + c) * spatial;
                    const size_t src0 = ((static_cast<size_t>(h) * 3 + c) * 2 + 0) * spatial;
                    const size_t src1 = ((static_cast<size_t>(h) * 3 + c) * 2 + 1) * spatial;
                    std::memcpy(t0.storage.data() + dst_off, src_b + src0, spatial);
                    std::memcpy(t1.storage.data() + dst_off, src_b + src1, spatial);
                }
            }
            store(w.patch.weight, std::move(t0), {H, 3 * P * P}, "v.patch_embd.weight");
            store(w.temporal.weight, std::move(t1), {H, 3 * P * P}, "v.patch_embd.weight.1");
        }
        for (const auto& [source, target] : layout.uploads) {
            auto host = sf.view_tensor(source->name);
            if (source->shape.size() == 1) host = model_io::to_f32_host(host);
            store(*target, std::move(host), source->shape, source->name);
        }
        if (sf.find_tensor("model.visual.pos_embed.weight")) {
            w.position = model_io::to_f32_host(sf.view_tensor("model.visual.pos_embed.weight"));
            if (w.position.desc.ndim != 2 || w.position.desc.shape[1] != H)
                throw std::invalid_argument("Invalid Safetensors vision pos_embed shape");
        }
        return;
    }
    if (!plan.gguf_) throw std::invalid_argument("Missing vision weight source");
    const auto& file = *plan.gguf_;
    w.info = plan.info_;
    const auto& g = w.info;
    w.qwen = qwen_projector(g.projector);
    w.gemma4 = gemma4_projector(g.projector);
    w.gemma = w.gemma4 || g.projector == "gemma" || g.projector == "gemma3";
    const bool qwen25 = g.projector.starts_with("qwen25") || g.projector.starts_with("qwen2.5");
    if (text_hidden_size != g.output_size) throw std::invalid_argument("mmproj output width does not match the text model");
    const int H = g.hidden_size, hd = H / g.heads, P = g.patch_size;
    w.eps = static_cast<float>(file.get_float("clip.vision.attention.layer_norm_epsilon", 1e-6));
    w.theta = static_cast<float>(file.get_float("clip.vision.rope.freq_base", w.qwen ? 10000 : w.gemma4 ? 100 : 0));
    w.rms = qwen25 || w.gemma4 || file.get_bool("clip.vision.use_rms_norm", false);
    w.gelu = w.gemma4 || !file.get_bool("clip.use_silu", qwen25);
    w.quick = !w.qwen && !w.gemma && file.find_tensor("v.class_embd") && !file.get_bool("clip.use_gelu", false);
    w.window_pattern = static_cast<int>(file.get_int("clip.vision.n_wa_pattern", 0));
    w.window = static_cast<int>(file.get_int("clip.vision.window_size", 112)) / (P * g.spatial_merge) * g.spatial_merge;
    if (!(w.eps > 0) || !std::isfinite(w.eps) || w.theta < 0 || !std::isfinite(w.theta) ||
        (w.theta && hd % 4) || w.window_pattern < 0 || (w.window_pattern && w.window < 1)) {
        throw std::invalid_argument("Invalid vision normalization, RoPE or attention window");
    }
    auto channels = [&](const char* key, auto& target) {
        const auto values = file.get_float_array(key);
        if (values.empty()) return;
        if (values.size() != target.size() || std::any_of(values.begin(), values.end(), [](float x) { return !std::isfinite(x); }))
            throw std::invalid_argument("Invalid vision color normalization");
        std::copy(values.begin(), values.end(), target.begin());
    };
    channels("clip.vision.image_mean", w.mean);
    channels("clip.vision.image_std", w.stddev);
    if (std::any_of(w.stddev.begin(), w.stddev.end(), [](float x) { return !(x > 0); }))
        throw std::invalid_argument("Invalid vision image standard deviation");

    const size_t bytes = plan.bytes();
    if (!streamed) {
        if (planned_device_bytes && planned_device_bytes != bytes)
            throw std::runtime_error("mmproj device size changed after placement planning");
        require_vision_memory(ctx, bytes, generation_reserve_bytes, "mmproj", planned_device_bytes != 0);
        w.arena.init(bytes);
    } else {
        w.gguf = plan.gguf_;
    }
    auto load = [&](const std::string& name, int64_t rows, int64_t cols, bool required) {
        VisionTensor vt;
        if (!file.find_tensor(name)) {
            if (required) throw std::invalid_argument("Missing mmproj tensor: " + name);
            return vt;
        }
        auto src = file.view_tensor(name);
        if ((cols == 0 && (src.desc.ndim != 1 || src.desc.shape[0] != rows)) ||
            (cols != 0 && (src.desc.ndim < 2 || src.desc.shape[0] != rows || src.desc.numel() / rows != cols ||
                           (src.desc.ndim != 2 && !name.starts_with("v.patch_embd.weight")))) ||
            src.desc.dtype == DType::I32) {
            throw std::invalid_argument("Invalid mmproj tensor shape or dtype: " + name);
        }
        if (cols == 0) src = model_io::to_f32_host(src);
        store(vt, std::move(src), cols ? std::vector<int64_t>{rows, cols} : std::vector<int64_t>{rows}, name);
        return vt;
    };
    auto affine = [&](const std::string& base, int64_t rows, int64_t cols, bool required = true) {
        Affine result;
        result.weight = load(base + ".weight", rows, cols, required);
        if (result.weight.present()) result.bias = load(base + ".bias", rows, 0, false);
        if (result.weight.present() && cols && w.gemma4) {
            auto range = [&](const std::string& tag, std::array<float, 2>& bounds) {
                bool have = false;
                for (int i = 0; i < 2; ++i) {
                    const auto key = base + tag + (i == 0 ? "_min" : "_max");
                    if (!file.find_tensor(key)) continue;
                    const auto value = model_io::to_f32_host(file.view_tensor(key));
                    if (value.desc.numel() != 1 || std::isnan(value.data<float>()[0]))
                        throw std::invalid_argument("Invalid mmproj clamp bound: " + key);
                    bounds[i] = value.data<float>()[0];
                    have = true;
                }
                if (bounds[0] > bounds[1]) throw std::invalid_argument("Invalid mmproj clamp bounds: " + base);
                return have;
            };
            result.clamp_input = range(".input", result.input_range);
            result.clamp_output = range(".output", result.output_range);
        }
        return result;
    };
    w.patch = affine("v.patch_embd", H, 3 * P * P);
    w.temporal.weight = load("v.patch_embd.weight.1", H, 3 * P * P, false);
    w.cls = load("v.class_embd", H, 0, false);
    if (w.cls.present() && w.theta) throw std::invalid_argument("Vision class token with 2D RoPE is unsupported");
    w.pre_norm = affine("v.pre_ln", H, 0, false);
    w.post_norm = affine("v.post_ln", H, 0, false);
    if (file.find_tensor("v.position_embd.weight")) {
        w.position = model_io::to_f32_host(file.view_tensor("v.position_embd.weight"));
        const auto& d = w.position.desc;
        if (w.gemma4 ? d.ndim != 3 || d.shape[0] != 2 || d.shape[2] != H : d.ndim != 2 || d.shape[1] != H)
            throw std::invalid_argument("Invalid vision position embedding shape");
    }
    const auto features = file.get_int_array("clip.vision.feature_layer");
    if (features.size() > 1) throw std::invalid_argument("Multiple CLIP feature layers are unsupported");
    int layers = g.layers;
    if (!features.empty()) {
        layers = features.front() < 0 ? g.layers + features.front() + 1 : features.front();
        if (layers < 0 || layers > g.layers) throw std::invalid_argument("Invalid CLIP vision feature layer");
    } else if (w.cls.present() && layers > 0) --layers;
    for (int i = 0; i < layers; ++i) {
        const std::string b = "v.blk." + std::to_string(i) + ".";
        VisionBlock layer;
        layer.attn_norm = affine(b + "ln1", H, 0);
        layer.qkv = affine(b + "attn_qkv", 3 * H, H, false);
        if (!layer.qkv.weight.present()) {
            layer.q = affine(b + "attn_q", H, H);
            layer.k = affine(b + "attn_k", H, H);
            layer.v = affine(b + "attn_v", H, H);
        }
        layer.o = affine(b + "attn_out", H, H);
        layer.q_norm = affine(b + "attn_q_norm", hd, 0, false);
        layer.k_norm = affine(b + "attn_k_norm", hd, 0, false);
        layer.attn_post = affine(b + "attn_post_norm", H, 0, false);
        layer.ffn_norm = affine(b + "ln2", H, 0);
        const auto* ff = file.find_tensor(b + "ffn_up.weight");
        if (!ff || ff->shape.size() != 2 || ff->shape[0] > 32768) throw std::invalid_argument("Invalid mmproj FFN width");
        const auto I = ff->shape[0];
        layer.up = affine(b + "ffn_up", I, H);
        layer.gate = affine(b + "ffn_gate", I, H, false);
        layer.down = affine(b + "ffn_down", H, I);
        layer.ffn_post = affine(b + "ffn_post_norm", H, 0, false);
        const std::string ds = "v.deepstack." + std::to_string(i) + ".";
        if (file.find_tensor(ds + "fc1.weight") || file.find_tensor(ds + "fc2.weight") ||
            file.find_tensor(ds + "norm.weight")) {
            const int merged = H * g.spatial_merge * g.spatial_merge;
            const auto* fc2 = file.find_tensor(ds + "fc2.weight");
            if (!fc2 || fc2->shape.size() != 2 || fc2->shape[1] <= 0 || fc2->shape[1] > 32768)
                throw std::invalid_argument("Invalid DeepStack projector: " + ds);
            layer.deepstack_norm = affine(ds + "norm", merged, 0);
            layer.deepstack_up = affine(ds + "fc1", fc2->shape[1], merged);
            layer.deepstack_down = affine(ds + "fc2", text_hidden_size, fc2->shape[1]);
            ++w.deepstack_layers;
        }
        w.layers.push_back(std::move(layer));
    }
    if (w.gemma4) {
        store(w.v_norm, model_io::make_ones_f32({hd}), {hd}, "v.v_norm");
        w.std_bias = load("v.std_bias", H, 0, false);
        w.std_scale = load("v.std_scale", H, 0, false);
        if (w.std_bias.present() != w.std_scale.present())
            throw std::invalid_argument("Expected both Gemma vision standardization vectors");
    }
    if (w.gemma && !w.gemma4) w.soft_norm = load("mm.soft_emb_norm.weight", H, 0, false);
    w.projector_norm = affine("mm.input_norm", H, 0, false);
    const auto* last = projection(file);
    const auto weight_suffix = std::string_view(".weight");
    const std::string name = last->name.substr(0, last->name.size() - weight_suffix.size());
    const int merged = H * (w.gemma ? 1 : g.spatial_merge * g.spatial_merge);
    if (gemma3_projection(g, *last)) {
        if (dtype_is_quantized(last->dtype) || last->dtype == DType::I32 || last->shape[1] != text_hidden_size)
            throw std::invalid_argument("Expected floating-point Gemma vision projection");
        const auto src = file.view_tensor(last->name);
        const size_t stride = dtype_type_size(last->dtype);
        auto transposed = HostTensor::create({text_hidden_size, H}, last->dtype);
        for (int i = 0; i < H; ++i) for (int j = 0; j < text_hidden_size; ++j) {
            const auto read = (static_cast<size_t>(i) * text_hidden_size + j) * stride;
            const auto write = (static_cast<size_t>(j) * H + i) * stride;
            std::memcpy(transposed.storage.data() + write, src.bytes().data() + read, stride);
        }
        store(w.projector.weight, std::move(transposed), {text_hidden_size, H}, last->name);
    } else if (name == "mm.2") {
        const auto mid = last->shape[1];
        if (mid <= 0 || mid > 32768) throw std::invalid_argument("Invalid vision MLP width");
        w.projector = affine("mm.0", mid, merged);
        w.projector_down = affine(name, text_hidden_size, mid);
    } else {
        w.projector = affine(name, text_hidden_size, merged);
    }
}

VisionEncoder::~VisionEncoder() = default;
const VisionInfo& VisionEncoder::info() const { return weights_->info; }
bool VisionEncoder::is_streamed() const { return weights_->streamed; }

VisionEmbedding VisionEncoder::encode(CudaContext& ctx, const Image& image, int max_tokens,
                                      size_t generation_reserve_bytes, CachedVisionImage* cache,
                                      bool cache_verified) const {
    const auto runtime = ctx.lock_runtime();
    const auto device = ctx.activate();
    const auto& w = *weights_;
    const auto& g = w.info;
    const int P = g.patch_size, H = g.hidden_size, merge = g.spatial_merge, hd = H / g.heads;
    const auto [gx, gy] = g.patch_grid(image);
    const auto patch_count = static_cast<int64_t>(gx) * gy;
    if (patch_count / (merge * merge) >= max_tokens)
        throw std::invalid_argument("Image tokens leave no room in the text context");
    const int patches = static_cast<int>(patch_count), count = patches / (merge * merge);
    const int cls = w.cls.present() ? 1 : 0, rows = patches + cls;
    // flash_attention_impl.cuh places queries along X for tiled noncausal
    // FP32 heads. The fallback uses one grid-Y workgroup per query.
    if (!w.layers.empty() && rows > 65535 && hd != 72 && hd != 64 && hd != 128 && hd != 256 && hd != 512)
        throw std::invalid_argument("Untiled CUDA vision attention exceeds the 65535-row grid-Y limit");
    auto& scratch = ctx.scratch_arena();
    auto restore = scratch.scoped_rewind();
    namespace ws = vision_workspace;
    const auto need = ws::requirements(w, gx, gy);
    const auto available = ws::remaining(scratch);
    const auto minimum = need.plan(available);
    CudaArena extra;
    CudaArena::BorrowedScope redirect;
    auto alloc = [&](int n, int d) { return scratch.alloc_tensor({n, d}, DType::F32); };
    auto apply_linear = [&](const Tensor& in, const Affine& a, const Tensor& w_dev, const Tensor& b_dev,
                            Tensor& out, int n) {
        auto temporary = scratch.scoped_rewind();
        const int cols = static_cast<int>(w_dev.shape[0]);
        if (a.clamp_input) {
            const int input = static_cast<int>(w_dev.shape[1]);
            auto clipped = alloc(n, input);
            cuda_ops::clamp_f32(in.ptr<float>(), clipped.ptr<float>(), n * input, a.input_range[0], a.input_range[1], ctx.stream());
            model_io::vision_linear_cuda(ctx, clipped, w_dev, out, n);
        } else model_io::vision_linear_cuda(ctx, in, w_dev, out, n);
        if (a.clamp_output)
            cuda_ops::clamp_f32(out.ptr<float>(), out.ptr<float>(), n * cols, a.output_range[0], a.output_range[1], ctx.stream());
        if (b_dev.data)
            cuda_ops::add_bias_f32(out.ptr<float>(), b_dev.ptr<float>(), n, cols, cols, ctx.stream());
    };
    auto linear = [&](const Tensor& in, const Affine& a, Tensor& out, int n) {
        auto temporary = scratch.scoped_rewind();
        const auto weight = a.weight.resolve(ctx);
        const auto bias = a.bias.present() ? a.bias.resolve(ctx) : Tensor{};
        apply_linear(in, a, weight, bias, out, n);
    };
    auto norm = [&](const Tensor& in, const Affine& a, Tensor& out, int n, int d) {
        auto temporary = scratch.scoped_rewind();
        const Tensor w_dev = a.weight.resolve(ctx);
        const Tensor b_dev = a.bias.present() ? a.bias.resolve(ctx) : Tensor{};
        if (w.rms) {
            cuda_ops::rmsnorm_f32(in.ptr<float>(), w_dev.ptr<float>(), out.ptr<float>(), n, d, w.eps, ctx.stream());
            if (b_dev.data) cuda_ops::add_bias_f32(out.ptr<float>(), b_dev.ptr<float>(), n, d, d, ctx.stream());
        } else cuda_ops::layernorm_f32(in.ptr<float>(), w_dev.ptr<float>(), b_dev.data ? b_dev.ptr<float>() : nullptr,
                                       out.ptr<float>(), n, d, w.eps, ctx.stream());
    };
    VisionEmbedding output;
    if (g.projector == "qwen3vl_merger") {
        output.grid_width = gx / merge;
        output.grid_height = gy / merge;
    }
    output.storage = std::make_unique<CudaArena>();
    const size_t row_bytes = static_cast<size_t>(g.output_size) * sizeof(float);
    if (static_cast<size_t>(count) > std::numeric_limits<size_t>::max() / row_bytes)
        throw std::overflow_error("Image embedding size overflow");
    const auto feature_bytes = detail::checked_align_up(static_cast<size_t>(count) * row_bytes, size_t{256});
    const auto outputs = size_t{1} + static_cast<size_t>(w.deepstack_layers);
    if (feature_bytes > std::numeric_limits<size_t>::max() / outputs)
        throw std::overflow_error("DeepStack embedding size overflow");
    const auto output_bytes = feature_bytes * outputs;
    const bool reuse = cache && (cache_verified ? cache->matches_encoder(*this) : cache->matches(*this, image));
    const auto budget = require_vision_memory(ctx, fit_offload::add(output_bytes, reuse ? 0 : minimum.extra_bytes),
        generation_reserve_bytes, "Image embeddings and vision workspace", true);
    output.storage->init(output_bytes);
    output.rows = output.storage->alloc_tensor({count, g.output_size}, DType::F32);
    if (reuse) {
        cache->restore(ctx, output);
        return output;
    }
    const auto plan = need.for_attention(available, budget - output_bytes, minimum);
    if (plan.extra_bytes) extra.init(plan.extra_bytes);
    auto& separate = plan.redirect_scratch ? scratch : extra;
    std::array<Tensor, ws::attention_frames> reserved;
    for (int i = 0; i < plan.separate_frames; ++i)
        reserved[i] = separate.alloc_tensor({rows, H}, DType::F32);
    if (plan.redirect_scratch) redirect.attach(scratch, extra.base(), extra.capacity());
    auto frame = [&](int i) { return i < plan.separate_frames ? reserved[i] : alloc(rows, H); };
    const auto activation_rows = [](int n, int64_t width) {
        // Activation kernels round the element count up to a 256-thread CTA.
        constexpr int limit = std::numeric_limits<int>::max() - 255;
        if (width <= 0 || width > limit) throw std::invalid_argument("Invalid vision activation width");
        return std::min(n, limit / static_cast<int>(width));
    };
    auto project = [&](const Tensor& features, const Tensor& spare, const Affine& up, const Affine& down, Tensor& target) {
        const size_t reusable = static_cast<size_t>(spare.numel());
        const auto batch = ws::tile_rows(activation_rows(count, up.weight.dim(0)), ws::remaining(scratch),
            [&](int n, bool fast) { return ws::projection(up, down, n, reusable, fast); });
        for (int first = 0; first < count; first += batch) {
            auto tile = scratch.scoped_rewind();
            const int n = std::min(batch, count - first);
            const auto in = features.slice_dim0(first, n);
            auto out = target.slice_dim0(first, n);
            if (!down.weight.present()) {
                linear(in, up, out, n);
                continue;
            }
            const int mid = static_cast<int>(up.weight.dim(0));
            // The previous feature buffer is dead after merge/normalization.
            auto projected = size_t(n) * mid <= reusable
                ? Tensor::make_contiguous({n, mid}, DType::F32, Backend::CUDA, spare.ptr()) : alloc(n, mid);
            linear(in, up, projected, n);
            cuda_ops::vision_activation_f32(projected.ptr<float>(), n * mid, true, false, ctx.stream());
            linear(projected, down, out, n);
        }
    };
    // Batch streamed vision weight uploads through the pinned double-buffered
    // staging ring instead of stalling cudaStreamSynchronize on every projection.
    std::optional<CudaContext::WeightUploadBatch> upload_batch;
    if (w.streamed) upload_batch.emplace(ctx);
    Tensor hidden = frame(0);
    {
        auto temporary = scratch.scoped_rewind();
        HostTensor pixels({patches, 3 * P * P}, DType::F32);
        auto* dst = pixels.data<float>();
        Image resized;
        const Image* source = &image;
        if ((w.gemma4 || g.max_pixels) && (image.width != gx * P || image.height != gy * P)) {
            resized = resize_gemma4_image(image, gx * P, gy * P);
            source = &resized;
        }
        for (int y = 0; y < gy; ++y) for (int x = 0; x < gx; ++x) {
            for (int c = 0; c < 3; ++c) for (int py = 0; py < P; ++py) for (int px = 0; px < P; ++px) {
                const int ix = x * P + px, iy = y * P + py;
                if (w.gemma4) {
                    *dst++ = source->rgb[(static_cast<size_t>(iy) * source->width + ix) * 3 + c] / 255.f * 2.f - 1.f;
                    continue;
                }
                const auto sample = g.max_pixels
                    ? source->rgb[(static_cast<size_t>(iy) * source->width + ix) * 3 + c] / 255.f
                    : bilinear((ix + 0.5f) * image.width / (gx * P) - 0.5f,
                    (iy + 0.5f) * image.height / (gy * P) - 0.5f, image.width, image.height,
                    [&](int sx, int sy) { return image.rgb[(static_cast<size_t>(sy) * image.width + sx) * 3 + c] / 255.f; });
                *dst++ = (sample - w.mean[c]) / w.stddev[c];
            }
        }
        const auto batch = ws::tile_rows(patches, ws::remaining(scratch),
            [&](int n, bool fast) { return ws::patch(w, n, fast); });
        for (int first = 0; first < patches; first += batch) {
            auto tile = scratch.scoped_rewind();
            const int n = std::min(batch, patches - first);
            const auto d_pixels = n == patches ? ctx.upload(pixels, false) : ctx.upload(pixels.slice_dim0(first, n), false);
            auto patches_out = hidden.slice_dim0(cls + first, n);
            linear(d_pixels, w.patch, patches_out, n);
            if (w.temporal.weight.present()) {
                auto other = alloc(n, H);
                linear(d_pixels, w.temporal, other, n);
                cuda_ops::add_residual_f32(other.ptr<float>(), patches_out.ptr<float>(), patches_out.ptr<float>(), n * H, ctx.stream());
            }
        }
        if (cls) {
            auto c_tmp = scratch.scoped_rewind();
            const Tensor c_dev = w.cls.resolve(ctx);
            copy_rows(ctx, hidden.ptr<float>(), c_dev.ptr<float>(), H);
        }
    }
    if (!w.position.bytes().empty()) {
        auto temporary = scratch.scoped_rewind();
        HostTensor pos({rows, H}, DType::F32);
        auto* out = pos.data<float>();
        const auto* table = w.position.data<float>();
        if (w.gemma4) {
            const int side = static_cast<int>(w.position.desc.shape[1]);
            if (gx > side || gy > side) throw std::invalid_argument("Image exceeds vision position table");
            for (int y = 0; y < gy; ++y) for (int x = 0; x < gx; ++x) for (int d = 0; d < H; ++d)
                *out++ = table[x * H + d] + table[(side + y) * H + d];
        } else {
            const int n = static_cast<int>(w.position.desc.shape[0]) - cls;
            const int side = static_cast<int>(std::sqrt(static_cast<float>(std::max(0, n))));
            if (side < 1 || side * side != n) throw std::invalid_argument("Vision position table must be square");
            if (cls) out = std::copy_n(table, H, out);
            for (int y = 0; y < gy; ++y) for (int x = 0; x < gx; ++x) for (int d = 0; d < H; ++d) {
                *out++ = bilinear(static_cast<float>(x) * (side - 1) / std::max(1, gx - 1),
                    static_cast<float>(y) * (side - 1) / std::max(1, gy - 1), side, side,
                    [&](int ix, int iy) { return table[(cls + iy * side + ix) * H + d]; });
            }
        }
        auto dev = frame(1);
        ctx.upload_into(pos, dev);
        cuda_ops::add_residual_f32(dev.ptr<float>(), hidden.ptr<float>(), hidden.ptr<float>(), rows * H, ctx.stream());
    }
    if (w.pre_norm.weight.present()) {
        auto temporary = scratch.scoped_rewind();
        auto tmp = frame(1);
        norm(hidden, w.pre_norm, tmp, rows, H);
        copy_rows(ctx, hidden.ptr<float>(), tmp.ptr<float>(), size_t(rows) * H);
    }
    for (size_t i = 0; i < w.layers.size(); ++i) {
        auto temporary = scratch.scoped_rewind();
        const auto& l = w.layers[i];
        // Normalized input dies before attention; Q dies before the output projection.
        auto a = frame(1), q = frame(2), k = frame(3), v = frame(4);
        norm(hidden, l.attn_norm, a, rows, H);
        if (l.qkv.weight.present()) {
            auto projection = scratch.scoped_rewind();
            const auto weight = l.qkv.weight.resolve(ctx);
            const auto bias = l.qkv.bias.present() ? l.qkv.bias.resolve(ctx) : Tensor{};
            const std::array<Tensor*, 3> projections{&q, &k, &v};
            // The three contiguous output-channel ranges can write directly to
            // the attention inputs when the full packed result would not fit.
            const auto temp = ws::linear(l.qkv, rows, true) - ws::weights(l.qkv);
            if (ws::matrix(rows, 3 * H) + temp <= ws::remaining(scratch)) {
                auto packed = alloc(rows, 3 * H);
                apply_linear(a, l.qkv, weight, bias, packed, rows);
                for (int index = 0; index < 3; ++index) {
                    FUSIONRT_CUDA_CHECK(cudaMemcpy2DAsync(projections[index]->ptr(), H * sizeof(float), packed.ptr<float>() + index * H,
                        3 * H * sizeof(float), H * sizeof(float), rows, cudaMemcpyDeviceToDevice, ctx.stream()));
                }
            } else {
                for (int index = 0; index < 3; ++index) {
                    const auto b = bias.data ? bias.slice_dim0(index * H, H) : Tensor{};
                    apply_linear(a, l.qkv, weight.slice_dim0(index * H, H), b, *projections[index], rows);
                }
            }
        } else {
            linear(a, l.q, q, rows); linear(a, l.k, k, rows); linear(a, l.v, v, rows);
        }
        if (l.q_norm.weight.present()) { norm(q, l.q_norm, a, rows * g.heads, hd); std::swap(q, a); }
        if (l.k_norm.weight.present()) { norm(k, l.k_norm, a, rows * g.heads, hd); std::swap(k, a); }
        if (w.v_norm.present()) {
            auto vn_tmp = scratch.scoped_rewind();
            const Tensor vn_dev = w.v_norm.resolve(ctx);
            cuda_ops::rmsnorm_f32(v.ptr<float>(), vn_dev.ptr<float>(), a.ptr<float>(), rows * g.heads, hd, w.eps, ctx.stream());
            std::swap(v, a);
        }
        if (w.theta) {
            cuda_ops::rope_2d_f32(q.ptr<float>(), gy, gx, g.heads, hd, w.theta, ctx.stream(), w.qwen);
            cuda_ops::rope_2d_f32(k.ptr<float>(), gy, gx, g.heads, hd, w.theta, ctx.stream(), w.qwen);
        }
        const float scale = w.gemma4 ? 1.f : 1.f / std::sqrt(static_cast<float>(hd));
        auto attention = [&](const Tensor& tq, const Tensor& tk, const Tensor& tv, Tensor& to, int n) {
            if (cuda_ops::try_dense_attention_f32(ctx, tq.ptr<float>(), tk.ptr<float>(), tv.ptr<float>(),
                                                   to.ptr<float>(), n, g.heads, hd, scale)) return;
            cuda_ops::gqa_prefill_causal_f32(tq.ptr<float>(), tk.ptr<float>(), tv.ptr<float>(), to.ptr<float>(),
                n, g.heads, g.heads, hd, 0, n, scale, ctx.stream(), 0, DType::F32, {}, 0, false);
        };
        if (ws::window_rows(w, i, gx, gy)) {
            for (int y = 0; y < gy; y += w.window) for (int xx = 0; xx < gx; xx += w.window) {
                auto window = scratch.scoped_rewind();
                const int height = std::min(w.window, gy - y), width = std::min(w.window, gx - xx);
                const int n = height * width;
                auto tq = alloc(n, H), tk = alloc(n, H), tv = alloc(n, H), to = alloc(n, H);
                const int first = (y * gx + xx) * H;
                auto move = [&](float* dst, int stride, const float* src, int pitch) {
                    FUSIONRT_CUDA_CHECK(cudaMemcpy2DAsync(dst, stride * sizeof(float), src, pitch * sizeof(float),
                        width * H * sizeof(float), height, cudaMemcpyDeviceToDevice, ctx.stream()));
                };
                move(tq.ptr<float>(), width * H, q.ptr<float>() + first, gx * H);
                move(tk.ptr<float>(), width * H, k.ptr<float>() + first, gx * H);
                move(tv.ptr<float>(), width * H, v.ptr<float>() + first, gx * H);
                attention(tq, tk, tv, to, n);
                move(a.ptr<float>() + first, gx * H, to.ptr<float>(), width * H);
            }
        } else attention(q, k, v, a, rows);
        linear(a, l.o, q, rows);
        if (l.attn_post.weight.present()) { norm(q, l.attn_post, a, rows, H); std::swap(q, a); }
        cuda_ops::add_residual_f32(q.ptr<float>(), hidden.ptr<float>(), hidden.ptr<float>(), rows * H, ctx.stream());
        temporary.rewind();
        const int I = static_cast<int>(l.up.weight.dim(0));
        const int batch = ws::tile_rows(activation_rows(rows, I), ws::remaining(scratch),
            [&](int n, bool fast) { return ws::ffn(l, n, H, fast); });
        for (int first = 0; first < rows; first += batch) {
            auto tile = scratch.scoped_rewind();
            const int n = std::min(batch, rows - first);
            auto h = hidden.slice_dim0(first, n);
            auto x = alloc(n, H);
            norm(h, l.ffn_norm, x, n, H);
            auto intermediate = scratch.scoped_rewind();
            auto up = alloc(n, I);
            linear(x, l.up, up, n);
            if (l.gate.weight.present()) {
                auto gate_scope = scratch.scoped_rewind();
                auto gate = alloc(n, I);
                linear(x, l.gate, gate, n);
                (w.gelu ? cuda_ops::geglu_f32 : cuda_ops::swiglu_f32)(gate.ptr<float>(), up.ptr<float>(), up.ptr<float>(),
                                                                    n * I, ctx.stream());
            } else cuda_ops::vision_activation_f32(up.ptr<float>(), n * I, w.gelu, w.quick, ctx.stream());
            linear(up, l.down, x, n);
            intermediate.rewind();
            if (l.ffn_post.weight.present()) {
                auto post = alloc(n, H);
                norm(x, l.ffn_post, post, n, H);
                x = post;
            }
            cuda_ops::add_residual_f32(x.ptr<float>(), h.ptr<float>(), h.ptr<float>(), n * H, ctx.stream());
        }
        if (l.deepstack_norm.weight.present()) {
            auto merge_scratch = scratch.scoped_rewind();
            const int width = H * merge * merge;
            auto merged = frame(1).slice_dim0(0, patches).view({count, width});
            auto normalized = frame(2).slice_dim0(0, patches).view({count, width});
            cuda_ops::vision_merge_f32(hidden.ptr<float>(), merged.ptr<float>(), gy, gx, H, merge, false, ctx.stream());
            norm(merged, l.deepstack_norm, normalized, count, width);
            auto& feature = output.deepstack.emplace_back(output.storage->alloc_tensor({count, g.output_size}, DType::F32));
            project(normalized, merged, l.deepstack_up, l.deepstack_down, feature);
        }
    }
    Tensor features = hidden.slice_dim0(cls, patches);
    auto other = frame(1).slice_dim0(0, patches);
    for (const auto* layer : {&w.post_norm, &w.projector_norm}) {
        if (!layer->weight.present()) continue;
        norm(features, *layer, other, patches, H);
        std::swap(features, other);
    }
    if (merge > 1) {
        auto merged = w.gemma ? other.slice_dim0(0, count) : other.view({count, H * merge * merge});
        cuda_ops::vision_merge_f32(features.ptr<float>(), merged.ptr<float>(), gy, gx, H, merge, w.gemma, ctx.stream());
        std::swap(features, merged);
        other = w.gemma ? merged.slice_dim0(0, count) : merged;
    }
    if (w.gemma4) {
        cuda_ops::scale_f32(features.ptr<float>(), count * H, std::sqrt(static_cast<float>(H)), ctx.stream());
        if (w.std_bias.present()) {
            auto std_tmp = scratch.scoped_rewind();
            const Tensor sb = w.std_bias.resolve(ctx);
            const Tensor ss = w.std_scale.resolve(ctx);
            cuda_ops::vision_standardize_f32(features.ptr<float>(), sb.ptr<float>(), ss.ptr<float>(),
                                              count, H, ctx.stream());
        }
        auto ones_tmp = scratch.scoped_rewind();
        const auto ones = ctx.upload(model_io::make_ones_f32({H}), false);
        cuda_ops::rmsnorm_f32(features.ptr<float>(), ones.ptr<float>(), other.ptr<float>(), count, H, w.eps, ctx.stream());
        std::swap(features, other);
    } else if (w.soft_norm.present()) {
        auto sn_tmp = scratch.scoped_rewind();
        const Tensor sn = w.soft_norm.resolve(ctx);
        cuda_ops::rmsnorm_f32(features.ptr<float>(), sn.ptr<float>(), other.ptr<float>(), count, H, w.eps, ctx.stream());
        std::swap(features, other);
    }
    project(features, other, w.projector, w.projector_down, output.rows);
    if (upload_batch) upload_batch->finish();
    else ctx.synchronize();
    if (w.streamed) {
#ifdef _WIN32
        // The last DMA is complete. These are the only weights that won't be
        // needed for text generation, so give them back before trimming experts.
        if (elastic_host::under_pressure() && !elastic_host::host_memory_healthy()) {
            SYSTEM_INFO info{};
            GetSystemInfo(&info);
            for (auto view : w.streamed_views)
                elastic_host::retire_mapped_pages(view.data(), view.size(), info.dwPageSize);
        }
#endif
        elastic_host::reclaim_after_inference_phase();
    }
    if (cache) output.content_hash = cache->remember(ctx, *this, image, output);
    return output;
}

VisionPrompt encode_vision_prompt(CudaContext& ctx, const VisionEncoder& encoder, const BpeTokenizer& tokenizer,
                                   std::string_view text, std::span<const Image* const> images, int context,
                                   size_t generation_reserve_bytes, FusionModel* owner) {
    std::vector<size_t> offsets;
    for (size_t pos = text.find(image_placeholder); pos != text.npos;
         pos = text.find(image_placeholder, pos + image_placeholder.size())) {
        offsets.push_back(pos);
    }
    return encode_vision_prompt(ctx, encoder, tokenizer, text, images, offsets, context, generation_reserve_bytes, {}, owner);
}

VisionPrompt encode_vision_prompt(CudaContext& ctx, const VisionEncoder& encoder, const BpeTokenizer& tokenizer,
                                   std::string_view text, std::span<const Image* const> images,
                                   std::span<const size_t> offsets, int context, size_t generation_reserve_bytes,
                                   std::span<CachedVisionImage> cache, FusionModel* owner,
                                   std::span<const uint8_t> cache_verified) {
    VisionPrompt prompt;
    auto embed = [&](size_t i, int pos, int image_context) {
        const bool verified = i < cache_verified.size() && cache_verified[i] != 0;
        const auto encode = [&] {
            return encoder.encode(ctx, *images[i], image_context, generation_reserve_bytes,
                                  i < cache.size() ? &cache[i] : nullptr, verified);
        };
        try {
            prompt.images.push_back(encode());
        } catch (const VisionMemoryShortfall& pressure) {
            // Release the encoder's runtime lock before taking the model lock.
            // Re-sample the original budget; never assume freed pages were resident.
            if (!owner || !owner->yield_cuda_expert_memory(ctx, pressure.deficit)) throw;
            prompt.images.push_back(encode());
        }
        const auto& image = prompt.images.back();
        const auto& info = encoder.info();
        const bool bidirectional = gemma4_projector(info.projector) && info.output_size != 1536 && info.output_size != 2560;
        prompt.inputs_embeds.push_back({pos, image.rows, bidirectional, {},
                                       image.grid_width, image.grid_height, image.deepstack,
                                       image.content_hash});
        return static_cast<size_t>(image.rows.shape[0]);
    };
    prompt.tokens = vision_prompt_tokens(encoder.info(), tokenizer, text, images, offsets, context, embed);
    return prompt;
}
#endif

}  // namespace fusionrt
