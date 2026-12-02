#include "fusionrt/vision.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#ifdef FUSIONRT_ENABLE_CUDA
#include "cuda_dispatch.h"
#include "cuda_memory_budget.h"
#include "model_loader.h"
#include "fusionrt/cuda_kernels.h"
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
bool gemma4_projector(std::string_view type) { return type == "gemma4" || type == "gemma4v"; }
bool gemma3_projection(const VisionInfo& g, const GgufTensorInfo& t) {
    return (g.projector == "gemma3" || g.projector == "gemma") &&
           t.name == "mm.input_projection.weight" && t.shape[0] == g.hidden_size;
}

}  // namespace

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
    v.image_size = get("image_size", 448, v.patch_size, 8192);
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
    return v;
}

#ifdef FUSIONRT_ENABLE_CUDA
namespace {

struct Affine {
    Tensor weight, bias;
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

// Gemma 4 budgets image tokens after pooling. Align both axes to whole pooling cells.
constexpr int gemma4_min_image_tokens = 70;
constexpr int gemma4_max_image_tokens = 1120;

std::pair<int, int> gemma4_image_grid(const Image& image, int cell) {
    const double w = static_cast<double>(image.width) / cell;
    const double h = static_cast<double>(image.height) / cell;
    int nx = std::max(1, static_cast<int>(std::round(w)));
    int ny = std::max(1, static_cast<int>(std::round(h)));
    if (nx * ny < gemma4_min_image_tokens) {
        const double scale = std::sqrt(gemma4_min_image_tokens / (w * h));
        nx = static_cast<int>(std::ceil(w * scale));
        ny = static_cast<int>(std::ceil(h * scale));
    } else if (nx * ny > gemma4_max_image_tokens) {
        const double scale = std::sqrt(gemma4_max_image_tokens / (w * h));
        nx = std::max(1, static_cast<int>(std::floor(w * scale)));
        ny = std::max(1, static_cast<int>(std::floor(h * scale)));
    }
    return {nx, ny};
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

void require_vision_memory(CudaContext& ctx, size_t bytes, size_t generation_reserve_bytes,
                           const char* allocation, bool planned_weights = false) {
    const auto memory = sample_cuda_memory(ctx, true);
    const size_t headroom = memory.headroom();
    const size_t margin = memory.static_reserve(ctx.device_profile().elastic_vram);
    const double profiled_bytes = ctx.device_profile().vram_total_mb * 1024.0 * 1024.0;
    const bool profile_capped = profiled_bytes > 0 && profiled_bytes < static_cast<double>(memory.total);
    size_t available = planned_weights && memory.nvml_free && !profile_capped
        ? memory.tight_eager_headroom()
        : headroom - std::min(headroom, margin);
    if (profile_capped) {
        const auto limit = static_cast<size_t>(profiled_bytes);
        const auto used = memory.wddm ? memory.wddm->usage : memory.total - std::min(memory.total, memory.free);
        available = std::min(available, limit - std::min(limit, used));
    }
    const size_t usable = available - std::min(available, generation_reserve_bytes);
    if (bytes > usable)
        throw std::runtime_error(std::string(allocation) + " needs " + std::to_string(bytes) +
                                 " device bytes, but the live budget after reserving generation memory is " +
                                 std::to_string(usable));
}

}  // namespace

struct VisionEncoder::Weights {
    VisionInfo info;
    CudaArena arena;
    Affine patch, temporal, pre_norm, post_norm, projector, projector_down, projector_norm;
    Tensor cls, v_norm, std_bias, std_scale, soft_norm;
    HostTensor position;
    std::vector<VisionBlock> layers;
    std::array<float, 3> mean{}, stddev{1,1,1};
    float eps = 1e-6f, theta = 0;
    int window = 0, window_pattern = 0, deepstack_layers = 0;
    int64_t min_pixels = 0, max_pixels = 0;
    bool qwen = false, gemma = false, gemma4 = false, rms = false, gelu = true, quick = false;
};

size_t VisionEncoder::planned_weight_bytes(const std::string& path) {
    const auto file = load_mmproj_header(path);
    return mmproj_arena_bytes(file, VisionInfo::from_gguf(file));
}

VisionEncoder::VisionEncoder(CudaContext& ctx, const std::string& path, int text_hidden_size,
                             size_t planned_device_bytes, size_t generation_reserve_bytes)
    : weights_(std::make_unique<Weights>()) {
    const auto device = ctx.activate();
    const auto file = load_mmproj_header(path);
    auto& w = *weights_;
    w.info = VisionInfo::from_gguf(file);
    const auto& g = w.info;
    w.qwen = qwen_projector(g.projector);
    if (g.projector == "qwen3vl_merger") {
        const int align = g.patch_size * g.spatial_merge;
        const int64_t unit = static_cast<int64_t>(align) * align;
        w.min_pixels = file.get_int("clip.vision.image_min_pixels", 8 * unit);
        w.max_pixels = std::min(file.get_int("clip.vision.image_max_pixels", 4096 * unit),
                                4096 * unit / (g.spatial_merge * g.spatial_merge));
        if (w.min_pixels < unit || w.max_pixels < w.min_pixels)
            throw std::invalid_argument("Invalid Qwen3-VL image pixel budget");
    }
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

    const size_t bytes = mmproj_arena_bytes(file, g);
    if (planned_device_bytes && planned_device_bytes != bytes)
        throw std::runtime_error("mmproj device size changed after placement planning");
    require_vision_memory(ctx, bytes, generation_reserve_bytes, "mmproj", planned_device_bytes != 0);
    w.arena.init(bytes);
    auto load = [&](const std::string& name, int64_t rows, int64_t cols, bool required) {
        if (!file.find_tensor(name)) {
            if (required) throw std::invalid_argument("Missing mmproj tensor: " + name);
            return Tensor{};
        }
        auto src = file.view_tensor(name);
        if ((cols == 0 && (src.desc.ndim != 1 || src.desc.shape[0] != rows)) ||
            (cols != 0 && (src.desc.ndim < 2 || src.desc.shape[0] != rows || src.desc.numel() / rows != cols ||
                           (src.desc.ndim != 2 && !name.starts_with("v.patch_embd.weight")))) ||
            src.desc.dtype == DType::I32) {
            throw std::invalid_argument("Invalid mmproj tensor shape or dtype: " + name);
        }
        if (cols == 0) src = model_io::to_f32_host(src);
        auto t = w.arena.alloc_tensor(cols ? std::vector<int64_t>{rows, cols} : std::vector<int64_t>{rows},
                                      src.desc.dtype, name);
        ctx.upload_into(src, t);
        return t;
    };
    auto affine = [&](const std::string& base, int64_t rows, int64_t cols, bool required = true) {
        Affine result;
        result.weight = load(base + ".weight", rows, cols, required);
        if (result.weight.data) result.bias = load(base + ".bias", rows, 0, false);
        if (result.weight.data && cols && w.gemma4) {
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
    if (w.cls.data && w.theta) throw std::invalid_argument("Vision class token with 2D RoPE is unsupported");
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
    } else if (w.cls.data && layers > 0) --layers;
    for (int i = 0; i < layers; ++i) {
        const std::string b = "v.blk." + std::to_string(i) + ".";
        VisionBlock layer;
        layer.attn_norm = affine(b + "ln1", H, 0);
        layer.qkv = affine(b + "attn_qkv", 3 * H, H, false);
        if (!layer.qkv.weight.data) {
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
        w.v_norm = w.arena.alloc_tensor({hd}, DType::F32);
        ctx.upload_into(model_io::make_ones_f32({hd}), w.v_norm);
        w.std_bias = load("v.std_bias", H, 0, false);
        w.std_scale = load("v.std_scale", H, 0, false);
        if (static_cast<bool>(w.std_bias.data) != static_cast<bool>(w.std_scale.data))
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
        w.projector.weight = w.arena.alloc_tensor({text_hidden_size, H}, last->dtype, last->name);
        ctx.upload_into(transposed, w.projector.weight);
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

VisionEmbedding VisionEncoder::encode(CudaContext& ctx, const Image& image, int max_tokens,
                                      size_t generation_reserve_bytes) const {
    const auto runtime = ctx.lock_runtime();
    const auto device = ctx.activate();
    const auto& w = *weights_;
    const auto& g = w.info;
    const int P = g.patch_size, H = g.hidden_size, merge = g.spatial_merge, hd = H / g.heads;
    if (image.width <= 0 || image.height <= 0 || image.width > 8192 || image.height > 8192 ||
        image.rgb.size() != static_cast<size_t>(image.width) * image.height * 3)
        throw std::invalid_argument("Invalid RGB image");
    const int limit = std::max(1, g.image_size / (P * merge));
    int gx = limit * merge, gy = gx;
    if (w.gemma4) {
        const auto [nx, ny] = gemma4_image_grid(image, P * merge);
        gx = nx * merge;
        gy = ny * merge;
    } else if (w.max_pixels > 0) {
        const int factor = P * merge;
        const int64_t pixels = static_cast<int64_t>(image.width) * image.height;
        const auto round_even = [&](int side) {
            const int lower = side / factor, remainder = side % factor;
            return std::max(1, lower + (2 * remainder > factor || (2 * remainder == factor && lower % 2)));
        };
        int nx = round_even(image.width), ny = round_even(image.height);
        const auto aligned = static_cast<int64_t>(nx) * ny * factor * factor;
        if (aligned > w.max_pixels || aligned < w.min_pixels) {
            const bool shrink = aligned > w.max_pixels;
            const double scale = std::sqrt(static_cast<double>(shrink ? w.max_pixels : w.min_pixels) / pixels);
            const auto adjust = [&](int side) {
                const double count = side * scale / factor;
                return std::max(1, static_cast<int>(shrink ? std::floor(count) : std::ceil(count)));
            };
            nx = adjust(image.width);
            ny = adjust(image.height);
        }
        gx = nx * merge;
        gy = ny * merge;
    } else if (w.qwen) {
        const int side = std::max(image.width, image.height);
        gx = std::max(1, (image.width * limit + side / 2) / side) * merge;
        gy = std::max(1, (image.height * limit + side / 2) / side) * merge;
    }
    const auto patch_count = static_cast<int64_t>(gx) * gy;
    const int patch_limit = w.gemma4 ? gemma4_max_image_tokens * merge * merge : 4096;
    if (patch_count > patch_limit || patch_count / (merge * merge) >= max_tokens)
        throw std::invalid_argument("Image patches exceed the vision or text context");
    const int patches = static_cast<int>(patch_count), count = patches / (merge * merge);
    const int cls = w.cls.data ? 1 : 0, rows = patches + cls;
    auto& scratch = ctx.scratch_arena();
    auto restore = scratch.scoped_rewind();
    auto alloc = [&](int n, int d) { return scratch.alloc_tensor({n, d}, DType::F32); };
    auto linear = [&](const Tensor& in, const Affine& a, Tensor& out, int n) {
        auto temporary = scratch.scoped_rewind();
        const int cols = static_cast<int>(a.weight.shape[0]);
        if (a.clamp_input) {
            const int input = static_cast<int>(a.weight.shape[1]);
            auto clipped = alloc(n, input);
            cuda_ops::clamp_f32(in.ptr<float>(), clipped.ptr<float>(), n * input, a.input_range[0], a.input_range[1], ctx.stream());
            model_io::vision_linear_cuda(ctx, clipped, a.weight, out, n);
        } else model_io::vision_linear_cuda(ctx, in, a.weight, out, n);
        if (a.clamp_output)
            cuda_ops::clamp_f32(out.ptr<float>(), out.ptr<float>(), n * cols, a.output_range[0], a.output_range[1], ctx.stream());
        if (a.bias.data) cuda_ops::add_bias_f32(out.ptr<float>(), a.bias.ptr<float>(), n,
            cols, cols, ctx.stream());
    };
    auto norm = [&](const Tensor& in, const Affine& a, Tensor& out, int n, int d) {
        if (w.rms) {
            cuda_ops::rmsnorm_f32(in.ptr<float>(), a.weight.ptr<float>(), out.ptr<float>(), n, d, w.eps, ctx.stream());
            if (a.bias.data) cuda_ops::add_bias_f32(out.ptr<float>(), a.bias.ptr<float>(), n, d, d, ctx.stream());
        } else cuda_ops::layernorm_f32(in.ptr<float>(), a.weight.ptr<float>(), a.bias.data ? a.bias.ptr<float>() : nullptr,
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
    require_vision_memory(ctx, output_bytes, generation_reserve_bytes, "Image embeddings");
    output.storage->init(output_bytes);
    output.rows = output.storage->alloc_tensor({count, g.output_size}, DType::F32);
    auto project = [&](const Tensor& features, const Affine& up, const Affine& down, Tensor& target) {
        if (!down.weight.data) {
            linear(features, up, target, count);
            return;
        }
        const int mid = static_cast<int>(up.weight.shape[0]);
        auto projected = alloc(count, mid);
        linear(features, up, projected, count);
        cuda_ops::vision_activation_f32(projected.ptr<float>(), count * mid, true, false, ctx.stream());
        linear(projected, down, target, count);
    };
    Tensor hidden = alloc(rows, H);
    {
        auto temporary = scratch.scoped_rewind();
        HostTensor pixels({patches, 3 * P * P}, DType::F32);
        auto* dst = pixels.data<float>();
        Image resized;
        const Image* source = &image;
        if ((w.gemma4 || w.max_pixels) && (image.width != gx * P || image.height != gy * P)) {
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
                const auto sample = w.max_pixels
                    ? source->rgb[(static_cast<size_t>(iy) * source->width + ix) * 3 + c] / 255.f
                    : bilinear((ix + 0.5f) * image.width / (gx * P) - 0.5f,
                    (iy + 0.5f) * image.height / (gy * P) - 0.5f, image.width, image.height,
                    [&](int sx, int sy) { return image.rgb[(static_cast<size_t>(sy) * image.width + sx) * 3 + c] / 255.f; });
                *dst++ = (sample - w.mean[c]) / w.stddev[c];
            }
        }
        const auto d_pixels = ctx.upload(pixels, false);
        auto patches_out = hidden.slice_dim0(cls, patches);
        linear(d_pixels, w.patch, patches_out, patches);
        if (w.temporal.weight.data) {
            auto other = alloc(patches, H);
            linear(d_pixels, w.temporal, other, patches);
            cuda_ops::add_residual_f32(other.ptr<float>(), patches_out.ptr<float>(), patches_out.ptr<float>(), patches * H, ctx.stream());
        }
        if (cls) copy_rows(ctx, hidden.ptr<float>(), w.cls.ptr<float>(), H);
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
        auto dev = ctx.upload(pos, false);
        cuda_ops::add_residual_f32(dev.ptr<float>(), hidden.ptr<float>(), hidden.ptr<float>(), rows * H, ctx.stream());
    }
    if (w.pre_norm.weight.data) {
        auto tmp = alloc(rows, H);
        norm(hidden, w.pre_norm, tmp, rows, H);
        hidden = tmp;
    }
    for (size_t i = 0; i < w.layers.size(); ++i) {
        auto temporary = scratch.scoped_rewind();
        const auto& l = w.layers[i];
        auto x = alloc(rows, H), q = alloc(rows, H), k = alloc(rows, H), v = alloc(rows, H), a = alloc(rows, H);
        norm(hidden, l.attn_norm, x, rows, H);
        if (l.qkv.weight.data) {
            auto packed = alloc(rows, 3 * H);
            linear(x, l.qkv, packed, rows);
            const std::array<Tensor*, 3> projections{&q, &k, &v};
            for (int index = 0; index < 3; ++index) {
                FUSIONRT_CUDA_CHECK(cudaMemcpy2DAsync(projections[index]->ptr(), H * sizeof(float), packed.ptr<float>() + index * H,
                    3 * H * sizeof(float), H * sizeof(float), rows, cudaMemcpyDeviceToDevice, ctx.stream()));
            }
        } else {
            linear(x, l.q, q, rows); linear(x, l.k, k, rows); linear(x, l.v, v, rows);
        }
        if (l.q_norm.weight.data) { norm(q, l.q_norm, a, rows * g.heads, hd); std::swap(q, a); }
        if (l.k_norm.weight.data) { norm(k, l.k_norm, a, rows * g.heads, hd); std::swap(k, a); }
        if (w.v_norm.data) {
            cuda_ops::rmsnorm_f32(v.ptr<float>(), w.v_norm.ptr<float>(), a.ptr<float>(), rows * g.heads, hd, w.eps, ctx.stream());
            std::swap(v, a);
        }
        if (w.theta) {
            cuda_ops::rope_2d_f32(q.ptr<float>(), gy, gx, g.heads, hd, w.theta, ctx.stream(), w.qwen);
            cuda_ops::rope_2d_f32(k.ptr<float>(), gy, gx, g.heads, hd, w.theta, ctx.stream(), w.qwen);
        }
        const float scale = w.gemma4 ? 1.f : 1.f / std::sqrt(static_cast<float>(hd));
        auto attention = [&](const Tensor& tq, const Tensor& tk, const Tensor& tv, Tensor& to, int n) {
            cuda_ops::gqa_prefill_causal_f32(tq.ptr<float>(), tk.ptr<float>(), tv.ptr<float>(), to.ptr<float>(),
                n, g.heads, g.heads, hd, 0, n, scale, ctx.stream(), 0, DType::F32, {}, 0, false);
        };
        if (w.window_pattern && (i + 1) % w.window_pattern != 0) {
            if (cls) throw std::invalid_argument("Windowed vision attention does not support a class token");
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
        linear(a, l.o, x, rows);
        if (l.attn_post.weight.data) { norm(x, l.attn_post, a, rows, H); std::swap(x, a); }
        cuda_ops::add_residual_f32(x.ptr<float>(), hidden.ptr<float>(), hidden.ptr<float>(), rows * H, ctx.stream());
        temporary.rewind();
        const int I = static_cast<int>(l.up.weight.shape[0]);
        // The ViT MLP is independent across patches, so tile it to bound scratch at high resolutions.
        const int batch = w.gemma4 ? std::min(rows, 1024) : rows;
        for (int first = 0; first < rows; first += batch) {
            auto tile = scratch.scoped_rewind();
            const int n = std::min(batch, rows - first);
            auto h = hidden.slice_dim0(first, n);
            auto ffn_in = alloc(n, H), up = alloc(n, I);
            norm(h, l.ffn_norm, ffn_in, n, H);
            linear(ffn_in, l.up, up, n);
            if (l.gate.weight.data) {
                auto gate = alloc(n, I);
                linear(ffn_in, l.gate, gate, n);
                (w.gelu ? cuda_ops::geglu_f32 : cuda_ops::swiglu_f32)(gate.ptr<float>(), up.ptr<float>(), up.ptr<float>(),
                                                                    n * I, ctx.stream());
            } else cuda_ops::vision_activation_f32(up.ptr<float>(), n * I, w.gelu, w.quick, ctx.stream());
            auto ffn_out = alloc(n, H);
            linear(up, l.down, ffn_out, n);
            if (l.ffn_post.weight.data) { norm(ffn_out, l.ffn_post, ffn_in, n, H); std::swap(ffn_in, ffn_out); }
            cuda_ops::add_residual_f32(ffn_out.ptr<float>(), h.ptr<float>(), h.ptr<float>(), n * H, ctx.stream());
        }
        if (l.deepstack_norm.weight.data) {
            auto merge_scratch = scratch.scoped_rewind();
            const int width = H * merge * merge;
            auto merged = alloc(count, width);
            auto normalized = alloc(count, width);
            cuda_ops::vision_merge_f32(hidden.ptr<float>(), merged.ptr<float>(), gy, gx, H, merge, false, ctx.stream());
            norm(merged, l.deepstack_norm, normalized, count, width);
            auto& feature = output.deepstack.emplace_back(output.storage->alloc_tensor({count, g.output_size}, DType::F32));
            project(normalized, l.deepstack_up, l.deepstack_down, feature);
        }
    }
    Tensor features = hidden.slice_dim0(cls, patches);
    if (w.post_norm.weight.data) { auto t = alloc(patches, H); norm(features, w.post_norm, t, patches, H); features = t; }
    if (w.projector_norm.weight.data) { auto t = alloc(patches, H); norm(features, w.projector_norm, t, patches, H); features = t; }
    if (merge > 1) {
        auto merged = alloc(count, H * (w.gemma ? 1 : merge * merge));
        cuda_ops::vision_merge_f32(features.ptr<float>(), merged.ptr<float>(), gy, gx, H, merge, w.gemma, ctx.stream());
        features = merged;
    }
    if (w.gemma4) {
        cuda_ops::scale_f32(features.ptr<float>(), count * H, std::sqrt(static_cast<float>(H)), ctx.stream());
        if (w.std_bias.data)
            cuda_ops::vision_standardize_f32(features.ptr<float>(), w.std_bias.ptr<float>(), w.std_scale.ptr<float>(),
                                              count, H, ctx.stream());
        auto t = alloc(count, H);
        const auto ones = ctx.upload(model_io::make_ones_f32({H}), false);
        cuda_ops::rmsnorm_f32(features.ptr<float>(), ones.ptr<float>(), t.ptr<float>(), count, H, w.eps, ctx.stream());
        features = t;
    } else if (w.soft_norm.data) {
        auto t = alloc(count, H);
        cuda_ops::rmsnorm_f32(features.ptr<float>(), w.soft_norm.ptr<float>(), t.ptr<float>(), count, H, w.eps, ctx.stream());
        features = t;
    }
    project(features, w.projector, w.projector_down, output.rows);
    ctx.synchronize();
    return output;
}

VisionPrompt encode_vision_prompt(CudaContext& ctx, const VisionEncoder& encoder, const BpeTokenizer& tokenizer,
                                   std::string_view text, std::span<const Image* const> images, int context,
                                   size_t generation_reserve_bytes) {
    std::vector<size_t> offsets;
    for (size_t pos = text.find(image_placeholder); pos != text.npos;
         pos = text.find(image_placeholder, pos + image_placeholder.size())) {
        offsets.push_back(pos);
    }
    return encode_vision_prompt(ctx, encoder, tokenizer, text, images, offsets, context, generation_reserve_bytes);
}

VisionPrompt encode_vision_prompt(CudaContext& ctx, const VisionEncoder& encoder, const BpeTokenizer& tokenizer,
                                   std::string_view text, std::span<const Image* const> images,
                                   std::span<const size_t> offsets, int context, size_t generation_reserve_bytes) {
    if (offsets.size() != images.size()) throw std::invalid_argument("Image placeholder count does not match images");
    VisionPrompt prompt;
    const bool qwen = qwen_projector(encoder.info().projector);
    const bool gemma = encoder.info().projector.starts_with("gemma");
    const bool gemma4 = gemma4_projector(encoder.info().projector);
    const int32_t start = tokenizer.token_id(qwen ? "<|vision_start|>" : gemma4 ? "<|image>" : gemma ? "<start_of_image>" : "");
    const int32_t end = tokenizer.token_id(qwen ? "<|vision_end|>" : gemma4 ? "<image|>" : gemma ? "<end_of_image>" : "");
    if (gemma4 && !images.empty() && (start < 0 || end < 0))
        throw std::invalid_argument("Gemma 4 tokenizer must provide <|image> and <image|>");
    // Gemma 4 uses the padding token for per-layer input lookups on projected image rows.
    const int32_t pad = std::max(0, tokenizer.token_id(qwen ? "<|image_pad|>" : "<pad>"));
    auto append = [&](std::string_view chunk, bool bos) {
        const auto ids = tokenizer.encode(std::string(chunk), bos);
        prompt.tokens.insert(prompt.tokens.end(), ids.begin(), ids.end());
        if (prompt.tokens.size() >= static_cast<size_t>(context)) throw prompt_context_error(prompt.tokens.size(), context);
    };
    size_t consumed = 0;
    for (size_t i = 0; i < images.size(); ++i) {
        const auto place = offsets[i];
        if (place < consumed || place >= text.size() || !text.substr(place).starts_with(image_placeholder) || !images[i])
            throw std::invalid_argument("Invalid image placeholder position");
        append(text.substr(consumed, place - consumed), i == 0);
        if (start >= 0) prompt.tokens.push_back(start);
        const int image_context = context - static_cast<int>(prompt.tokens.size()) - (end >= 0);
        prompt.images.push_back(encoder.encode(ctx, *images[i], image_context, generation_reserve_bytes));
        const auto& image = prompt.images.back();
        const auto& info = encoder.info();
        const bool bidirectional = gemma4_projector(info.projector) && info.output_size != 1536 && info.output_size != 2560;
        prompt.inputs_embeds.push_back({static_cast<int>(prompt.tokens.size()), image.rows, bidirectional, {},
                                       image.grid_width, image.grid_height, image.deepstack});
        prompt.tokens.insert(prompt.tokens.end(), static_cast<size_t>(image.rows.shape[0]), pad);
        if (end >= 0) prompt.tokens.push_back(end);
        consumed = place + image_placeholder.size();
    }
    append(text.substr(consumed), images.empty());
    return prompt;
}
#endif

}  // namespace fusionrt
