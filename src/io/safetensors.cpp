#include "fusionrt/safetensors.h"
#include "fusionrt/json.h"
#include "mapped_file.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace fusionrt {

#ifdef FUSIONRT_NVFP4_ENCODER_AVX2
PackedWeightSource::Encode nvfp4_encoder_avx2(bool scaled) noexcept;
#endif

namespace {

// Every Safetensors dtype needs a byte width so offsets can be validated.
// Integer / double metadata sidecars that the runtime never reads are parsed
// but not exposed as tensors; silently dropping them keeps inspect/load working
// on RadixArk checkpoints that embed I64/U32/F64 bookkeeping tensors.
struct StDtypeInfo {
    DType dtype;
    size_t bytes;
    bool exposed;
    bool is_e8m0 = false;
};

StDtypeInfo str_to_st_dtype(const std::string& s) {
    if (s == "F32") return {DType::F32, 4, true};
    if (s == "F16") return {DType::F16, 2, true};
    if (s == "BF16") return {DType::BF16, 2, true};
    if (s == "F8_E4M3") return {DType::F8_E4M3, 1, true};
    if (s == "F8_E5M2") return {DType::F8_E5M2, 1, true};
    if (s == "F8_E8M0") return {DType::U8, 1, true, true};
    if (s == "I32") return {DType::I32, 4, true};
    if (s == "U8") return {DType::U8, 1, true};
    if (s == "I8") return {DType::I8, 1, true};
    if (s == "I64") return {DType::I32, 8, false};
    if (s == "U64") return {DType::I32, 8, false};
    if (s == "U32") return {DType::I32, 4, false};
    if (s == "U16") return {DType::U8, 2, false};
    if (s == "F64") return {DType::F32, 8, false};
    if (s == "BOOL") return {DType::U8, 1, false};
    throw std::runtime_error("Unsupported Safetensors dtype: " + s);
}

std::string st_dtype_to_str(DType dt) {
    switch (dt) {
        case DType::F32: return "F32";
        case DType::F16: return "F16";
        case DType::BF16: return "BF16";
        case DType::F8_E4M3: return "F8_E4M3";
        case DType::F8_E5M2: return "F8_E5M2";
        case DType::I32: return "I32";
        case DType::U8: return "U8";
        case DType::I8: return "I8";
        default: throw std::runtime_error("Unsupported DType for Safetensors export");
    }
}

bool scalar_entry(const SafetensorsEntry* entry) {
    if (!entry) return false;
    if (entry->dtype != DType::F32 && entry->dtype != DType::F16 && entry->dtype != DType::BF16) return false;
    int64_t count = 1;
    for (const auto dim : entry->shape) count *= dim;
    return count == 1;
}

float scalar_value(const HostTensor& tensor) {
    const auto bytes = tensor.payload();
    switch (tensor.desc.dtype) {
        case DType::F32: {
            float value = 0.0f;
            std::memcpy(&value, bytes.data(), sizeof(value));
            return value;
        }
        case DType::F16: {
            uint16_t value = 0;
            std::memcpy(&value, bytes.data(), sizeof(value));
            return fp16_to_fp32(value);
        }
        case DType::BF16: {
            uint16_t value = 0;
            std::memcpy(&value, bytes.data(), sizeof(value));
            return bf16_to_fp32(value);
        }
        default: throw std::runtime_error("Expected a floating-point NVFP4 scalar: " + tensor.desc.name);
    }
}

// Unsigned E4M3, matching the runtime decoders that ignore bit 7.
float ue4m3_value(uint8_t encoded) {
    const unsigned u = encoded & 0x7fu;
    if (u == 0x7fu) return 0.0f;
    const unsigned exponent = u >> 3, mantissa = u & 7u;
    return exponent ? std::ldexp(1.0f + static_cast<float>(mantissa) / 8.0f, static_cast<int>(exponent) - 7)
                    : std::ldexp(static_cast<float>(mantissa), -9);
}

float e2m1_value(unsigned nibble) {
    constexpr float magnitudes[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float magnitude = magnitudes[nibble & 7u];
    return (nibble & 8u) ? -magnitude : magnitude;
}

float triplet_global_scale(const SafetensorsCheckpoint& checkpoint, const Nvfp4Triplet& triplet) {
    if (triplet.global_scale.empty()) return 1.0f;
    const auto tensor = checkpoint.view_tensor(triplet.global_scale);
    if (tensor.desc.numel() != 1) throw std::runtime_error("Invalid NVFP4 global scale: " + triplet.global_scale);
    const float scalar = scalar_value(tensor);
    const float value = triplet.global_is_inverse ? 1.0f / scalar : scalar;
    if (!std::isfinite(value) || value <= 0.0f) throw std::runtime_error("Invalid NVFP4 global scale: " + triplet.global_scale);
    return value;
}

struct Nvfp4Geometry {
    const SafetensorsEntry* weight = nullptr;
    const SafetensorsEntry* scale = nullptr;
    int64_t rows = 0;
    int64_t cols = 0;
};

Nvfp4Geometry nvfp4_geometry(const SafetensorsCheckpoint& checkpoint, const Nvfp4Triplet& triplet) {
    Nvfp4Geometry geometry;
    geometry.weight = checkpoint.find_tensor(triplet.weight);
    geometry.scale = checkpoint.find_tensor(triplet.scale);
    if (!geometry.weight || !geometry.scale ||
        (geometry.weight->dtype != DType::U8 && geometry.weight->dtype != DType::I8) ||
        geometry.scale->dtype != DType::F8_E4M3 || geometry.weight->shape.size() != 2 ||
        geometry.weight->shape[0] <= 0 || geometry.weight->shape[1] <= 0 ||
        geometry.weight->shape[1] > std::numeric_limits<int64_t>::max() / 2)
        throw std::runtime_error("Invalid NVFP4 weight or E4M3 block scales: " + triplet.prefix);
    geometry.rows = geometry.weight->shape[0];
    geometry.cols = 2 * geometry.weight->shape[1];
    if (geometry.cols % 16 != 0 ||
        geometry.scale->shape != std::vector<int64_t>{geometry.rows, geometry.cols / 16})
        throw std::runtime_error("Invalid NVFP4 weight or E4M3 block scales: " + triplet.prefix);
    return geometry;
}

}  // namespace

std::vector<Nvfp4Triplet> find_nvfp4_triplets(const SafetensorsCheckpoint& checkpoint) {
    std::vector<Nvfp4Triplet> triplets;
    for (const auto* entry : checkpoint.tensors()) {
        if (!entry || (entry->dtype != DType::U8 && entry->dtype != DType::I8) ||
            entry->shape.size() != 2 || entry->shape[0] <= 0 || entry->shape[1] <= 0 ||
            entry->shape[1] > std::numeric_limits<int64_t>::max() / 2)
            continue;
        const std::string_view suffix = entry->name.ends_with(".weight_packed") ? ".weight_packed" : ".weight";
        if (!entry->name.ends_with(suffix)) continue;
        Nvfp4Triplet triplet;
        triplet.prefix = entry->name.substr(0, entry->name.size() - suffix.size());
        triplet.weight = entry->name;
        triplet.scale = triplet.prefix + ".weight_scale";
        const auto* scale = checkpoint.find_tensor(triplet.scale);
        if (!scale || scale->dtype != DType::F8_E4M3) continue;
        triplet.rows = entry->shape[0];
        triplet.cols = 2 * entry->shape[1];
        if (triplet.cols % 16 != 0 ||
            scale->shape != std::vector<int64_t>{triplet.rows, triplet.cols / 16})
            continue;
        if (const auto* global = checkpoint.find_tensor(triplet.prefix + ".weight_scale_2");
            global && scalar_entry(global)) {
            triplet.global_scale = global->name;
        } else if (const auto* global_inv = checkpoint.find_tensor(triplet.prefix + ".weight_global_scale");
                   global_inv && scalar_entry(global_inv)) {
            triplet.global_scale = global_inv->name;
            triplet.global_is_inverse = true;
        } else if (const auto pos = triplet.prefix.rfind(".shard_"); pos != std::string::npos) {
            const auto* shared = checkpoint.find_tensor(triplet.prefix.substr(0, pos) + ".weight_scale_2");
            if (shared && scalar_entry(shared)) triplet.global_scale = shared->name;
        }
        if (const auto* input = checkpoint.find_tensor(triplet.prefix + ".input_scale");
            input && scalar_entry(input))
            triplet.input_scale = input->name;
        triplets.push_back(std::move(triplet));
    }
    return triplets;
}

HostTensor decode_nvfp4_triplet_to_f32(const SafetensorsCheckpoint& checkpoint,
                                       const Nvfp4Triplet& triplet) {
    const auto geometry = nvfp4_geometry(checkpoint, triplet);
    const auto values = checkpoint.view_tensor(triplet.weight);
    const auto scales = checkpoint.view_tensor(triplet.scale);
    const float global = triplet_global_scale(checkpoint, triplet);
    const uint8_t* packed = values.bytes().data();
    const uint8_t* block_scales = scales.bytes().data();
    const int64_t blocks = geometry.cols / 16;
    HostTensor out = HostTensor::create({geometry.rows, geometry.cols}, DType::F32);
    out.desc.name = triplet.prefix + ".weight";
    for (int64_t r = 0; r < geometry.rows; ++r) {
        for (int64_t b = 0; b < blocks; ++b) {
            const float block_scale = ue4m3_value(block_scales[r * blocks + b]) * global;
            const uint8_t* src = packed + r * (geometry.cols / 2) + b * 8;
            float* dst = out.data<float>() + r * geometry.cols + b * 16;
            for (int j = 0; j < 16; ++j)
                dst[j] = e2m1_value((src[j / 2] >> (4 * (j % 2))) & 15u) * block_scale;
        }
    }
    return out;
}

namespace {

template<DType Format>
void encode_nvfp4_blocks(const uint8_t* packed, const uint8_t* scales, float global,
                         uint8_t* output, size_t first, size_t count, size_t) noexcept {
    constexpr size_t stride = dtype_type_size(Format);
    for (size_t b = first; b < first + count; ++b, output += stride) {
        std::memcpy(output, scales + b * 4, 4);
        for (int group = 0; group < 4; ++group) {
            const uint8_t* src = packed + b * 32 + group * 8;
            auto* dst = output + 4 + group * 8;
            for (int i = 0; i < 4; ++i) {
                // ModelOpt pairs adjacent nibbles; the runtime pairs the halves.
                dst[2 * i] = (src[i] & 15u) | ((src[4 + i] & 15u) << 4);
                dst[2 * i + 1] = (src[i] >> 4) | (src[4 + i] & 0xf0u);
            }
        }
        if constexpr (Format == DType::NVFP4_SCALED)
            std::memcpy(output + dtype_type_size(DType::NVFP4), &global, sizeof(global));
    }
}

}  // namespace

MappedQuantizedMatrix map_channel_fp8(const SafetensorsCheckpoint& checkpoint, const std::string& weight,
                                      int64_t rows, int64_t cols) {
    constexpr auto type = DType::F8_E4M3_SCALED;
    const auto* w = checkpoint.find_tensor(weight);
    const auto* s = checkpoint.find_tensor(weight + "_scale");
    if (!w || !s || w->dtype != DType::F8_E4M3 || s->dtype != DType::F32 ||
        rows <= 0 || cols <= 0 || cols % dtype_block_size(type) ||
        w->shape != std::vector<int64_t>{rows, cols} || s->shape != std::vector<int64_t>{rows, 1})
        throw std::runtime_error("Invalid FP8 channel geometry: " + weight);
    auto values = checkpoint.view_tensor(weight);
    auto scales = checkpoint.view_tensor(s->name);
    for (int64_t r = 0; r < rows; ++r) {
        float scale;
        std::memcpy(&scale, scales.bytes().data() + r * sizeof(float), sizeof(float));
        if (!std::isfinite(scale) || scale <= 0)
            throw std::runtime_error("Invalid FP8 channel scale: " + weight);
    }
    auto desc = Tensor::make_contiguous({rows, cols}, type, Backend::CPU);
    auto encode = [](const uint8_t* v, const uint8_t* s, float, uint8_t* dst,
                     size_t first, size_t count, size_t stride) noexcept {
        // One 128-byte weight payload (four codes per warp lane) plus a
        // lossless copy of the channel multiplier per independently read block.
        constexpr size_t codes = dtype_block_size(DType::F8_E4M3_SCALED);
        constexpr size_t bytes = dtype_type_size(DType::F8_E4M3_SCALED);
        static_assert(bytes == codes + sizeof(float));
        const size_t blocks = stride / bytes;
        v += first * blocks * codes;
        for (size_t r = first; r < first + count; ++r)
            for (size_t b = 0; b < blocks; ++b, dst += bytes, v += codes) {
                std::memcpy(dst, v, codes);
                std::memcpy(dst + codes, s + r * sizeof(float), sizeof(float));
            }
    };
    return {std::move(desc), std::move(values), std::move(scales), 1.f, encode,
            MappedWeightLayout::ChannelFp8};
}

MappedQuantizedMatrix map_nvfp4_triplet(const SafetensorsCheckpoint& checkpoint,
                                      const Nvfp4Triplet& triplet, Nvfp4ScaleStorage scale_storage) {
    const auto geometry = nvfp4_geometry(checkpoint, triplet);
    if (geometry.cols % 64 != 0)
        throw std::runtime_error("NVFP4 weights require 64-element column blocks: " + triplet.prefix);
    if ((triplet.rows && triplet.rows != geometry.rows) || (triplet.cols && triplet.cols != geometry.cols))
        throw std::runtime_error("NVFP4 matrix dimensions disagree with the model: " + triplet.prefix);
    auto values = checkpoint.view_tensor(triplet.weight);
    auto scales = checkpoint.view_tensor(triplet.scale);
    const float global = triplet_global_scale(checkpoint, triplet);
    if (std::ranges::any_of(scales.bytes(), [](uint8_t scale) { return scale >= 127; }))
        throw std::runtime_error("Invalid unsigned E4M3 block scale: " + triplet.prefix);
    const bool scaled = scale_storage == Nvfp4ScaleStorage::InBlocks && global != 1.f;
    auto desc = Tensor::make_contiguous({geometry.rows, geometry.cols},
        scaled ? DType::NVFP4_SCALED : DType::NVFP4, Backend::CPU);
    desc.name = triplet.weight;
    PackedWeightSource::Encode encode = scaled ? encode_nvfp4_blocks<DType::NVFP4_SCALED>
                                              : encode_nvfp4_blocks<DType::NVFP4>;
#ifdef FUSIONRT_NVFP4_ENCODER_AVX2
#if defined(_WIN32)
    static const bool avx2 = IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE) != 0;
#else
    static const bool avx2 = __builtin_cpu_supports("avx2");
#endif
    if (avx2) encode = nvfp4_encoder_avx2(scaled);
#endif
    return {std::move(desc), std::move(values), std::move(scales), global, encode,
            MappedWeightLayout::ModelOptNvfp4};
}

HostTensor pack_nvfp4_triplet_host(const SafetensorsCheckpoint& checkpoint,
                                   const Nvfp4Triplet& triplet) {
    const auto mapped = map_nvfp4_triplet(checkpoint, triplet);
    auto out = HostTensor::create({mapped.desc.shape[0], mapped.desc.shape[1]}, mapped.desc.dtype);
    out.desc.name = mapped.desc.name;
    mapped.source().pack(out.storage.data(), 0, out.storage.size());
    return out;
}

float e8m0_to_f32(uint8_t exponent) noexcept {
    if (exponent == 255u) return std::numeric_limits<float>::quiet_NaN();
    const uint32_t bits = exponent == 0u ? 0x00400000u : (static_cast<uint32_t>(exponent) << 23);
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

HostTensor pack_mxfp4_matrix_host(std::span<const uint8_t> blocks,
                                  std::span<const uint8_t> scales,
                                  std::initializer_list<int64_t> out_shape,
                                  bool deinterleave_gate_up) {
    std::vector<int64_t> shape(out_shape);
    if ((shape.size() != 2 && shape.size() != 3) ||
        std::any_of(shape.begin(), shape.end(), [](int64_t d) { return d <= 0; }))
        throw std::runtime_error("MXFP4 packing requires a positive 2D or 3D shape");
    const int64_t cols = shape.back();
    if (cols % 32 != 0)
        throw std::runtime_error("MXFP4 requires columns to be a multiple of 32");
    const int64_t experts = shape.size() == 3 ? shape[0] : 1;
    const int64_t rows = shape.size() == 3 ? shape[1] : shape[0];
    if (deinterleave_gate_up && (rows % 2 != 0))
        throw std::runtime_error("MXFP4 gate/up de-interleave requires an even row count");
    const size_t blocks_per_row = static_cast<size_t>(cols / 32);
    const size_t total_blocks = static_cast<size_t>(experts) * static_cast<size_t>(rows) * blocks_per_row;
    if (scales.size() != total_blocks || blocks.size() != total_blocks * 16)
        throw std::runtime_error("MXFP4 blocks/scales byte size disagrees with matrix dimensions");

    auto out = HostTensor::create(out_shape, DType::MXFP4);
    const size_t row_dst_bytes = blocks_per_row * 17;
    const int64_t half_rows = rows / 2;
    auto pack_row = [&](size_t src_row_idx, size_t dst_row_idx) {
        const uint8_t* src_b = blocks.data() + src_row_idx * blocks_per_row * 16;
        const uint8_t* src_s = scales.data() + src_row_idx * blocks_per_row;
        uint8_t* dst = out.storage.data() + dst_row_idx * row_dst_bytes;
        for (size_t b = 0; b < blocks_per_row; ++b, src_b += 16, dst += 17) {
            if (src_s[b] == 255u) throw std::runtime_error("Invalid NaN E8M0 MXFP4 scale");
            dst[0] = src_s[b];
            // HF/OpenAI/DeepSeek pair adjacent nibbles [2k, 2k+1]; native DType::MXFP4 splits
            // the 32 elements into low nibbles [0..15] and high nibbles [16..31].
            for (int i = 0; i < 8; ++i) {
                dst[1 + 2 * i] = (src_b[i] & 0x0fu) | ((src_b[8 + i] & 0x0fu) << 4);
                dst[1 + 2 * i + 1] = (src_b[i] >> 4) | (src_b[8 + i] & 0xf0u);
            }
        }
    };
    for (int64_t e = 0; e < experts; ++e) {
        const size_t row_base = static_cast<size_t>(e) * static_cast<size_t>(rows);
        if (deinterleave_gate_up) {
            for (int64_t r = 0; r < half_rows; ++r) {
                pack_row(row_base + static_cast<size_t>(2 * r), row_base + static_cast<size_t>(r));
                pack_row(row_base + static_cast<size_t>(2 * r + 1), row_base + static_cast<size_t>(half_rows + r));
            }
        } else {
            for (int64_t r = 0; r < rows; ++r)
                pack_row(row_base + static_cast<size_t>(r), row_base + static_cast<size_t>(r));
        }
    }
    return out;
}

bool SafetensorsFile::load(const std::string& path, std::string* err) {
    try {
        SafetensorsFile loaded;
        loaded.path_ = path;
        size_t file_size = 0;
        loaded.mapping_ = io_detail::map_readonly_file(
            std::filesystem::path(std::u8string(path.begin(), path.end())), file_size);
        uint64_t hdr_len = 0;
        if (file_size < sizeof(hdr_len)) {
            if (err) *err = "Failed reading safetensors header length";
            return false;
        }
        std::memcpy(&hdr_len, loaded.mapping_.get(), sizeof(hdr_len));
        if (hdr_len == 0 || hdr_len > 64ULL * 1024ULL * 1024ULL) {
            if (err) *err = "Invalid safetensors header length";
            return false;
        }
        if (hdr_len > file_size - sizeof(hdr_len)) {
            if (err) *err = "Failed reading safetensors JSON header";
            return false;
        }
        const std::string hdr_str(reinterpret_cast<const char*>(loaded.mapping_.get()) + sizeof(hdr_len),
                                  static_cast<size_t>(hdr_len));
        loaded.data_offset_ = sizeof(hdr_len) + hdr_len;
        const uint64_t payload_size = static_cast<uint64_t>(file_size) - loaded.data_offset_;
        const auto integer = [](const JsonValue& val) {
            if (!val.is_int() || val.as_int() < 0)
                throw std::runtime_error("Expected non-negative safetensors integer");
            return static_cast<uint64_t>(val.as_int());
        };

        JsonValue root = JsonValue::parse(hdr_str);
        if (!root.is_object()) {
            if (err) *err = "Safetensors header must be JSON object";
            return false;
        }
        struct ByteRange { std::string_view name; uint64_t begin, end; };
        std::vector<ByteRange> ranges;
        ranges.reserve(root.as_object().size());
        for (const auto& [key, val] : root.as_object()) {
            if (key == "__metadata__") {
                if (val.is_object()) {
                    for (const auto& [mk, mv] : val.as_object()) {
                        if (mv.is_string()) loaded.metadata_[mk] = mv.as_string();
                    }
                }
                continue;
            }
            const auto& obj = val.as_object();
            const auto info = str_to_st_dtype(obj.at("dtype").as_string());
            SafetensorsEntry e;
            e.name = key;
            e.dtype = info.dtype;
            e.is_e8m0 = info.is_e8m0;
            const auto& dims = obj.at("shape").as_array();
            if (dims.size() > 8) throw std::runtime_error("Safetensors rank exceeds limit for " + key);
            if (dims.empty()) e.shape.push_back(1); // Scalar sidecars use the runtime's one-element view.
            uint64_t elements = 1;
            bool empty = false;
            for (const auto& dim : dims) {
                const auto d = integer(dim);
                if (d && elements > static_cast<uint64_t>(INT64_MAX) / d)
                    throw std::runtime_error("Safetensors element count overflow for " + key);
                elements *= std::max<uint64_t>(1, d);
                empty |= d == 0;
                e.shape.push_back(static_cast<int64_t>(d));
            }
            const auto& offs = obj.at("data_offsets").as_array();
            if (offs.size() != 2) throw std::runtime_error("Invalid safetensors offsets for " + key);
            e.begin = integer(offs[0]);
            e.end = integer(offs[1]);
            const auto type_bytes = info.bytes;
            if (e.begin > e.end || e.end > payload_size ||
                elements > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / type_bytes ||
                (empty ? 0 : elements * type_bytes) != e.end - e.begin)
                throw std::runtime_error("Invalid safetensors byte range for " + key);
            ranges.push_back({key, e.begin, e.end});
            if (!info.exposed) {
                if (obj.at("dtype").as_string() == "I64" && !empty) {
                    loaded.i64_ranges_.emplace(key, I64Range{e.begin, e.end});
                }
                loaded.skipped_.insert(key);
                continue;  // Bookkeeping sidecars stay out of the tensor map but still participate in range validation.
            }
            loaded.tensors_.push_back(std::move(e));
        }
        for (size_t i = 0; i < loaded.tensors_.size(); ++i) {
            const auto& entry = loaded.tensors_[i];
            loaded.tensor_index_[entry.name] = i;
        }
        std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) {
            return a.begin < b.begin;
        });
        uint64_t previous_end = 0;
        for (const auto& range : ranges) {
            if (range.begin == range.end) continue;
            if (range.begin < previous_end)
                throw std::runtime_error("Overlapping safetensors byte range for " + std::string(range.name));
            previous_end = range.end;
        }
        *this = std::move(loaded);
        return true;
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return false;
    }
}

const SafetensorsEntry* SafetensorsFile::find_tensor(const std::string& name) const {
    auto it = tensor_index_.find(name);
    if (it == tensor_index_.end()) return nullptr;
    return &tensors_[it->second];
}

bool SafetensorsFile::has_entry(const std::string& name) const {
    return tensor_index_.contains(name) || skipped_.contains(name);
}

bool SafetensorsFile::has_i64(const std::string& name) const {
    return i64_ranges_.contains(name);
}

std::vector<int64_t> SafetensorsFile::read_i64(const std::string& name) const {
    const auto it = i64_ranges_.find(name);
    if (it == i64_ranges_.end()) throw std::runtime_error("Safetensors I64 tensor not found: " + name);
    const size_t nbytes = static_cast<size_t>(it->second.end - it->second.begin);
    std::vector<int64_t> vals(nbytes / sizeof(int64_t));
    if (nbytes > 0) {
        std::memcpy(vals.data(), mapping_.get() + data_offset_ + it->second.begin, nbytes);
    }
    return vals;
}

std::vector<std::string> SafetensorsFile::i64_names() const {
    std::vector<std::string> names;
    names.reserve(i64_ranges_.size());
    for (const auto& [k, _] : i64_ranges_) names.push_back(k);
    return names;
}

HostTensor SafetensorsFile::read_tensor(const std::string& name) const {
    auto tensor = view_tensor(name);
    (void)tensor.data<uint8_t>();
    return tensor;
}

HostTensor SafetensorsFile::view_tensor(const std::string& name) const {
    const SafetensorsEntry* e = find_tensor(name);
    if (!e) throw std::runtime_error("Safetensors tensor not found: " + name);
    if (e->shape.size() > Tensor{}.shape.size())
        throw std::invalid_argument("Safetensors tensor rank exceeds the runtime limit; use view_tensor_bytes: " + name);
    auto desc = Tensor::from_shape(e->shape, e->dtype, Backend::CPU);
    desc.name = name;
    const auto* data = mapping_.get() + data_offset_ + e->begin;
    auto tensor = HostTensor::mapped(std::move(desc), {mapping_, data}, static_cast<size_t>(e->end - e->begin));
    // Files may pack byte-sized tensors before wider scalars without padding.
    if (reinterpret_cast<uintptr_t>(data) % dtype_type_size(e->dtype)) (void)tensor.data<uint8_t>();
    return tensor;
}

std::span<const uint8_t> SafetensorsFile::view_tensor_bytes(const std::string& name) const {
    const auto* e = find_tensor(name);
    if (!e) throw std::runtime_error("Safetensors tensor not found: " + name);
    return {mapping_.get() + data_offset_ + e->begin, static_cast<size_t>(e->end - e->begin)};
}

bool SafetensorsFile::write(const std::string& path,
                            const std::map<std::string, std::string>& meta,
                            const std::vector<std::pair<std::string, HostTensor>>& tensors,
                            std::string* err) {
    try {
        JsonObject root;
        if (!meta.empty()) {
            JsonObject mobj;
            for (const auto& [k, v] : meta) mobj[k] = JsonValue(v);
            root["__metadata__"] = JsonValue(std::move(mobj));
        }
        uint64_t offset = 0;
        for (const auto& [name, ht] : tensors) {
            JsonObject tobj;
            tobj["dtype"] = JsonValue(st_dtype_to_str(ht.desc.dtype));
            JsonArray sh;
            for (int d = 0; d < ht.desc.ndim; ++d) sh.emplace_back(ht.desc.shape[d]);
            tobj["shape"] = JsonValue(std::move(sh));
            const uint64_t sz = ht.payload().size();
            JsonArray offs;
            offs.emplace_back(static_cast<int64_t>(offset));
            offs.emplace_back(static_cast<int64_t>(offset + sz));
            tobj["data_offsets"] = JsonValue(std::move(offs));
            offset += sz;
            root[name] = JsonValue(std::move(tobj));
        }
        std::string hdr = JsonValue(std::move(root)).dump(0);
        while ((hdr.size() % 8) != 0) hdr.push_back(' ');

        std::ofstream ofs(std::filesystem::path(std::u8string(path.begin(), path.end())), std::ios::binary);
        if (!ofs) {
            if (err) *err = "Cannot create safetensors file: " + path;
            return false;
        }
        uint64_t hdr_len = hdr.size();
        ofs.write(reinterpret_cast<const char*>(&hdr_len), 8);
        ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        for (const auto& [name, ht] : tensors) {
            const auto bytes = ht.payload();
            if (!bytes.empty()) {
                ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            }
        }
        return true;
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return false;
    }
}

bool SafetensorsCheckpoint::load(const std::string& path, std::string* err) try {
    SafetensorsCheckpoint checkpoint;
    std::filesystem::path p(std::u8string(path.begin(), path.end()));
    if (std::filesystem::is_directory(p)) {
        const auto index = p / "model.safetensors.index.json";
        p = std::filesystem::exists(index) ? index : p / "model.safetensors";
    }
    const auto utf8 = [](const std::filesystem::path& file) {
        const auto s = file.u8string();
        return std::string(s.begin(), s.end());
    };
    const auto load_shard = [&](const std::filesystem::path& file) {
        auto& shard = checkpoint.shards_.emplace_back();
        std::string error;
        if (!shard.load(utf8(file), &error)) throw std::runtime_error(error);
        checkpoint.paths_.push_back(shard.path());
        return checkpoint.shards_.size() - 1;
    };
    if (p.extension() == ".json") {
        checkpoint.paths_.push_back(utf8(p));
        std::ifstream in(p, std::ios::binary | std::ios::ate);
        const auto size = in.tellg();
        if (size <= 0 || size > 64 * 1024 * 1024)
            throw std::runtime_error("Cannot open Safetensors checkpoint index or index is too large");
        std::string contents(static_cast<size_t>(size), '\0');
        in.seekg(0);
        if (!in.read(contents.data(), static_cast<std::streamsize>(contents.size())))
            throw std::runtime_error("Cannot read Safetensors checkpoint index");
        const auto index = JsonValue::parse(contents);
        const auto& weights = index.as_object().at("weight_map").as_object();
        if (weights.empty()) throw std::runtime_error("Empty Safetensors weight_map");
        std::map<std::string, size_t> files;
        for (const auto& [name, value] : weights) {
            if (!value.is_string()) throw std::runtime_error("Invalid Safetensors shard name");
            const auto filename = value.as_string();
            const std::filesystem::path shard(std::u8string(filename.begin(), filename.end()));
            if (shard.has_root_path() || shard.has_parent_path() || shard != shard.filename() ||
                shard.extension() != ".safetensors" || filename.find(':') != std::string::npos ||
                filename.find('\\') != std::string::npos || filename.find('\0') != std::string::npos)
                throw std::runtime_error("Expected a Safetensors shard filename in the checkpoint directory");
            if (!files.contains(filename)) files[filename] = load_shard(p.parent_path() / shard);
            const auto at = files.at(filename);
            if (!checkpoint.shards_[at].find_tensor(name) && !checkpoint.shards_[at].has_entry(name))
                throw std::runtime_error("Safetensors shard does not contain indexed tensor: " + name);
            if (checkpoint.shards_[at].find_tensor(name))
                checkpoint.locations_.emplace(name, at);
            if (checkpoint.shards_[at].has_i64(name))
                checkpoint.i64_locations_.emplace(name, at);
        }
        // Quantized checkpoints keep sibling scale tensors in the shard but do not
        // always list them in weight_map; expose every tensor of the loaded shards.
        for (size_t shard = 0; shard < checkpoint.shards_.size(); ++shard) {
            for (const auto& tensor : checkpoint.shards_[shard].tensors())
                checkpoint.locations_.emplace(tensor.name, shard);
            for (const auto& name : checkpoint.shards_[shard].i64_names())
                checkpoint.i64_locations_.emplace(name, shard);
        }
    } else {
        load_shard(p);
        for (const auto& tensor : checkpoint.shards_.front().tensors()) checkpoint.locations_.emplace(tensor.name, 0);
        for (const auto& name : checkpoint.shards_.front().i64_names()) checkpoint.i64_locations_.emplace(name, 0);
    }
    *this = std::move(checkpoint);
    return true;
} catch (const std::exception& e) {
    if (err) *err = e.what();
    return false;
}

std::vector<const SafetensorsEntry*> SafetensorsCheckpoint::tensors() const {
    std::vector<const SafetensorsEntry*> result;
    result.reserve(size());
    for (const auto& [name, shard] : locations_) {
        if (const auto* entry = shards_[shard].find_tensor(name)) result.push_back(entry);
    }
    return result;
}

const SafetensorsEntry* SafetensorsCheckpoint::find_tensor(const std::string& name) const {
    const auto it = locations_.find(name);
    return it == locations_.end() ? nullptr : shards_[it->second].find_tensor(name);
}

std::optional<SafetensorsCheckpoint::TensorLocation> SafetensorsCheckpoint::find_location(const std::string& name) const {
    const auto it = locations_.find(name);
    if (it == locations_.end()) return std::nullopt;
    const auto& shard = shards_[it->second];
    const SafetensorsEntry* entry = shard.find_tensor(name);
    if (!entry) return std::nullopt;
    return TensorLocation{shard.path(), shard.data_offset() + entry->begin, entry};
}

std::vector<int64_t> SafetensorsCheckpoint::read_i64_array(const std::string& name) const {
    const auto it = i64_locations_.find(name);
    if (it == i64_locations_.end()) throw std::runtime_error("Safetensors I64 tensor not found: " + name);
    return shards_[it->second].read_i64(name);
}

HostTensor SafetensorsCheckpoint::read_tensor(const std::string& name) const {
    const auto it = locations_.find(name);
    if (it == locations_.end()) throw std::runtime_error("Safetensors tensor not found: " + name);
    return shards_[it->second].read_tensor(name);
}

HostTensor SafetensorsCheckpoint::view_tensor(const std::string& name) const {
    const auto it = locations_.find(name);
    if (it == locations_.end()) throw std::runtime_error("Safetensors tensor not found: " + name);
    return shards_[it->second].view_tensor(name);
}

std::span<const uint8_t> SafetensorsCheckpoint::view_tensor_bytes(const std::string& name) const {
    const auto it = locations_.find(name);
    if (it == locations_.end()) throw std::runtime_error("Safetensors tensor not found: " + name);
    return shards_[it->second].view_tensor_bytes(name);
}

}  // namespace fusionrt
