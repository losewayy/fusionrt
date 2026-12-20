#include "fusionrt/gguf.h"
#include "fusionrt/arena_mark.h"
#include "mapped_file.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace fusionrt {

namespace {

class GgufReader {
public:
    explicit GgufReader(std::span<const uint8_t> bytes) : remaining_(bytes) {}
    size_t remaining() const { return remaining_.size(); }
    std::span<const uint8_t> take(uint64_t count) {
        if (count > remaining_.size()) throw std::runtime_error("Unexpected EOF reading GGUF");
        const auto n = static_cast<size_t>(count);
        const auto result = remaining_.first(n);
        remaining_ = remaining_.subspan(n);
        return result;
    }

private:
    std::span<const uint8_t> remaining_;
};

enum class GgufValType : uint32_t {
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32 = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12,
};

DType ggml_to_dtype(uint32_t t) {
    switch (t) {
#define FUSIONRT_GGML_CASE(name, id, block, bytes) case id: return DType::name;
        FUSIONRT_GGML_FORMATS(FUSIONRT_GGML_CASE)
#undef FUSIONRT_GGML_CASE
        default: throw std::runtime_error("Unsupported GGML tensor type: " + std::to_string(t));
    }
}

uint32_t dtype_to_ggml(DType dt) {
    switch (dt) {
#define FUSIONRT_GGML_CASE(name, id, block, bytes) case DType::name: return id;
        FUSIONRT_GGML_FORMATS(FUSIONRT_GGML_CASE)
#undef FUSIONRT_GGML_CASE
        default: throw std::runtime_error("Unsupported DType for GGUF export");
    }
}

template <typename T>
T read_le(GgufReader& input) {
    T val{};
    std::memcpy(&val, input.take(sizeof(T)).data(), sizeof(T));
    return val;
}

template <typename T>
void write_le(std::ofstream& ofs, const T& val) {
    ofs.write(reinterpret_cast<const char*>(&val), sizeof(T));
}

std::string read_str(GgufReader& input) {
    const auto bytes = input.take(read_le<uint64_t>(input));
    return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

void write_str(std::ofstream& ofs, const std::string& s) {
    uint64_t len = s.size();
    write_le(ofs, len);
    if (len > 0) ofs.write(s.data(), static_cast<std::streamsize>(len));
}

void skip_gguf_val(GgufReader& input, uint32_t type) {
    constexpr std::array<uint8_t, 13> widths{1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type == static_cast<uint32_t>(GgufValType::STRING)) {
        input.take(read_le<uint64_t>(input));
    } else if (type == static_cast<uint32_t>(GgufValType::ARRAY)) {
        const auto element = read_le<uint32_t>(input);
        const auto count = read_le<uint64_t>(input);
        if (element >= widths.size() || element == static_cast<uint32_t>(GgufValType::ARRAY))
            throw std::runtime_error("Invalid GGUF array type");
        if (const auto width = widths[element]) {
            if (count > input.remaining() / width) throw std::runtime_error("Truncated GGUF array");
            input.take(count * width);
        } else {
            for (uint64_t i = 0; i < count; ++i) skip_gguf_val(input, element);
        }
    } else {
        if (type >= widths.size()) throw std::runtime_error("Unsupported GGUF value type");
        input.take(widths[type]);
    }
}

template <typename T>
std::vector<T> read_array(GgufReader& input, uint64_t n) {
    if (n > input.remaining() / sizeof(T)) throw std::runtime_error("Truncated GGUF array");
    const auto bytes = input.take(n * sizeof(T));
    std::vector<T> result(static_cast<size_t>(n));
    if (n) std::memcpy(result.data(), bytes.data(), bytes.size());
    return result;
}

GgufMetaValue read_gguf_val(GgufReader& ifs, uint32_t vtype) {
    switch (static_cast<GgufValType>(vtype)) {
        case GgufValType::UINT8: return read_le<uint8_t>(ifs);
        case GgufValType::INT8: return read_le<int8_t>(ifs);
        case GgufValType::UINT16: return read_le<uint16_t>(ifs);
        case GgufValType::INT16: return read_le<int16_t>(ifs);
        case GgufValType::UINT32: return read_le<uint32_t>(ifs);
        case GgufValType::INT32: return read_le<int32_t>(ifs);
        case GgufValType::FLOAT32: return read_le<float>(ifs);
        case GgufValType::BOOL: return static_cast<bool>(read_le<uint8_t>(ifs) != 0);
        case GgufValType::STRING: return read_str(ifs);
        case GgufValType::UINT64: return read_le<uint64_t>(ifs);
        case GgufValType::INT64: return read_le<int64_t>(ifs);
        case GgufValType::FLOAT64: return read_le<double>(ifs);
        case GgufValType::ARRAY: {
            uint32_t elem_type = read_le<uint32_t>(ifs);
            uint64_t n = read_le<uint64_t>(ifs);
            if (elem_type == static_cast<uint32_t>(GgufValType::STRING)) {
                if (n > ifs.remaining() / sizeof(uint64_t)) throw std::runtime_error("Truncated GGUF string array");
                std::vector<std::string> arr;
                arr.reserve(static_cast<size_t>(n));
                for (uint64_t i = 0; i < n; ++i) arr.push_back(read_str(ifs));
                return arr;
            } else if (elem_type == static_cast<uint32_t>(GgufValType::BOOL)) {
                if (n > ifs.remaining()) throw std::runtime_error("Truncated GGUF boolean array");
                std::vector<bool> arr(static_cast<size_t>(n));
                for (uint64_t i = 0; i < n; ++i) arr[i] = read_le<uint8_t>(ifs) != 0;
                return arr;
            } else if (elem_type == static_cast<uint32_t>(GgufValType::INT32)) {
                return read_array<int32_t>(ifs, n);
            } else if (elem_type == static_cast<uint32_t>(GgufValType::UINT32)) {
                return read_array<uint32_t>(ifs, n);
            } else if (elem_type == static_cast<uint32_t>(GgufValType::INT64)) {
                return read_array<int64_t>(ifs, n);
            } else if (elem_type == static_cast<uint32_t>(GgufValType::UINT64)) {
                return read_array<uint64_t>(ifs, n);
            } else if (elem_type == static_cast<uint32_t>(GgufValType::FLOAT32)) {
                return read_array<float>(ifs, n);
            } else {
                for (uint64_t i = 0; i < n; ++i) skip_gguf_val(ifs, elem_type);
                return uint64_t(n);
            }
        }
    }
    throw std::runtime_error("Unsupported GGUF value type: " + std::to_string(vtype));
}

void write_gguf_val(std::ofstream& ofs, const GgufMetaValue& mv) {
    if (std::holds_alternative<uint8_t>(mv)) {
        write_le(ofs, static_cast<uint32_t>(GgufValType::UINT8));
        write_le(ofs, std::get<uint8_t>(mv));
    } else if (std::holds_alternative<int8_t>(mv)) {
        write_le(ofs, static_cast<uint32_t>(GgufValType::INT8));
        write_le(ofs, std::get<int8_t>(mv));
    } else if (std::holds_alternative<uint16_t>(mv)) {
        write_le(ofs, static_cast<uint32_t>(GgufValType::UINT16));
        write_le(ofs, std::get<uint16_t>(mv));
    } else if (std::holds_alternative<int16_t>(mv)) {
        write_le(ofs, static_cast<uint32_t>(GgufValType::INT16));
        write_le(ofs, std::get<int16_t>(mv));
    } else if (std::holds_alternative<uint32_t>(mv)) {
        write_le(ofs, static_cast<uint32_t>(GgufValType::UINT32));
        write_le(ofs, std::get<uint32_t>(mv));
    } else if (std::holds_alternative<int32_t>(mv)) {
        write_le(ofs, static_cast<uint32_t>(GgufValType::INT32));
        write_le(ofs, std::get<int32_t>(mv));
    } else if (std::holds_alternative<float>(mv)) {
        write_le(ofs, static_cast<uint32_t>(GgufValType::FLOAT32));
        write_le(ofs, std::get<float>(mv));
    } else if (std::holds_alternative<bool>(mv)) {
        write_le(ofs, static_cast<uint32_t>(GgufValType::BOOL));
        write_le<uint8_t>(ofs, std::get<bool>(mv) ? 1 : 0);
    } else if (std::holds_alternative<std::string>(mv)) {
        write_le(ofs, static_cast<uint32_t>(GgufValType::STRING));
        write_str(ofs, std::get<std::string>(mv));
    } else if (std::holds_alternative<uint64_t>(mv)) {
        write_le(ofs, static_cast<uint32_t>(GgufValType::UINT64));
        write_le(ofs, std::get<uint64_t>(mv));
    } else if (std::holds_alternative<int64_t>(mv)) {
        write_le(ofs, static_cast<uint32_t>(GgufValType::INT64));
        write_le(ofs, std::get<int64_t>(mv));
    } else if (std::holds_alternative<double>(mv)) {
        write_le(ofs, static_cast<uint32_t>(GgufValType::FLOAT64));
        write_le(ofs, std::get<double>(mv));
    } else if (std::holds_alternative<std::vector<std::string>>(mv)) {
        write_le(ofs, static_cast<uint32_t>(GgufValType::ARRAY));
        write_le(ofs, static_cast<uint32_t>(GgufValType::STRING));
        const auto& arr = std::get<std::vector<std::string>>(mv);
        write_le<uint64_t>(ofs, arr.size());
        for (const auto& s : arr) write_str(ofs, s);
    } else if (std::holds_alternative<std::vector<bool>>(mv)) {
        write_le(ofs, static_cast<uint32_t>(GgufValType::ARRAY));
        write_le(ofs, static_cast<uint32_t>(GgufValType::BOOL));
        const auto& arr = std::get<std::vector<bool>>(mv);
        write_le<uint64_t>(ofs, arr.size());
        for (bool value : arr) write_le<uint8_t>(ofs, value);
    } else if (std::holds_alternative<std::vector<int32_t>>(mv)) {
        write_le(ofs, static_cast<uint32_t>(GgufValType::ARRAY));
        write_le(ofs, static_cast<uint32_t>(GgufValType::INT32));
        const auto& arr = std::get<std::vector<int32_t>>(mv);
        write_le<uint64_t>(ofs, arr.size());
        if (!arr.empty()) ofs.write(reinterpret_cast<const char*>(arr.data()), static_cast<std::streamsize>(arr.size() * 4));
    } else if (std::holds_alternative<std::vector<uint32_t>>(mv)) {
        write_le(ofs, static_cast<uint32_t>(GgufValType::ARRAY));
        write_le(ofs, static_cast<uint32_t>(GgufValType::UINT32));
        const auto& arr = std::get<std::vector<uint32_t>>(mv);
        write_le<uint64_t>(ofs, arr.size());
        if (!arr.empty()) ofs.write(reinterpret_cast<const char*>(arr.data()), static_cast<std::streamsize>(arr.size() * 4));
    } else if (std::holds_alternative<std::vector<int64_t>>(mv)) {
        write_le(ofs, static_cast<uint32_t>(GgufValType::ARRAY));
        write_le(ofs, static_cast<uint32_t>(GgufValType::INT64));
        const auto& arr = std::get<std::vector<int64_t>>(mv);
        write_le<uint64_t>(ofs, arr.size());
        if (!arr.empty()) ofs.write(reinterpret_cast<const char*>(arr.data()), static_cast<std::streamsize>(arr.size() * 8));
    } else if (std::holds_alternative<std::vector<uint64_t>>(mv)) {
        write_le(ofs, static_cast<uint32_t>(GgufValType::ARRAY));
        write_le(ofs, static_cast<uint32_t>(GgufValType::UINT64));
        const auto& arr = std::get<std::vector<uint64_t>>(mv);
        write_le<uint64_t>(ofs, arr.size());
        if (!arr.empty()) ofs.write(reinterpret_cast<const char*>(arr.data()), static_cast<std::streamsize>(arr.size() * 8));
    } else if (std::holds_alternative<std::vector<float>>(mv)) {
        write_le(ofs, static_cast<uint32_t>(GgufValType::ARRAY));
        write_le(ofs, static_cast<uint32_t>(GgufValType::FLOAT32));
        const auto& arr = std::get<std::vector<float>>(mv);
        write_le<uint64_t>(ofs, arr.size());
        if (!arr.empty()) ofs.write(reinterpret_cast<const char*>(arr.data()), static_cast<std::streamsize>(arr.size() * 4));
    }
}

}  // namespace

bool GgufFile::load(const std::string& path, std::string* err, bool read_tokenizer) {
    *this = GgufFile{};
    try {
        auto mapping = io_detail::map_readonly_file(std::filesystem::path(std::u8string(path.begin(), path.end())), file_bytes_);
        GgufReader ifs({mapping.get(), file_bytes_});
        if (std::memcmp(ifs.take(4).data(), "GGUF", 4) != 0) throw std::runtime_error("Invalid GGUF magic");
        version_ = read_le<uint32_t>(ifs);
        if (version_ < 2 || version_ > 3) {
            throw std::runtime_error("Unsupported GGUF version: " + std::to_string(version_));
        }
        uint64_t n_tensors = read_le<uint64_t>(ifs);
        uint64_t n_kv = read_le<uint64_t>(ifs);

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = read_str(ifs);
            uint32_t vtype = read_le<uint32_t>(ifs);
            const bool generation_id = key == "tokenizer.ggml.mask_token_id" ||
                key == "tokenizer.ggml.eos_token_id" || key == "tokenizer.ggml.padding_token_id";
            if (!read_tokenizer && key.starts_with("tokenizer.") && !generation_id) skip_gguf_val(ifs, vtype);
            else metadata_.insert_or_assign(std::move(key), read_gguf_val(ifs, vtype));
        }

        auto alignment = get_int("general.alignment", 32);
        if (alignment == 0) alignment = 32;
        if (alignment <= 0 || alignment > static_cast<int64_t>(file_bytes_))
            throw std::runtime_error("Invalid GGUF alignment");
        alignment_ = static_cast<uint64_t>(alignment);

        constexpr size_t min_tensor_header = sizeof(uint64_t) * 3 + sizeof(uint32_t) * 2;
        if (n_tensors > ifs.remaining() / min_tensor_header) throw std::runtime_error("Truncated GGUF tensor table");
        tensors_.reserve(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            GgufTensorInfo info;
            info.name = read_str(ifs);
            uint32_t n_dims = read_le<uint32_t>(ifs);
            if (n_dims == 0 || n_dims > 4) throw std::runtime_error("Invalid GGUF tensor rank: " + info.name);
            std::vector<int64_t> ne(n_dims);
            uint64_t elements = 1;
            for (uint32_t d = 0; d < n_dims; ++d) {
                const auto dim = read_le<uint64_t>(ifs);
                if (dim == 0 || dim > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / elements)
                    throw std::runtime_error("Invalid GGUF tensor shape: " + info.name);
                elements *= dim;
                ne[d] = static_cast<int64_t>(dim);
            }
            // GGUF stores innermost dim first (ne[0]); convert to row-major outer -> inner
            info.shape.assign(ne.rbegin(), ne.rend());
            uint32_t ttype = read_le<uint32_t>(ifs);
            info.dtype = ggml_to_dtype(ttype);
            info.offset = read_le<uint64_t>(ifs);
            const size_t block = dtype_block_size(info.dtype);
            const size_t width = dtype_type_size(info.dtype);
            if (ne.front() % block != 0 || elements / block > file_bytes_ / width)
                throw std::runtime_error("Invalid GGUF tensor size: " + info.name);
            info.nbytes = static_cast<size_t>(elements / block) * width;
            if (!tensor_index_.emplace(info.name, tensors_.size()).second)
                throw std::runtime_error("Duplicate GGUF tensor: " + info.name);
            tensors_.push_back(std::move(info));
        }

        const uint64_t cur = file_bytes_ - ifs.remaining();
        const uint64_t padding = (alignment_ - cur % alignment_) % alignment_;
        if (padding > ifs.remaining()) throw std::runtime_error("Truncated GGUF header padding");
        const auto data_offset = cur + padding;
        const size_t data_bytes = file_bytes_ - data_offset;
        for (const auto& info : tensors_) {
            if (info.offset > data_bytes || info.nbytes > data_bytes - info.offset)
                throw std::runtime_error("GGUF tensor extends beyond the file: " + info.name);
            // Most GGUF quant blocks contain 16-bit scales even when the host structs are packed.
            const size_t required_align = info.dtype == DType::F32 || info.dtype == DType::I32
                ? alignof(uint32_t) : (info.dtype == DType::MXFP4 ? 1 : alignof(uint16_t));
            if ((data_offset + info.offset) % required_align != 0)
                throw std::runtime_error("Misaligned GGUF tensor offset: " + info.name);
        }
        if (std::any_of(tensors_.begin(), tensors_.end(),
                        [](const auto& t) { return t.dtype == DType::Q2_0; })) {
            std::vector<const GgufTensorInfo*> ordered;
            ordered.reserve(tensors_.size());
            for (const auto& t : tensors_) ordered.push_back(&t);
            std::sort(ordered.begin(), ordered.end(), [](auto* a, auto* b) { return a->offset < b->offset; });
            for (size_t i = 1; i < ordered.size(); ++i) {
                const auto& prev = *ordered[i - 1];
                if (prev.dtype == DType::Q2_0 && prev.nbytes > ordered[i]->offset - prev.offset)
                    throw std::runtime_error("Overlapping Q2_0 tensor " + prev.name +
                        " (GGML ID 42 requires group-64 layout, use PQ2_0 for legacy group-128 weights)");
            }
        }
        sources_.push_back({path, std::move(mapping), data_offset});
        return true;
    } catch (const std::exception& e) {
        *this = GgufFile{};
        if (err) *err = e.what();
        return false;
    }
}

bool GgufFile::load_checkpoint(const std::string& path, std::string* err) try {
    if (!load(path, err, false)) return false;
    const auto count = get_int("split.count", metadata_.contains("split.count") ? -1 : 1);
    if (count < 1 || count > std::numeric_limits<uint16_t>::max())
        throw std::runtime_error("Invalid GGUF split.count");
    if (get_int("split.no", count == 1 ? 0 : -1) != 0)
        throw std::runtime_error("Open the first GGUF shard (-00001-of-...)");
    if (count == 1) return true;

    // GGUF uses zero-based uint16 metadata and one-based five-digit filenames.
    const auto digits = [](int64_t value) {
        auto str = std::to_string(value);
        return std::string(5 - str.size(), '0') + str;
    };
    const auto ext = path.rfind('.');
    const std::string suffix = "-00001-of-" + digits(count);
    if (ext == std::string::npos || !std::string_view(path).substr(0, ext).ends_with(suffix) ||
        path.find_first_of("/\\", ext) != std::string::npos)
        throw std::runtime_error("Expected first GGUF shard ending in " + suffix + ".gguf");
    const auto total = get_int("split.tensors.count", -1);
    if (total < 0) throw std::runtime_error("Invalid GGUF split.tensors.count");
    for (int64_t n = 1; n < count; ++n) {
        auto next = path;
        next.replace(ext - suffix.size() + 1, 5, digits(n + 1));
        GgufFile part;
        std::string reason;
        if (!part.load(next, &reason, false))
            throw std::runtime_error("Cannot load GGUF shard " + next + ": " + reason);
        if (part.get_int("split.no", -1) != n || part.get_int("split.count", -1) != count ||
            part.get_int("split.tensors.count", -1) != total)
            throw std::runtime_error("Inconsistent GGUF shard metadata: " + next);
        if (part.file_bytes_ > std::numeric_limits<size_t>::max() - file_bytes_)
            throw std::runtime_error("GGUF checkpoint size overflow");
        file_bytes_ += part.file_bytes_;
        sources_.push_back(std::move(part.sources_.front()));
        for (auto& info : part.tensors_) {
            if (!tensor_index_.emplace(info.name, tensors_.size()).second)
                throw std::runtime_error("Duplicate GGUF tensor: " + info.name);
            info.shard = sources_.size() - 1;
            tensors_.push_back(std::move(info));
        }
    }
    if (tensors_.size() != static_cast<uint64_t>(total))
        throw std::runtime_error("GGUF split.tensors.count does not match checkpoint");
    return true;
} catch (const std::exception& e) {
    *this = GgufFile{};
    if (err) *err = e.what();
    return false;
}

const GgufTensorInfo* GgufFile::find_tensor(const std::string& name) const {
    auto it = tensor_index_.find(name);
    if (it == tensor_index_.end()) return nullptr;
    return &tensors_[it->second];
}

HostTensor GgufFile::read_tensor(const std::string& name) const {
    auto out = view_tensor(name);
    out.data<uint8_t>();
    return out;
}

HostTensor GgufFile::view_tensor(const std::string& name) const {
    const GgufTensorInfo* info = find_tensor(name);
    if (!info) throw std::runtime_error("GGUF tensor not found: " + name);
    auto desc = Tensor::from_shape(info->shape, info->dtype, Backend::CPU);
    desc.name = name;
    const auto& src = sources_.at(info->shard);
    return HostTensor::mapped(std::move(desc),
        {src.mapping, src.mapping.get() + src.data_offset + info->offset}, info->nbytes);
}

std::string GgufFile::get_string(const std::string& key, const std::string& def) const {
    auto it = metadata_.find(key);
    if (it != metadata_.end() && std::holds_alternative<std::string>(it->second)) {
        return std::get<std::string>(it->second);
    }
    return def;
}

int64_t GgufFile::get_int(const std::string& key, int64_t def) const {
    auto it = metadata_.find(key);
    if (it == metadata_.end()) return def;
    const auto& v = it->second;
    if (std::holds_alternative<int64_t>(v)) return std::get<int64_t>(v);
    if (std::holds_alternative<uint64_t>(v)) return static_cast<int64_t>(std::get<uint64_t>(v));
    if (std::holds_alternative<int32_t>(v)) return std::get<int32_t>(v);
    if (std::holds_alternative<uint32_t>(v)) return static_cast<int64_t>(std::get<uint32_t>(v));
    if (std::holds_alternative<int16_t>(v)) return std::get<int16_t>(v);
    if (std::holds_alternative<uint16_t>(v)) return std::get<uint16_t>(v);
    if (std::holds_alternative<int8_t>(v)) return std::get<int8_t>(v);
    if (std::holds_alternative<uint8_t>(v)) return std::get<uint8_t>(v);
    return def;
}

double GgufFile::get_float(const std::string& key, double def) const {
    auto it = metadata_.find(key);
    if (it == metadata_.end()) return def;
    const auto& v = it->second;
    if (std::holds_alternative<double>(v)) return std::get<double>(v);
    if (std::holds_alternative<float>(v)) return static_cast<double>(std::get<float>(v));
    return def;
}

bool GgufFile::get_bool(const std::string& key, bool def) const {
    auto it = metadata_.find(key);
    if (it == metadata_.end()) return def;
    const auto& v = it->second;
    if (std::holds_alternative<bool>(v)) return std::get<bool>(v);
    if (std::holds_alternative<uint8_t>(v)) return std::get<uint8_t>(v) != 0;
    if (std::holds_alternative<int32_t>(v)) return std::get<int32_t>(v) != 0;
    return def;
}

std::vector<std::string> GgufFile::get_string_array(const std::string& key) const {
    auto it = metadata_.find(key);
    if (it != metadata_.end() && std::holds_alternative<std::vector<std::string>>(it->second)) {
        return std::get<std::vector<std::string>>(it->second);
    }
    return {};
}

std::vector<float> GgufFile::get_float_array(const std::string& key) const {
    auto it = metadata_.find(key);
    if (it != metadata_.end() && std::holds_alternative<std::vector<float>>(it->second)) {
        return std::get<std::vector<float>>(it->second);
    }
    return {};
}

std::vector<int32_t> GgufFile::get_int_array(const std::string& key) const {
    auto it = metadata_.find(key);
    if (it == metadata_.end()) return {};
    if (std::holds_alternative<std::vector<int32_t>>(it->second)) {
        return std::get<std::vector<int32_t>>(it->second);
    }
    if (std::holds_alternative<std::vector<uint32_t>>(it->second)) {
        const auto& src = std::get<std::vector<uint32_t>>(it->second);
        std::vector<int32_t> out(src.size());
        for (size_t i = 0; i < src.size(); ++i) out[i] = static_cast<int32_t>(src[i]);
        return out;
    }
    return {};
}

std::vector<uint64_t> GgufFile::get_uint64_array(const std::string& key) const {
    auto it = metadata_.find(key);
    if (it == metadata_.end()) return {};
    if (std::holds_alternative<std::vector<uint64_t>>(it->second)) {
        return std::get<std::vector<uint64_t>>(it->second);
    }
    if (std::holds_alternative<std::vector<int64_t>>(it->second)) {
        const auto& src = std::get<std::vector<int64_t>>(it->second);
        std::vector<uint64_t> out(src.size());
        for (size_t i = 0; i < src.size(); ++i) out[i] = static_cast<uint64_t>(src[i]);
        return out;
    }
    if (std::holds_alternative<std::vector<uint32_t>>(it->second)) {
        const auto& src = std::get<std::vector<uint32_t>>(it->second);
        std::vector<uint64_t> out(src.size());
        for (size_t i = 0; i < src.size(); ++i) out[i] = static_cast<uint64_t>(src[i]);
        return out;
    }
    if (std::holds_alternative<std::vector<int32_t>>(it->second)) {
        const auto& src = std::get<std::vector<int32_t>>(it->second);
        std::vector<uint64_t> out(src.size());
        for (size_t i = 0; i < src.size(); ++i) out[i] = static_cast<uint64_t>(src[i]);
        return out;
    }
    return {};
}

std::vector<bool> GgufFile::get_bool_array(const std::string& key) const {
    auto it = metadata_.find(key);
    if (it != metadata_.end() && std::holds_alternative<std::vector<bool>>(it->second)) {
        return std::get<std::vector<bool>>(it->second);
    }
    return {};
}

bool GgufFile::write_v3(const std::string& path,
                        const std::map<std::string, GgufMetaValue>& meta,
                        const std::vector<std::pair<std::string, HostTensor>>& tensors,
                        std::string* err) {
    try {
        uint64_t align = 32;
        if (auto it = meta.find("general.alignment"); it != meta.end()) {
            align = std::visit([](const auto& value) -> uint64_t {
                using T = std::decay_t<decltype(value)>;
                if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
                    if (value > 0 && static_cast<uint64_t>(value) <= UINT32_MAX &&
                        std::has_single_bit(static_cast<uint64_t>(value)))
                        return static_cast<uint64_t>(value);
                }
                throw std::invalid_argument("Invalid GGUF alignment");
            }, it->second);
        }
        struct Payload {
            std::span<const uint8_t> bytes;
            uint32_t type;
            uint64_t offset, padding;
        };
        std::vector<Payload> payloads;
        payloads.reserve(tensors.size());
        uint64_t offset = 0;
        for (const auto& [name, tensor] : tensors) {
            const auto bytes = tensor.payload();
            if (bytes.empty() || bytes.size() > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max()))
                throw std::invalid_argument("Invalid GGUF tensor payload: " + name);
            const auto padded = detail::checked_align_up(static_cast<uint64_t>(bytes.size()), align);
            if (padded > std::numeric_limits<uint64_t>::max() - offset)
                throw std::overflow_error("GGUF payload offsets overflow");
            payloads.push_back({bytes, dtype_to_ggml(tensor.desc.dtype), offset, padded - bytes.size()});
            offset += padded;
        }
        std::ofstream ofs(std::filesystem::path(std::u8string(path.begin(), path.end())), std::ios::binary);
        if (!ofs) {
            if (err) *err = "Cannot create GGUF file: " + path;
            return false;
        }
        ofs.write("GGUF", 4);
        write_le<uint32_t>(ofs, 3);
        write_le<uint64_t>(ofs, tensors.size());
        write_le<uint64_t>(ofs, meta.size());

        for (const auto& [k, v] : meta) {
            write_str(ofs, k);
            write_gguf_val(ofs, v);
        }

        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto& [name, ht] = tensors[i];
            write_str(ofs, name);
            write_le<uint32_t>(ofs, static_cast<uint32_t>(ht.desc.ndim));
            for (int d = ht.desc.ndim - 1; d >= 0; --d) {
                write_le<uint64_t>(ofs, static_cast<uint64_t>(ht.desc.shape[d]));
            }
            write_le<uint32_t>(ofs, payloads[i].type);
            write_le<uint64_t>(ofs, payloads[i].offset);
        }

        const auto position = ofs.tellp();
        if (position == std::streampos(-1)) throw std::runtime_error("Cannot write GGUF file: " + path);
        const auto pad = [&](uint64_t size) {
            const std::array<char, 256> zeros{};
            while (size) {
                const auto chunk = std::min<uint64_t>(size, zeros.size());
                ofs.write(zeros.data(), static_cast<std::streamsize>(chunk));
                size -= chunk;
            }
        };
        const auto header_bytes = static_cast<uint64_t>(position);
        pad(detail::checked_align_up(header_bytes, align) - header_bytes);
        for (const auto& payload : payloads) {
            ofs.write(reinterpret_cast<const char*>(payload.bytes.data()),
                      static_cast<std::streamsize>(payload.bytes.size()));
            pad(payload.padding);
        }
        ofs.flush();
        ofs.close();
        if (!ofs) throw std::runtime_error("Cannot write GGUF file: " + path);
        return true;
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return false;
    }
}

}  // namespace fusionrt
