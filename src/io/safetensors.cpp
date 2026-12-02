#include "fusionrt/safetensors.h"
#include "fusionrt/json.h"
#include "mapped_file.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace fusionrt {

namespace {

DType str_to_st_dtype(const std::string& s) {
    if (s == "F32") return DType::F32;
    if (s == "F16") return DType::F16;
    if (s == "BF16") return DType::BF16;
    if (s == "F8_E4M3") return DType::F8_E4M3;
    if (s == "F8_E5M2") return DType::F8_E5M2;
    if (s == "I32") return DType::I32;
    if (s == "U8") return DType::U8;
    if (s == "I8") return DType::I8;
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

}  // namespace

bool SafetensorsFile::load(const std::string& path, std::string* err) {
    try {
        SafetensorsFile loaded;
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
            SafetensorsEntry e;
            e.name = key;
            e.dtype = str_to_st_dtype(obj.at("dtype").as_string());
            const auto& dims = obj.at("shape").as_array();
            if (dims.size() > Tensor{}.shape.size())
                throw std::runtime_error("Invalid safetensors rank for " + key);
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
            const auto type_bytes = dtype_type_size(e.dtype);
            if (e.begin > e.end || e.end > payload_size ||
                elements > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / type_bytes ||
                (empty ? 0 : elements * type_bytes) != e.end - e.begin)
                throw std::runtime_error("Invalid safetensors byte range for " + key);
            loaded.tensors_.push_back(std::move(e));
        }
        std::vector<const SafetensorsEntry*> ranges;
        for (size_t i = 0; i < loaded.tensors_.size(); ++i) {
            const auto& entry = loaded.tensors_[i];
            ranges.push_back(&entry);
            loaded.tensor_index_[entry.name] = i;
        }
        std::sort(ranges.begin(), ranges.end(), [](const auto* a, const auto* b) {
            return a->begin != b->begin ? a->begin < b->begin : a->end < b->end;
        });
        uint64_t previous_end = 0;
        for (const auto* e : ranges) {
            if (e->begin == e->end) continue;
            if (e->begin < previous_end)
                throw std::runtime_error("Overlapping safetensors byte range for " + e->name);
            previous_end = e->end;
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

HostTensor SafetensorsFile::read_tensor(const std::string& name) const {
    auto tensor = view_tensor(name);
    (void)tensor.data<uint8_t>();
    return tensor;
}

HostTensor SafetensorsFile::view_tensor(const std::string& name) const {
    const SafetensorsEntry* e = find_tensor(name);
    if (!e) throw std::runtime_error("Safetensors tensor not found: " + name);
    auto desc = Tensor::from_shape(e->shape, e->dtype, Backend::CPU);
    desc.name = name;
    const auto* data = mapping_.get() + data_offset_ + e->begin;
    auto tensor = HostTensor::mapped(std::move(desc), {mapping_, data}, static_cast<size_t>(e->end - e->begin));
    // Files may pack byte-sized tensors before wider scalars without padding.
    if (reinterpret_cast<uintptr_t>(data) % dtype_type_size(e->dtype)) (void)tensor.data<uint8_t>();
    return tensor;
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
        return checkpoint.shards_.size() - 1;
    };
    if (p.extension() == ".json") {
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
                filename.find('\\') != std::string::npos)
                throw std::runtime_error("Expected a Safetensors shard filename in the checkpoint directory");
            if (!files.contains(filename)) files[filename] = load_shard(p.parent_path() / shard);
            const auto at = files.at(filename);
            if (!checkpoint.shards_[at].find_tensor(name))
                throw std::runtime_error("Safetensors shard does not contain indexed tensor: " + name);
            checkpoint.locations_.emplace(name, at);
        }
    } else {
        load_shard(p);
        for (const auto& tensor : checkpoint.shards_.front().tensors()) checkpoint.locations_.emplace(tensor.name, 0);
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
    for (const auto& [name, shard] : locations_) result.push_back(shards_[shard].find_tensor(name));
    return result;
}

const SafetensorsEntry* SafetensorsCheckpoint::find_tensor(const std::string& name) const {
    const auto it = locations_.find(name);
    return it == locations_.end() ? nullptr : shards_[it->second].find_tensor(name);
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

}  // namespace fusionrt
