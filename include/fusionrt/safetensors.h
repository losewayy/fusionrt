#pragma once

#include "fusionrt/packed_weight_source.h"
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <vector>

namespace fusionrt {

struct SafetensorsEntry {
    std::string name;
    DType dtype = DType::F32;
    std::vector<int64_t> shape;
    uint64_t begin = 0;
    uint64_t end = 0;
    bool is_e8m0 = false;
};

class SafetensorsFile {
public:
    bool load(const std::string& path, std::string* err = nullptr);

    const std::string& path() const { return path_; }
    uint64_t data_offset() const { return data_offset_; }
    const std::map<std::string, std::string>& metadata() const { return metadata_; }
    const std::vector<SafetensorsEntry>& tensors() const { return tensors_; }
    const SafetensorsEntry* find_tensor(const std::string& name) const;
    bool has_i64(const std::string& name) const;
    std::vector<int64_t> read_i64(const std::string& name) const;
    // True for header entries parsed but not exposed as tensors (I64/U32/F64
    // bookkeeping sidecars), so an index weight_map entry for them still
    // validates against the shard.
    bool has_entry(const std::string& name) const;
    std::vector<std::string> i64_names() const;
    HostTensor read_tensor(const std::string& name) const;
    HostTensor view_tensor(const std::string& name) const;
    // Raw payload for any exposed rank, borrowed until the mapping is replaced or destroyed.
    std::span<const uint8_t> view_tensor_bytes(const std::string& name) const;

    static bool write(const std::string& path,
                      const std::map<std::string, std::string>& meta,
                      const std::vector<std::pair<std::string, HostTensor>>& tensors,
                      std::string* err = nullptr);

private:
    std::string path_;
    std::shared_ptr<const uint8_t> mapping_;
    uint64_t data_offset_ = 0;
    std::map<std::string, std::string> metadata_;
    std::vector<SafetensorsEntry> tensors_;
    std::map<std::string, size_t> tensor_index_;
    struct I64Range { uint64_t begin = 0, end = 0; };
    std::map<std::string, I64Range> i64_ranges_;
    std::set<std::string> skipped_;
};

// A Hugging Face checkpoint is either a single file or an indexed set of shards.
class SafetensorsCheckpoint {
public:
    struct TensorLocation {
        std::string path;
        uint64_t file_offset = 0;
        const SafetensorsEntry* entry = nullptr;
    };
    bool load(const std::string& path, std::string* err = nullptr);
    // Metadata retains the complete checkpoint shape even when it exceeds Tensor's rank limit.
    const SafetensorsEntry* find_tensor(const std::string& name) const;
    std::optional<TensorLocation> find_location(const std::string& name) const;
    std::vector<int64_t> read_i64_array(const std::string& name) const;
    HostTensor read_tensor(const std::string& name) const;
    HostTensor view_tensor(const std::string& name) const;
    // Raw payload for any exposed rank, borrowed until the checkpoint is replaced or destroyed.
    std::span<const uint8_t> view_tensor_bytes(const std::string& name) const;
    // Index (when present) and the weight files opened by the last successful load.
    const std::vector<std::string>& paths() const { return paths_; }
    size_t size() const { return locations_.size(); }
    std::vector<const SafetensorsEntry*> tensors() const;

private:
    std::vector<std::string> paths_;
    std::vector<SafetensorsFile> shards_;
    std::map<std::string, size_t> locations_;
    std::map<std::string, size_t> i64_locations_;
};

// NVFP4 matrices can use .weight or .weight_packed with sibling scales.
//   <prefix>.weight          packed U8/I8, two E2M1 values per byte, [out, in/2]
//   <prefix>.weight_scale    per-16-element E4M3 block scale, [out, in/16]
//   <prefix>.weight_scale_2  F32 global scalar, or <prefix>.weight_global_scale
//   <prefix>.input_scale     optional F32 activation scalar
struct Nvfp4Triplet {
    std::string prefix;        // Name without the weight suffix.
    std::string weight;        // Packed E2M1 bytes.
    std::string scale;         // E4M3 per-16-element block scales.
    std::string global_scale;  // Empty when the triplet has no tensor-wide scale.
    std::string input_scale;   // Empty when no activation scale is stored.
    int64_t rows = 0;          // out_features
    int64_t cols = 0;          // in_features (unpacked)
    bool global_is_inverse = false;  // weight_global_scale stores 1 / multiplier
};

// Discovers every complete NVFP4 triplet in a checkpoint, in tensor-name order.
std::vector<Nvfp4Triplet> find_nvfp4_triplets(const SafetensorsCheckpoint& checkpoint);

// CPU reference dequantization: E2M1 * E4M3 block scale * F32 global scale.
HostTensor decode_nvfp4_triplet_to_f32(const SafetensorsCheckpoint& checkpoint,
                                       const Nvfp4Triplet& triplet);

// Uses the same codec as eager packing, without allocating the packed matrix.
// A projection bank can keep the global scale in metadata instead of every block.
enum class Nvfp4ScaleStorage { InBlocks, PerProjection };
MappedQuantizedMatrix map_channel_fp8(const SafetensorsCheckpoint&, const std::string& weight,
                                      int64_t rows, int64_t cols);
MappedQuantizedMatrix map_nvfp4_triplet(const SafetensorsCheckpoint&, const Nvfp4Triplet&,
                                      Nvfp4ScaleStorage = Nvfp4ScaleStorage::InBlocks);

// Adopts a triplet into the packed runtime layout (DType::NVFP4, or
// DType::NVFP4_SCALED when the global scale is not one) without expanding to F32.
HostTensor pack_nvfp4_triplet_host(const SafetensorsCheckpoint& checkpoint,
                                   const Nvfp4Triplet& triplet);

// Decodes an unsigned E8M0 exponent byte (float8_e8m0fnu: 2^(e - 127), 255 = NaN).
float e8m0_to_f32(uint8_t exponent) noexcept;

// Packs Hugging Face / OpenAI / DeepSeek MXFP4 adjacent-nibble E2M1 blocks (16B per 32 elements)
// and per-32-element E8M0 scale bytes into FusionRT's native DType::MXFP4 (17B per 32 elements).
// Supports 2D {rows, cols} and 3D {experts, rows, cols}; when deinterleave_gate_up is true on a
// 3D {E, 2*I, K} tensor, remaps interleaved [gate_0, up_0, ...] rows to contiguous [gate, up].
HostTensor pack_mxfp4_matrix_host(std::span<const uint8_t> blocks,
                                  std::span<const uint8_t> scales,
                                  std::initializer_list<int64_t> out_shape,
                                  bool deinterleave_gate_up = false);

}  // namespace fusionrt
