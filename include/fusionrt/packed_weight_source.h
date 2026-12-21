#pragma once

#include "fusionrt/tensor.h"

#include <cstring>

namespace fusionrt {

// A borrow of a packed matrix. Composite sources encode whole blocks into a
// destination owned by the caller; raw sources keep the direct memcpy path.
struct PackedWeightSource {
    using Encode = void (*)(const uint8_t* values, const uint8_t* scales, float global,
                            uint8_t* dst, size_t first_block, size_t blocks, size_t block_bytes) noexcept;

    PackedWeightSource() = default;
    PackedWeightSource(std::span<const uint8_t> raw, bool file_backed = false)
        : values(raw.data()), bytes(raw.size()), values_bytes(raw.size()), file_backed(file_backed) {}
    PackedWeightSource(const uint8_t* values, const uint8_t* scales, size_t bytes,
                       size_t block_bytes, float global, Encode encode,
                       size_t values_bytes = 0, size_t scales_bytes = 0, bool file_backed = false)
        : values(values), scales(scales), bytes(bytes), block_bytes(block_bytes),
          values_bytes(values_bytes), scales_bytes(scales_bytes), global(global), encode(encode),
          file_backed(file_backed) {}

    size_t size() const { return bytes; }
    bool empty() const { return bytes == 0; }

    // Callers split transfers on block boundaries and retain the source owner.
    void pack(uint8_t* dst, size_t offset, size_t length) const noexcept {
        if (encode) encode(values, scales, global, dst, offset / block_bytes, length / block_bytes, block_bytes);
        else std::memcpy(dst, values + offset, length);
    }

    const uint8_t* values = nullptr;
    const uint8_t* scales = nullptr;
    size_t bytes = 0;
    size_t block_bytes = 1;
    size_t values_bytes = 0;
    size_t scales_bytes = 0;
    float global = 1.f;
    Encode encode = nullptr;
    bool file_backed = false;
};

enum class MappedWeightLayout : uint8_t { Other, ModelOptNvfp4, ChannelFp8 };

// Metadata describes the runtime layout, not a contiguous host allocation.
// Keep the original mappings alive independently of the checkpoint index.
struct MappedQuantizedMatrix {
    Tensor desc;
    HostTensor values;
    HostTensor block_scales;
    float global = 1.f;
    PackedWeightSource::Encode encode = nullptr;
    MappedWeightLayout layout = MappedWeightLayout::Other;

    PackedWeightSource source() const {
        const bool scales_ok = block_scales.bytes().empty() || block_scales.is_file_backed();
        // Per-channel sources must transfer complete rows so both backing
        // files can be sliced at a constant stride, including direct I/O.
        const size_t unit = layout == MappedWeightLayout::ChannelFp8
            ? desc.nbytes() / desc.shape[0] : dtype_type_size(desc.dtype);
        return {values.bytes().data(), block_scales.bytes().data(), desc.nbytes(),
                unit, global, encode,
                values.bytes().size(), block_scales.bytes().size(),
                values.is_file_backed() && scales_ok};
    }
};

}  // namespace fusionrt
