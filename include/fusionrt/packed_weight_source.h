#pragma once

#include "fusionrt/tensor.h"

#include <cstring>

namespace fusionrt {

// A borrow of a packed matrix. Composite sources encode whole blocks into a
// destination owned by the caller; raw sources keep the direct memcpy path.
struct PackedWeightSource {
    using Encode = void (*)(const uint8_t* values, const uint8_t* scales, float global,
                            uint8_t* dst, size_t first_block, size_t blocks) noexcept;

    PackedWeightSource() = default;
    PackedWeightSource(std::span<const uint8_t> raw) : values(raw.data()), bytes(raw.size()) {}
    PackedWeightSource(const uint8_t* values, const uint8_t* scales, size_t bytes,
                       size_t block_bytes, float global, Encode encode)
        : values(values), scales(scales), bytes(bytes), block_bytes(block_bytes),
          global(global), encode(encode) {}

    size_t size() const { return bytes; }
    bool empty() const { return bytes == 0; }

    // Callers split transfers on block boundaries and retain the source owner.
    void pack(uint8_t* dst, size_t offset, size_t length) const noexcept {
        if (encode) encode(values, scales, global, dst, offset / block_bytes, length / block_bytes);
        else std::memcpy(dst, values + offset, length);
    }

    const uint8_t* values = nullptr;
    const uint8_t* scales = nullptr;
    size_t bytes = 0;
    size_t block_bytes = 1;
    float global = 1.f;
    Encode encode = nullptr;
};

enum class MappedWeightLayout : uint8_t { Other, ModelOptNvfp4 };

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
        return {values.bytes().data(), block_scales.bytes().data(), desc.nbytes(),
                dtype_type_size(desc.dtype), global, encode};
    }
};

}  // namespace fusionrt
