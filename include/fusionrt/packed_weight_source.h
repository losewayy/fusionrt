#pragma once

#include "fusionrt/tensor.h"

#include <cstring>

namespace fusionrt {

// Byte size of a planar ChannelFp8 matrix [rows, cols] (cols % 128 == 0):
//   values [0, rows * cols)
//   scales [rows * cols, rows * cols + rows * sizeof(float))
//   zero-padded tail rounded up to a 128-byte boundary.
#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr size_t channel_fp8_planar_bytes(int64_t rows, int64_t cols) noexcept {
    if (rows <= 0 || cols <= 0) return 0;
    const size_t val_bytes = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const size_t scl_bytes = (static_cast<size_t>(rows) * sizeof(float) + 127u) & ~size_t{127u};
    return val_bytes + scl_bytes;
}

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
                       size_t values_bytes = 0, size_t scales_bytes = 0,
                       bool file_backed = false, bool planar_concat = false)
        : values(values), scales(scales), bytes(bytes), block_bytes(block_bytes),
          values_bytes(values_bytes), scales_bytes(scales_bytes), global(global), encode(encode),
          file_backed(file_backed), planar_concat(planar_concat) {}

    size_t size() const { return bytes; }
    bool empty() const { return bytes == 0; }

    // Encodes from caller-supplied value/scale buffers (e.g. direct I/O bounce
    // buffers). Planar concat sources must be transferred as a whole matrix.
    void pack_from(const uint8_t* v, const uint8_t* s, uint8_t* dst,
                   size_t offset, size_t length) const noexcept {
        if (planar_concat) {
            if (offset == 0 && length == bytes && v &&
                values_bytes <= bytes && scales_bytes <= bytes - values_bytes) {
                std::memcpy(dst, v, values_bytes);
                if (scales_bytes > 0 && s) std::memcpy(dst + values_bytes, s, scales_bytes);
                if (bytes > values_bytes + scales_bytes) {
                    std::memset(dst + values_bytes + scales_bytes, 0, bytes - values_bytes - scales_bytes);
                }
            }
            return;
        }
        if (encode) encode(v, s, global, dst, offset / block_bytes, length / block_bytes, block_bytes);
        else std::memcpy(dst, v + offset, length);
    }

    // Callers split transfers on block boundaries and retain the source owner.
    void pack(uint8_t* dst, size_t offset, size_t length) const noexcept {
        pack_from(values, scales, dst, offset, length);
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
    bool planar_concat = false;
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
        if (layout == MappedWeightLayout::ChannelFp8) {
            // Whole-matrix atomic transfer for planar [values][scales][128B pad].
            const size_t total = channel_fp8_planar_bytes(desc.shape[0], desc.shape[1]);
            return {values.bytes().data(), block_scales.bytes().data(), total,
                    total, global, nullptr,
                    values.bytes().size(), block_scales.bytes().size(),
                    values.is_file_backed() && scales_ok, /*planar_concat=*/true};
        }
        return {values.bytes().data(), block_scales.bytes().data(), desc.nbytes(),
                dtype_type_size(desc.dtype), global, encode,
                values.bytes().size(), block_scales.bytes().size(),
                values.is_file_backed() && scales_ok, /*planar_concat=*/false};
    }
};

}  // namespace fusionrt
