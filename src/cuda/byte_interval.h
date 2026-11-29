#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace fusionrt::cuda_ops {

struct ByteInterval {
    uintptr_t begin;
    uintptr_t end;

    ByteInterval(const void* ptr, size_t rows, size_t row_bytes)
        : begin(reinterpret_cast<uintptr_t>(ptr)), end(begin) {
        if (!ptr || !row_bytes) return;
        if (rows > (std::numeric_limits<uintptr_t>::max() - begin) / row_bytes)
            throw std::invalid_argument("CUDA buffer address range overflows");
        end += rows * row_bytes;
    }

    bool overlaps(ByteInterval other) const {
        return begin < end && other.begin < other.end && begin < other.end && other.begin < end;
    }
};

}  // namespace fusionrt::cuda_ops
