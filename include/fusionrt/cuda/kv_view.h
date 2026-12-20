#pragma once

#include "fusionrt/types.h"

namespace fusionrt {

inline constexpr int kKvPageTokens = 128;

struct CudaKvView {
    uint8_t** pages = nullptr;
    size_t plane_bytes = 0;   // Key plane size and byte offset of the value plane.
    int elements = 0;         // Elements in one plane before quantization.
    int max_pages = 0;
    DType dtype = DType::F32;
    bool latent = false;

    size_t page_bytes() const {
        if (latent) return plane_bytes;
        return plane_bytes + (dtype == DType::K8V4 ? row_nbytes(kv_value_dtype(dtype), elements) : plane_bytes);
    }
};

}  // namespace fusionrt
