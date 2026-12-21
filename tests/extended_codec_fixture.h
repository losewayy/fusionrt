#pragma once

#include "fusionrt/types.h"

namespace fusionrt::test {

// Preserve random quant codes while constraining scales to finite test values.
inline bool set_extended_codec_scales(DType dtype, uint8_t* b, uint16_t h, size_t seed) {
    switch (dtype) {
        case DType::IQ1_M:
            for (int i = 0; i < 4; ++i)
                b[49 + 2 * i] = (b[49 + 2 * i] & 15) | ((h >> (4 * i) & 15) << 4);
            return true;
        case DType::Q8_K: {
            const float d = fp16_to_fp32(h) * 0.125f;
            std::memcpy(b, &d, sizeof(d));
            return true;
        }
        case DType::NVFP4:
        case DType::NVFP4_SCALED:
            for (int i = 0; i < 4; ++i) b[i] = static_cast<uint8_t>((i + seed) % 7 + 7);
            if (dtype == DType::NVFP4_SCALED) {
                constexpr float d = 0.75f;
                std::memcpy(b + 36, &d, sizeof(d));
            }
            return true;
        case DType::F8_E4M3_SCALED: {
            for (int i = 0; i < 128; ++i) b[i] &= 0x9f;
            const float d = static_cast<float>(seed % 4 + 1) / 8;
            std::memcpy(b + 128, &d, sizeof(d));
            return true;
        }
        case DType::F8_E4M3:
        case DType::F8_E5M2:
            b[0] = static_cast<uint8_t>((b[0] & 128) | (b[0] % 32));
            return true;
        default: return false;
    }
}

}  // namespace fusionrt::test
