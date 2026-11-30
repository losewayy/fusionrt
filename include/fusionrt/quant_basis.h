#pragma once

#include <cstdint>

namespace fusionrt {

// A packed weight subgroup reconstructs as scale * q + offset.
struct IntegerWeightGroup {
    float scale;
    float offset = 0.f;
};

// Layout describes storage, not how activation values are quantized.
enum class Q8Layout : uint8_t { LegacyAoS, WarpSoA, TokenPlanar, MmqD4, CpuTile };
enum class Q8ScaleEncoding : uint8_t { F32, F16, F16RoundedF32 };
enum class Q8SumEncoding : uint8_t { None, ExactInteger, ScaledInteger, InputFloat };
enum class Q8Rounding : uint8_t { NearestEven, NearestAway };

struct Q8ActivationSpec {
    Q8Layout layout;
    Q8ScaleEncoding scale;
    Q8Rounding rounding;
    uint16_t quant_group;
    Q8SumEncoding sum16 = Q8SumEncoding::None;
    Q8SumEncoding sum32 = Q8SumEncoding::None;
    uint64_t row_stride_bytes = 0;
    uint32_t transform_id = 0;
};

} // namespace fusionrt
