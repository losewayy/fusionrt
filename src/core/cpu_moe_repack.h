#pragma once

#include "cpu_moe.h"

namespace fusionrt {

enum class CpuMoeRepackIsa { Auto, Avx2, Vnni };
enum class CpuMoeRepackPolicy { Always, IfFaster };

// CPU-only companion to the GGUF tensor. Each row starts on a cache line and
// contains a contiguous nibble plane followed by compact integer/FP16 metadata.
// The original tensor remains valid for GPU uploads, paging and FP32 fallback.
struct CpuMoeDecodeMatrix {
    std::shared_ptr<const uint8_t> data;
    size_t stride = 0, bytes = 0;
    CpuMoeRepackIsa isa = CpuMoeRepackIsa::Auto;

    const uint8_t* row(size_t i) const { return data.get() + i * stride; }
};

struct CpuMoeDecodeWeights {
    CpuMoeDecodeMatrix gate, up, down;
};

CpuMoeDecodeMatrix cpu_moe_repack_decode(CpuWorkers& workers, const HostTensor& weights,
                                        CpuMoeRepackPolicy policy = CpuMoeRepackPolicy::Always);

CpuMoeQ8SmallDot cpu_moe_repacked_small_dot(DType type, CpuMoeRepackIsa isa = CpuMoeRepackIsa::Auto);
CpuMoeQ8Dot cpu_moe_repacked_q8_dot(DType type, CpuMoeRepackIsa isa = CpuMoeRepackIsa::Auto);

namespace cpu_moe_repack {
inline constexpr int kCodes = 128;
inline constexpr size_t kAlignment = 64;

constexpr int metadata_bytes(DType type) {
    switch (type) {
        case DType::IQ3_XXS: case DType::IQ3_S: case DType::IQ4_XS: return 10;
        case DType::Q3_K: return 18;
        case DType::Q4_K: return 20;
        default: return 0;
    }
}

// IQ3 grids each have exactly eight magnitudes. Encoding the sign in the
// nibble removes both table gathers and sign-plane expansion at decode time.
template<DType Type>
inline constexpr int8_t grid[16] = {};

template<>
inline constexpr int8_t grid<DType::Q3_K>[16] = {
    -4, -3, -2, -1, 0, 1, 2, 3, -4, -3, -2, -1, 0, 1, 2, 3
};
template<>
inline constexpr int8_t grid<DType::IQ3_XXS>[16] = {
    4, 12, 20, 28, 36, 44, 52, 62, -4, -12, -20, -28, -36, -44, -52, -62
};
template<>
inline constexpr int8_t grid<DType::IQ3_S>[16] = {
    1, 3, 5, 7, 9, 11, 13, 15, -1, -3, -5, -7, -9, -11, -13, -15
};

CpuMoeQ8SmallDot avx2_small_dot(DType type);
CpuMoeQ8SmallDot vnni_small_dot(DType type);
CpuMoeQ8Dot avx2_q8_dot(DType type);
CpuMoeQ8Dot vnni_q8_dot(DType type);
}  // namespace cpu_moe_repack
}  // namespace fusionrt
