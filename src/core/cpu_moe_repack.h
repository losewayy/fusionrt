#pragma once

#include "cpu_moe.h"
#include <array>

namespace fusionrt {

enum class CpuMoeRepackIsa { Auto, Avx2, Vnni };
enum class CpuMoeRepackPolicy { Always, IfFaster };

namespace cpu_moe_repack {
// The outer GEMM iterates over any number of these tiles (including tails).
inline constexpr int kTileRows = 4;
}

// CPU-only companion to the GGUF tensor. Each row starts on a cache line and
// contains a contiguous nibble plane followed by compact integer/FP16 metadata.
// The original tensor remains valid for GPU uploads, paging and FP32 fallback.
struct CpuMoeRepackedMatrix {
    std::shared_ptr<const uint8_t> data;
    size_t stride = 0, bytes = 0;
    CpuMoeRepackIsa decode_isa = CpuMoeRepackIsa::Auto;
    CpuMoeRepackIsa prefill_isa = CpuMoeRepackIsa::Auto;
    bool pack_decode = true, pack_prefill = true;
    // All-worker elapsed nanoseconds per weight row, indexed by activation tile size - 1.
    // Also retained when raw GGUF wins and the packed allocation is discarded.
    std::array<double, cpu_moe_repack::kTileRows> prefill_ns{};

    bool use_packed(bool decode) const { return data && (decode ? pack_decode : pack_prefill); }
    CpuMoeRepackIsa isa(bool decode) const { return decode ? decode_isa : prefill_isa; }
    bool has_prefill_cost() const { return prefill_ns.back() > 0.; }
    double prefill_time_ns(int batch, int channels) const {
        constexpr int tile = cpu_moe_repack::kTileRows;
        const int tail = batch % tile;
        return channels * ((batch / tile) * prefill_ns.back() + (tail ? prefill_ns[tail - 1] : 0.0));
    }
    const uint8_t* row(size_t i) const { return data.get() + i * stride; }
};

struct CpuMoePreparedWeights {
    CpuMoeRepackedMatrix gate, up, down;
};

// Native K repacks use one Q8K scale per 256 values. Indexed CUDA MoE
// instead requires Q8_1 scales per 32 values, including its cold routes.
inline bool cpu_moe_can_repack(DType type, CpuMoeMode mode) {
    return mode == CpuMoeMode::ParallelQ8 ||
        (mode == CpuMoeMode::ParallelQ8_1 && !visit_native_moe_q8_1(type, []<DType> { return true; }));
}

CpuMoeRepackedMatrix cpu_moe_prepare_weight(CpuWorkers& workers, const HostTensor& weights,
                                           CpuMoeRepackPolicy policy = CpuMoeRepackPolicy::Always,
                                           CpuMoeMode mode = CpuMoeMode::ParallelQ8);

CpuMoeQ8SmallDot cpu_moe_repacked_small_dot(DType type, CpuMoeRepackIsa isa = CpuMoeRepackIsa::Auto);
CpuMoeQ8Dot cpu_moe_repacked_q8_dot(DType type, CpuMoeRepackIsa isa = CpuMoeRepackIsa::Auto);
CpuMoeQ8SmallRows cpu_moe_repacked_small_rows(DType type, CpuMoeRepackIsa isa = CpuMoeRepackIsa::Auto);
CpuMoeQ8Rows cpu_moe_repacked_q8_rows(DType type, CpuMoeRepackIsa isa = CpuMoeRepackIsa::Auto);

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
CpuMoeQ8SmallRows avx2_small_rows(DType type);
CpuMoeQ8SmallRows vnni_small_rows(DType type);
CpuMoeQ8Rows avx2_q8_rows(DType type);
CpuMoeQ8Rows vnni_q8_rows(DType type);
}  // namespace cpu_moe_repack
}  // namespace fusionrt
