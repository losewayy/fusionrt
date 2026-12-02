#pragma once

#include "fusionrt/cost_model.h"

namespace fusionrt {

struct ColdExpertWeight {
    DType dtype{};
    size_t packed_bytes = 0;
};

constexpr double cold_expert_cpu_rate_ratio(DType dtype) {
    // Relative packed-byte throughput of the grouped CPU Q8 path. IQ lookups,
    // sign expansion, and per-group scales cost more than a Q4 dot per byte.
    // These are crossover estimates for raw prefill weights, not decode repacks.
    switch (dtype) {
        case DType::IQ3_XXS:
        case DType::IQ3_S: return 0.50;
        case DType::Q3_K: return 0.65;
        case DType::IQ4_XS: return 0.70;
        default: return 1.0;
    }
}

inline ColdExpertPath select_cold_expert_path(const CostHardware& hw, size_t transfer_bytes, int cpu_passes,
                                             std::span<const ColdExpertWeight> weights) {
    // Price each projection in Q4-equivalent bytes, not by the most expensive
    // quant in the layer. PCIe still transfers the actual aligned payload.
    double equivalent_bytes = 0;
    for (const auto& w : weights)
        equivalent_bytes += w.packed_bytes / cold_expert_cpu_rate_ratio(w.dtype);
    if (equivalent_bytes == 0) return ColdExpertPath::CpuInPlace;
    const CostHardware effective{.hbm_bw_gbps = hw.hbm_bw_gbps,
        .cpu_q4_gemv_gbps = hw.cpu_q4_gemv_gbps * (transfer_bytes / equivalent_bytes),
        .pcie_h2d_gbps = hw.pcie_h2d_gbps, .pcie_latency_us = hw.pcie_latency_us};
    return select_cold_expert_path(effective, transfer_bytes, cpu_passes);
}

}  // namespace fusionrt
