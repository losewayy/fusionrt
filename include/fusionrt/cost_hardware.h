#pragma once

#include "fusionrt/device_profile.h"

#include <cstddef>
#include <vector>

namespace fusionrt {

size_t query_host_available_memory_bytes();
size_t query_host_total_memory_bytes();

struct HostCacheBudget {
    size_t kv_bytes = 0;
    size_t checkpoint_bytes = 0;
    size_t pinned_bytes = 0;  // Pinned ceiling; the remainder falls back to pageable memory.
    size_t pageable_spare = 0;  // Unassigned cache space, never an additional pin reservation.
};

struct CostHardware {
    int sm_count = 0;
    double hbm_bw_gbps = 0;
    double int8_tc_tflops = 0;
    double fp16_tc_tflops = 0;
    size_t l2_bytes = 0;
    double cpu_q4_gemv_gbps = 0;
    double pcie_h2d_gbps = 0;
    double pcie_latency_us = 0;
    double l2_bw_gbps = 0;
    double sm_clock_ghz = 0;
    int shared_bytes_per_sm = 100 * 1024;
    int shared_bytes_per_block = 96 * 1024;
    std::vector<MmqMeasurement> mmq_measurements{};
};

}  // namespace fusionrt
