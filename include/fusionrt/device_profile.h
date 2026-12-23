#pragma once

#include "fusionrt/types.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace fusionrt {

// Bump when the production codec-MMQ implementation or candidate IDs change.
inline constexpr std::string_view kMmqCalibrationImplementation = "fusionrt.codec-mmq-int8.v2";

struct DeviceIdentity {
    std::optional<Backend> backend{};
    int index = -1;
    std::string uuid{};

    bool matches(const DeviceIdentity& actual) const;
};

std::string format_device_uuid(const void* bytes);

struct MmqMeasurement {
    DType dtype;
    int m, n, k;
    unsigned candidate_id;
    int shared_bytes;
    bool l2_resident;
    double median_us;
};

struct DeviceProfile {
    // Runtime-consumed scheduling and kernel-selection fields.
    int mmq_crossover_m = 4;
    bool recommend_cuda_graph = true;
    uint64_t empirical_l2_bytes = 0;
    uint64_t reported_l2_bytes = 0;
    uint64_t heuristic_l2_bytes = 0;
    int preferred_gemv_warps = 0;
    int preferred_gemv_rows_per_warp = 0;

    int sm_count = 0;
    double vram_total_mb = 0;
    double measured_hbm_bw_gbps = 0;
    double measured_l2_bw_gbps = 0;
    double measured_fp16_tc_tflops = 0;
    double measured_int8_tc_tflops = 0;
    double launch_floor_us = 0;
    double graph_replay_us = 0;
    int empirical_l1_kb = 0;  // L1 read-cache cliff (not a shared-memory cap).
    double cpu_ddr_bw_gbps = 0;
    double cpu_q4_gemv_gbps = 0;
    double pcie_h2d_gbps = 0;
    double pcie_latency_us = 0;
    double pcie_h2d_latency_us = 0;  // Directional 4 KiB copy time, when available.

    // Display / diagnostic metadata (not used directly for placement or kernel caps).
    double measured_vram_copy_bw_gbps = 0;
    double measured_dp4a_gemv_gbps = 0;
    double host_ram_mb = 0;
    double pcie_d2h_gbps = 0;
    double pcie_d2h_latency_us = 0.0;
    std::string pcie_latency_source;

    // Optional inferpeak "storage" probe (absent on profiles without an SSD
    // measurement); has_storage_profile is set when any metric is measured.
    double storage_rand4k_read_us = 0;
    double storage_read_64k_gbps = 0;
    double storage_read_256k_gbps = 0;
    uint64_t storage_probe_bytes = 0;
    bool storage_direct_io = false;
    bool has_storage_profile = false;

    // Runtime-consumed kernel/tile hints and calibration state.
    int preferred_mmq_tile_m = 0;
    int preferred_mmq_tile_n = 0;
    int preferred_vk_gemv_rows = 0;
    bool vk_supports_int_dot = false;
    bool calibrated = false;
    bool loaded_from_file = false;
    std::string generated_at;
    DeviceIdentity device{};
    std::vector<MmqMeasurement> mmq_measurements{};

    // Runtime policy supplied by the caller, outside the profile file format.
    bool elastic_vram = true;

    // An empty path checks FUSIONRT_DEVICE_PROFILE, then uses built-in defaults.
    static DeviceProfile load(std::string path = {}, DeviceIdentity device = {});
};

}  // namespace fusionrt
