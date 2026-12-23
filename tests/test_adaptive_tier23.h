#pragma once

#include "test_support.h"
#include "../src/core/moe_residency.h"

namespace fusionrt::test {

inline void test_adaptive_tier23() {
    const auto check = [](bool ok, const char* message) {
        if (!ok) throw std::runtime_error(message);
    };
    const double measured_hbm = 628.313089204254;
    check(JsonValue::parse(JsonValue(measured_hbm).dump()).as_double() == measured_hbm,
          "JSON must preserve the measured bandwidth at full precision");
    struct Fixture {
        std::string path = "adaptive-device_profile.v1.json";
        ~Fixture() {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
    } fixture;
    const auto load = [&](std::string_view json) {
        std::ofstream(fixture.path, std::ios::binary) << json;
        return DeviceProfile::load(fixture.path);
    };
    const auto profile = load(R"({"schema_version":"device_profile.v1","mmq_crossover_m":8,
        "preferred_gemv_warps":8,"preferred_gemv_rows_per_warp":1,"measured_dp4a_gemv_gbps":123.5,
        "launch_floor_us":3.5,"graph_replay_us":1.25,"recommend_cuda_graph":true,
        "preferred_mmq_tile_m":16,"preferred_mmq_tile_n":32,"preferred_vk_gemv_rows":4,
        "measured_vram_copy_bw_gbps":368.25,"backend":"cuda","device_uuid":"test-device",
        "mmq_implementation":"fusionrt.codec-mmq-int8.v1","mmq_measurements":[
            {"dtype":"Q5_K","m":512,"n":4096,"k":4096,"candidate_id":"m16n32k256-w1x1-s2","shared_bytes":12000,"l2_resident":true,"median_us":110},
            {"dtype":"Q5_K","m":512,"n":4096,"k":4096,"candidate_id":10,"stable_candidate_id":"m128n128k128-w4x2-s2","shared_bytes":76000,"l2_resident":true,"median_us":120},
            {"dtype":"Q5_K","m":512,"n":4096,"k":4096,"candidate_id":10,"stable_candidate_id":"m16n32k256-w1x1-s2","shared_bytes":76000,"l2_resident":true,"median_us":1}],
        "vk_supports_int_dot":true,"calibrated":true})");
    check(profile.preferred_mmq_tile_m == 16 && profile.preferred_mmq_tile_n == 32 &&
          profile.preferred_vk_gemv_rows == 4 && profile.vk_supports_int_dot && profile.calibrated,
          "Calibrated device profile fields were not loaded");
    check(profile.measured_dp4a_gemv_gbps == 123.5 && profile.launch_floor_us == 3.5 &&
          profile.graph_replay_us == 1.25 && profile.recommend_cuda_graph, "Existing profile measurements changed");
    check(profile.measured_vram_copy_bw_gbps == 368.25 && profile.device.uuid == "test-device" &&
          profile.mmq_measurements.size() == 2, "Scoped CUDA MMQ timings were not loaded");
    const auto cuda = select_cuda_gemv(profile);
    check(cuda.warps == 8 && cuda.rows_per_warp == 1 && cuda.mmq_crossover_m == 8, "CUDA GEMV hints were lost");
    constexpr int vk_rows[] = {1, 4};
    const auto vk = select_vulkan_gemv(profile, vk_rows, true);
    check(vk.rows == 4 && vk.int_dot && !select_vulkan_gemv(profile, vk_rows, false).int_dot,
          "Vulkan GEMV tuning did not respect the device capability");

    const auto legacy = load(R"({"schema_version":"device_profile.v1","measured_hbm_bw_gbps":132.5})");
    check(legacy.measured_hbm_bw_gbps == 132.5 && legacy.preferred_mmq_tile_m == 0 && legacy.preferred_mmq_tile_n == 0 &&
          legacy.preferred_vk_gemv_rows == 0 && !legacy.vk_supports_int_dot && !legacy.calibrated &&
          select_cuda_gemv(legacy).mmq_crossover_m == DeviceProfile{}.mmq_crossover_m &&
          select_vulkan_gemv(legacy, vk_rows, true).rows == 0, "Legacy profile did not keep built-in defaults");

    const auto report = [&] {
        std::ofstream(fixture.path, std::ios::binary) << R"({"roofline_by_device":[
            {"backend":"cuda","device_index":0,"uuid":"test-gpu","hbm_bw_gbs":500},
            {"backend":"vulkan","device_index":1,"uuid":"test-vk","l2_size_bytes":1024,
             "l2_size_heuristic":true,"fp16_tflops":null,"hbm_bw_gbs":300}]})";
        return DeviceProfile::load(fixture.path, {Backend::Vulkan, 1, "test-vk"});
    }();
    check(report.measured_hbm_bw_gbps == 300 && report.measured_fp16_tc_tflops == 0 &&
          report.reported_l2_bytes == 0, "Per-device roofline must retain scoped and unavailable fields");

    CostHardware hw{.sm_count = 48, .hbm_bw_gbps = 600, .int8_tc_tflops = 100, .l2_bytes = 32 * 1024 * 1024};
    constexpr auto small = MmqTileConfig::M16N32;
    constexpr auto large = MmqTileConfig::M128N128;
    constexpr unsigned small_mask = 1u << static_cast<unsigned>(small);
    constexpr unsigned large_mask = 1u << static_cast<unsigned>(large);
    int shared[std::size(cost_detail::mmq_tiles)] = {};
    shared[static_cast<unsigned>(small)] = 12000;
    shared[static_cast<unsigned>(large)] = 76000;
    const auto select = [&](int m, int k, bool supports_large = true, unsigned menu = ~0u) {
        return select_mmq_tile(hw, m, 4096, k, sizeof(BlockQ5_K), supports_large, true,
                               menu & (small_mask | large_mask), shared);
    };
    check(select(512, 4096, true, 0) == MmqTileConfig::Invalid &&
          select(512, 4096, false, large_mask) == MmqTileConfig::Invalid,
          "An empty or ineligible MMQ menu must have no selection");
    cost_detail::MmqResidency residency;
    auto& active_ctas = residency.active_ctas.emplace();
    check(select_mmq_tile(hw, 512, 4096, 4096, sizeof(BlockQ5_K), true, true,
                          small_mask | large_mask, shared, DType::Q5_K, &residency) == MmqTileConfig::Invalid,
          "Zero CUDA residency must make every candidate ineligible");
    active_ctas[static_cast<unsigned>(large)] = 1;
    check(select_mmq_tile(hw, 512, 4096, 4096, sizeof(BlockQ5_K), true, true,
                          small_mask | large_mask, shared, DType::Q5_K, &residency) == large &&
          std::string_view(cost_detail::mmq_tiles[static_cast<unsigned>(large)].id) == "m128n128k128-w4x2-s2",
          "MMQ must select only the verified resident candidate with the stable geometry ID");
    const auto physics = select(512, 4096);
    const auto short_physics = select(32, 4096);
    const auto misaligned_physics = select(32, 288);
    hw.mmq_measurements = profile.mmq_measurements;
    check(select(512, 4096) == small, "Complete production INT8 race was not used");
    check(select(32, 4096) == short_physics && select(32, 288) == misaligned_physics &&
          select(512, 4096, true, large_mask) == large && select(512, 4096, false) == small,
          "Scoped timings overrode launch geometry or availability");
    hw.mmq_measurements.back().l2_resident = false;
    check(select(512, 4096) == physics, "A partial race mixed different cache regimes");
    hw.mmq_measurements = profile.mmq_measurements;
    hw.mmq_measurements.front().shared_bytes += 16;
    check(select(512, 4096) == physics, "Timing matched a different shared-memory allocation");
    hw.mmq_measurements = profile.mmq_measurements;
    hw.mmq_measurements.front().dtype = DType::Q4_KA;
    check(select(512, 4096) == physics, "A timing for another encoding overrode the physical score");

    using Controller = RuntimeElasticityController;
    const auto zero = Controller::Clock::time_point{};
    constexpr size_t budget = 1000;
    constexpr Controller::Memory pressure{0, budget}, recovered{budget, budget};
    const Controller policy;
    const auto cooldown = policy.cooldown_ms;
    const Controller::Memory middle{
        std::midpoint(policy.reserve(budget), static_cast<size_t>(budget * policy.recover_watermark_ratio)),
        budget};
    // Exercise the original public policy API with every downgrade enabled. Neither
    // pressure nor a reset after recovery may reinterpret the allocated storage.
    for (auto dtype : {DType::F16, DType::Q8_0, DType::K8V4, DType::K4V4}) {
        Controller control;
        check(!control.evaluate(pressure, zero, dtype, DType::F16, true, true, false, false, true, true),
              "A fixed cache requested a layout change under pressure");
        const auto stop = control.evaluate(pressure, zero, dtype, DType::F16, true, true, true, false, true, true);
        check(stop && stop->kv_dtype == dtype && stop->pause_admission, "Pressure changed KV precision");
        control.commit(*stop, zero);
        const auto start = control.evaluate(recovered, zero + cooldown, dtype, DType::F16,
                                            true, true, true, false, true, true);
        check(start && start->kv_dtype == dtype && !start->pause_admission, "Recovery changed KV precision");
    }

    Controller cache_control;
    check(cache_control.begin_sample(zero) && !cache_control.begin_sample(zero + cooldown / 2) &&
          cache_control.begin_sample(zero + cooldown), "Healthy requests did not debounce memory sampling");
    check(!cache_control.evaluate_admission({}, zero + cooldown) &&
          !cache_control.evaluate_admission(pressure, zero + cooldown, true),
          "Elasticity ran without a budget or during decode");
    const auto pause = cache_control.evaluate_admission(pressure, zero + cooldown);
    check(pause && pause->pause_admission, "Pressure did not pause MoE without a KV change");
    const int32_t resident[] = {0}, route[] = {1};
    auto mapping = moe_expert_to_slot(2, resident);
    MoeDynamicCache cache(2, resident);
    hw.cpu_q4_gemv_gbps = 10;
    hw.pcie_h2d_gbps = 100;
    const auto weights = make_ones_f32({2, 2, 2});
    const float input[] = {1, 2};
    constexpr float route_weight = 1;
    CpuMoeWorkspace workspace;
    const auto cold_output = [&] {
        std::array<float, 2> out{};
        const int cold = cpu_moe_accumulate_layer(nullptr, workspace, weights, weights, weights, route, &route_weight,
            0, 0, 1, 1, input, out.data(), CpuMoeMode::Parallel, false, nullptr, nullptr, mapping.data());
        check(cold == 1, "Expected the pending expert to run on CPU");
        return std::bit_cast<std::array<uint32_t, 2>>(out);
    };
    const auto expected = cold_output();
    check(expected[0] != 0, "MoE fixture produced no expert contribution");
    for (int i = 0; i < 3; ++i) (void)cache.observe(route, mapping, hw, 4096, 2);
    cache_control.commit_admission(*pause, zero + cooldown);
    cache.set_admission_paused(cache_control.admission_paused());
    for (int i = 0; i < 8; ++i) {
        check(!cache.observe(route, mapping, hw, 4096, 2) && cache.moves() == 0 && cold_output() == expected,
              "Paused admission changed routing or the exact cold expert output");
    }
    check(!cache_control.evaluate_admission(recovered, zero + cooldown + cooldown / 2) &&
          !cache_control.evaluate_admission(middle, zero + 2 * cooldown) &&
          !cache_control.evaluate_admission(pressure, zero + 2 * cooldown) && cache_control.adjust_count == 1,
          "Admission ignored cooldown, hysteresis or a previous pause");
    const auto resume = cache_control.evaluate_admission(recovered, zero + 2 * cooldown);
    check(resume && !resume->pause_admission, "Recovered headroom did not resume MoE admissions");
    cache_control.commit_admission(*resume, zero + 2 * cooldown);
    cache.set_admission_paused(cache_control.admission_paused());
    const auto move = cache.observe(route, mapping, hw, 4096, 2);
    check(move && move->expert == 1 && move->slot == 0, "MoE fixture never qualified for an admission");
    std::cout << "  [PASS] Offline device tuning, stable KV layout and debounced MoE admission\n";
}

}  // namespace fusionrt::test
