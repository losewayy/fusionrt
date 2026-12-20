#include "test_support.h"
#include "test_agent_reasoning.h"
#include "test_sam_draft_support.h"
#include "test_host_budget_and_gdn_bf16.h"
#include "test_moe_route_heat.h"
#include "test_vision_workspace.h"
#include "../src/core/spec_cost.h"
#include "../src/core/ngram_draft.h"
#include "../src/models/cuda_ir.h"
#include "../src/models/cuda_weights.h"
#include "../src/models/cuda_memory_budget.h"
#include "../src/models/dflash2_selector.h"
#include "../src/models/adaptive_draft.h"
#include <sstream>
#include "../src/models/multimodal_positions.h"
#ifdef FUSIONRT_ENABLE_VULKAN
#include "fusionrt/vulkan_dispatch.h"
#endif

namespace fusionrt::test {

static void test_dflash2_candidate_conditioning() {
    DFlash2Weights weights{};
    weights.geometry.vocab = 3;
    weights.geometry.width = 3;
    weights.geometry.selector_top_k = 2;
    weights.geometry.selector_rank = 1;
    weights.predecessor_codebook = HostTensor({3, 1}, DType::BF16);
    weights.successor_codebook = HostTensor({3, 1}, DType::BF16);
    auto* pred = weights.predecessor_codebook.data<uint16_t>();
    auto* succ = weights.successor_codebook.data<uint16_t>();
    pred[0] = fp32_to_bf16(1.f);
    pred[1] = fp32_to_bf16(-1.f);
    pred[2] = fp32_to_bf16(1.f);
    succ[1] = fp32_to_bf16(1.f);
    succ[2] = fp32_to_bf16(-1.f);
    const std::array<int32_t, 4> ids{1, 2, 1, 2};
    const std::array<float, 4> unary{};
    const std::array<float, 2> projected{1.f, 1.f};
    std::mt19937_64 rng(1);
    const auto greedy = select_dflash2_path(weights, {ids, unary, projected}, 0, 0.f, rng);
    if (greedy[0].id != 1 || greedy[1].id != 2 || greedy[1].probabilities[0].first != 1.0)
        throw std::runtime_error("DFlash 2 next row must use the proposal selected on the previous row");
    const auto sample = select_dflash2_path(weights, {ids, unary, projected}, 0, 1.f, rng);
    const double p = 1.0 / (1.0 + std::exp(-2.0));
    const double conditioned = sample[0].id == 1 ? 1.0 - p : p;
    if (std::abs(greedy[0].confidence - p) > 1e-6 || std::abs(greedy[1].confidence - p) > 1e-6 ||
        std::abs(sample[0].confidence - p) > 1e-6)
        throw std::runtime_error("DFlash 2 confidence must use the conditioned shortlist posterior");
    if (std::abs(sample[0].probabilities[0].first - p) > 1e-12 ||
        std::abs(sample[1].probabilities[0].first - conditioned) > 1e-12)
        throw std::runtime_error("DFlash 2 verification needs the sampled path's conditional probability");
}

static void test_adaptive_draft() {
    std::array<DraftToken, 7> path{};
    AdaptiveDraft auto_window(std::nullopt, true, 7);
    for (int n = 0; n <= 7; ++n) {
        for (auto& token : path) token.confidence = 1.f;
        if (n < 7) path[n].confidence = 0.f;
        const auto chosen = auto_window.proposals(path, 0.25f);
        if (!AdaptiveDraft::bucket(chosen + 1) || (n % 2 == 1 && chosen != n))
            throw std::runtime_error("Verify bucket did not follow cumulative prefix confidence");
    }
    for (int n = 0; n <= 7; ++n) {
        const auto tail = std::span(path).first(static_cast<size_t>(n));
        const int count = auto_window.proposals(tail, 0.f);
        if (count > n || (n && !AdaptiveDraft::bucket(count + 1)) || (!n && count))
            throw std::runtime_error("Verification exceeded the available draft tail");
    }
    for (auto& token : path) token.confidence = 0.77f;
    const int cold = auto_window.proposals(path, 0.f);
    if (auto_window.proposals(path, 0.95f) <= cold)
        throw std::runtime_error("L1 hit rate did not affect the verification budget");
    auto_window.observe(0);
    if (std::abs(auto_window.mean_accepted() - 7.f / 3.f) > 1e-5f)
        throw std::runtime_error("Expected an eight-round acceptance EWMA");
    for (int i = 0; i < 8; ++i) auto_window.observe(7);
    if (auto_window.proposals(path, 0.f) <= cold)
        throw std::runtime_error("Sustained acceptance did not extend the window");
    path[0].confidence = 0.f;
    if (auto_window.proposals(path, 1.f) != 7 || auto_window.proposals(path, 0.f) != 1)
        throw std::runtime_error("All-hot or cold-expert boundary failed");
    {
        auto likely = path;
        for (auto& token : likely) token.confidence = 0.87f;
        AdaptiveDraft timed(true, true, 7);
        timed.observe_window(8, 80.0);
        timed.observe_window(4, 70.0);
        if (timed.proposals(likely, 0.99f) != 7)
            throw std::runtime_error("First-use graph capture must not price a window");
        timed.observe_window(4, 10.0);
        timed.observe_window(8, 23.0);
        if (timed.proposals(likely, 0.99f) != 3 || timed.proposals(likely, 0.99f, true) != 7)
            throw std::runtime_error("Measured throughput must apply immediately to greedy and lag 1 round for stochastic");
        if (timed.proposals(likely, 0.99f, true) != 3)
            throw std::runtime_error("Measured throughput must carry over to the following stochastic round");
        timed.observe_window(4, 500.0);
        timed.observe_window(4, 10.0);
        if (timed.proposals(likely, 0.99f) != 3)
            throw std::runtime_error("One slow window must not dominate adaptive pricing");
        timed.fallback();
        if (timed.proposals(likely, 0.99f) != 7)
            throw std::runtime_error("Fallback must disable timing decisions");
    }
    {
        AdaptiveDraft priced(true, true, 7);
        auto uncertain = path;
        for (auto& token : uncertain) token.confidence = 0.6f;
        for (int i = 0; i < 2; ++i) {
            priced.observe_window(4, 15.0);
            priced.observe_window(6, 21.0);
        }
        if (priced.proposals(uncertain, 0.99f) != 7)
            throw std::runtime_error("An unmeasured full window should run before it can be priced");
        priced.observe_window(8, 30.0);
        priced.observe_window(8, 27.0);
        if (priced.proposals(uncertain, 0.99f) != 1)
            throw std::runtime_error("A cheap short verification should trim a low-confidence path");
        priced.observe_window(2, 1.0);
        priced.observe_window(2, 15.0);
        if (priced.proposals(uncertain, 0.99f) != 3)
            throw std::runtime_error("A replay measurement should replace the short-window estimate");
    }
    AdaptiveDraft sampled(true, true, 7);
    if (sampled.proposals(path, 0.f, true) != 7)
        throw std::runtime_error("Sampled window must not depend on its own draws");
    for (auto& token : path) token.confidence = 1.f;
    if (sampled.proposals(path, 0.f, true) != 1 || sampled.proposals(path, 0.f, true) != 7)
        throw std::runtime_error("Sampled window must use the preceding round");
    AdaptiveDraft independent(true, true, 7);
    for (auto& token : path) {
        token.confidence = 0.f;
        token.pre_sample_confidence = true;
    }
    if (independent.proposals(path, 0.f, true) != 1)
        throw std::runtime_error("Independent block scores should price the current sampled window");
    auto_window.fallback();
    for (auto fixed : {auto_window, AdaptiveDraft(false, true, 7), AdaptiveDraft(true, false, 7),
                       AdaptiveDraft(std::nullopt, false, 7), AdaptiveDraft(true, true, 1)}) {
        if (fixed.enabled() || fixed.proposals(path, 0.f) != 7)
            throw std::runtime_error("Fixed or resident verification must keep all proposals");
    }
    AdaptiveDraft smaller_cap(true, true, 3);
    if (!smaller_cap.enabled())
        throw std::runtime_error("AdaptiveDraft must enable for capacities in [2, 7]");
    {
        AdaptiveDraft cal(true, true, 7);
        std::array<float, 7> low_confs{0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f};
        for (auto& token : path) token.confidence = 0.4f;
        const int before = cal.proposals(path, 0.3f);
        for (int r = 0; r < 12; ++r) cal.observe_round(low_confs, 7);
        if (cal.calibrated_prob(0.4f) <= 0.8f || cal.proposals(path, 0.3f) <= before)
            throw std::runtime_error("Empirical acceptance calibration did not lift pessimistic stochastic confidence");
    }
    {
        // Cold topic-swap spike recovery: M=4/6/8 poisoned at 58..110ms while L1 hit is 0.55;
        // once L1 warms to 0.90, AdaptiveDraft must re-probe wider buckets and escape M=2 lock-in.
        AdaptiveDraft cold_recover(true, true, 7);
        auto high_conf = path;
        for (auto& token : high_conf) token.confidence = 0.85f;
        for (int i = 0; i < 2; ++i) {
            cold_recover.observe_window(2, 18.0, 0.55f);
            cold_recover.observe_window(4, 58.0, 0.55f);
            cold_recover.observe_window(6, 85.0, 0.55f);
            cold_recover.observe_window(8, 110.0, 0.55f);
        }
        // Initially stuck at M=2 while L1 is cold.
        if (cold_recover.proposals(high_conf, 0.55f) != 1)
            throw std::runtime_error("AdaptiveDraft should start narrow during cold-swap spikes");
        // Advance 5 warm rounds at L1=0.90; M=4 should be re-probed and snap to warm 19ms.
        bool reprobed_wider = false;
        for (int r = 0; r < 10; ++r) {
            const int chosen = cold_recover.proposals(high_conf, 0.90f);
            if (chosen >= 3) {
                reprobed_wider = true;
                cold_recover.observe_window(chosen + 1, 19.5, 0.90f);
                break;
            }
            cold_recover.observe_window(2, 18.0, 0.90f);
        }
        if (!reprobed_wider || cold_recover.proposals(high_conf, 0.90f) < 3)
            throw std::runtime_error("AdaptiveDraft failed to re-probe and recover after L1 warmed");
    }
}

void test_sampling_and_benchmark_gates() {
    test_dflash2_candidate_conditioning();
    test_adaptive_draft();
    auto rejected = [](auto&& fn) {
        try { fn(); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::array<float, 2> bad{nan, nan};
    const std::array<float, 3> mixed{nan, -1.f, -2.f};
    std::mt19937_64 rng(7);
    if (!rejected([&] { (void)Sampler::sample(bad.data(), 2, {}, {}, rng); }) ||
        !rejected([&] { (void)Sampler::distribution(nullptr, 0, {}, {}); }) ||
        !rejected([&] { (void)Sampler::argmax(bad.data(), 2); }) ||
        !rejected([&] { (void)Sampler::draw({}, rng); }) || Sampler::argmax(mixed.data(), 3) != 1)
        throw std::runtime_error("Sampling must reject empty and all-NaN logits");
    if (bench::benchmark_passed(0, 0) || bench::benchmark_passed(2, 1) || !bench::benchmark_passed(1, 0))
        throw std::runtime_error("Benchmark gate must reject empty and failing reports");
    struct Fixture {
        std::string path = "test-failed-benchmark.json";
        ~Fixture() { std::error_code ec; std::filesystem::remove(path, ec); }
    } fixture;
    auto check_suite = [&](const char* suite, std::optional<int> vk_device = {}) {
        if (bench::run_benchmark_suite(suite, fixture.path, vk_device) == 0)
            throw std::runtime_error("An unavailable suite must return a nonzero exit code");
        std::ifstream input(fixture.path);
        const std::string json((std::istreambuf_iterator<char>(input)), {});
        const auto report = JsonValue::parse(json).as_object();
        if (report.at("summary").as_object().at("overall_status").as_string() != "fail")
            throw std::runtime_error("An unavailable suite must write a failing report");
        if (vk_device && report.at("error").as_string().find("Unavailable Vulkan device") == std::string::npos)
            throw std::runtime_error("An unavailable explicit Vulkan device must be reported");
    };
    check_suite("nonexistent-suite");
    check_suite("all", std::numeric_limits<int>::max());
    struct FailedFlush : std::stringbuf { int sync() override { return -1; } } buffer;
    std::ostream incomplete(&buffer);
    if (bench::write_benchmark_report(incomplete, {{"test", true}}) || buffer.str().empty())
        throw std::runtime_error("Benchmark report must detect a failed flush after writing");
#ifndef FUSIONRT_ENABLE_CUDA
    check_suite("blocks");
#endif
    std::cout << "  [PASS] Empty and all-NaN sampling, empty/failing/unknown benchmark gate\n";
}

void test_device_profile_and_cost_model() {
    auto check = [](bool ok, const char* label) {
        if (!ok) throw std::runtime_error(std::string("Device cost model: ") + label);
    };
    const DeviceIdentity cuda{Backend::CUDA, 0, "01234567-89ab-cdef-0123-456789abcdef"};
    const DeviceIdentity reordered{Backend::CUDA, 4, "GPU-0123456789ABCDEF0123456789ABCDEF"};
    const DeviceIdentity legacy_device{Backend::CUDA, 4, {}};
    check(reordered.matches(cuda) && cuda.matches(reordered) && !legacy_device.matches(cuda),
          "CUDA UUID survives ordinal remapping, legacy identity still requires its ordinal");
    struct Fixture {
        std::filesystem::path path = "test-device-cost-profile.json";
        ~Fixture() {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
        }
    } fixture;
    auto load = [&](const char* json) {
        std::ofstream(fixture.path) << json;
        return DeviceProfile::load(fixture.path.string());
    };
    const auto wave1 = load(R"({"schema_version":"device_profile.v1","mmq_crossover_m":7,
        "recommend_cuda_graph":true,"empirical_l2_bytes":33554432,"measured_dp4a_gemv_gbps":430.5,
        "empirical_l1_kb":48,"graph_replay_us":3.125})");
    check(wave1.mmq_crossover_m == 7 && wave1.recommend_cuda_graph && wave1.empirical_l2_bytes == 33554432 &&
          wave1.measured_dp4a_gemv_gbps == 430.5 && wave1.empirical_l1_kb == 48 && wave1.graph_replay_us == 3.125 &&
          wave1.sm_count == 0 && wave1.cpu_q4_gemv_gbps == 0, "Wave 1 measurements and defaults");
    const auto wave2 = load(R"({"schema_version":"device_profile.v1","mmq_crossover_m":0,
        "sm_count":46,"vram_total_mb":12199.75,"measured_hbm_bw_gbps":548.5,"measured_l2_bw_gbps":2100,
        "reported_l2_bytes":37748736,"measured_fp16_tc_tflops":50.125,"measured_int8_tc_tflops":162.625,
        "launch_floor_us":4.125,"host_ram_mb":31965.8125,"cpu_ddr_bw_gbps":39.875,"cpu_q4_gemv_gbps":51.375,
        "pcie_h2d_gbps":14.25,"pcie_d2h_gbps":14.5,"pcie_latency_us":12.0625})");
    check(wave2.mmq_crossover_m == DeviceProfile{}.mmq_crossover_m && wave2.sm_count == 46 &&
          wave2.vram_total_mb == 12199.75 && wave2.measured_hbm_bw_gbps == 548.5 &&
          wave2.measured_l2_bw_gbps == 2100 && wave2.reported_l2_bytes == 37748736 &&
          wave2.measured_fp16_tc_tflops == 50.125 && wave2.measured_int8_tc_tflops == 162.625 &&
          wave2.launch_floor_us == 4.125 && wave2.host_ram_mb == 31965.8125 &&
          wave2.cpu_ddr_bw_gbps == 39.875 && wave2.cpu_q4_gemv_gbps == 51.375 &&
          wave2.pcie_h2d_gbps == 14.25 && wave2.pcie_d2h_gbps == 14.5 &&
          wave2.pcie_latency_us == 12.0625, "Wave 2 measurements and unmeasured crossover");
    if (const char* path = std::getenv("FUSIONRT_TEST_WAVE2_PROFILE"); path && *path) {
        const auto measured = DeviceProfile::load(path);
        check(measured.sm_count > 0 && measured.vram_total_mb > 0 && measured.measured_hbm_bw_gbps > 0 &&
              measured.measured_fp16_tc_tflops > 0 && measured.measured_int8_tc_tflops > 0 &&
              measured.cpu_ddr_bw_gbps > 0 && measured.cpu_q4_gemv_gbps > 0 &&
              measured.pcie_h2d_gbps > 0 && measured.pcie_d2h_gbps > 0 && measured.pcie_latency_us > 0,
              "inferpeak Wave 2 fixture");
        std::cout << "inferpeak Wave 2 device profile loaded\n";
    }

    CostHardware hw{.sm_count = 46, .hbm_bw_gbps = 549, .int8_tc_tflops = 160, .l2_bytes = 36 * 1024 * 1024,
                    .cpu_q4_gemv_gbps = 51.38, .pcie_h2d_gbps = 14.24, .pcie_latency_us = 12, .l2_bw_gbps = 2400};
    auto tile_for = [&](int sms, int rows) {
        hw.sm_count = sms;
        return cost_detail::mmq_tiles[static_cast<unsigned>(
            select_mmq_tile(hw, rows, 4096, 4096, sizeof(BlockQ4_KA), true, true))];
    };
    const auto small_gpu = tile_for(28, 128);
    const auto mid_gpu = tile_for(46, 128);
    const auto large_gpu = tile_for(128, 128);
    check(small_gpu.m >= tile_for(28, 16).m && mid_gpu.m > tile_for(46, 16).m &&
          large_gpu.m >= tile_for(128, 16).m, "MMQ tile scales with prompt rows");
    check(large_gpu.m * large_gpu.n < mid_gpu.m * mid_gpu.n, "MMQ tiles expose more CTAs on a larger GPU");
    hw.sm_count = 46;
    check(!should_repack_q6_a(hw, 151936, 4096, true) && should_repack_q6_a(hw, 4096, 4096, false),
          "Q6 decode head and prefill projection");
    check(select_decode_splits(hw, 64, 8, 128) == select_decode_splits(hw, 128, 8, 128) &&
          select_decode_splits(hw, 64, 4, 128) > select_decode_splits(hw, 64, 8, 128) &&
          select_decode_splits(hw, 8192, 8, 128) > select_decode_splits(hw, 128, 8, 128) &&
          select_decode_splits(hw, 8192, 8, 8) == 8, "Decode split buckets and cap");
    hw.pcie_h2d_gbps = 64;
    hw.cpu_q4_gemv_gbps = 20;
    hw.int8_tc_tflops = 10;
    const auto staged = cold_expert_staging_ns(hw, 1 << 20, 10e9);
    check(staged > hw.pcie_latency_us * 1000 + ((1 << 20) / hw.pcie_h2d_gbps) + 1e6,
          "Cold staging must charge host packing and GPU projection in addition to PCIe");

    const auto resident = prefix_copy_ms(1 << 20, 1, 592, 4);
    const auto spilled = resident + prefix_copy_ms(1 << 20, 1, 14, 12);
    check(prefix_restore_worthwhile(resident, 0.05) && !prefix_restore_worthwhile(spilled, 0.05) &&
          !prefix_restore_worthwhile(0.05, 0.05), "A prefix restore must save time after spill and snapshot copies");

    MtpDepthController depth;
    // Bonsai 2.5 PTQ1_0: measured widths 2, 4, 6 and 8, with intermediate widths interpolated.
    const double verify_ms[] = {1000 / 43.26, 27.97, 31, 33.72, 60, 87.04, 79, 71.30};
    // Conditional probabilities reconstructed from the observed acceptance fractions.
    const double acceptance[] = {0.78, 0.75, 0.73, 0.60, 0.58, 0.30, 0.28};
    for (int i = 0; i < 8; ++i) depth.observe_verify(i + 1, verify_ms[i]);
    for (int i = 0; i < 7; ++i) depth.observe_acceptance(i + 1, acceptance[i]);
    depth.observe_draft(0.8);
    depth.observe_rewind(1, 0.25);
    check(depth.best_depth(7) > 0 && depth.best_depth(7) < 4, "MTP must avoid the measured verification cliff");
    for (int i = 0; i < 16; ++i) depth.observe_acceptance(1, false);
    check(depth.best_depth(7) == 0, "MTP must back off when early proposals are rejected");

    MtpDepthController probe;
    check(probe.choose_depth(7) == 0, "MTP must measure its baseline first");
    probe.observe_verify(1, verify_ms[0]);
    const int first = probe.choose_depth(7);
    check(first > 0 && first <= 7, "MTP did not try a legal depth");
    probe.observe_verify(first + 1, verify_ms[first]);
    int next = 0;
    for (int step = 0; step < 256 && !next; ++step) next = probe.choose_depth(7);
    check(next > 0 && next <= 7 && next != first, "MTP did not eventually explore another legal depth");

    MtpDepthController warm;
    warm.observe_draft(1);
    warm.observe_verify(1, 20);
    warm.observe_verify(2, 21);
    warm.observe_verify(3, 38); // first replay after switching
    warm.observe_verify(3, 23);
    warm.observe_verify(4, 46);
    warm.begin_request();
    check(warm.choose_depth(7) == 1, "Warm MTP must reuse device costs without rerunning baseline");
    warm.observe_acceptance(1, true);
    check(warm.choose_depth(7) == 2, "Warm MTP must prefer a profitable consecutive replay");
    warm.begin_request();
    for (int i = 0; i < 32; ++i) warm.observe_acceptance(1, false);
    check(warm.best_depth(7) == 0, "MTP must discard previous prompt acceptance");
    MtpDepthController cutoff;
    cutoff.observe_verify(1, 20);
    for (int i = 0; i < 2; ++i) check(cutoff.choose_depth(7) == 1, "MTP must allow graph warmup");
    check(cutoff.choose_depth(7) == 0, "MTP must not continuously retry a cutoff");

    MtpDepthController cheap;
    cheap.begin_request(true);
    cheap.observe_verify(1, 20);
    cheap.observe_draft(1);
    cheap.observe_acceptance(1, 0.9);
    const int first_profitable = cheap.choose_depth(7);
    check(first_profitable > 1, "MTP should skip intermediate widths when the draft is cheap");
    check(cheap.choose_depth(1) <= 1, "MTP must honor the remaining output budget");
    cheap.begin_request(false);
    cheap.observe_acceptance(1, 0.9);
    check(cheap.choose_depth(7) == 1, "Sampled MTP must retain incremental calibration");

    MtpDepthController expensive;
    expensive.begin_request(true);
    expensive.observe_draft(21);
    expensive.observe_verify(1, 20);
    expensive.observe_acceptance(1, true);
    check(expensive.choose_depth(4) == 0, "MTP must price extra draft work before expanding");

    // Verify DraftTemperatureAdapter counterfactual overlap maximization.
    {
        SamplingParams sp{};
        sp.temperature = 1.0f;
        sp.top_k = 4;
        sp.top_p = 1.0f;
        sp.min_p = 0.0f;
        // Sharp target P vs flatter draft logits (needs sharpening, scale < 1.0).
        const Sampler::Distribution target_sharp = {{0.85, 10}, {0.10, 20}, {0.03, 30}, {0.02, 40}};
        const std::array<float, 4> flat_scores = {2.0f, 1.4f, 1.0f, 0.8f};
        const std::array<int32_t, 4> ids = {10, 20, 30, 40};
        Sampler::Distribution flat_q = Sampler::distribution_topk(flat_scores, ids, sp);
        std::sort(flat_q.begin(), flat_q.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
        DraftTemperatureAdapter adapt;
        check(adapt.scale() == 1.0f, "DraftTemperatureAdapter must start neutral at 1.0");
        const double base_ov = distribution_overlap(target_sharp, flat_q);
        for (int i = 0; i < 8; ++i) {
            const double ov = adapt.observe(target_sharp, flat_q, sp, flat_scores, ids);
            check(std::abs(ov - base_ov) < 1e-9, "observe must return realized overlap");
        }
        check(adapt.scale() < 0.7f, "Adapter must sharpen draft temperature when draft is flatter than target");
        check(adapt.expected_overlap() > base_ov + 0.15, "Sharpened draft must strictly improve overlap");

        // Rescaled-distribution fallback (no raw logits, e.g. DFlash 2) should also sharpen.
        DraftTemperatureAdapter adapt_probs;
        for (int i = 0; i < 8; ++i) adapt_probs.observe(target_sharp, flat_q, sp);
        check(adapt_probs.scale() < 0.7f, "Probability-only adapter must also sharpen when draft is flatter");

        // Already-matched target == draft should stay at neutral 1.0.
        DraftTemperatureAdapter matched;
        for (int i = 0; i < 8; ++i) matched.observe(flat_q, flat_q, sp, flat_scores, ids);
        check(matched.scale() == 1.0f, "Matched draft/target distributions must stay at neutral scale 1.0");
    }

    // Verify non-monotonic hardware optimum discovery (e.g., M=5 256-bit load faster than M=4 cliff).
    {
        MtpDepthController nonmono;
        nonmono.begin_request(true);
        nonmono.observe_draft(1.1);
        nonmono.observe_verify(1, 20.0);
        nonmono.observe_verify(2, 20.5);
        nonmono.observe_verify(3, 25.5);
        nonmono.observe_verify(4, 32.0); // M=4 cliff
        for (int i = 0; i < 8; ++i) {
            nonmono.observe_acceptance(1, 0.72);
            nonmono.observe_acceptance(2, 0.72);
            nonmono.observe_acceptance(3, 0.72);
        }
        const int picked = nonmono.choose_depth(7);
        check(picked >= 4, "Controller must probe beyond a narrower M=4 latency cliff using lower-envelope floor");
        // Now measure M=5 at 24.5 ms (faster than M=4!) and M=6..8 expensive.
        nonmono.observe_verify(5, 24.5);
        nonmono.observe_verify(5, 24.5);
        nonmono.observe_verify(6, 39.0);
        nonmono.observe_verify(7, 43.0);
        nonmono.observe_verify(8, 46.0);
        check(nonmono.best_depth(7) == 4, "Controller must lock onto M=5 (depth 4) non-monotonic optimum");
    }

    // Verify hierarchical depth-2 shrinkage: a single miss at depth 2 must not poison depth 2..4.
    {
        MtpDepthController shrink;
        shrink.begin_request(true);
        shrink.observe_draft(1.1);
        shrink.observe_verify(1, 20.0);
        shrink.observe_verify(2, 20.4);
        shrink.observe_verify(3, 25.0);
        shrink.observe_verify(4, 29.0);
        shrink.observe_verify(5, 24.5);
        for (int i = 0; i < 20; ++i) shrink.observe_acceptance(1, 0.70);
        shrink.observe_acceptance(2, 0.0); // single unlucky miss at depth 2
        check(shrink.best_depth(4) == 4, "Single miss at depth 2 must shrink toward depth-1 rate instead of collapsing to M=2");
    }

    // Verify thermal/clock drift rescaling preserves relative verify rankings across requests.
    {
        MtpDepthController drift;
        drift.begin_request(true);
        drift.observe_draft(1.0);
        drift.observe_verify(1, 20.0);
        drift.observe_verify(2, 21.0); drift.observe_verify(2, 21.0);
        drift.observe_verify(5, 24.0); drift.observe_verify(5, 24.0);
        // Simulate 20% GPU clock drop while running at M=2 (21 -> 25.2 ms).
        for (int i = 0; i < 12; ++i) drift.observe_verify(2, 25.2);
        for (int i = 0; i < 10; ++i) drift.observe_acceptance(1, 0.70);
        check(drift.best_depth(4) == 4, "Thermal drift rescaling must preserve M=5 optimum over M=2");
    }

    // Verify cold Task-0 M=5 measurement (42 ms) is recovered on Task-1 refresh probe + graph warmup.
    {
        MtpDepthController cold_rec;
        cold_rec.begin_request(true);
        cold_rec.observe_draft(1.1);
        cold_rec.observe_verify(1, 25.0);
        cold_rec.observe_verify(2, 26.0); cold_rec.observe_verify(2, 26.0);
        cold_rec.observe_verify(5, 42.0); cold_rec.observe_verify(5, 42.0); // cold 1500MHz
        // New hot request: M=2 drops to 21ms; periodic refresh probes M=5 -> capture discarded -> retry_probe(4)
        cold_rec.begin_request(true);
        cold_rec.observe_verify(2, 21.0); cold_rec.observe_verify(2, 21.0);
        cold_rec.retry_probe(4); // simulates graph capture at M=5 discarded by verify_graph_warm
        check(cold_rec.choose_depth(7) == 4, "Warmup retry must immediately replay M=5");
        cold_rec.observe_verify(5, 24.5); // warm replay at 2200MHz must fast-drop 42ms -> 24.5ms
        for (int i = 0; i < 10; ++i) cold_rec.observe_acceptance(1, 0.70);
        check(cold_rec.best_depth(7) == 4, "Recovered warm M=5 (24.5ms) must beat M=2 (21ms)");
    }

}

void test_agent_protocols() {
    using namespace agent;
    auto check = [](bool value, const char* label) {
        if (!value) throw std::runtime_error(std::string("Agent protocol: ") + label);
    };
    auto parse = [](const char* json, Protocol protocol) {
        return parse_request(JsonValue::parse(json).as_object(), protocol);
    };
    auto chat = parse(R"({
        "messages":[{"role":"developer","content":[{"type":"text","text":"Be concise"}]},
            {"role":"user","content":"Calculate"},
            {"role":"assistant","tool_calls":[{"type":"function","id":"a","function":{"name":"calc","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"a","content":"391"}],
        "tools":[{"type":"function","function":{"name":"calc"}}],
        "tool_choice":{"type":"function","function":{"name":"calc"}},
        "stream_options":{"include_usage":true}
    })", Protocol::chat);
    check(chat.choice == Choice::named && chat.tool_name == "calc" && chat.generation.stream_usage &&
          chat.messages[0].role == Role::system && std::get<ToolResult>(chat.messages.back().content[0]).name == "calc",
          "Chat maps developer, named choice and tool result");
    const auto chat_replayed = parse(R"({
        "messages":[{"role":"system","content":"Be concise"},
            {"role":"user","content":"Calculate"},
            {"role":"assistant","reasoning_content":"hidden thought","content":"Checking",
             "tool_calls":[{"type":"function","id":"a","function":{"name":"calc","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"a","content":"391"}]
    })", Protocol::chat);
    const auto responses = parse(R"({"instructions":"Be concise","max_output_tokens":64,"input":[
        {"role":"user","content":[{"type":"input_text","text":"Calculate"}]},
        {"type":"reasoning","id":"rs_b","summary":[],"content":[{"type":"reasoning_text","text":"hidden thought"}]},
        {"type":"message","role":"assistant","content":[{"type":"output_text","text":"Checking"}]},
        {"type":"function_call","name":"calc","call_id":"b","arguments":"{}"},
        {"type":"function_call_output","call_id":"b","output":"391"}]})", Protocol::responses);
    check(responses.generation.max_tokens == 64 &&
          std::get<ToolResult>(responses.messages.back().content[0]).content == "391", "Responses input replay");
    const auto anthropic = parse(R"({"system":[{"type":"text","text":"Be concise"}],"messages":[
        {"role":"user","content":"Calculate"},
        {"role":"assistant","content":[{"type":"thinking","thinking":"hidden thought"},{"type":"text","text":"Checking"},
            {"type":"tool_use","name":"calc","id":"c","input":{}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"c","is_error":true,"content":"Unavailable"}]}
    ]})", Protocol::messages);
    check(std::get<ToolResult>(anthropic.messages.back().content[0]).is_error, "Messages preserves tool failure");
    BpeTokenizer tokenizer;
    tokenizer.init_byte_fallback();
    for (const auto* request : {&chat_replayed, &responses, &anthropic}) {
        const auto rendered = render_prompt(*request, tokenizer);
        check(request->messages.size() == 4 && request->messages[2].content.size() == 3 &&
              std::get<Thought>(request->messages[2].content[0]).text == "hidden thought" &&
              std::get<std::string>(request->messages[2].content[1]) == "Checking" &&
              std::holds_alternative<ToolCall>(request->messages[2].content[2]) &&
              rendered.text.find("<think>\nhidden thought\n</think>\nChecking\n<tool_call>") != std::string::npos &&
              rendered.text.find("<tool_response>") != std::string::npos,
              "Echoed reasoning replays thought before assistant text, tools and tool results");
    }
    bool rejected = false;
    try {
        parse(R"({"input":[{"type":"function_call_output","call_id":"other","output":"data"}]})", Protocol::responses);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "unknown result ID rejected");

    struct Frame {
        std::string event, data;
    };
    for (const auto protocol : {Protocol::chat, Protocol::responses, Protocol::messages}) {
        std::vector<Frame> frames;
        AgentResponse output(protocol, "sample", "model", 0, true, [&](std::string_view e, std::string_view d) {
            frames.push_back({std::string(e), std::string(d)});
            return true;
        });
        output.start(10, protocol == Protocol::messages ? 8 : 0);
        if (protocol != Protocol::messages) output.set_input_usage(10, 8);
        ToolParser parser(chat, {}, [&](std::string_view text) { output.text(text); },
                          [&](ToolCall call) { output.call(std::move(call)); });
        const std::string generated = "<think>secret</think>ok<tool_call>"
            R"({"name":"calc","arguments":{"text":"</tool_call>"}}</tool_call><tool_ca)";
        for (const char c : generated) parser.push(std::string_view(&c, 1));
        parser.finish();
        output.finish(Finish::stop, 5);
        const auto& blocks = output.result().output;
        check(blocks.size() == 3 && std::get<std::string>(blocks[0]) == "ok" &&
              std::get<ToolCall>(blocks[1]).arguments.at("text").as_string() == "</tool_call>" &&
              std::get<std::string>(blocks[2]) == "<tool_ca",
              "fragmented markup and quoted delimiters");
        const auto& id = std::get<ToolCall>(blocks[1]).id;
        const auto body = output.body().as_object();
        const auto& usage = body.at("usage").as_object();
        if (protocol == Protocol::chat) {
            const auto terminal = JsonValue::parse(frames[frames.size() - 2].data).as_object();
            check(usage.at("prompt_tokens").as_int() == 10 && usage.at("total_tokens").as_int() == 15 &&
                  terminal.at("usage").as_object().at("prompt_tokens_details").as_object().at("cached_tokens").as_int() == 8,
                  "Chat inclusive input and terminal cache usage");
            const auto& choice = body.at("choices").as_array()[0].as_object();
            const auto& message = choice.at("message").as_object();
            check(choice.at("finish_reason").as_string() == "tool_calls" && frames.back().data == "[DONE]" &&
                  message.at("tool_calls").as_array()[0].as_object().at("id").as_string() == id, "Chat completion");
        } else if (protocol == Protocol::responses) {
            const auto terminal = JsonValue::parse(frames.back().data).as_object();
            check(usage.at("input_tokens").as_int() == 10 &&
                  terminal.at("response").as_object().at("usage").as_object().at("input_tokens_details")
                      .as_object().at("cached_tokens").as_int() == 8, "Responses inclusive input and terminal cache usage");
            const auto& call = body.at("output").as_array()[1].as_object();
            check(frames.front().event == "response.created" && frames.back().event == "response.completed" &&
                  call.at("call_id").as_string() == id && call.at("id").as_string() != id, "Responses completion");
        } else {
            const auto start = JsonValue::parse(frames.front().data).as_object();
            const auto& starting_usage = start.at("message").as_object().at("usage").as_object();
            check(usage.at("input_tokens").as_int() == 2 && usage.at("cache_read_input_tokens").as_int() == 8 &&
                  starting_usage.at("input_tokens").as_int() == 2 && starting_usage.at("cache_read_input_tokens").as_int() == 8,
                  "Messages uncached input and cache hit at stream start");
            const auto& call = body.at("content").as_array()[1].as_object();
            check(frames.front().event == "message_start" && frames.back().event == "message_stop" &&
                  body.at("stop_reason").as_string() == "tool_use" && call.at("id").as_string() == id,
                  "Messages completion");
        }

        AgentResponse truncated(protocol, "truncated", "model", 0, false);
        truncated.start(10);
        ToolParser incomplete(chat, {}, [&](std::string_view text) { truncated.text(text); },
                              [&](ToolCall call) { truncated.call(std::move(call)); });
        const std::string tail = R"(<tool_call>{"name":"calc","arguments":{"value":)";
        incomplete.push(R"(<tool_call>{"name":"calc","arguments":{}}</tool_call>)");
        incomplete.push(tail);
        incomplete.finish();
        check(incomplete.truncated_call() && truncated.result().output.size() == 2 &&
              std::get<std::string>(truncated.result().output.back()) == tail, "Incomplete tool call must retain raw text");
        truncated.finish(Finish::truncated_tool_call, 5);
        const auto truncated_body = truncated.body().as_object();
        if (protocol == Protocol::chat)
            check(truncated_body.at("choices").as_array()[0].as_object().at("finish_reason").as_string() == "length",
                  "Chat tool truncation must finish with length");
        else if (protocol == Protocol::responses) {
            const auto& items = truncated_body.at("output").as_array();
            check(truncated_body.at("status").as_string() == "incomplete" &&
                  items.front().as_object().at("status").as_string() == "completed" &&
                  items.back().as_object().at("status").as_string() == "incomplete",
                  "Only the raw tail of a truncated tool call is incomplete");
        } else
            check(truncated_body.at("stop_reason").as_string() == "max_tokens", "Messages tool truncation must be max_tokens");
    }
    for (const bool reasoning : {false, true}) {
        JsonArray done;
        JsonObject terminal;
        AgentResponse partial(Protocol::responses, "limit", "model", 0, false,
            [&](std::string_view event, std::string_view data) {
                if (event == "response.output_item.done" || event == "response.incomplete") {
                    const auto frame = JsonValue::parse(std::string(data)).as_object();
                    if (event == "response.output_item.done") done.push_back(frame.at("item"));
                    else terminal = frame.at("response").as_object();
                }
                return true;
            });
        partial.start(10);
        if (reasoning) partial.thought("unfinished");
        else {
            partial.thought("done");
            partial.call({"", "calc", {}});
            partial.text("unfinished");
        }
        partial.finish(Finish::length, 5);
        const auto body = partial.body().as_object();
        check(done.size() == (reasoning ? 1u : 3u) && done.back().as_object().at("status").as_string() == "incomplete" &&
              JsonValue(done).dump(0) == terminal.at("output").dump(0) &&
              JsonValue(done).dump(0) == body.at("output").dump(0) &&
              body.at("incomplete_details").as_object().at("reason").as_string() == "max_output_tokens",
              "Truncated Responses items must agree across JSON, item.done and the terminal event");
        if (!reasoning)
            check(done[0].as_object().at("status").as_string() == "completed" &&
                  done[1].as_object().at("status").as_string() == "completed", "Preserve prior completed items");
    }
    for (const auto protocol : {Protocol::chat, Protocol::messages}) {
        const bool is_chat = protocol == Protocol::chat;
        for (const std::string_view tail : {"", "text", "thought"}) {
            std::vector<Frame> frames;
            AgentResponse limited(protocol, "limit", "model", 0, false,
                [&](std::string_view event, std::string_view data) {
                    frames.push_back({std::string(event), std::string(data)});
                    return true;
                });
            limited.start(10);
            limited.call({"", "calc", {}});
            if (tail == "text") limited.text("unfinished");
            if (tail == "thought") limited.thought("unfinished");
            limited.finish(Finish::length, 5);
            const auto body = limited.body().as_object();
            check(frames.size() >= 2 && (is_chat ? frames.back().data == "[DONE]" : frames.back().event == "message_stop"),
                  "Missing terminal frame after tool call");
            const auto terminal = JsonValue::parse(frames[frames.size() - 2].data).as_object();
            const auto reason = [&](const JsonObject& obj) {
                return is_chat ? obj.at("choices").as_array().front().as_object().at("finish_reason").as_string()
                               : obj.at("stop_reason").as_string();
            };
            const auto expected = tail.empty() ? (is_chat ? "tool_calls" : "tool_use")
                                               : (is_chat ? "length" : "max_tokens");
            check(reason(body) == expected && reason(is_chat ? terminal : terminal.at("delta").as_object()) == expected &&
                  limited.result().has_calls(),
                  "JSON and SSE must preserve the call and report truncation of any trailing block");
        }
    }
    AgentResponse boundary(Protocol::responses, "boundary", "model", 0, false);
    boundary.call({"", "calc", {}});
    boundary.finish(Finish::length, 5);
    check(boundary.body().as_object().at("status").as_string() == "completed",
          "A complete final tool call remains executable at the length limit");
    int count = 0;
    AgentPrompt llama;
    llama.tool_syntax = ToolSyntax::llama_json;
    ToolParser llama_parser(chat, llama, [](std::string_view) {}, [&](ToolCall) { ++count; });
    llama_parser.push(R"(<|python_tag|>{"name":"calc","parameters":{"number":391}})");
    llama_parser.finish();
    check(count == 1, "Llama native JSON tool call");
    AgentPrompt xml;
    xml.tool_syntax = ToolSyntax::tagged_xml;
    chat.tools.front().parameters = JsonValue::parse(R"({"properties":{
        "count":{"type":"integer"},"text":{"type":"string"},"options":{"type":["object","null"]},
        "enabled":{"type":"boolean"}}})").as_object();
    std::string plain;
    std::vector<ToolCall> calls;
    const auto on_text = [&](std::string_view v) { plain += v; };
    const auto on_call = [&](ToolCall c) { calls.push_back(std::move(c)); };
    ToolParser xml_parser(chat, xml, on_text, on_call);
    const std::string malformed = "<tool_call><function=calc><parameter=count>1.5</parameter></function></tool_call>";
    const std::string generated = malformed + "<tool_call>\n<function=calc>\n"
        "<parameter=text>\r\n  \"</tool_call>&lt;/parameter&gt; &amp;lt;\r\n</parameter>\n"
        "<parameter=count>391</parameter><parameter=enabled>true</parameter>"
        "<parameter=options>{\"nested\":[false,2]}</parameter></function>\n</tool_call>"
        R"(<tool_call>{"name":"calc","arguments":{}}</tool_call>)";
    for (const char c : generated) xml_parser.push(std::string_view(&c, 1));
    xml_parser.finish();
    check(calls.size() == 2 && plain == malformed && !xml_parser.truncated_call(), "XML failure recovery and tagged JSON fallback");
    const auto& args = calls.front().arguments;
    check(args.at("text").as_string() == "  \"</tool_call></parameter> &lt;" && args.at("count").is_int() &&
          args.at("count").as_int() == 391 && std::get<bool>(args.at("enabled").val) &&
          args.at("options").as_object().at("nested").as_array()[1].as_int() == 2, "XML framing and typed values");
    xml.call_prefix = "<tool_call>\n<function=calc>\n";
    plain.clear();
    const std::string broken_tail = "<parameter=text>incomplete";
    ToolParser forced(chat, xml, on_text, on_call);
    forced.push(broken_tail);
    forced.finish();
    check(forced.truncated_call() && calls.size() == 2 && plain == broken_tail, "XML truncation excludes injected prefix");
    ToolParser named(chat, xml, on_text, on_call);
    named.push("</function></tool_call>");
    named.finish();
    check(calls.size() == 3 && calls.back().arguments.empty(), "Forced XML zero-argument tool");
    {
        // Strata-inspired ToolParser resilience: code-fence isolation, quoted
        // </parameter> inside file edits, unambiguous MCP alias, drifted openers,
        // <arguments> JSON body, anyOf + Python booleans.
        AgentRequest rec_req;
        rec_req.tools.push_back({"mcp__fs__edit", "", JsonValue::parse(
            R"({"type":"object","properties":{"content":{"type":"string"},"flag":{"anyOf":[{"type":"boolean"},{"type":"null"}]}}})").as_object()});
        AgentPrompt rec_prompt;
        rec_prompt.tool_syntax = ToolSyntax::tagged_xml;
        rec_prompt.reasoning_template = ReasoningTemplate::qwen4;
        std::vector<ToolCall> rec_calls;
        std::string rec_plain;
        ToolParser rec_parser(rec_req, rec_prompt,
            [&](std::string_view s) { rec_plain += s; },
            [&](ToolCall c) { rec_calls.push_back(std::move(c)); });
        const std::string payload =
            "Example:\n```xml\n<tool_call>\n<function=mcp__fs__edit><parameter=content>ignored</parameter></function>\n</tool_call>\n```\n"
            "<tool_call>\n<function:mcp_fs_edit>\n"
            "<parameter=content>\nline1\n</parameter>\nline2\n</parameter>\n"
            "<parameter=flag>True</parameter>\n"
            "</tool_call>"
            "<tool_call>\n<=functions.mcp__fs__edit>\n<arguments>{\"content\":\"via_args\"}</arguments></function>\n</tool_call>";
        for (size_t i = 0; i < payload.size(); i += 7)
            rec_parser.push(std::string_view(payload).substr(i, std::min<size_t>(7, payload.size() - i)));
        rec_parser.finish();
        check(rec_calls.size() == 2 && !rec_parser.truncated_call(), "ToolParser recovery call count");
        check(rec_calls[0].name == "mcp__fs__edit" &&
              rec_calls[0].arguments.at("content").as_string() == "line1\n</parameter>\nline2" &&
              rec_calls[0].arguments.at("flag").is_bool() && std::get<bool>(rec_calls[0].arguments.at("flag").val),
              "ToolParser quoted </parameter>, alias, missing </function>, and anyOf Python bool");
        check(rec_calls[1].name == "mcp__fs__edit" &&
              rec_calls[1].arguments.at("content").as_string() == "via_args",
              "ToolParser <=functions.NAME> and <arguments> recovery");
        check(rec_plain.find("<tool_call>") != std::string::npos, "Code-fenced <tool_call> must stay literal text");
    }
    {
        // A named choice must not turn another declared tool into an alias.
        auto req = parse(R"({
            "messages":[{"role":"user","content":"Edit"}],
            "tools":[{"type":"function","function":{"name":"mcp__fs__edit"}},
                     {"type":"function","function":{"name":"mcp_fs_edit"}}],
            "tool_choice":{"type":"function","function":{"name":"mcp__fs__edit"}},
            "parallel_tool_calls":false
        })", Protocol::chat);
        const auto parse_calls = [&](ToolSyntax syntax, std::string_view payload, bool stream) {
            AgentPrompt prompt;
            prompt.tool_syntax = syntax;
            std::vector<ToolCall> parsed;
            ToolParser parser(req, prompt, [](std::string_view) {},
                              [&](ToolCall call) { parsed.push_back(std::move(call)); });
            if (stream) {
                for (char c : payload) parser.push(std::string_view(&c, 1));
            } else parser.push(payload);
            parser.finish();
            return parsed;
        };
        constexpr std::string_view other =
            R"(<tool_call>{"name":"mcp_fs_edit","arguments":{"id":1}}</tool_call>)";
        constexpr std::string_view alias =
            "<tool_call><function=mcp.fs.edit><parameter=id>2</parameter></function></tool_call>";
        constexpr std::string_view batch =
            R"([TOOL_CALLS][{"name":"mcp_fs_edit","arguments":{"id":1}},{"name":"mcp__fs__edit","arguments":{"id":3}}])";
        for (bool stream : {false, true}) {
            check(parse_calls(ToolSyntax::tagged_json, other, stream).empty(),
                  "Named choice redirected a different declared tool");
            check(parse_calls(ToolSyntax::tagged_xml, alias, stream).empty(),
                  "Named choice hid an ambiguous alias");
            const auto parsed = parse_calls(ToolSyntax::mistral, batch, stream);
            check(parsed.size() == 1 && parsed.front().name == req.tool_name &&
                  parsed.front().arguments.at("id").as_int() == 3,
                  "Rejected tool consumed the single-call allowance");
        }
        req.choice = Choice::automatic;
        const auto exact = parse_calls(ToolSyntax::tagged_json, other, true);
        check(exact.size() == 1 && exact.front().name == "mcp_fs_edit", "Exact tool name lost to alias");
        req.choice = Choice::named;
        req.tools.pop_back();
        const auto recovered = parse_calls(ToolSyntax::tagged_xml, alias, true);
        check(recovered.size() == 1 && recovered.front().name == req.tool_name,
              "Named choice lost unique alias recovery");
    }
    std::cout << "[agent] Request replay, tool extraction, and SSE completion passed\n";
}

static void test_model_behavior_and_jinja_edge_cases() {
    using namespace agent;
    const auto check = [](bool ok, const char* label) {
        if (!ok) throw std::runtime_error(std::string("Model behavior/Jinja edge case: ") + label);
    };
    const auto parse = [](const char* json, Protocol protocol = Protocol::chat) {
        return parse_request(JsonValue::parse(json).as_object(), protocol);
    };
    auto make_family_tok = [](std::string arch, std::string pre, std::string tmpl,
                              std::vector<std::string> specials,
                              uint32_t bos_id = 1, uint32_t eos_id = 2,
                              std::map<std::string, GgufMetaValue> extra_meta = {}) {
        TestTempDirectory tmp{"model_edge"};
        const auto path = (tmp.dir / "m.gguf").string();
        std::vector<std::string> tokens = std::move(specials);
        for (int b = 33; b <= 126; ++b) tokens.emplace_back(1, static_cast<char>(b));
        std::map<std::string, GgufMetaValue> meta{
            {"general.architecture", std::move(arch)},
            {"tokenizer.ggml.model", std::string(pre == "gemma4" ? "gemma4" : "gpt2")},
            {"tokenizer.ggml.pre", std::move(pre)},
            {"tokenizer.ggml.tokens", std::move(tokens)},
            {"tokenizer.ggml.bos_token_id", bos_id},
            {"tokenizer.ggml.eos_token_id", eos_id},
            {"tokenizer.chat_template", std::move(tmpl)},
        };
        for (auto& [k, v] : extra_meta) meta[k] = std::move(v);
        GgufFile gguf;
        BpeTokenizer tok;
        std::string err;
        if (!GgufFile::write_v3(path, meta, {}, &err) || !gguf.load(path, &err) || !tok.load_from_gguf(gguf))
            throw std::runtime_error("Family edge fixture failed: " + err);
        return tok;
    };

    // 1. Partial sampling metadata & partial request override coverage.
    {
        // Partial metadata (top_p / min_p / top_k without temperature) on unknown & omitted architectures.
        {
            ModelSamplingDefaults top_p_unknown;
            top_p_unknown.architecture = "future_arch_v2";
            top_p_unknown.top_p = 0.88f;
            SamplingParams s_off, s_think;
            AgentPrompt p_think;
            p_think.thinking_enabled = true;
            const auto r_off = apply_sampling_defaults(s_off, {}, {}, top_p_unknown);
            const auto r_think = apply_sampling_defaults(s_think, {}, p_think, top_p_unknown);
            check(std::abs(s_off.temperature - 0.7f) < 1e-4f && std::abs(s_off.top_p - 0.88f) < 1e-4f &&
                  s_off.top_k == 40 && std::abs(s_off.min_p - 0.05f) < 1e-4f && r_off.source == "model_metadata",
                  "Unknown arch top_p-only metadata fills non-thinking fallback cleanly");
            check(std::abs(s_think.temperature - 0.6f) < 1e-4f && std::abs(s_think.top_p - 0.88f) < 1e-4f &&
                  s_think.top_k == 40 && std::abs(s_think.min_p - 0.0f) < 1e-4f && r_think.source == "model_metadata",
                  "Unknown arch top_p-only metadata adapts temperature and min_p when thinking is enabled");

            ModelSamplingDefaults top_p_omitted_arch;
            top_p_omitted_arch.top_p = 0.9f;
            SamplingParams s_syn;
            apply_sampling_defaults(s_syn, {}, {}, top_p_omitted_arch);
            check(std::abs(s_syn.temperature - 0.7f) < 1e-4f && std::abs(s_syn.top_p - 0.9f) < 1e-4f,
                  "Omitted-arch top_p-only metadata still avoids greedy collapse");

            ModelSamplingDefaults min_p_only;
            min_p_only.architecture = "future_arch_v2";
            min_p_only.min_p = 0.08f;
            SamplingParams s_minp;
            apply_sampling_defaults(s_minp, {}, {}, min_p_only);
            check(std::abs(s_minp.temperature - 0.7f) < 1e-4f && std::abs(s_minp.min_p - 0.08f) < 1e-4f &&
                  std::abs(s_minp.top_p - 0.95f) < 1e-4f && s_minp.top_k == 40,
                  "min_p-only metadata avoids greedy collapse and preserves min_p");

            ModelSamplingDefaults explicit_zero_temp;
            explicit_zero_temp.architecture = "future_arch_v2";
            explicit_zero_temp.temperature = 0.0f;
            explicit_zero_temp.top_p = 0.9f;
            SamplingParams s_zero;
            apply_sampling_defaults(s_zero, {}, {}, explicit_zero_temp);
            check(s_zero.temperature == 0.0f && std::abs(s_zero.top_p - 0.9f) < 1e-4f,
                  "Explicit metadata temperature=0.0 is preserved without fallback overwrite");
        }

        // Partial HTTP request (top_p without temperature) across all 6 target families.
        struct FamilyPartialCase {
            const char* arch;
            bool thinking;
            float expected_temp;
            int expected_top_k;
        };
        const auto partial_req_body = JsonValue::parse(R"({"top_p":0.85})").as_object();
        for (const auto& fc : std::array<FamilyPartialCase, 6>{{
                 {"gemma4", false, 1.0f, 64},
                 {"deepseek_v4", true, 1.0f, 0},
                 {"llama", false, 0.6f, 0},
                 {"mistral", false, 0.7f, 0},
                 {"phi3", false, 0.7f, 0},
                 {"glm_moe_dsa", true, 1.0f, 0},
             }}) {
            ModelSamplingDefaults m;
            m.architecture = fc.arch;
            AgentPrompt p;
            p.thinking_enabled = fc.thinking;
            auto s = parse_generation(partial_req_body, "max_tokens").sampling;
            const auto res = apply_sampling_defaults(s, partial_req_body, p, m);
            check(std::abs(s.temperature - fc.expected_temp) < 1e-4f && std::abs(s.top_p - 0.85f) < 1e-4f &&
                  s.top_k == fc.expected_top_k && res.source == "request+family_preset",
                  "Partial client top_p request preserves each family's native temperature");
        }

        // Server CLI partial override (top_p without temperature) preserves family temperature.
        {
            ServeBehaviorDefaults srv;
            srv.top_p = 0.92f;
            ModelSamplingDefaults llama_m;
            llama_m.architecture = "llama";
            SamplingParams s;
            const auto res = apply_sampling_defaults(s, {}, {}, llama_m, &srv);
            check(std::abs(s.temperature - 0.6f) < 1e-4f && std::abs(s.top_p - 0.92f) < 1e-4f &&
                  res.source == "server_cli",
                  "Server CLI partial top_p override preserves family temperature");
        }

        // GLM4 & DeepSeek2 thinking-off mode switch overrides thinking metadata with non-thinking preset.
        {
            ModelSamplingDefaults glm_meta;
            glm_meta.architecture = "glm4";
            glm_meta.temperature = 1.0f;
            AgentPrompt glm_off;
            glm_off.reasoning_template = ReasoningTemplate::glm;
            glm_off.thinking_enabled = false;
            SamplingParams s_glm;
            const auto r_glm = apply_sampling_defaults(s_glm, {}, glm_off, glm_meta);
            check(std::abs(s_glm.temperature - 0.7f) < 1e-4f && r_glm.source == "family_preset",
                  "GLM4 disabling thinking switches away from thinking metadata to 0.7 preset");

            ModelSamplingDefaults ds_meta;
            ds_meta.architecture = "deepseek2";
            ds_meta.temperature = 0.6f;
            AgentPrompt ds_off;
            ds_off.reasoning_template = ReasoningTemplate::deepseek;
            ds_off.thinking_enabled = false;
            SamplingParams s_ds;
            const auto r_ds = apply_sampling_defaults(s_ds, {}, ds_off, ds_meta);
            check(std::abs(s_ds.temperature - 0.7f) < 1e-4f && r_ds.source == "family_preset",
                  "DeepSeek2 disabling thinking switches away from thinking metadata to 0.7 preset");
        }

        // HF generation_config.json with top_p only (no temperature) loaded from disk avoids greedy collapse.
        {
            TestTempDirectory hf_partial{"hf_partial_top_p"};
            auto write_file = [](const std::filesystem::path& p, std::string_view body) {
                std::ofstream out(p, std::ios::binary);
                out.write(body.data(), static_cast<std::streamsize>(body.size()));
            };
            write_file(hf_partial.dir / "tokenizer.json", R"({
                "version":"1.0",
                "added_tokens":[{"id":0,"content":"<|begin_of_text|>","special":true},{"id":1,"content":"<|eot_id|>","special":true}],
                "model":{"type":"BPE","vocab":{"<|begin_of_text|>":0,"<|eot_id|>":1,"hi":2},"merges":[]}
            })");
            write_file(hf_partial.dir / "config.json", R"({"model_type":"custom_unseen_llm","eos_token_id":1})");
            write_file(hf_partial.dir / "generation_config.json", R"({"top_p":0.91})");
            BpeTokenizer tok;
            std::string err;
            check(tok.load_from_json((hf_partial.dir / "tokenizer.json").string(), &err), "HF partial fixture loads");
            SamplingParams s;
            const auto res = apply_sampling_defaults(s, {}, {}, tok.sampling_defaults());
            check(std::abs(s.temperature - 0.7f) < 1e-4f && std::abs(s.top_p - 0.91f) < 1e-4f &&
                  s.top_k == 40 && res.source == "model_metadata",
                  "HF generation_config.json with top_p only resolves non-greedy fallback");
        }
    }

    // 2. Multi-family native protocol, forced-tool, and reasoning edge cases (Gemma4, DeepSeek-V4, Llama3, Mistral, Phi, GLM).
    {
        // Gemma4: thinking + system + tools + parallel <|tool_call> + named forced tool + error tool_response.
        const auto gemma_tok = make_family_tok("gemma4", "gemma4", "<|turn>model\n",
            {"<pad>", "<bos>", "<turn|>", "<|turn>", "<|think|>", "<|channel>", "<channel|>",
             "<|tool>", "<tool|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>", "<|\"|>", "<eos>"});
        check(gemma_tok.is_end_of_generation(gemma_tok.token_id("<eos>")) &&
              gemma_tok.is_end_of_generation(gemma_tok.token_id("<turn|>")) &&
              gemma_tok.is_end_of_generation(gemma_tok.token_id("<|tool_response>")) &&
              !gemma_tok.is_end_of_generation(gemma_tok.token_id("<tool_call|>")) &&
              !gemma_tok.is_end_of_generation(gemma_tok.token_id("<tool_response|>")),
              "Gemma4 stops before tool results without cutting off parallel calls");
        const auto g4_req = parse(R"({
            "messages":[
                {"role":"system","content":"Be precise."},
                {"role":"user","content":"Check weather and time"},
                {"role":"assistant","content":null,"tool_calls":[
                    {"type":"function","id":"c1","function":{"name":"weather","arguments":"{\"city\":\"Paris, FR\"}"}},
                    {"type":"function","id":"c2","function":{"name":"clock","arguments":"{\"tz\":\"UTC\"}"}}
                ]},
                {"role":"tool","tool_call_id":"c1","content":"{\"temp\":21}"},
                {"role":"tool","tool_call_id":"c2","content":"12:00"}
            ],
            "tools":[
                {"type":"function","function":{"name":"weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}},
                {"type":"function","function":{"name":"clock","description":"Get time","parameters":{"type":"object","properties":{"tz":{"type":"string"}}}}}
            ],
            "enable_thinking":true
        })");
        const auto g4_prompt = render_prompt(g4_req, gemma_tok);
        check(g4_prompt.text.starts_with("<|turn>system\n<|think|>\nBe precise.") &&
              g4_prompt.text.find("<|tool>declaration:weather") != std::string::npos &&
              g4_prompt.text.find("<|tool_response>response:weather{temp:21}<tool_response|>"
                                  "<|tool_response>response:clock{value:<|\"|>12:00<|\"|>}<tool_response|>") != std::string::npos,
              "Gemma4 merges thinking tag, system prompt, tools, and consecutive tool responses");

        auto g4_image = g4_req;
        std::get<ToolResult>(g4_image.messages.back().content.front()).images.push_back({0, {}});
        try {
            (void)render_prompt(g4_image, gemma_tok);
            throw std::runtime_error("Gemma4 silently discarded a tool image");
        } catch (const std::invalid_argument&) {}

        auto g4_named = g4_req;
        g4_named.choice = Choice::named;
        g4_named.tool_name = "weather";
        const auto g4_named_prompt = render_prompt(g4_named, gemma_tok);
        check(!g4_named_prompt.open_thought &&
              g4_named_prompt.text.ends_with("<|tool_call>call:weather{"),
              "Gemma4 named tool_choice disables thinking and prefills call prefix");
        std::vector<ToolCall> g4_calls;
        ToolParser g4_named_parser(g4_named, g4_named_prompt, [](std::string_view) {},
                                   [&](ToolCall c) { g4_calls.push_back(std::move(c)); });
        g4_named_parser.push("city:<|\"|>Lyon, FR: 69000<|\"|>}<tool_call|>");
        g4_named_parser.finish();
        check(g4_calls.size() == 1 && g4_calls[0].name == "weather" &&
              g4_calls[0].arguments.at("city").as_string() == "Lyon, FR: 69000",
              "Gemma4 named forced-tool parser handles commas/colons inside <|\"> strings");

        // DeepSeek-V4: forced tool must NOT inject tool prefix into open <think>\n; disabling thinking enables forced prefix.
        const auto dsv4_tok = make_family_tok("deepseek_v4", "deepseek-v3",
            "{{ '<\xef\xbd\x9c" "User\xef\xbd\x9c><\xef\xbd\x9c" "Assistant\xef\xbd\x9c><think>' }}",
            {"<pad>", "<\xef\xbd\x9c" "begin\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>",
             "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>",
             "<\xef\xbd\x9c" "User\xef\xbd\x9c>", "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>",
             "<think>", "</think>",
             "<\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "begin\xef\xbd\x9c>",
             "<\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "end\xef\xbd\x9c>",
             "<\xef\xbd\x9c" "tool\xe2\x96\x81" "call\xe2\x96\x81" "begin\xef\xbd\x9c>",
             "<\xef\xbd\x9c" "tool\xe2\x96\x81" "call\xe2\x96\x81" "end\xef\xbd\x9c>",
             "<\xef\xbd\x9c" "tool\xe2\x96\x81" "sep\xef\xbd\x9c>"});
        const auto ds_req_open = parse(R"({
            "messages":[{"role":"user","content":"Run lookup"}],
            "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],
            "tool_choice":{"type":"function","function":{"name":"lookup"}}
        })");
        const auto ds_open_prompt = render_prompt(ds_req_open, dsv4_tok);
        check(ds_open_prompt.open_thought && ds_open_prompt.call_prefix.empty() &&
              ds_open_prompt.text.ends_with("<\xef\xbd\x9c" "Assistant\xef\xbd\x9c><think>\n"),
              "DeepSeek-V4 open thought never injects forced tool prefix inside <think>");
        const auto ds_req_off = parse(R"({
            "messages":[{"role":"user","content":"Run lookup"}],
            "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],
            "tool_choice":{"type":"function","function":{"name":"lookup"}},
            "enable_thinking":false
        })");
        const auto ds_off_prompt = render_prompt(ds_req_off, dsv4_tok);
        check(!ds_off_prompt.open_thought && !ds_off_prompt.call_prefix.empty() &&
              ds_off_prompt.text.find("<think>\n\n</think>\n<\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "begin\xef\xbd\x9c>") != std::string::npos,
              "DeepSeek-V4 with thinking explicitly disabled injects forced tool prefix after closed thought");
        std::vector<ToolCall> ds_calls;
        ToolParser ds_forced_parser(ds_req_off, ds_off_prompt, [](std::string_view) {},
                                    [&](ToolCall c) { ds_calls.push_back(std::move(c)); });
        ds_forced_parser.push("{\"id\":7}\n```<\xef\xbd\x9c" "tool\xe2\x96\x81" "call\xe2\x96\x81" "end\xef\xbd\x9c>"
                              "<\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "end\xef\xbd\x9c>");
        ds_forced_parser.finish();
        check(ds_calls.size() == 1 && ds_calls[0].name == "lookup" && ds_calls[0].arguments.at("id").as_int() == 7,
              "DeepSeek-V4 forced-tool continuation parses cleanly");

        // Llama3: Cutting Knowledge Date + tools_in_user_message + ipython tool replay + <|python_tag|> call.
        const auto llama3_tok = make_family_tok("llama", "llama-bpe",
            "<|start_header_id|> Cutting Knowledge Date: December 2023 tools_in_user_message",
            {"<pad>", "<|begin_of_text|>", "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>", "<|python_tag|>"});
        const auto l3_req = parse(R"({
            "messages":[
                {"role":"user","content":"Find docs"},
                {"role":"assistant","content":null,"tool_calls":[{"type":"function","id":"t1","function":{"name":"search","arguments":"{\"q\":\"kv\"}"}}]},
                {"role":"tool","tool_call_id":"t1","content":"line1\n\"ok\""}
            ],
            "tools":[{"type":"function","function":{"name":"search","description":"Search","parameters":{"type":"object"}}}]
        })");
        const auto l3_prompt = render_prompt(l3_req, llama3_tok);
        check(llama3_tok.chat_format() == ChatFormat::llama && l3_prompt.tool_syntax == ToolSyntax::llama_json &&
              l3_prompt.text.find("Environment: ipython\nCutting Knowledge Date: December 2023") != std::string::npos &&
              l3_prompt.text.find("<|start_header_id|>user<|end_header_id|>\n\nGiven the following functions") != std::string::npos &&
              l3_prompt.text.find("<|start_header_id|>ipython<|end_header_id|>\n\n\"line1\\n\\\"ok\\\"\"<|eot_id|>") != std::string::npos,
              "Llama3 injects Environment: ipython, places tools in user turn, and JSON-escapes ipython tool results");
        std::vector<ToolCall> l3_calls;
        ToolParser l3_parser(l3_req, l3_prompt, [](std::string_view) {}, [&](ToolCall c) { l3_calls.push_back(std::move(c)); });
        l3_parser.push("<|python_tag|>{\"name\":\"search\",\"parameters\":{\"q\":\"rope\"}}");
        l3_parser.finish();
        check(l3_calls.size() == 1 && l3_calls[0].name == "search" && l3_calls[0].arguments.at("q").as_string() == "rope",
              "Llama3 <|python_tag|> function call parses parameters cleanly");

        // Mistral: Devstral name[ARGS]{...} sequential calls + stringified JSON array arguments.
        const auto mis_tok = make_family_tok("mistral", "tekken", "[INST] [/INST] [TOOL_CALLS]",
            {"<pad>", "<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
             "[THINK]", "[/THINK]", "[TOOL_CALLS]"});
        {
            // Same function, non-lexical IDs, opposite completion order.
            auto parallel = parse(R"({"input":[
                {"role":"user","content":"Find both codes"},
                {"type":"function_call","name":"lookup","call_id":"z","arguments":"{\"city\":\"Paris\"}"},
                {"type":"function_call","name":"lookup","call_id":"a","arguments":"{\"city\":\"Tokyo\"}"},
                {"type":"function_call_output","call_id":"a","output":"JADE"},
                {"type":"function_call_output","call_id":"z","output":"COBALT"}
            ]})", Protocol::responses);
            // A reasoning item splits the assistant messages without resolving the first call.
            const auto split = parse(R"({"input":[
                {"role":"user","content":"Find both codes"},
                {"type":"function_call","name":"lookup","call_id":"z","arguments":"{\"city\":\"Paris\"}"},
                {"type":"reasoning","summary":[{"type":"summary_text","text":"Check Tokyo too"}]},
                {"type":"function_call","name":"lookup","call_id":"a","arguments":"{\"city\":\"Tokyo\"}"},
                {"type":"function_call_output","call_id":"a","output":"JADE"},
                {"type":"function_call_output","call_id":"z","output":"COBALT"}
            ]})", Protocol::responses);
            auto ordered = split;
            std::swap(ordered.messages.at(3), ordered.messages.at(4));
            auto serial = parallel;
            std::swap(serial.messages[2], serial.messages[3]);
            for (const auto* tok : {&gemma_tok, &dsv4_tok, &llama3_tok, &mis_tok}) {
                const auto replay = render_prompt(split, *tok).text;
                check(replay == render_prompt(ordered, *tok).text && replay.find("COBALT") < replay.find("JADE") &&
                      replay.find("JADE") != std::string::npos,
                      "Reasoning between calls lost the order of outstanding tool results");
                const auto text = render_prompt(parallel, *tok).text;
                check(text == render_prompt(serial, *tok).text && text.find("COBALT") < text.find("JADE") &&
                      text.find("JADE") != std::string::npos,
                      "Native tool results must follow call order regardless of completion order");
            }
            BpeTokenizer tok;
            tok.init_byte_fallback();
            auto& second = std::get<ToolResult>(parallel.messages[2].content.front());
            auto& first = std::get<ToolResult>(parallel.messages[3].content.front());
            second.images.push_back({0, {}});
            first.images.push_back({0, {}});
            const auto rendered = render_prompt(parallel, tok);
            check(rendered.images == std::vector<const Image*>{&first.images[0].image, &second.images[0].image},
                  "Parallel result images must move with their corresponding tool text");
            parallel.messages.insert(parallel.messages.begin() + 3, Message{Role::user, {std::string("intervening")}});
            const auto separated = render_prompt(parallel, tok);
            check(separated.text.find("JADE") < separated.text.find("intervening") &&
                  separated.text.find("intervening") < separated.text.find("COBALT"),
                  "Tool results must not be reordered across user text");
        }
        const auto mis_req = parse(R"({
            "messages":[{"role":"user","content":"Do two calls"}],
            "tools":[
                {"type":"function","function":{"name":"alpha","parameters":{"type":"object"}}},
                {"type":"function","function":{"name":"beta","parameters":{"type":"object"}}}
            ]
        })");
        const auto mis_prompt = render_prompt(mis_req, mis_tok);
        std::vector<ToolCall> mis_calls;
        ToolParser mis_parser(mis_req, mis_prompt, [](std::string_view) {}, [&](ToolCall c) { mis_calls.push_back(std::move(c)); });
        mis_parser.push("[TOOL_CALLS]alpha[ARGS]{\"x\":1}[TOOL_CALLS]beta[ARGS]{\"y\":\"two\"}");
        mis_parser.finish();
        check(mis_calls.size() == 2 && mis_calls[0].name == "alpha" && mis_calls[0].arguments.at("x").as_int() == 1 &&
              mis_calls[1].name == "beta" && mis_calls[1].arguments.at("y").as_string() == "two",
              "Mistral/Devstral sequential name[ARGS]{...} tool calls parse cleanly");

        auto single = mis_req;
        single.parallel_tool_calls = false;
        mis_calls.clear();
        ToolParser limited(single, mis_prompt, [](std::string_view) {}, [&](ToolCall c) { mis_calls.push_back(std::move(c)); });
        limited.push(R"([TOOL_CALLS][{"name":"unknown"},{"name":"alpha","arguments":{}},{"name":"beta","arguments":{}}])");
        limited.finish();
        check(limited.single_call_complete() && mis_calls.size() == 1 && mis_calls.front().name == "alpha",
              "Single-call mode selects only the first valid tool inside a batch");

        // A coding agent can include the protocol itself in a file or command argument.
        const std::string devstral = R"json([TOOL_CALLS]alpha[ARGS] {"x":{"code":"print(\"}[TOOL_CALLS]beta[ARGS]{}\")"}})json";
        for (size_t split = 0; split <= devstral.size(); ++split) {
            mis_calls.clear();
            std::string text;
            ToolParser streamed(single, mis_prompt, [&](std::string_view t) { text += t; },
                                [&](ToolCall c) { mis_calls.push_back(std::move(c)); });
            streamed.push(std::string_view(devstral).substr(0, split));
            if (split < devstral.size()) check(mis_calls.empty(), "Premature Devstral tool call");
            streamed.push(std::string_view(devstral).substr(split));
            check(streamed.single_call_complete() && mis_calls.size() == 1 && mis_calls[0].name == "alpha" &&
                  mis_calls[0].arguments.at("x").as_object().at("code").as_string() ==
                      R"code(print("}[TOOL_CALLS]beta[ARGS]{}"))code",
                  "Devstral call must complete at the closing brace without splitting quoted markers");
            streamed.finish();
            check(text.empty() && !streamed.truncated_call(), "Devstral argument leaked into assistant text");
        }
        mis_calls.clear();
        ToolParser partial(mis_req, mis_prompt, [](std::string_view) {},
                           [&](ToolCall c) { mis_calls.push_back(std::move(c)); });
        partial.push(R"([TOOL_CALLS]alpha[ARGS]{"x":1}[TOOL_CALLS]beta[ARGS]{"y":)");
        partial.finish();
        check(partial.truncated_call() && mis_calls.size() == 1 && mis_calls.front().name == "alpha",
              "A truncated Devstral argument must not be published or hidden by an earlier valid call");

        mis_calls.clear();
        std::string trailing;
        ToolParser mixed(mis_req, mis_prompt, [&](std::string_view t) { trailing += t; },
                         [&](ToolCall c) { mis_calls.push_back(std::move(c)); });
        const std::string formats =
            R"([TOOL_CALLS] {"name":"alpha","arguments":{"x":"[ARGS]"}}[TOOL_CALLS] [{"name":"beta","arguments":{"y":["]"]}}]done)";
        for (const char c : formats) mixed.push(std::string_view(&c, 1));
        mixed.finish();
        check(mis_calls.size() == 2 && mis_calls[0].arguments.at("x").as_string() == "[ARGS]" &&
              mis_calls[1].arguments.at("y").as_array().front().as_string() == "]" && trailing == "done",
              "Chunked Mistral object and array payloads must preserve quoted delimiters and trailing text");

        // Phi & GLM native summaries + GLM clear_thinking / observation role.
        const auto phi_tok = make_family_tok("phi3", "", "",
            {"<pad>", "<|endoftext|>", "<|end|>", "<|system|>", "<|user|>", "<|assistant|>"});
        const auto phi_summary = model_behavior_summary(phi_tok);
        check(phi_summary.at("chat_format").as_string() == "phi" &&
              phi_summary.at("template_kind").as_string() == "phi" &&
              std::abs(phi_summary.at("sampling_defaults").as_object().at("temperature").as_double() - 0.7) < 1e-4,
              "Phi model behavior summary reports phi format/kind and 0.7 temperature");

        const auto glm_tok = make_family_tok("glm4", "", "[gMASK]<sop><|user|><think></think>",
            {"<pad>", "[gMASK]", "<|endoftext|>", "<sop>", "<|user|>", "<|assistant|>", "<|observation|>", "<think>", "</think>"});
        const auto glm_req = parse(R"({
            "messages":[
                {"role":"user","content":"U1"},
                {"role":"assistant","reasoning_content":"OLD_GLM","content":"A1"},
                {"role":"user","content":"U2"}
            ],
            "chat_template_kwargs":{"clear_thinking":true},
            "enable_thinking":false
        })");
        const auto glm_prompt = render_prompt(glm_req, glm_tok);
        check(glm_tok.chat_format() == ChatFormat::glm &&
              glm_prompt.text.find("OLD_GLM") == std::string::npos &&
              glm_prompt.text.ends_with("<|assistant|>\n<think>\n\n</think>\n"),
              "GLM4 honors clear_thinking=true and closes thought when thinking is disabled");
    }

    // 3. Complex Jinja2 template edge cases across Gemma4, DeepSeek-V4, Llama3, Mistral, Phi, GLM.
    {
        // 3a. bos_token & eos_token in Jinja context resolve to literal special token strings (not empty).
        struct BosEosCase {
            const char *arch, *bos, *eos;
        };
        for (const auto& [arch, bos, eos] : std::array<BosEosCase, 4>{{
                 {"llama", "<|begin_of_text|>", "<|eot_id|>"},
                 {"mistral", "<s>", "</s>"},
                 {"deepseek_v4", "<\xef\xbd\x9c" "begin\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>",
                                 "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>"},
                 {"gemma4", "<bos>", "<turn|>"},
             }}) {
            auto tok = make_family_tok(arch, "", "", {"<pad>", bos, eos});
            TestTempDirectory jdir{"jinja_bos_eos"};
            const auto jpath = jdir.dir / "bos_eos.jinja";
            {
                std::ofstream jf(jpath, std::ios::binary);
                jf << "{{ bos_token }}{%- for m in messages -%}[{{ m.role }}:{{ m.content }}]{{ eos_token }}{%- endfor -%}";
            }
            std::string err;
            check(tok.set_chat_template_override(jpath.string(), true, &err), "Set bos/eos Jinja override");
            const auto req = parse(R"({"messages":[{"role":"user","content":"ping"}]})");
            const auto rendered = render_prompt(req, tok);
            check(rendered.text == std::string(bos) + "[user:ping]" + eos,
                  "Jinja context exposes literal bos_token and eos_token strings");
        }

        {
            auto tok = make_family_tok("custom", "", "", {"<pad>", "<bos>", "<eos>"});
            TestTempDirectory jdir{"jinja_images"};
            const auto path = jdir.dir / "images.jinja";
            auto use_template = [&](const char* tmpl) {
                std::ofstream(path, std::ios::binary) << tmpl;
                std::string err;
                check(tok.set_chat_template_override(path.string(), true, &err), "Set image Jinja override");
            };
            use_template("{% for m in messages %}{{ m.content }}|{% endfor %}");
            const Image preset[] = {{1, 1, {255, 0, 0}}};
            AgentRequest req;
            req.messages.push_back({Role::system, {std::string("<image>[image:0]")}});
            req.messages.push_back({Role::user, {std::string("x"), Image{}, std::string("y")}});
            ToolResult result{"id", "snapshot", "ab", true};
            result.images.push_back({1, {}});
            req.messages.push_back({Role::tool, {result}});
            const auto rendered = render_prompt(req, tok, preset);
            check(rendered.text == "<image>[image:0]|<image>x<image>y|Tool error: a<image>b|" &&
                  rendered.image_offsets == std::vector<size_t>{17, 25, 47} &&
                  rendered.images == std::vector<const Image*>{preset, &std::get<Image>(req.messages[1].content[1]),
                      &std::get<ToolResult>(req.messages[2].content[0]).images[0].image},
                  "Jinja keeps preset, user and tool images distinct from literal markers");
            auto reject = [&] {
                try { (void)render_prompt(req, tok, preset); }
                catch (const std::invalid_argument&) { return; }
                throw std::runtime_error("Lost, duplicated or reordered Jinja image");
            };
            for (const auto* tmpl : {"{{ messages[0].content }}",
                     "{% for m in messages %}{{ m.content }}{{ m.content }}{% endfor %}",
                     "{{ messages[2].content }}{{ messages[1].content }}"}) {
                use_template(tmpl);
                reject();
            }
            req.messages.resize(1);
            reject();
        }

        // 3b. Custom Jinja templates opening Gemma4/Mistral/Harmony/DeepSeek thoughts set reasoning_template & think_close_id.
        struct JinjaThoughtCase {
            const char* close_tok;
            const char* open_tag;
            const char* model_out;
            ReasoningTemplate expected_tmpl;
        };
        for (const auto& tc : std::array<JinjaThoughtCase, 4>{{
                 {"<channel|>", "<|channel>thought\n", "pondering<channel|>final4", ReasoningTemplate::gemma4},
                 {"[/THINK]", "[THINK]", "steps[/THINK]doneM", ReasoningTemplate::mistral},
                 {"<|end|>", "<|channel|>analysis<|message|>", "analyze<|end|>ansH", ReasoningTemplate::harmony},
                 {"</think>", "<think>\n", "reason</think>ansD", ReasoningTemplate::generic},
             }}) {
            auto tok = make_family_tok("custom", "", "", {"<pad>", "<bos>", "<eos>", tc.close_tok});
            TestTempDirectory jdir{"jinja_thought"};
            const auto jpath = jdir.dir / "thought.jinja";
            {
                std::ofstream jf(jpath, std::ios::binary);
                jf << "{%- for m in messages -%}{{ m.content }}{%- endfor -%}" << tc.open_tag;
            }
            std::string err;
            check(tok.set_chat_template_override(jpath.string(), true, &err), "Set thought Jinja override");
            const auto req = parse(R"({"messages":[{"role":"user","content":"Q"}]})");
            const auto prompt = render_prompt(req, tok);
            check(prompt.open_thought && prompt.thinking_enabled &&
                  prompt.reasoning_template == tc.expected_tmpl &&
                  prompt.think_close_id == tok.token_id(tc.close_tok),
                  "Jinja thought opening tag sets matching reasoning_template and think_close_id");
            std::string thought, answer;
            ToolParser parser(req, prompt, [&](std::string_view s) { answer += s; }, [](ToolCall) {},
                              [&](std::string_view s) { thought += s; });
            for (char c : std::string_view(tc.model_out)) parser.push(std::string_view(&c, 1));
            parser.finish();
            check(!thought.empty() && !answer.empty() && !parser.in_thought(),
                  "ToolParser cleanly closes Jinja-opened thought on family-specific delimiter");
        }

        // 3c. Anthropic multi-tool_result in a single user message expands into distinct tool messages for Jinja.
        {
            auto tok = make_family_tok("custom", "", "", {"<pad>", "<bos>", "<eos>"});
            TestTempDirectory jdir{"jinja_multi_tool"};
            const auto jpath = jdir.dir / "multi_tool.jinja";
            {
                std::ofstream jf(jpath, std::ios::binary);
                jf << "{%- for m in messages -%}"
                      "[{{ m.role }}"
                      "{%- if m.tool_call_id is defined %}:{{ m.tool_call_id }}:{{ m.name|default('') }}{% endif -%}"
                      "={{ m.content }}]"
                      "{%- endfor -%}";
            }
            std::string err;
            check(tok.set_chat_template_override(jpath.string(), true, &err), "Set multi-tool Jinja override");
            const auto req = parse(R"({
                "messages":[
                    {"role":"user","content":"run two"},
                    {"role":"assistant","content":[
                        {"type":"tool_use","id":"id1","name":"f1","input":{}},
                        {"type":"tool_use","id":"id2","name":"f2","input":{}}
                    ]},
                    {"role":"user","content":[
                        {"type":"tool_result","tool_use_id":"id1","content":"r1"},
                        {"type":"tool_result","tool_use_id":"id2","content":"r2","is_error":true},
                        {"type":"text","text":"follow-up"}
                    ]}
                ]
            })", Protocol::messages);
            const auto rendered = render_prompt(req, tok);
            check(rendered.text.find("[tool:id1:f1=r1][tool:id2:f2=Tool error: r2][user=follow-up]") != std::string::npos,
                  "Anthropic multi-tool_result user message expands into separate tool entries in Jinja context");
        }

        // 3d. Gemma4-style recursive macro + items + sort + extra_template_kwargs.
        {
            const std::string gemma_macro_tmpl = R"jinja(
{%- macro fmt_val(v) -%}
{%- if v is string -%}<|"|>{{ v }}<|"|>
{%- elif v is mapping -%}{
{%- for k, val in v | items -%}
{%- if not loop.first %},{% endif -%}{{ k }}:{{ fmt_val(val) }}
{%- endfor -%}}
{%- elif v is sequence -%}[
{%- for item in v -%}
{%- if not loop.first %},{% endif -%}{{ fmt_val(item) }}
{%- endfor -%}]
{%- else -%}{{ v | tojson }}
{%- endif -%}
{%- endmacro -%}
{{- tag_prefix|default('') -}}
{%- for t in tools -%}
declaration:{{ t.function.name }}{{ fmt_val(t.function.parameters) }}
{%- endfor -%}
)jinja";
            auto tok = make_family_tok("gemma4", "gemma4", "", {"<pad>", "<bos>", "<turn|>"});
            TestTempDirectory jdir{"jinja_gemma_macro"};
            const auto jpath = jdir.dir / "gemma_macro.jinja";
            {
                std::ofstream jf(jpath, std::ios::binary);
                jf << gemma_macro_tmpl;
            }
            std::string err;
            check(tok.set_chat_template_override(jpath.string(), true, &err), "Set Gemma macro Jinja override");
            const auto req = parse(R"({
                "messages":[{"role":"user","content":"go"}],
                "tools":[{"type":"function","function":{"name":"calc","parameters":{"type":"object","required":["a","b"]}}}],
                "chat_template_kwargs":{"tag_prefix":"<|tool>"}
            })");
            const auto rendered = render_prompt(req, tok);
            check(rendered.text == "<|tool>declaration:calc{required:[<|\"|>a<|\"|>,<|\"|>b<|\"|>],type:<|\"|>object<|\"|>}",
                  "Recursive Jinja macro formats nested schema objects, arrays, and extra_template_kwargs");
        }

        // 3e. DeepSeek-V4 / GLM-style last_user_idx namespace + clear_thinking + generation block + tojson.
        {
            const std::string ds_glm_tmpl = R"jinja(
{%- set ns = namespace(last_user=-1) -%}
{%- for m in messages -%}
{%- if m.role == 'user' -%}{%- set ns.last_user = loop.index0 -%}{%- endif -%}
{%- endfor -%}
{%- for m in messages -%}
{%- if m.role == 'assistant' -%}
{%- generation -%}
{%- if m.reasoning_content is defined and (not clear_thinking|default(false) or loop.index0 > ns.last_user) -%}
<think>{{ m.reasoning_content }}</think>
{%- endif -%}
{{ m.content }}
{%- if m.tool_calls is defined -%}
{%- for tc in m.tool_calls -%}[CALL:{{ tc.function.name }}={{ tc.function.arguments | tojson }}]{%- endfor -%}
{%- endif -%}
{%- endgeneration -%}
{%- else -%}[{{ m.role }}:{{ m.content }}]{%- endif -%}
{%- endfor -%}
)jinja";
            const JsonObject ctx{
                {"messages", JsonArray{
                    JsonObject{{"role", "user"}, {"content", "u1"}},
                    JsonObject{{"role", "assistant"}, {"reasoning_content", "old"}, {"content", "a1"}},
                    JsonObject{{"role", "user"}, {"content", "u2"}},
                    JsonObject{{"role", "assistant"}, {"reasoning_content", "new"}, {"content", "a2"},
                               {"tool_calls", JsonArray{JsonObject{{"function", JsonObject{{"name", "fn"}, {"arguments", JsonObject{{"k", 1}}}}}}}}}
                }},
                {"clear_thinking", true},
            };
            const auto out = render_jinja_template(ds_glm_tmpl, ctx);
            check(out == "[user:u1]a1[user:u2]<think>new</think>a2[CALL:fn={\"k\": 1}]",
                  "DeepSeek/GLM Jinja template strips old reasoning, keeps post-last-user reasoning, and handles generation+tojson");
        }

        {
            const JsonObject ctx{{"args", JsonObject{{"cities", JsonArray{"深圳", "a,b:c"}}, {"ok", true}}}};
            const auto compact = R"({"cities":["深圳","a,b:c"],"ok":true})";
            check(render_jinja_template("{{ args | tojson }}", ctx) == R"({"cities": ["深圳", "a,b:c"], "ok": true})",
                  "HF default JSON separators must preserve Unicode and punctuation inside values");
            check(render_jinja_template("{{ args | tojson(separators=(',', ':')) }}", ctx) == compact &&
                  ctx.at("args").dump(0) == compact, "Explicit compact template and HTTP JSON");
            check(render_jinja_template("{{ args | tojson(false, 2) }}", ctx) == ctx.at("args").dump(2) &&
                  render_jinja_template("{{ [1, 2] | tojson(indent=0) }}", ctx) == "[\n1,\n2\n]",
                  "Jinja JSON indentation must distinguish zero from unspecified");
            bool rejected = false;
            try { (void)render_jinja_template("{{ args | tojson(indent=2147483647) }}", ctx); }
            catch (const JinjaError&) { rejected = true; }
            check(rejected, "Template JSON indentation must respect the output budget");
        }

        // 3f. Llama3/Mistral/Phi Jinja features: strftime_now, slice messages[1:], selectattr/rejectattr/map/join,
        //     block {% set %}, default(boolean=true), break/continue, and raise_exception error propagation.
        {
            const std::string complex_tmpl = R"jinja(
{%- set year = strftime_now('%Y') -%}
{%- set header -%}SYS:{{ messages[0].content if messages[0].role == 'system' else 'none' }}{%- endset -%}
{%- set rest = messages[1:] if messages[0].role == 'system' else messages -%}
{%- set users = rest | selectattr('role', 'equalto', 'user') | map(attribute='content') | join('+') -%}
{%- set non_sys = messages | rejectattr('role', 'equalto', 'system') | length -%}
{%- set ns = namespace(seen='') -%}
{%- for m in rest -%}
{%- if m.role == 'assistant' -%}{%- continue -%}{%- endif -%}
{%- set ns.seen = ns.seen ~ (m.content | default('empty', boolean=true)) ~ ',' -%}
{%- if m.content == 'stop' -%}{%- break -%}{%- endif -%}
{%- endfor -%}
{{ year|length }}|{{ header }}|{{ users }}|{{ non_sys }}|{{ ns.seen -}}
)jinja";
            const JsonObject ctx{
                {"messages", JsonArray{
                    JsonObject{{"role", "system"}, {"content", "S"}},
                    JsonObject{{"role", "user"}, {"content", ""}},
                    JsonObject{{"role", "assistant"}, {"content", "skip"}},
                    JsonObject{{"role", "user"}, {"content", "stop"}},
                    JsonObject{{"role", "user"}, {"content", "after"}},
                }}
            };
            const auto out = render_jinja_template(complex_tmpl, ctx);
            check(out == "4|SYS:S|+stop+after|4|empty,stop,",
                  "Complex Jinja covers strftime_now, block set, slice, selectattr/rejectattr/map/join, default(boolean), break/continue");

            auto err_tok = make_family_tok("custom", "", "", {"<pad>", "<bos>", "<eos>"});
            TestTempDirectory jdir{"jinja_raise"};
            const auto jpath = jdir.dir / "raise.jinja";
            {
                std::ofstream jf(jpath, std::ios::binary);
                jf << "{%- if messages[0].role != 'system' -%}{{ raise_exception('system required') }}{%- endif -%}";
            }
            std::string err;
            check(err_tok.set_chat_template_override(jpath.string(), true, &err), "Set raise_exception Jinja override");
            bool threw = false;
            try {
                (void)render_prompt(parse(R"({"messages":[{"role":"user","content":"hi"}]})"), err_tok);
            } catch (const std::invalid_argument& e) {
                threw = std::string_view(e.what()).find("system required") != std::string_view::npos;
            }
            check(threw, "Jinja raise_exception propagates cleanly as std::invalid_argument");
        }
    }

    std::cout << "  [PASS] Model behavior, partial sampling metadata, and 6-family Jinja edge cases\n";
}

void test_agent_reasoning() {
    using namespace agent;
    test_native_reasoning();
    auto check = [](bool ok, const char* label) {
        if (!ok) throw std::runtime_error(std::string("Agent reasoning: ") + label);
    };
    AgentRequest request;
    request.tools.push_back({"calc", "", {}});
    constexpr std::string_view thought = R"(plan <tool_call>{"name":"calc","arguments":{"hidden":true}}</tool_call>)";
    constexpr std::string_view call = R"(<tool_call>{"name":"calc","arguments":{"visible":true}}</tool_call>)";
    for (const auto partial : {"<thi", "<tool_cal"}) {
        std::string text;
        const AgentPrompt prompt;
        ToolParser parser(request, prompt, [&](std::string_view chunk) { text += chunk; },
            [&](ToolCall) { throw std::runtime_error("An incomplete delimiter is plain text"); });
        parser.push("answer ");
        parser.push(partial);
        check(text == "answer ", "partial plain-text delimiter held before EOF");
        parser.finish();
        check(text == std::string("answer ") + partial, "plain-text delimiter suffix flushed verbatim");
    }
    enum class Input { explicit_tags, open_thought, plain, empty_thought };
    for (const auto protocol : {Protocol::chat, Protocol::messages, Protocol::responses}) {
        for (const bool stream : {false, true}) {
            for (const auto input : {Input::explicit_tags, Input::open_thought, Input::plain, Input::empty_thought}) {
                const bool thinking = input == Input::explicit_tags || input == Input::open_thought;
                std::vector<std::pair<std::string, JsonValue>> frames;
                EventSink events;
                if (stream) events = [&](std::string_view event, std::string_view data) {
                    if (data != "[DONE]") frames.emplace_back(event, JsonValue::parse(std::string(data)));
                    return true;
                };
                AgentResponse response(protocol, "sample", "model", 0, false, std::move(events));
                response.start(10);
                const size_t initial_frames = frames.size();
                AgentPrompt prompt;
                prompt.open_thought = input == Input::open_thought;
                std::string parsed_thought;
                ToolParser parser(request, prompt, [&](std::string_view text) { response.text(text); },
                    [&](ToolCall tool) { response.call(std::move(tool)); },
                    [&](std::string_view text) { parsed_thought += text; response.thought(text); });
                if (input == Input::explicit_tags) {
                    parser.push("<th");
                    parser.push("ink>");
                }
                if (thinking) {
                    parser.push(thought.substr(0, 5));
                    check(parsed_thought == thought.substr(0, 5) && (!stream || frames.size() > initial_frames),
                          "safe bytes streamed before the closing tag");
                    parser.push(thought.substr(5));
                    parser.push("</thi");
                    check(parsed_thought == thought && !response.result().has_calls(),
                          "partial delimiter held and inner tool ignored");
                    parser.push("nk>");
                } else if (input == Input::empty_thought) parser.push("<think></think>");
                parser.push("answer");
                parser.push(call);
                parser.finish();
                response.finish(Finish::stop, 5);
                check(parsed_thought == (thinking ? thought : ""), "isolated thought text");
                const auto& blocks = response.result().output;
                const size_t first_text = thinking ? 1 : 0;
                check(blocks.size() == first_text + 2 && std::get<std::string>(blocks[first_text]) == "answer" &&
                      std::get<ToolCall>(blocks.back()).arguments.contains("visible"), "clean text and one real tool");

                const auto body = response.body();
                const auto& obj = body.as_object();
                std::string item_id;
                if (protocol == Protocol::chat) {
                    const auto& message = obj.at("choices").as_array()[0].as_object().at("message").as_object();
                    check(message.at("content").as_string() == "answer" && message.at("tool_calls").as_array().size() == 1 &&
                          message.contains("reasoning_content") == thinking &&
                          (!thinking || message.at("reasoning_content").as_string() == thought), "Chat message");
                } else {
                    const auto& items = obj.at(protocol == Protocol::messages ? "content" : "output").as_array();
                    const bool anthropic = protocol == Protocol::messages;
                    check(items.size() == first_text + 2 && items[first_text].as_object().at("type").as_string() ==
                          (anthropic ? "text" : "message") && items.back().as_object().at("type").as_string() ==
                          (anthropic ? "tool_use" : "function_call"), "answer and tool order");
                    if (thinking) {
                        const auto& reason = items[0].as_object();
                        if (anthropic) {
                            check(reason.at("type").as_string() == "thinking" &&
                                  reason.at("thinking").as_string() == thought, "Messages thinking block");
                        } else {
                            const auto& part = reason.at("content").as_array()[0].as_object();
                            item_id = reason.at("id").as_string();
                            check(reason.at("type").as_string() == "reasoning" && part.at("type").as_string() ==
                                  "reasoning_text" && part.at("text").as_string() == thought, "Responses reasoning item");
                        }
                    }
                }
                if (!stream) continue;
                std::string streamed_thought, streamed_text;
                std::vector<std::string> starts, stops;
                int reasoning_done = 0, tool_deltas = 0;
                for (const auto& [event, data] : frames) {
                    const auto& frame = data.as_object();
                    if (protocol == Protocol::chat) {
                        const auto& delta = frame.at("choices").as_array()[0].as_object().at("delta").as_object();
                        if (delta.contains("reasoning_content")) {
                            check(!delta.contains("content") && streamed_text.empty(), "Chat thought-only delta");
                            streamed_thought += delta.at("reasoning_content").as_string();
                        }
                        if (delta.contains("content")) streamed_text += delta.at("content").as_string();
                        tool_deltas += delta.contains("tool_calls");
                    } else if (protocol == Protocol::messages) {
                        if (event == "content_block_start") {
                            const auto& block = frame.at("content_block").as_object();
                            starts.push_back(block.at("type").as_string());
                            if (starts.back() == "thinking")
                                check(block.at("thinking").as_string().empty(), "Messages thinking starts empty");
                        } else if (event == "content_block_delta") {
                            const auto& delta = frame.at("delta").as_object();
                            if (delta.at("type").as_string() == "thinking_delta") {
                                check(frame.at("index").as_int() == 0 && stops.empty(), "Messages thinking delta index");
                                streamed_thought += delta.at("thinking").as_string();
                            }
                            if (delta.contains("text")) streamed_text += delta.at("text").as_string();
                            tool_deltas += delta.at("type").as_string() == "input_json_delta";
                        } else if (event == "content_block_stop") {
                            stops.push_back(starts.at(static_cast<size_t>(frame.at("index").as_int())));
                        }
                    } else {
                        if (event == "response.output_item.added" || event == "response.output_item.done") {
                            auto& order = event == "response.output_item.added" ? starts : stops;
                            order.push_back(frame.at("item").as_object().at("type").as_string());
                        } else if (event == "response.reasoning_text.delta" || event == "response.reasoning_text.done") {
                            check(frame.at("item_id").as_string() == item_id && frame.at("output_index").as_int() == 0 &&
                                  frame.at("content_index").as_int() == 0 && streamed_text.empty(), "Responses reasoning event indices");
                            if (event.ends_with(".delta")) streamed_thought += frame.at("delta").as_string();
                            else {
                                ++reasoning_done;
                                check(frame.at("text").as_string() == thought, "Responses final reasoning text");
                            }
                        } else if (event == "response.output_text.delta") streamed_text += frame.at("delta").as_string();
                        else if (event == "response.function_call_arguments.delta") ++tool_deltas;
                    }
                }
                check(streamed_thought == (thinking ? thought : "") && streamed_text == "answer" && tool_deltas == 1,
                      "stream keeps reasoning separate from answer and tools");
                if (protocol != Protocol::chat) {
                    const bool anthropic = protocol == Protocol::messages;
                    std::vector<std::string> expected;
                    if (thinking) expected.push_back(anthropic ? "thinking" : "reasoning");
                    expected.push_back(anthropic ? "text" : "message");
                    expected.push_back(anthropic ? "tool_use" : "function_call");
                    check(starts == expected && stops == expected && reasoning_done == (!anthropic && thinking ? 1 : 0),
                          "reasoning closes before subsequent output blocks");
                }
            }
        }
    }
    struct TokenizerFixture {
        std::string path = "test-agent-reasoning-qwen35.gguf";
        ~TokenizerFixture() { std::error_code ec; std::filesystem::remove(path, ec); }
    } tok_fixture;
    std::vector<std::string> vocab{"<pad>", "<bos>", "<|im_end|>", "<|im_start|>", "<think>", "</think>"};
    for (int b = 33; b <= 126; ++b) vocab.emplace_back(1, static_cast<char>(b));
    vocab.push_back("\xC4\xA0");
    vocab.push_back("\xC4\x8A");
    vocab.push_back("\xC4\x8A\xC4\x8A");
    struct ReplayCase {
        const char *pre, *tmpl, *suffix, *output;
        bool open;
    };
    for (const auto& sample : std::array<ReplayCase, 5>{{
        {"qwen35", "{% if enable_thinking is true %}{{- '<think>\\n' }}{% endif %}",
         "<|im_start|>assistant\n<think>\n", "Let me add.\n</think>\n\n4", true},
        {"qwen35", "{% if enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{% else %}{{- '<think>\\n' }}{% endif %}",
         "<|im_start|>assistant\n<think>\n", "Let me add.\n</think>\n\n4", true},
        {"qwen2", "{% if enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{% endif %}",
         "<|im_start|>assistant\n", "<think>\nLet me add.\n</think>\n\n4", false},
        {"qwen4", "<|im_start|>assistant\n<think>", "<|im_start|>assistant\n<think>", "Let me add.</think>4", true},
        {"gemma4", "<|turn>model\n", "<|turn>model\n", "<|channel>thought\nLet me add.\n<channel|>4", false}
    }}) {
        const auto tokenizer = reasoning_tokenizer(sample.pre, sample.tmpl);
        const auto turn1_req = parse_request(JsonValue::parse(
            R"({"messages":[{"role":"user","content":"2+2?"}],"enable_thinking":true})").as_object(), Protocol::chat);
        const auto turn1_prompt = render_prompt(turn1_req, tokenizer);
        check(turn1_prompt.open_thought == sample.open && turn1_prompt.text.ends_with(sample.suffix),
              "Template-specific thought prefill");
        const std::string generated_raw = sample.output;
        auto turn1_tokens = tokenizer.encode(turn1_prompt.text, false);
        const auto output_tokens = tokenizer.encode(generated_raw, false);
        turn1_tokens.insert(turn1_tokens.end(), output_tokens.begin(), output_tokens.end());

        for (const auto protocol : {Protocol::chat, Protocol::responses, Protocol::messages}) {
            AgentResponse resp(protocol, "r1", "model", 0, false);
            resp.start(static_cast<int>(turn1_tokens.size()));
            ToolParser parser(turn1_req, turn1_prompt,
                [&](std::string_view t) { resp.text(t); },
                [&](ToolCall c) { resp.call(std::move(c)); },
                [&](std::string_view t) { resp.thought(t); });
            for (const auto c : generated_raw) parser.push(std::string_view(&c, 1));
            parser.finish();
            resp.finish(Finish::stop, 8);
            const auto body = resp.body().as_object();

            JsonObject turn2_obj;
            if (protocol == Protocol::chat) {
                const auto& msg = body.at("choices").as_array()[0].as_object().at("message").as_object();
                turn2_obj = JsonObject{{"messages", JsonArray{
                    JsonObject{{"role", "user"}, {"content", "2+2?"}},
                    msg,
                    JsonObject{{"role", "user"}, {"content", "+3?"}}
                }}};
            } else if (protocol == Protocol::responses) {
                JsonArray input{JsonObject{{"role", "user"}, {"content", "2+2?"}}};
                for (const auto& item : body.at("output").as_array()) input.push_back(item);
                input.push_back(JsonObject{{"role", "user"}, {"content", "+3?"}});
                turn2_obj = JsonObject{{"input", std::move(input)}};
            } else {
                turn2_obj = JsonObject{{"messages", JsonArray{
                    JsonObject{{"role", "user"}, {"content", "2+2?"}},
                    JsonObject{{"role", "assistant"}, {"content", body.at("content")}},
                    JsonObject{{"role", "user"}, {"content", "+3?"}}
                }}};
            }
            turn2_obj["enable_thinking"] = true;
            const auto turn2_req = parse_request(turn2_obj, protocol);
            const auto turn2_prompt = render_prompt(turn2_req, tokenizer);
            const auto turn2_tokens = tokenizer.encode(turn2_prompt.text, false);
            check(turn2_prompt.text.starts_with(turn1_prompt.text + generated_raw) &&
                  turn2_tokens.size() > turn1_tokens.size() &&
                  std::equal(turn1_tokens.begin(), turn1_tokens.end(), turn2_tokens.begin()),
                  "Turn 2 replayed prompt must match Turn 1 token sequence prefix identically");
        }
    }

    // Protocol parsing for thinking toggle & budget across all 3 protocols.
    {
        auto parse = [](const char* json, Protocol protocol) {
            return parse_request(JsonValue::parse(json).as_object(), protocol);
        };
        auto check_mode = [&](const char* json, Protocol protocol, ThinkingMode mode, int budget, const char* label) {
            const auto req = parse(json, protocol);
            if (req.generation.thinking_mode != mode || req.generation.thinking_budget != budget) {
                throw std::runtime_error(std::string("Thinking parsing mismatch: ") + label);
            }
        };
        auto check_rejected = [&](const char* json, Protocol protocol, const char* label) {
            bool bad = false;
            try { (void)parse(json, protocol); }
            catch (const std::invalid_argument&) { bad = true; }
            if (!bad) throw std::runtime_error(std::string("Expected invalid_argument: ") + label);
        };

        const char* chat_base = R"("messages":[{"role":"user","content":"hi"}])";
        auto chat_json = [&](const std::string& extra) {
            return std::string("{") + chat_base + (extra.empty() ? "" : "," + extra) + "}";
        };
        check_mode(chat_json("").c_str(), Protocol::chat, ThinkingMode::auto_default, 0, "chat default");
        check_mode(chat_json(R"("reasoning_effort":null,"thinking_budget":null,"enable_thinking":null,"chat_template_kwargs":null,"reasoning":null)").c_str(),
                   Protocol::chat, ThinkingMode::auto_default, 0, "chat null fields ignored");
        check_mode(chat_json(R"("reasoning_effort":"none")").c_str(), Protocol::chat, ThinkingMode::disabled, 0, "chat effort none");
        check_mode(chat_json(R"("reasoning_effort":"off")").c_str(), Protocol::chat, ThinkingMode::disabled, 0, "chat effort off");
        check_mode(chat_json(R"("reasoning_effort":"minimal")").c_str(), Protocol::chat, ThinkingMode::enabled, 0, "chat effort minimal");
        check_mode(chat_json(R"("reasoning_effort":"low")").c_str(), Protocol::chat, ThinkingMode::enabled, 0, "chat effort low");
        check_mode(chat_json(R"("reasoning_effort":"medium")").c_str(), Protocol::chat, ThinkingMode::enabled, 0, "chat effort medium");
        check_mode(chat_json(R"("reasoning_effort":"high")").c_str(), Protocol::chat, ThinkingMode::enabled, 0, "chat effort high");
        check_mode(chat_json(R"("reasoning_effort":"xhigh")").c_str(), Protocol::chat, ThinkingMode::enabled, 0, "chat effort xhigh");
        check_mode(chat_json(R"("reasoning_effort":"max")").c_str(), Protocol::chat, ThinkingMode::enabled, 0, "chat effort max");
        check_mode(chat_json(R"("enable_thinking":false)").c_str(), Protocol::chat, ThinkingMode::disabled, 0, "chat enable_thinking false");
        check_mode(chat_json(R"("enable_thinking":true)").c_str(), Protocol::chat, ThinkingMode::enabled, 0, "chat enable_thinking true");
        check_mode(chat_json(R"("chat_template_kwargs":{"enable_thinking":false})").c_str(), Protocol::chat, ThinkingMode::disabled, 0, "chat kwargs false");
        check_mode(chat_json(R"("chat_template_kwargs":{"enable_thinking":true})").c_str(), Protocol::chat, ThinkingMode::enabled, 0, "chat kwargs true");
        check_mode(chat_json(R"("reasoning":{"effort":"low"})").c_str(), Protocol::chat, ThinkingMode::enabled, 0, "chat reasoning.effort low");
        check_mode(chat_json(R"("reasoning":{"enabled":false})").c_str(), Protocol::chat, ThinkingMode::disabled, 0, "chat reasoning.enabled false");
        check_mode(chat_json(R"("reasoning":{"effort":"high","enabled":false})").c_str(), Protocol::chat, ThinkingMode::disabled, 0, "chat reasoning disable overrides effort");
        check_mode(chat_json(R"("thinking_budget":512)").c_str(), Protocol::chat, ThinkingMode::enabled, 512, "chat thinking_budget");
        check_mode(chat_json(R"("thinking_token_budget":768)").c_str(), Protocol::chat, ThinkingMode::enabled, 768, "chat thinking_token_budget");
        check_mode(chat_json(R"("thinking_budget_tokens":1536)").c_str(), Protocol::chat, ThinkingMode::enabled, 1536, "chat thinking_budget_tokens");
        check_mode(chat_json(R"("thinking_budget":0)").c_str(), Protocol::chat, ThinkingMode::disabled, 0, "chat thinking_budget 0");
        check_mode(chat_json(R"("enable_thinking":true,"thinking_budget":640)").c_str(), Protocol::chat, ThinkingMode::enabled, 640, "chat enable_thinking + budget");
        check_mode(chat_json(R"("reasoning_effort":"low","thinking_budget":2048)").c_str(), Protocol::chat, ThinkingMode::enabled, 2048, "chat explicit budget overrides effort");
        check_rejected(chat_json(R"("reasoning_effort":"bogus")").c_str(), Protocol::chat, "chat invalid reasoning_effort");
        check_rejected(chat_json(R"("thinking_budget":-1)").c_str(), Protocol::chat, "chat negative budget");

        check_mode(R"({"input":"hi","reasoning":{"effort":"medium","summary":"auto"}})",
                   Protocol::responses, ThinkingMode::enabled, 0, "responses reasoning effort medium");
        check_mode(R"({"input":"hi","reasoning":{"effort":"none"}})",
                   Protocol::responses, ThinkingMode::disabled, 0, "responses reasoning effort none");
        check_mode(R"({"input":"hi","reasoning":{"budget_tokens":900}})",
                   Protocol::responses, ThinkingMode::enabled, 900, "responses reasoning budget_tokens");
        check_mode(R"({"input":"hi","reasoning":{"effort":"high","budget_tokens":320}})",
                   Protocol::responses, ThinkingMode::enabled, 320, "responses reasoning budget overrides effort");
        check_mode(R"({"input":"hi","reasoning":{"budget_tokens":0}})",
                   Protocol::responses, ThinkingMode::disabled, 0, "responses reasoning budget 0");
        check_rejected(R"({"input":"hi","reasoning":"low"})", Protocol::responses, "responses non-object reasoning");

        check_mode(R"({"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"disabled"}})",
                   Protocol::messages, ThinkingMode::disabled, 0, "messages disabled");
        check_mode(R"({"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"enabled"}})",
                   Protocol::messages, ThinkingMode::enabled, 0, "messages enabled unlimited");
        check_mode(R"({"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"enabled","budget_tokens":1800}})",
                   Protocol::messages, ThinkingMode::enabled, 1800, "messages enabled budget");
        check_mode(R"({"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"adaptive"}})",
                   Protocol::messages, ThinkingMode::enabled, 0, "messages adaptive");
        check_mode(R"({"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"adaptive","budget_tokens":2400}})",
                   Protocol::messages, ThinkingMode::enabled, 2400, "messages adaptive budget");
        check_rejected(R"({"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"invalid"}})",
                       Protocol::messages, "messages invalid thinking type");

        // Disabled thinking closes Qwen3.5/Bonsai <think>\n cleanly and leaves non-thinking templates untouched.
        const std::map<std::string, GgufMetaValue> qwen_meta{
            {"general.architecture", std::string("qwen35")},
            {"tokenizer.ggml.model", std::string("gpt2")},
            {"tokenizer.ggml.pre", std::string("qwen35")},
            {"tokenizer.ggml.tokens", vocab},
            {"tokenizer.ggml.bos_token_id", uint32_t{1}},
            {"tokenizer.ggml.eos_token_id", uint32_t{2}},
            {"tokenizer.chat_template", std::string("{{ '<|im_start|><|im_end|>' }}{% if enable_thinking is true %}{{- '<think>\\n' }}{% endif %}")}
        };
        const std::map<std::string, GgufMetaValue> plain_chatml_meta{
            {"general.architecture", std::string("qwen2")},
            {"tokenizer.ggml.model", std::string("gpt2")},
            {"tokenizer.ggml.pre", std::string("qwen2")},
            {"tokenizer.ggml.tokens", vocab},
            {"tokenizer.ggml.bos_token_id", uint32_t{1}},
            {"tokenizer.ggml.eos_token_id", uint32_t{2}},
            {"tokenizer.chat_template", std::string("{{ '<|im_start|><|im_end|>' }}")}
        };
        std::string err;
        BpeTokenizer qwen_tok, plain_tok;
        {
            GgufFile gguf_q;
            if (!GgufFile::write_v3(tok_fixture.path, qwen_meta, {}, &err) ||
                !gguf_q.load(tok_fixture.path, &err) || !qwen_tok.load_from_gguf(gguf_q))
                throw std::runtime_error("Qwen3.5 thinking disable fixture failed: " + err);
        }
        {
            GgufFile gguf_p;
            if (!GgufFile::write_v3(tok_fixture.path, plain_chatml_meta, {}, &err) ||
                !gguf_p.load(tok_fixture.path, &err) || !plain_tok.load_from_gguf(gguf_p))
                throw std::runtime_error("Plain ChatML fixture failed: " + err);
        }

        const auto disabled_req = parse(
            R"({"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"2+2?"}],
                "tools":[{"type":"function","function":{"name":"calc","parameters":{"type":"object"}}}],
                "reasoning_effort":"none"})",
            Protocol::chat);
        const auto qwen_disabled = render_prompt(disabled_req, qwen_tok);
        check(!qwen_disabled.open_thought && qwen_disabled.text.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
              "Disabled thinking must match the template's empty thought and two newlines");
        AgentResponse disabled_resp(Protocol::chat, "d1", "model", 0, false);
        disabled_resp.start(10);
        ToolParser disabled_parser(disabled_req, qwen_disabled,
            [&](std::string_view t) { disabled_resp.text(t); },
            [&](ToolCall c) { disabled_resp.call(std::move(c)); },
            [&](std::string_view t) { disabled_resp.thought(t); });
        disabled_parser.push("4");
        disabled_parser.finish();
        disabled_resp.finish(Finish::stop, 1);
        const auto dbody = disabled_resp.body().as_object();
        const auto& dmsg = dbody.at("choices").as_array()[0].as_object().at("message").as_object();
        check(!dmsg.contains("reasoning_content") && dmsg.at("content").as_string() == "4",
              "Disabled thinking puts direct answer in content with empty reasoning_content");

        const auto plain_default = render_prompt(parse(
            R"({"messages":[{"role":"user","content":"2+2?"}]})", Protocol::chat), plain_tok);
        const auto plain_disabled = render_prompt(disabled_req, plain_tok);
        check(!plain_disabled.open_thought && plain_disabled.text.find("</think>") == std::string::npos &&
              plain_default.text.ends_with("<|im_start|>assistant\n"),
              "Non-thinking templates must remain untouched when thinking is disabled");

        // system_prefix_chars aligns cleanly across Turn 1 and simulated /compact Turn 2.
        const auto compact_t1_req = parse(R"({
            "messages":[{"role":"system","content":"System instructions."},
                        {"role":"user","content":"Turn 1"},
                        {"role":"assistant","content":"Reply 1"},
                        {"role":"user","content":"Turn 2"}],
            "tools":[{"type":"function","function":{"name":"calc","parameters":{"type":"object"}}}]
        })", Protocol::chat);
        const auto compact_t2_req = parse(R"({
            "messages":[{"role":"system","content":"System instructions."},
                        {"role":"user","content":"Summary of turns.\nNew query"}],
            "tools":[{"type":"function","function":{"name":"calc","parameters":{"type":"object"}}}]
        })", Protocol::chat);
        const auto t1_prompt = render_prompt(compact_t1_req, qwen_tok);
        const auto t2_prompt = render_prompt(compact_t2_req, qwen_tok);
        check(t1_prompt.system_prefix_chars > 0 &&
              t1_prompt.system_prefix_chars == t2_prompt.system_prefix_chars &&
              t1_prompt.text.substr(0, t1_prompt.system_prefix_chars) ==
                  t2_prompt.text.substr(0, t2_prompt.system_prefix_chars) &&
              t1_prompt.text.substr(t1_prompt.system_prefix_chars).starts_with("<|im_start|>user\n"),
              "system_prefix_chars must anchor right after system+tools block before user turn");
        const auto t1_prefix_ids = qwen_tok.encode(t1_prompt.text.substr(0, t1_prompt.system_prefix_chars));
        const auto t1_all_ids = qwen_tok.encode(t1_prompt.text);
        const auto t2_all_ids = qwen_tok.encode(t2_prompt.text);
        check(!t1_prefix_ids.empty() && t1_prefix_ids.size() < t1_all_ids.size() &&
              t1_prefix_ids.size() < t2_all_ids.size() &&
              std::equal(t1_prefix_ids.begin(), t1_prefix_ids.end(), t1_all_ids.begin()) &&
              std::equal(t1_prefix_ids.begin(), t1_prefix_ids.end(), t2_all_ids.begin()),
              "Tokenized system+tools prefix must match identically across /compact");

        const auto no_sys = render_prompt(parse(R"({"messages":[{"role":"user","content":"hi"}]})", Protocol::chat),
                                          qwen_tok);
        check(no_sys.system_prefix_chars == 0, "Requests without system/tools must have system_prefix_chars == 0");
    }
    // Check fallback aliases (chat `reasoning`, responses `summary_text`), tool-only with null content, and no double-wrapping.
    for (const auto& [protocol, json] : std::vector<std::pair<Protocol, std::string>>{
        {Protocol::chat, R"({"messages":[{"role":"user","content":"q"},{"role":"assistant","reasoning":"r1","content":null,"tool_calls":[{"type":"function","id":"1","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"1","content":"ok"}]})"},
        {Protocol::responses, R"({"input":[{"role":"user","content":"q"},{"type":"reasoning","summary":[{"type":"summary_text","text":"r1"}]},{"type":"function_call","call_id":"1","name":"f","arguments":"{}"},{"type":"function_call_output","call_id":"1","output":"ok"}]})"},
        {Protocol::chat, R"({"messages":[{"role":"user","content":"q"},{"role":"assistant","reasoning_content":"r1","content":"<think>\nr1\n</think>\n\nok"}]})"},
        {Protocol::messages, R"({"messages":[{"role":"user","content":"q"},{"role":"assistant","content":[{"type":"thinking","thinking":"<think>\nr1\n</think>"},{"type":"text","text":"\n\nok"}]}]})"}
    }) {
        const auto req = parse_request(JsonValue::parse(json).as_object(), protocol);
        BpeTokenizer bt;
        bt.init_byte_fallback();
        const auto rendered = render_prompt(req, bt);
        const size_t first_open = rendered.text.find("<think>");
        const size_t second_open = first_open == std::string::npos ? std::string::npos : rendered.text.find("<think>", first_open + 7);
        check(first_open != std::string::npos && second_open == std::string::npos,
              "Replay must emit exactly one <think>...</think> block without double-wrapping");
    }

    // Parallel tool calls, tool_choice modes across all 3 protocols, and minor malformed JSON recovery.
    {
        for (const auto protocol : {Protocol::chat, Protocol::responses, Protocol::messages}) {
            const char* req_json =
                protocol == Protocol::chat ? R"({
                    "messages":[{"role":"user","content":"Read both"}],
                    "tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}},
                             {"type":"function","function":{"name":"list_dir","parameters":{"type":"object"}}}],
                    "tool_choice":"auto",
                    "stream_options":{"include_usage":true}
                })" :
                protocol == Protocol::responses ? R"({
                    "input":"Read both",
                    "tools":[{"type":"function","name":"read_file","parameters":{"type":"object"}},
                             {"type":"function","name":"list_dir","parameters":{"type":"object"}}],
                    "tool_choice":"required"
                })" : R"({
                    "messages":[{"role":"user","content":"Read both"}],
                    "tools":[{"name":"read_file","input_schema":{"type":"object"}},
                             {"name":"list_dir","input_schema":{"type":"object"}}],
                    "tool_choice":{"type":"any"}
                })";
            const auto req = parse_request(JsonValue::parse(req_json).as_object(), protocol);
            check(req.choice == (protocol == Protocol::chat ? Choice::automatic : Choice::required),
                  "tool_choice auto/required/any must map cleanly across protocols");
            std::vector<std::string> frames;
            AgentResponse resp(protocol, "parallel", "model", 0, true, [&](std::string_view, std::string_view data) {
                frames.emplace_back(data);
                return true;
            });
            resp.start(20, 15);
            if (protocol != Protocol::messages) resp.set_input_usage(20, 15);
            AgentPrompt prompt;
            ToolParser parser(req, prompt, [&](std::string_view t) { resp.text(t); },
                              [&](ToolCall c) { resp.call(std::move(c)); },
                              [&](std::string_view t) { resp.thought(t); });
            const std::string multi =
                "<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.cpp\",\"tags\":[1,2,],}}\n</tool_call>\n"
                "<tool_call>\n{\"name\":\"list_dir\",\"arguments\":{\"note\":\"line1\nline2,\n}\",}}\n</tool_call>";
            for (const char c : multi) parser.push(std::string_view(&c, 1));
            parser.finish();
            resp.finish(Finish::stop, 12, {}, {}, 4);
            const auto& out = resp.result().output;
            int call_count = 0;
            for (const auto& b : out) call_count += std::holds_alternative<ToolCall>(b);
            check(call_count == 2 && !parser.truncated_call(), "Parallel tool calls with trailing commas & unescaped newlines must both parse");
            const auto body = resp.body().as_object();
            if (protocol == Protocol::chat) {
                const auto& ch = body.at("choices").as_array()[0].as_object();
                const auto& tcs = ch.at("message").as_object().at("tool_calls").as_array();
                const auto& u = body.at("usage").as_object();
                check(ch.at("finish_reason").as_string() == "tool_calls" && tcs.size() == 2 &&
                      tcs[0].as_object().at("function").as_object().at("name").as_string() == "read_file" &&
                      tcs[1].as_object().at("function").as_object().at("name").as_string() == "list_dir" &&
                      u.at("completion_tokens_details").as_object().at("reasoning_tokens").as_int() == 4,
                      "Chat parallel tool_calls and reasoning_tokens usage");
                std::vector<int64_t> streamed_indices;
                for (const auto& f : frames) {
                    if (f == "[DONE]") continue;
                    const auto fo = JsonValue::parse(f).as_object();
                    if (!fo.at("choices").as_array().empty()) {
                        const auto& d = fo.at("choices").as_array()[0].as_object().at("delta").as_object();
                        if (d.contains("tool_calls")) {
                            streamed_indices.push_back(d.at("tool_calls").as_array()[0].as_object().at("index").as_int());
                        }
                    }
                }
                check(streamed_indices == std::vector<int64_t>{0, 1}, "Chat SSE parallel tool_calls indices 0, 1");
            } else if (protocol == Protocol::responses) {
                const auto& u = body.at("usage").as_object();
                check(body.at("status").as_string() == "completed" &&
                      u.at("output_tokens_details").as_object().at("reasoning_tokens").as_int() == 4,
                      "Responses parallel calls completed with real reasoning_tokens");
                int fc_done = 0;
                for (const auto& f : frames) {
                    const auto fo = JsonValue::parse(f).as_object();
                    if (fo.at("type").as_string() == "response.function_call_arguments.done") ++fc_done;
                }
                check(fc_done == 2, "Responses SSE parallel function_call_arguments.done events");
            } else {
                const auto& content = body.at("content").as_array();
                int tool_uses = 0;
                for (const auto& it : content) tool_uses += it.as_object().at("type").as_string() == "tool_use";
                check(tool_uses == 2 && body.at("stop_reason").as_string() == "tool_use",
                      "Messages parallel tool_use blocks and stop_reason");
                int tu_starts = 0;
                for (const auto& f : frames) {
                    const auto fo = JsonValue::parse(f).as_object();
                    if (fo.at("type").as_string() == "content_block_start" &&
                        fo.at("content_block").as_object().at("type").as_string() == "tool_use") ++tu_starts;
                }
                check(tu_starts == 2, "Messages SSE parallel tool_use starts");
            }
        }

        // tool_choice == none ignores <tool_call> tags cleanly without buffering or truncation.
        const auto none_req = parse_request(JsonValue::parse(R"({
            "messages":[{"role":"user","content":"explain"}],
            "tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}],
            "tool_choice":"none"
        })").as_object(), Protocol::chat);
        check(none_req.choice == Choice::none, "tool_choice none parsed");
        std::string plain_none;
        int none_calls = 0;
        ToolParser none_parser(none_req, {}, [&](std::string_view t) { plain_none += t; },
                               [&](ToolCall) { ++none_calls; });
        none_parser.push("<tool_call>{\"name\":\"read_file\"}");
        check(none_parser.truncated_call() == false && none_calls == 0 && plain_none.starts_with("<tool_call>"),
              "tool_choice=none must stream <tool_call> literally without holding or truncating");
        none_parser.finish();
        check(!none_parser.truncated_call() && none_calls == 0, "tool_choice=none finish clean");

        // Strict broken JSON inside <tool_call> fails cleanly as raw text (not a crash).
        const auto auto_req = parse_request(JsonValue::parse(R"({
            "messages":[{"role":"user","content":"call"}],
            "tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}]
        })").as_object(), Protocol::chat);
        std::string broken_text;
        int broken_calls = 0;
        ToolParser broken_parser(auto_req, {}, [&](std::string_view t) { broken_text += t; },
                                 [&](ToolCall) { ++broken_calls; });
        broken_parser.push("<tool_call>{\"name\":\"read_file\",\"arguments\":{unquoted}}</tool_call>");
        broken_parser.finish();
        check(broken_calls == 0 && !broken_parser.truncated_call() && broken_text.find("unquoted") != std::string::npos,
              "Irrecoverable malformed JSON inside closed <tool_call> must emit raw text cleanly");
    }
    test_model_behavior_and_jinja_edge_cases();
    std::cout << "[agent] Thinking tags, reasoning streaming and non-streaming for all three protocols passed\n";
}

#ifdef FUSIONRT_ENABLE_VULKAN
void test_vulkan_all_devices() {
    auto vk_devs = VkContext::enumerate_devices();
    std::cout << "[6/7] Testing Vulkan compute & CoopMat & Batched Layer across " << vk_devs.size() << " device(s)...\n";
    std::mt19937_64 rng(707);

    for (const auto& info : vk_devs) {
        std::cout << "  Device [" << info.device_index << "] " << info.name << " (" << info.device_type << ")\n";
        VkContext vk(info.device_index, 64, 64);

        // Test 1: Fused Pre-Norm + GEMV vs FP64
        int K = 256, N = 128;
        HostTensor hx = rand_f32({1, K}, rng, 0.4f);
        HostTensor hnw = rand_f32({K}, rng, 0.5f);
        HostTensor hw = rand_f32({N, K}, rng, 0.2f);
        std::vector<double> ref(static_cast<size_t>(N), 0.0);
        double ss = 0.0;
        for (int k = 0; k < K; ++k) ss += static_cast<double>(hx.data<float>()[k]) * hx.data<float>()[k];
        double inv = 1.0 / std::sqrt(ss / K + 1e-6);
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += (hx.data<float>()[k] * inv * hnw.data<float>()[k]) * hw.data<float>()[n * K + k];
            ref[static_cast<size_t>(n)] = acc;
        }
        Tensor dx = vk.upload(hx, false);
        Tensor dnw = vk.upload(hnw, false);
        Tensor dw = vk.upload(hw, false);
        Tensor dy = vk.scratch_arena().alloc_tensor({1, N}, DType::F32);
        vk_ops::fused_rmsnorm_gemv(vk, dx, dnw, dw, dy, 1, N, K, 1e-6f);
        HostTensor hy = vk.download(dy);
        expect_close(std::vector<float>(hy.data<float>(), hy.data<float>() + N), ref, 1e-4, 1e-4, "Vulkan fused_rmsnorm_gemv");

        // Test 2: Cooperative Matrix FP16 GEMM (64x64x64) if supported, else tiled FP32 fallback
        if (vk.info().coop_mat.supported && vk.info().coop_mat.fp16_in_fp32_acc) {
            int M = 64, GN = 64, GK = 64;
            HostTensor ha32 = rand_f32({M, GK}, rng, 0.2f);
            HostTensor hb32 = rand_f32({GK, GN}, rng, 0.2f);
            HostTensor ha16 = HostTensor::create({M, GK}, DType::F16);
            HostTensor hb16 = HostTensor::create({GK, GN}, DType::F16);
            convert_f32_to_f16(ha32.data<float>(), reinterpret_cast<uint16_t*>(ha16.storage.data()), M * GK);
            convert_f32_to_f16(hb32.data<float>(), reinterpret_cast<uint16_t*>(hb16.storage.data()), GK * GN);

            std::vector<double> cref(static_cast<size_t>(M * GN), 0.0);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < GN; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < GK; ++k) {
                        acc += static_cast<double>(fp16_to_fp32(reinterpret_cast<uint16_t*>(ha16.storage.data())[m * GK + k]))
                             * static_cast<double>(fp16_to_fp32(reinterpret_cast<uint16_t*>(hb16.storage.data())[k * GN + n]));
                    }
                    cref[static_cast<size_t>(m * GN + n)] = acc;
                }
            }
            Tensor va = vk.upload(ha16, false);
            Tensor vb = vk.upload(hb16, false);
            Tensor vc = vk.scratch_arena().alloc_tensor({M, GN}, DType::F32);
            vk_ops::gemm_auto(vk, va, vb, vc, M, GN, GK, true);
            HostTensor hvc = vk.download(vc);
            expect_close(std::vector<float>(hvc.data<float>(), hvc.data<float>() + M * GN), cref, 1e-2, 1e-2, "Vulkan CoopMat 16x16x16");
        } else {
            int M = 64, GN = 64, GK = 64;
            HostTensor ha32 = rand_f32({M, GK}, rng, 0.2f);
            HostTensor hb32 = rand_f32({GN, GK}, rng, 0.2f);
            std::vector<double> cref(static_cast<size_t>(M * GN), 0.0);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < GN; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < GK; ++k) {
                        acc += static_cast<double>(ha32.data<float>()[m * GK + k])
                             * static_cast<double>(hb32.data<float>()[n * GK + k]);
                    }
                    cref[static_cast<size_t>(m * GN + n)] = acc;
                }
            }
            Tensor va = vk.upload(ha32, false);
            Tensor vb = vk.upload(hb32, false);
            Tensor vc = vk.scratch_arena().alloc_tensor({M, GN}, DType::F32);
            vk_ops::gemm_auto(vk, va, vb, vc, M, GN, GK, false);
            HostTensor hvc = vk.download(vc);
            expect_close(std::vector<float>(hvc.data<float>(), hvc.data<float>() + M * GN), cref, 1e-4, 1e-4, "Vulkan Tiled GEMM fallback");
        }
        vk.scratch_arena().reset();
    }
}

void test_vulkan_batched_vs_unbatched() {
    std::cout << "[7/7] Testing Vulkan Single-Command-Buffer Batched vs Unbatched layer parity...\n";
    VkContext vk(0, 64, 64);
    {
        constexpr int rows = 3, vocab = 521;
        const float inf = std::numeric_limits<float>::infinity();
        const float nan = std::numeric_limits<float>::quiet_NaN();
        HostTensor logits({rows, vocab}, DType::F32);
        std::fill_n(logits.data<float>(), rows * vocab, -inf);
        logits.data<float>()[2] = 3.f;
        logits.data<float>()[257] = 3.f;
        logits.data<float>()[vocab] = nan;
        logits.data<float>()[vocab + vocab - 1] = inf;
        logits.data<float>()[2 * vocab + 256] = nan;
        const auto device_logits = vk.upload(logits);
        const auto ids = vk.scratch_arena().alloc_tensor({rows}, DType::I32);
        VulkanDispatch::Batch batch{vk};
        VulkanDispatch::append_argmax(batch, device_logits, ids, rows, vocab);
        std::array<int32_t, rows> actual;
        vk.dispatch_readback(batch.ops, ids, actual);
        if (actual[0] != Sampler::argmax(logits.data<float>(), vocab) ||
            actual[1] != Sampler::argmax(logits.data<float>() + vocab, vocab) || actual[2] != -1)
            throw std::runtime_error("Vulkan argmax must retain CPU ties and invalid rows");
        const auto before = vk.scratch_arena().used();
        HostTensor truncated({4}, DType::F32);
        truncated.storage.pop_back();
        bool rejected = false;
        try { vk.upload(truncated, false); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected || vk.scratch_arena().used() != before)
            throw std::runtime_error("Vulkan must reject a truncated host tensor before allocating");
        batch.ops.clear();
        VulkanDispatch::append_copy(batch, ids, ids, {{0, sizeof(int32_t), ids.nbytes()}});
        rejected = false;
        try { vk.dispatch_batched(batch.ops, false); }
        catch (const std::out_of_range&) { rejected = true; }
        if (!rejected) throw std::runtime_error("Vulkan copy must stay inside the tensor suballocation");
    }
    std::mt19937_64 rng(808);
    int H = 128, nq = 4, nkv = 2, hd = 32, inter = 256, max_seq = 64;
    int q_dim = nq * hd, kv_dim = nkv * hd, qkv_dim = q_dim + 2 * kv_dim;

    Tensor x_in = vk.upload(rand_f32({H}, rng, 0.2f), true);
    Tensor anw = vk.upload(rand_f32({H}, rng, 0.5f), true);
    Tensor qkvw = vk.upload(rand_f32({qkv_dim, H}, rng, 0.1f), true);
    Tensor qnw = vk.upload(rand_f32({hd}, rng, 0.5f), true);
    Tensor knw = vk.upload(rand_f32({hd}, rng, 0.5f), true);
    Tensor ow = vk.upload(rand_f32({H, q_dim}, rng, 0.1f), true);
    Tensor mnw = vk.upload(rand_f32({H}, rng, 0.5f), true);
    Tensor guw = vk.upload(rand_f32({2 * inter, H}, rng, 0.1f), true);
    Tensor dw = vk.upload(rand_f32({H, inter}, rng, 0.1f), true);

    Tensor qkv_buf = vk.scratch_arena().alloc_tensor({qkv_dim}, DType::F32);
    Tensor q_buf = vk.scratch_arena().alloc_tensor({q_dim}, DType::F32);
    Tensor k_buf = vk.scratch_arena().alloc_tensor({kv_dim}, DType::F32);
    Tensor v_buf = vk.scratch_arena().alloc_tensor({kv_dim}, DType::F32);
    Tensor kc = vk.scratch_arena().alloc_tensor({max_seq, nkv, hd}, DType::F32);
    Tensor vc = vk.scratch_arena().alloc_tensor({max_seq, nkv, hd}, DType::F32);
    Tensor attn_out = vk.scratch_arena().alloc_tensor({q_dim}, DType::F32);
    Tensor o_buf = vk.scratch_arena().alloc_tensor({H}, DType::F32);
    Tensor gu_buf = vk.scratch_arena().alloc_tensor({2 * inter}, DType::F32);
    Tensor sw_buf = vk.scratch_arena().alloc_tensor({inter}, DType::F32);
    Tensor d_buf = vk.scratch_arena().alloc_tensor({H}, DType::F32);
    Tensor x_out1 = vk.scratch_arena().alloc_tensor({H}, DType::F32);
    Tensor x_out2 = vk.scratch_arena().alloc_tensor({H}, DType::F32);

    std::vector<std::vector<uint8_t>> p1, p2;
    auto ops1 = vk_ops::build_dense_layer_dispatches(
        x_in, anw, qkvw, qnw, knw, ow, mnw, guw, dw,
        qkv_buf, q_buf, k_buf, v_buf, kc, vc, attn_out, o_buf, gu_buf, sw_buf, d_buf, x_out1,
        H, nq, nkv, hd, hd, inter, 0, 1, 1000000.0f, 1e-6f, true, true, p1);
    auto ops2 = vk_ops::build_dense_layer_dispatches(
        x_in, anw, qkvw, qnw, knw, ow, mnw, guw, dw,
        qkv_buf, q_buf, k_buf, v_buf, kc, vc, attn_out, o_buf, gu_buf, sw_buf, d_buf, x_out2,
        H, nq, nkv, hd, hd, inter, 0, 1, 1000000.0f, 1e-6f, true, true, p2);

    vk.dispatch_unbatched(ops1, true);
    vk.dispatch_batched(ops2, true);
    HostTensor h1 = vk.download(x_out1);
    HostTensor h2 = vk.download(x_out2);
    std::vector<double> ref(h1.data<float>(), h1.data<float>() + H);
    expect_close(std::vector<float>(h2.data<float>(), h2.data<float>() + H), ref, 1e-6, 1e-6, "Vulkan batched vs unbatched layer");
}

void test_vulkan_continued_turn() {
    VkContext vk(0, 32, 32);
    HybridModelConfig cfg;
    cfg.vocab_size = 32;
    cfg.num_layers = 1;
    cfg.dense.hidden_size = cfg.dense.intermediate_size = 64;
    cfg.dense.num_attention_heads = 2;
    cfg.dense.num_key_value_heads = 1;
    cfg.dense.head_dim = 32;
    cfg.dense.max_seq_len = 32;
    constexpr uint64_t seed = 781;
    const std::vector<int32_t> prompt{1, 5, 9};
    FusionModel fresh(cfg);
    fresh.init_synthetic_vulkan(vk, seed);
    const auto first = fresh.generate_vulkan(vk, prompt, 1);
    try {
        (void)fresh.generate_vulkan(vk, {1, 32}, 1);
        throw std::runtime_error("Vulkan accepted an out-of-range token");
    } catch (const std::invalid_argument& e) {
        if (std::string_view(e.what()).find("Token ID 32 at position 1 is outside vocabulary size 32") ==
            std::string_view::npos) throw;
    }
    const int next_pos = static_cast<int>(first.size());
    const int32_t next_user_token = (first.back() + 1) % cfg.vocab_size;
    for (int i = 0; i < next_pos; ++i) (void)fresh.forward_token_vulkan(vk, first[i], i);
    const auto expected = fresh.forward_token_vulkan(vk, next_user_token, next_pos);
    const std::vector<double> expected_ref(expected.begin(), expected.end());
    for (const auto eos : {int32_t{-1}, first.back()}) {
        FusionModel continued(cfg);
        continued.init_synthetic_vulkan(vk, seed);
        const auto answer = continued.generate_vulkan(vk, prompt, eos < 0 ? 1 : 4, nullptr, true, 0, eos);
        if (answer != first)
            throw std::runtime_error("Vulkan must cache the final token before continuing a turn");
        const auto got = continued.forward_token_vulkan(vk, next_user_token, next_pos);
        expect_close(got, expected_ref, 1e-5, 1e-5, "Vulkan continued-turn logits");
    }
    std::cout << "  [PASS] Vulkan continued-turn logits after EOS and max steps\n";
    {
        const auto baseline = fresh.generate_vulkan(vk, prompt, 8);
        int32_t forced_id = 0;
        while (forced_id == baseline[prompt.size() + 3] || forced_id == baseline[prompt.size() + 2]) ++forced_id;
        GenerationOptions budget_opts;
        budget_opts.open_thought = true;
        budget_opts.thinking_budget = 3;
        budget_opts.think_close_id = forced_id;
        const auto bounded = fresh.generate_vulkan(vk, prompt, 8, nullptr, false, 0, -1, budget_opts);
        if (bounded.size() != prompt.size() + 8 || bounded[prompt.size() + 3] != forced_id) {
            throw std::runtime_error("Vulkan thinking budget did not force </think> and continue generation");
        }
        std::cout << "  [PASS] Vulkan thinking budget enforcement\n";
    }
    VkPhysicalDeviceMemoryProperties heaps{};
    heaps.memoryHeapCount = heaps.memoryTypeCount = 2;
    heaps.memoryTypes[1].heapIndex = 1;
    heaps.memoryHeaps[0].size = 4096;
    heaps.memoryHeaps[1].size = 512;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT heap_budget{};
    heap_budget.heapBudget[0] = 4096;
    heap_budget.heapBudget[1] = 512;
    heap_budget.heapUsage[1] = 500;
    if (vulkan_detail::available_heap_bytes(heaps, &heap_budget, 1, 0) != 12 ||
        vulkan_detail::available_heap_bytes(heaps, nullptr, 1, 500) != 12)
        throw std::runtime_error("Vulkan preflight must use the selected memory type's heap");
    heaps.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    heaps.memoryTypes[1].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const VkMemoryRequirements request{256, 64, 3};
    const auto budget_check = [&](uint32_t type, VkDeviceSize size) {
        if (size > vulkan_detail::available_heap_bytes(heaps, &heap_budget, type, 0))
            throw std::runtime_error("Test heap is out of budget");
    };
    if (vulkan_detail::select_memory_type(heaps, request, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, budget_check, true) != 0)
        throw std::runtime_error("An integrated device must try the shared heap when dedicated memory runs out");
    VkContext capacity(0, 0, 32);
    FusionModel exact(cfg);
    exact.init_synthetic_vulkan(capacity, seed);
    const auto slack = capacity.weight_arena().capacity() - capacity.weight_arena().used();
    if (capacity.weight_arena().used() > capacity.weight_arena().capacity() ||
        slack > capacity.info().min_storage_offset_align * 2)
        throw std::runtime_error("Vulkan arenas must match the calculated backend bytes closely");
    try {
        capacity.reserve_model_memory(0, capacity.info().device_local_vram_bytes + 1);
        throw std::runtime_error("Vulkan accepted an oversized model footprint");
    } catch (const std::runtime_error& e) {
        if (std::string_view(e.what()).find("KV/state bytes") == std::string_view::npos) throw;
    }
    std::cout << "  [PASS] Vulkan exact arena, OOM accounting, and out-of-range token rejection\n";
}
#endif  // FUSIONRT_ENABLE_VULKAN

static void test_safetensors_vision_manifest() {
    struct Fixture {
        std::filesystem::path directory = "test-safetensors-vision-" + std::to_string(std::random_device{}());
        Fixture() {
            if (!std::filesystem::create_directory(directory)) throw std::runtime_error("Cannot create vision fixture directory");
        }
        ~Fixture() {
            std::error_code ignored;
            for (const auto* file : {"model.safetensors.index.json", "model.safetensors", "invalid.safetensors",
                                     "text_only.safetensors", "config.json"})
                std::filesystem::remove(directory / file, ignored);
            std::filesystem::remove(directory, ignored);
        }
    } fixture;
    const auto& dir = fixture.directory;
    std::ofstream(dir / "config.json") << R"({"vision_config":{"model_type":"qwen3_vl","hidden_size":4,
        "patch_size":4,"num_heads":1,"depth":1,"out_hidden_size":4,"spatial_merge_size":2}})";
    const std::string patch = "model.visual.patch_embed.proj.weight";
    const auto model = (dir / "model.safetensors").string();
    const auto invalid = (dir / "invalid.safetensors").string();
    const auto text_only = (dir / "text_only.safetensors").string();
    const auto index = (dir / "model.safetensors.index.json").string();
    const auto write_shard = [](const std::string& path, JsonObject manifest, const std::vector<uint8_t>& payload) {
        auto header = JsonValue(std::move(manifest)).dump(0);
        while (header.size() % 8) header.push_back(' ');
        const uint64_t length = header.size();
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&length), sizeof(length));
        out.write(header.data(), static_cast<std::streamsize>(header.size()));
        out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        if (!out) throw std::runtime_error("Cannot write Safetensors vision fixture");
    };
    JsonObject manifest;
    std::vector<uint8_t> payload;
    const auto append = [&](const std::string& name, std::vector<int64_t> shape) {
        int64_t bytes = 2; // BF16
        JsonArray dims;
        for (const auto dim : shape) { dims.emplace_back(dim); bytes *= dim; }
        const auto begin = static_cast<int64_t>(payload.size());
        manifest[name] = JsonObject{{"dtype", "BF16"}, {"shape", std::move(dims)},
                                    {"data_offsets", JsonArray{JsonValue(begin), JsonValue(begin + bytes)}}};
        payload.resize(static_cast<size_t>(begin + bytes), 0x5a);
    };
    append("model.visual.pos_embed.weight", {4, 4});
    write_shard(text_only, manifest, payload);
    append(patch, {4, 3, 2, 4, 4});
    const std::string block = "model.visual.blocks.0.";
    append(block + "norm1.weight", {4});
    append(block + "attn.qkv.weight", {12, 4});
    append(block + "attn.proj.weight", {4, 4});
    append(block + "norm2.weight", {4});
    append(block + "mlp.linear_fc1.weight", {8, 4});
    append(block + "mlp.linear_fc2.weight", {4, 8});
    append("model.visual.merger.linear_fc1.weight", {8, 16});
    append("model.visual.merger.linear_fc2.weight", {4, 8});
    append("model.visual.unused.weight", {128, 4});
    write_shard(model, manifest, payload);

    SafetensorsCheckpoint checkpoint;
    std::string error;
    if (!checkpoint.load(model, &error)) throw std::runtime_error(error);
    const auto* entry = checkpoint.find_tensor(patch);
    if (!entry || entry->shape != std::vector<int64_t>{4, 3, 2, 4, 4} || entry->dtype != DType::BF16)
        throw std::runtime_error("Safetensors 5D patch metadata was not preserved");
    const auto bytes = checkpoint.view_tensor_bytes(patch);
    if (bytes.size() != 768 || !std::ranges::all_of(bytes, [](uint8_t b) { return b == 0x5a; }))
        throw std::runtime_error("Invalid Safetensors 5D patch payload");
    if (!has_embedded_safetensors_vision(model) || has_embedded_safetensors_vision(text_only))
        throw std::runtime_error("Embedded vision discovery must require the patch tensor, not just vision_config or a prefix");
#ifdef FUSIONRT_ENABLE_CUDA
    // Two 384-byte patch matrices, F32 norms, BF16 linears, and 256-byte alignment.
    if (VisionEncoder::planned_weight_bytes(model) != 2880)
        throw std::runtime_error("Safetensors vision budget must match the device upload set and dtype");
#endif

    const auto write_index = [&](const std::string& filename) {
        std::ofstream(index) << JsonValue(JsonObject{{"weight_map", JsonObject{{patch, filename}}}}).dump(0);
    };
    write_index("model.safetensors");
    if (!has_embedded_safetensors_vision(dir.string())) throw std::runtime_error("Indexed vision patch was not discovered");
    write_index("../" + dir.filename().string() + "/model.safetensors");
    if (checkpoint.load(index, &error) || error.find("shard filename") == std::string::npos ||
        has_embedded_safetensors_vision(dir.string()))
        throw std::runtime_error("Safetensors accepted a path traversal in a 5D patch shard index");

    auto bad_length = manifest;
    auto patch_entry = bad_length.at(patch).as_object();
    patch_entry["data_offsets"] = JsonArray{JsonValue(int64_t{32}), JsonValue(int64_t{798})};
    bad_length[patch] = std::move(patch_entry);
    write_shard(invalid, std::move(bad_length), payload);
    if (checkpoint.load(invalid, &error) || error.find("Invalid safetensors byte range") == std::string::npos)
        throw std::runtime_error("Safetensors accepted a 5D patch with a mismatched offset length");

    manifest["bookkeeping"] = JsonObject{{"dtype", "I64"}, {"shape", JsonArray{JsonValue(int64_t{1})}},
        {"data_offsets", JsonArray{JsonValue(int64_t{32}), JsonValue(int64_t{40})}}};
    write_shard(invalid, std::move(manifest), payload);
    if (checkpoint.load(invalid, &error) || error.find("Overlapping safetensors byte range") == std::string::npos)
        throw std::runtime_error("Safetensors accepted a bookkeeping tensor overlapping a 5D patch");
    std::cout << "  [PASS] Validated 5D Safetensors patch metadata, payload, discovery and byte ranges\n";
}

void test_stage7b_images_and_protocols() {
    using namespace agent;
    test_safetensors_vision_manifest();
    const std::string ppm = "UDYKMSAxCjI1NQr/AAA=";
    const std::vector<uint8_t> colors{255,0,0,0,255,0,0,0,255,255,255,255};
    for (const auto* b64 : {
        "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAGUlEQVR4AQEOAPH/AP8AAAD/AAAAAP////8f7gX73t3sKwAAAABJRU5ErkJggg==",
        "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFElEQVR4AWP4z8DAAMIM/////w8AH+4F+w7A5KwAAAAASUVORK5CYII="}) {
        const auto decoded = decode_image_base64(b64);
        if (decoded.width != 2 || decoded.height != 2 || decoded.rgb != colors)
            throw std::runtime_error("Stored/fixed PNG decoding");
    }
    const auto dynamic = decode_image_base64("iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAT0lEQVR42u2VuQ0AQAjDvErmYn8pY9wUviolFYI8BkiSu7u2ZfP3GXsf9j3Y/8LWA1tvbD9h+xU7D9h5w84zdl+wvhwPxoPxYDwYD37w4AFHlCw9N3VFOgAAAABJRU5ErkJggg==");
    if (dynamic.width != 32 || dynamic.height != 32) throw std::runtime_error("Dynamic PNG geometry");
    constexpr std::array<uint8_t, 4> tones{0, 33, 91, 232};
    for (int y = 0; y < 32; ++y) for (int x = 0; x < 96; ++x) {
        if (dynamic.rgb[y * 96 + x] != tones[((y * 97 + x + 1) / 4) % 4])
            throw std::runtime_error("Dynamic PNG pixels");
    }
    const auto reject_png = [](std::string_view b64, std::string_view reason) {
        try { (void)decode_image_base64(b64); }
        catch (const std::invalid_argument& e) {
            if (std::string_view(e.what()).find(reason) != std::string_view::npos) return;
            throw;
        }
        throw std::runtime_error("Malformed PNG was accepted");
    };
    reject_png("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGP4DwABAQEAsTj2FAAAAABJRU5Erg==",
               "Truncated PNG chunk");
    reject_png("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGP4DwABAQEAsTj2FAAAAABJRU5ErkJggw==",
               "Incorrect PNG chunk checksum");
    // The valid CRCs of this 16-bit PNG do not mask a corrupt zlib checksum.
    reject_png("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABEAAAAABq7kcWAAAAC0lEQVR4nGP4/x8AAwAB/osi7McAAAAASUVORK5CYII=",
               "Incorrect PNG zlib checksum");
    reject_png("iVBORw0KGgoAAAANSUhEUgAAJxAAACcQCAAAAACfJT37AAAACklEQVR4nGP4DwABAQEAsTj2FAAAAABJRU5ErkJggg==",
               "Image dimensions exceed the supported limit");
    constexpr std::string_view png16 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABEAAAAABq7kcWAAAAC0lEQVR4nGP4/x8AAwAB//wl3FEAAAAASUVORK5CYII=";
#ifdef _WIN32
    const auto decoded16 = decode_image_base64(png16);
    if (decoded16.width != 1 || decoded16.height != 1 || decoded16.rgb.size() != 3)
        throw std::runtime_error("WIC did not decode a valid 16-bit PNG");
    // Uncompressed grayscale TIFF with six distinct pixels and IFD orientation.
    const std::array<std::string_view, 8> oriented{
        "123456", "214365", "654321", "563412", "135246", "531642", "642531", "246135"};
    for (uint8_t tag = 1; tag <= oriented.size(); ++tag) {
        const std::vector<uint8_t> tiff{
            'I','I',42,0,8,0,0,0, 10,0,
            0,1,3,0,1,0,0,0,2,0,0,0,    1,1,3,0,1,0,0,0,3,0,0,0,
            2,1,3,0,1,0,0,0,8,0,0,0,    3,1,3,0,1,0,0,0,1,0,0,0,
            6,1,3,0,1,0,0,0,1,0,0,0,    17,1,4,0,1,0,0,0,134,0,0,0,
            18,1,3,0,1,0,0,0,tag,0,0,0, 21,1,3,0,1,0,0,0,1,0,0,0,
            22,1,4,0,1,0,0,0,3,0,0,0,   23,1,4,0,1,0,0,0,6,0,0,0,
            0,0,0,0, '1','2','3','4','5','6'};
        const auto decoded = decode_image(tiff);
        std::string pixels;
        for (size_t i = 0; i < decoded.rgb.size(); i += 3) pixels += static_cast<char>(decoded.rgb[i]);
        if (pixels != oriented[tag - 1] || decoded.width != (tag < 5 ? 2 : 3) || decoded.height != (tag < 5 ? 3 : 2))
            throw std::runtime_error("WIC image orientation " + std::to_string(tag) + " yielded " + pixels);
    }
#else
    reject_png(png16, "Unsupported PNG bit depth or interlacing");
#endif
    std::vector<uint8_t> bmp(58);
    bmp[0] = 'B'; bmp[1] = 'M'; bmp[2] = 58; bmp[10] = 54; bmp[14] = 40;
    bmp[18] = 1; bmp[22] = 1; bmp[26] = 1; bmp[28] = 24; bmp[56] = 255;
    if (decode_image(bmp).rgb != std::vector<uint8_t>{255,0,0} ||
        decode_image_base64("UDUKMSAxCjI1NQoR").rgb != std::vector<uint8_t>{17,17,17})
        throw std::runtime_error("BMP or PGM decoding");

    const std::string uri = "data:image/x-portable-pixmap;base64," + ppm;
    BpeTokenizer tok;
    tok.init_byte_fallback();
    const std::vector<std::pair<Protocol, std::string>> requests{
        {Protocol::chat, R"({"messages":[{"role":"user","content":[{"type":"text","text":"literal <image> before"},{"type":"image_url","image_url":{"url":")" + uri + R"("}},{"type":"text","text":"after"}]}]})"},
        {Protocol::responses, R"({"input":[{"role":"user","content":[{"type":"input_image","image_url":")" + uri + R"("}]}]})"},
        {Protocol::responses, R"({"input":[{"type":"function_call","name":"draw","call_id":"call","arguments":"{}"},
            {"type":"function_call_output","call_id":"call","output":[{"type":"input_text","text":"literal <image> before"},
            {"type":"input_image","image_url":")" + uri + R"("},{"type":"input_text","text":"after"}]}]})"},
        {Protocol::chat, R"({"messages":[{"role":"assistant","tool_calls":[{"id":"call","type":"function","function":{"name":"draw","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"call","content":[{"type":"text","text":"literal <image> before"},
            {"type":"image_url","image_url":{"url":")" + uri + R"("}},{"type":"text","text":"after"}]}]})"},
        {Protocol::messages, R"({"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/x-portable-pixmap","data":")" + ppm + R"("}}]}]})"},
        {Protocol::messages, R"({"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"call","name":"draw","input":{}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"call","content":[{"type":"text","text":"literal <image> before"},{"type":"image","source":{"type":"base64","media_type":"image/x-portable-pixmap","data":")" + ppm + R"("}},{"type":"text","text":"after"}]}]}]})"}
    };
    auto bad_request = [](const auto& obj, Protocol protocol, bool loaded) {
        try { (void)parse_request(obj, protocol, loaded); }
        catch (const std::invalid_argument&) { return; } // The HTTP dispatcher returns 400 for this exception.
        throw std::runtime_error("Invalid image request was accepted");
    };
    for (const auto& [protocol, json] : requests) {
        const auto obj = JsonValue::parse(json).as_object();
        const auto parsed = parse_request(obj, protocol, true);
        const auto prompt = render_prompt(parsed, tok);
        if (prompt.images.size() != 1 || prompt.images[0]->rgb != std::vector<uint8_t>{255,0,0} ||
            prompt.image_offsets.size() != 1 ||
            prompt.text.substr(prompt.image_offsets[0], image_placeholder.size()) != image_placeholder ||
            (json.find("literal <image>") != std::string::npos &&
             (prompt.text.find(image_placeholder) >= prompt.image_offsets[0] ||
              prompt.text.substr(prompt.image_offsets[0] - 6, 18) != "before<image>after")))
            throw std::runtime_error("Image request or prompt order");
        bad_request(obj, protocol, false);
        auto broken = json;
        broken.replace(broken.find(ppm), ppm.size(), "!!!!");
        bad_request(JsonValue::parse(broken).as_object(), protocol, true);
        broken = json;
        broken.replace(broken.find(ppm), ppm.size(), "QUJDRA==");
        bad_request(JsonValue::parse(broken).as_object(), protocol, true);
    }
    const std::vector<uint8_t> cr_raster{'P','6','\n','1',' ','1','\n','2','5','5','\r',0x0a,20,30};
    if (decode_image(cr_raster).rgb != std::vector<uint8_t>{10,20,30})
        throw std::runtime_error("Binary PPM CR delimiter must preserve first LF pixel byte");
    std::cout << "  [PASS] PNG, BMP/PPM/PGM, CR raster, literal image marker and OpenAI/Anthropic tool-result images\n";
}

#ifdef FUSIONRT_ENABLE_CUDA
void test_stage7b_cuda_vision() {
    CudaContext ctx(0, 24, 32);
    test_vision_workspace(ctx);
    auto& scratch = ctx.scratch_arena();
    std::mt19937_64 rng(712);
    auto compare = [&](const Tensor& result, const std::vector<double>& reference, const char* name) {
        const auto host = ctx.download(result);
        const std::vector<float> values(host.data<float>(), host.data<float>() + host.desc.numel());
        double diff = 0, base = 0;
        for (size_t i = 0; i < values.size(); ++i) {
            const double d = values[i] - reference[i];
            diff += d * d;
            base += reference[i] * reference[i];
        }
        const double rel = std::sqrt(diff / base);
        if (!(rel < 1e-5)) throw std::runtime_error(std::string(name) + " relative error: " + std::to_string(rel));
        std::cout << "  [PASS] " << name << " rel_l2=" << rel << '\n';
    };
    {
        constexpr int rows = 6, dim = 64;
        const auto q = rand_f32({rows, dim}, rng), k = rand_f32({rows, dim}, rng), v = rand_f32({rows, dim}, rng);
        auto dq = ctx.upload(q, false), dk = ctx.upload(k, false), dv = ctx.upload(v, false);
        auto output = scratch.alloc_tensor({rows, dim}, DType::F32);
        const float scale = 1.f / std::sqrt(static_cast<float>(dim));
        cuda_ops::gqa_prefill_causal_f32(dq.ptr<float>(), dk.ptr<float>(), dv.ptr<float>(), output.ptr<float>(),
            rows, 1, 1, dim, 0, rows, scale, ctx.stream(), 0, DType::F32, {}, 0, false);
        std::vector<double> ref(rows * dim);
        for (int i = 0; i < rows; ++i) {
            double sum = 0;
            for (int j = 0; j < rows; ++j) {
                double score = 0;
                for (int d = 0; d < dim; ++d) score += double(q.data<float>()[i*dim+d]) * k.data<float>()[j*dim+d];
                const double p = std::exp(score * scale);
                sum += p;
                for (int d = 0; d < dim; ++d) ref[i*dim+d] += p * v.data<float>()[j*dim+d];
            }
            for (int d = 0; d < dim; ++d) ref[i*dim+d] /= sum;
        }
        compare(output, ref, "Bidirectional FA2 vs FP64");
        auto w = make_ones_f32({dim}), b = rand_f32({dim}, rng);
        auto dw = ctx.upload(w, false), db = ctx.upload(b, false);
        cuda_ops::layernorm_f32(dq.ptr<float>(), dw.ptr<float>(), db.ptr<float>(), output.ptr<float>(), rows, dim, 1e-5f, ctx.stream());
        for (int row = 0; row < rows; ++row) {
            const auto* x = q.data<float>() + row * dim;
            double sum = 0, sq = 0;
            for (int d = 0; d < dim; ++d) sum += x[d];
            const double mean = sum / dim;
            for (int d = 0; d < dim; ++d) sq += (x[d] - mean) * (x[d] - mean);
            for (int d = 0; d < dim; ++d) ref[row*dim+d] = (x[d] - mean) / std::sqrt(sq / dim + 1e-5) + b.data<float>()[d];
        }
        compare(output, ref, "LayerNorm vs FP64");
        constexpr int width = 3, quarter = dim / 4;
        for (const bool qwen : {false, true}) {
            auto d_rope = ctx.upload(q, false);
            cuda_ops::rope_2d_f32(d_rope.ptr<float>(), 2, width, 1, dim, 10000.f, ctx.stream(), qwen);
            for (int row = 0; row < rows; ++row) for (int axis = 0; axis < 2; ++axis) for (int d = 0; d < quarter; ++d) {
                const int lo = row*dim + (qwen ? axis*quarter : axis*2*quarter) + d;
                const int hi = lo + (qwen ? 2*quarter : quarter);
                const double angle = ((axis != 0) != qwen ? row / width : row % width) /
                                     std::pow(10000.0, double(d)/quarter);
                ref[lo] = q.data<float>()[lo]*std::cos(angle) - q.data<float>()[hi]*std::sin(angle);
                ref[hi] = q.data<float>()[lo]*std::sin(angle) + q.data<float>()[hi]*std::cos(angle);
            }
            compare(d_rope, ref, qwen ? "2D RoPE vision layout vs FP64" : "2D RoPE split spatial axes vs FP64");
        }
    }
    scratch.reset();
    {
        const std::array<InputEmbedding, 2> spans{{
            {1, Tensor::from_shape({6, 8}, DType::F32, Backend::CPU), false, {}, 3, 2},
            {8, Tensor::from_shape({4, 8}, DType::F32, Backend::CPU), false, {}, 2, 2}}};
        const auto positions = image_rope_positions(0, 13, spans);
        if (positions[0] != std::array<int32_t, 4>{0, 0, 0, 0} ||
            positions[6] != std::array<int32_t, 4>{1, 2, 3, 0} ||
            positions[7] != std::array<int32_t, 4>{4, 4, 4, 4} ||
            positions[11] != std::array<int32_t, 4>{5, 6, 6, 0} ||
            positions[12] != std::array<int32_t, 4>{7, 7, 7, 7} || image_rope_offset(spans) != -5)
            throw std::runtime_error("M-RoPE must use separate positions and KV offsets for multiple images");

        // A single sweep must never split an image or consume the final
        // logits row, including after a saved prefix and with two images.
        auto shifted = spans;
        for (auto& s : shifted) s.start += 18;
        const auto plan = image_prefill_plan(shifted, 31, 18, 16, 8);
        if (plan.text != 18 || plan.media != 12 ||
            image_prefill_plan(shifted, 30, 18, 16, 8).media ||
            image_prefill_plan(shifted, 31, 25, 16, 8).media ||
            image_prefill_plan(shifted, 38, 18, 16, 8).media)
            throw std::runtime_error("Image sweep dropped an anchor or a text tail");
        constexpr size_t tile = kMoePrefillLayerTileRows;
        constexpr size_t wide = kMoePrefillUntiledRows;
        static_assert(cuda_prefill_rows(tile + 1, true).attention == tile);
        static_assert(cuda_prefill_rows(tile + 1, true).experts == tile + 1);
        static_assert(cuda_prefill_rows(wide, true).hidden_copies == 2);
        static_assert(cuda_prefill_rows(wide + 1, true).experts == tile);
        static_assert(cuda_prefill_rows(wide + 1, true).hidden_copies == 1);
        static_assert(cuda_prefill_rows(wide + 1, false).attention == wide + 1);
        auto larger = shifted;
        larger.back().rows = Tensor::from_shape({20, 8}, DType::F32, Backend::CPU);
        larger.back().grid_height = 10;
        if (image_prefill_plan(larger, 50, 18, 16, 8).media != 28)
            throw std::runtime_error("A tile boundary split the image sweep");
        const ImagePrefillSuffix split(shifted, plan.text);
        const auto whole = image_rope_positions(0, 31, shifted);
        const auto partial = image_rope_positions(plan.text, plan.media, split.spans);
        if (!std::equal(partial.begin(), partial.end(), whole.begin() + plan.text) ||
            whole.back()[0] != plan.text + plan.media + image_rope_offset(split.spans))
            throw std::runtime_error("Image sweep changed rotary positions");

        constexpr int dim = 8, rows = 2, first = 5;
        HostTensor pos({rows, 4}, DType::I32);
        std::copy_n(positions[first].data(), 4, pos.data<int32_t>());
        std::copy_n(positions[first + 1].data(), 4, pos.data<int32_t>() + 4);
        const auto device_pos = ctx.upload(pos, false);
        const auto q = rand_f32({rows, dim}, rng);
        auto rotated = ctx.upload(q, false);
        cuda_ops::batched_qk_norm_rope_kv_append_f32(rotated.ptr<float>(), nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, rows, 1, 0, dim, dim, first, 13, 10000.f, 1e-6f, true, ctx.stream(),
            0, 0, 0, nullptr, DType::F32, {}, false, nullptr, {device_pos.ptr<int32_t>(), 0, 3, 1, 0});
        std::vector<double> expected(rows * dim);
        const std::array axis{0, 1, 3, 0};
        for (int r = 0; r < rows; ++r) for (int i = 0; i < dim / 2; ++i) {
            const double angle = positions[first + r][axis[i]] / std::pow(10000.0, 2.0 * i / dim);
            const int re = r * dim + i, im = re + dim / 2;
            expected[re] = q.data<float>()[re] * std::cos(angle) - q.data<float>()[im] * std::sin(angle);
            expected[im] = q.data<float>()[re] * std::sin(angle) + q.data<float>()[im] * std::cos(angle);
        }
        compare(rotated, expected, "Interleaved M-RoPE image positions vs FP64");
    }
    scratch.reset();
    constexpr int H = 64;
    struct Fixture {
        std::string path = "stage7b-test-mmproj.gguf";
        ~Fixture() { std::error_code ec; std::filesystem::remove(path, ec); }
    } fixture;
    const std::map<std::string, GgufMetaValue> meta{
        {"general.architecture", std::string("clip")}, {"clip.vision.patch_size", uint32_t{1}},
        {"clip.vision.image_size", uint32_t{4}}, {"clip.vision.embedding_length", uint32_t{H}},
        {"clip.vision.attention.head_count", uint32_t{1}}, {"clip.vision.block_count", uint32_t{1}},
        {"clip.vision.spatial_merge_size", uint32_t{2}}, {"clip.vision.rope.freq_base", 10000.0f}
    };
    const std::vector<std::pair<std::string, HostTensor>> tensors{
        {"v.patch_embd.weight", rand_f32({H,3,1,1}, rng)}, {"v.patch_embd.bias", HostTensor({H}, DType::F32)},
        {"v.position_embd.weight", rand_f32({4,H}, rng, 0.02f)},
        {"v.blk.0.ln1.weight", make_ones_f32({H})}, {"v.blk.0.ln2.weight", make_ones_f32({H})},
        {"v.blk.0.attn_qkv.weight", rand_f32({3*H,H}, rng, 0.05f)},
        {"v.blk.0.attn_out.weight", rand_f32({H,H}, rng, 0.05f)},
        {"v.blk.0.ffn_up.weight", rand_f32({2*H,H}, rng, 0.05f)},
        {"v.blk.0.ffn_down.weight", rand_f32({H,2*H}, rng, 0.05f)},
        {"mm.0.weight", rand_f32({H,4*H}, rng, 0.08f)}, {"mm.2.weight", rand_f32({H,H}, rng, 0.12f)}
    };
    std::string error;
    if (!GgufFile::write_v3(fixture.path, meta, tensors, &error)) throw std::runtime_error(error);
    VisionEncoder vision(ctx, fixture.path, H);
    if (vision.info().layers != 1 || vision.info().heads != 1 || vision.info().spatial_merge != 2)
        throw std::runtime_error("mmproj geometry roundtrip");
    const auto red = decode_image_base64("UDYKMSAxCjI1NQr/AAA=");
    const auto green = decode_image_base64("UDYKMSAxCjI1NQoA/wA=");
    bool rejected_image = false;
    try {
        (void)vision.encode(ctx, red, 64, ctx.info().total_vram_bytes);
    } catch (const std::runtime_error& e) {
        rejected_image = std::string_view(e.what()).find("live budget") != std::string_view::npos;
    }
    if (!rejected_image) throw std::runtime_error("Vision embedding admission must protect reserved generation memory");
    const Image* images[] = {&red};
    BpeTokenizer tokenizer;
    tokenizer.init_byte_fallback();
    const auto a = encode_vision_prompt(ctx, vision, tokenizer, "A<image>Z", images, 64);
    images[0] = &green;
    const auto b = encode_vision_prompt(ctx, vision, tokenizer, "A<image>Z", images, 64);
    if (a.tokens != b.tokens || a.inputs_embeds[0].rows.shape[0] != 4) throw std::runtime_error("Image placeholder geometry");
    {
        agent::AgentRequest request;
        request.messages.push_back({agent::Role::user, {std::string("literal <image> "), red, std::string("end")}});
        const auto rendered = agent::render_prompt(request, tokenizer);
        const auto with_literal = encode_vision_prompt(ctx, vision, tokenizer, rendered.text, rendered.images,
                                                       rendered.image_offsets, 64);
        const auto plain = tokenizer.encode("user: literal <image> ");
        if (with_literal.inputs_embeds.size() != 1 || with_literal.inputs_embeds[0].start != static_cast<int>(plain.size()) ||
            !std::equal(plain.begin(), plain.end(), with_literal.tokens.begin()))
            throw std::runtime_error("Literal <image> must remain text before the CUDA image splice");
    }
    HybridModelConfig cfg;
    cfg.vocab_size = tokenizer.vocab_size();
    cfg.num_layers = 2;
    cfg.dense.hidden_size = H;
    cfg.dense.intermediate_size = 2 * H;
    cfg.dense.num_attention_heads = 2;
    cfg.dense.num_key_value_heads = 1;
    cfg.dense.head_dim = 32;
    cfg.dense.max_seq_len = 64;
    FusionModel model(cfg);
    model.set_num_slots(2);
    model.init_synthetic(ctx, 71);
    ctx.set_prefill_batch(3);
    model.reset_kv_and_state(ctx);
    const auto logits_a = model.forward_prefill_cuda(ctx, a.tokens, 0, true, a.inputs_embeds);
    const auto logits_b = model.forward_prefill_cuda(ctx, b.tokens, 0, true, b.inputs_embeds);
    if (logits_a == logits_b) throw std::runtime_error("Different images produced identical logits");
    images[0] = &red;
    const auto followup = encode_vision_prompt(ctx, vision, tokenizer, "A<image>ZY!", images, 64);
    if (!std::equal(a.tokens.begin(), a.tokens.end(), followup.tokens.begin()))
        throw std::runtime_error("Vision fixture prompts do not share the expected prefix");
    const auto reference = model.forward_prefill_cuda(ctx, followup.tokens, 0, true, followup.inputs_embeds);
    int prefilled = 0;
    auto cached = [&](const VisionPrompt& p) {
        return model.prefill_cached_cuda(ctx, p.tokens, true, &prefilled, nullptr, nullptr, nullptr, 0, p.inputs_embeds);
    };
    model.prefill_cached_cuda(ctx, a.tokens);
    require_codec_close(DType::F32, "image must not use text placeholder KV", cached(a), logits_a);
    const int image_start = a.inputs_embeds[0].start;
    if (static_cast<int>(a.tokens.size()) - prefilled != image_start)
        throw std::runtime_error("Image prefix must stop before cached text padding");
    require_codec_close(DType::F32, "multimodal cached suffix logits", cached(followup), reference);
    if (followup.tokens.size() - prefilled != a.tokens.size())
        throw std::runtime_error("Same image at a new device address must reuse all of turn one");
    require_codec_close(DType::F32, "changed image logits", cached(b), logits_b);
    if (static_cast<int>(b.tokens.size()) - prefilled != image_start)
        throw std::runtime_error("Changed image must invalidate the whole image span");

    FusionModel serving(cfg);
    serving.set_num_slots(2);
    serving.init_synthetic(ctx, 71);
    auto run = [&](const VisionPrompt& p, size_t expected_cached) {
        int seen_cached = -1;
        std::vector<int32_t> ids;
        GenerationOptions opts;
        opts.inputs_embeds = p.inputs_embeds;
        opts.reuse_prefix = true;
        opts.on_prefill = [&](int, int n) { seen_cached = n; return true; };
        opts.on_token = [&](int32_t id) { ids.push_back(id); return true; };
        GenerationStats stats;
        auto step = serving.serve_cuda_steps(ctx, p.tokens, 6, false, stats, opts);
        for (auto progress = step(); progress != GenerationProgress::done; progress = step()) {
            if (progress == GenerationProgress::waiting) throw std::runtime_error("Vision serve turn failed to lease");
        }
        if (seen_cached != static_cast<int>(expected_cached) || ids.size() != 6)
            throw std::runtime_error("Vision serve turn cached an unexpected prefix");
        return ids;
    };
    run(a, 0);
    GenerationOptions cold_opts;
    cold_opts.inputs_embeds = followup.inputs_embeds;
    const auto cold = model.generate_cuda(ctx, followup.tokens, 6, true, false, nullptr, false, 0, -1, cold_opts);
    const auto warm = run(followup, a.tokens.size());
    if (!std::equal(warm.begin(), warm.end(), cold.begin() + followup.tokens.size()))
        throw std::runtime_error("Vision serve suffix changed generated tokens");
    run(b, image_start);
    std::cout << "  [PASS] mmproj prefill and leased CUDA generation: image cache parity and invalidation\n";
}

void test_gemma4v_vision() {
    CudaContext ctx(0, 0, 32);
    constexpr int H = 64, side = 32;
    struct Fixture {
        std::string path = "test-gemma4v-mmproj.gguf";
        ~Fixture() { std::error_code ec; std::filesystem::remove(path, ec); }
    } fixture;
    const std::map<std::string, GgufMetaValue> meta{
        {"general.architecture", std::string("clip")}, {"clip.vision.projector_type", std::string("gemma4v")},
        {"clip.vision.patch_size", uint32_t{1}}, {"clip.vision.image_size", uint32_t{12}},
        {"clip.vision.embedding_length", uint32_t{H}}, {"clip.vision.block_count", uint32_t{1}},
        {"tokenizer.ggml.model", std::string("gemma4")},
        {"tokenizer.ggml.tokens", std::vector<std::string>{
            "<pad>", "<bos>", "<unk>", "<|image>", "<image|>", "<|image|>", "a", "z"}},
        {"tokenizer.ggml.bos_token_id", uint32_t{1}}, {"tokenizer.ggml.add_bos_token", true}
    };
    HostTensor patch({H, 3, 1, 1}, DType::F16), projection({H, H}, DType::F16);
    patch.data<uint16_t>()[0] = 0x3c00;
    for (int i = 0; i < H; ++i) projection.data<uint16_t>()[i * H + i] = 0x3c00;
    HostTensor positions({2, side, H}, DType::F32), post_norm({H}, DType::F32), clamp({1}, DType::F32);
    for (int i = 0; i < side; ++i) {
        positions.data<float>()[i * H + 1] = static_cast<float>(i) / side;
        positions.data<float>()[(side + i) * H + 2] = static_cast<float>(i) / side;
    }
    post_norm.data<float>()[3] = 1.f;
    clamp.data<float>()[0] = 0.25f;
    const auto ones = make_ones_f32({H});
    const HostTensor zero({H, H}, DType::F32);
    const std::vector<std::pair<std::string, HostTensor>> tensors{
        {"v.patch_embd.weight", patch}, {"v.position_embd.weight", positions},
        {"v.blk.0.ln1.weight", ones}, {"v.blk.0.ln2.weight", ones},
        {"v.blk.0.attn_q.weight", zero}, {"v.blk.0.attn_k.weight", zero}, {"v.blk.0.attn_v.weight", zero},
        {"v.blk.0.attn_q_norm.weight", ones}, {"v.blk.0.attn_k_norm.weight", ones},
        {"v.blk.0.attn_out.weight", zero}, {"v.blk.0.attn_out.output_min", clamp},
        {"v.blk.0.attn_out.output_max", clamp}, {"v.blk.0.attn_post_norm.weight", post_norm},
        {"v.blk.0.ffn_gate.weight", zero}, {"v.blk.0.ffn_up.weight", zero}, {"v.blk.0.ffn_down.weight", zero},
        {"v.blk.0.ffn_post_norm.weight", ones}, {"mm.input_projection.weight", projection},
        {"a.test.weight", zero}, {"mm.a.test.weight", zero}
    };
    std::string error;
    GgufFile file;
    BpeTokenizer tokenizer;
    if (!GgufFile::write_v3(fixture.path, meta, tensors, &error) ||
        !file.load(fixture.path, &error) || !tokenizer.load_from_gguf(file))
        throw std::runtime_error("Gemma 4 vision fixture: " + error);
    VisionEncoder encoder(ctx, fixture.path, H);
    const auto red = decode_image_base64("UDYKMSAxCjI1NQr/AAA=");
    const auto green = decode_image_base64("UDYKMSAxCjI1NQoA/wA=");
    constexpr int grid = 9, count = grid * grid;
    double diff = 0, base = 0;
    for (const auto* image : {&red, &green}) {
        const auto prompt = encode_vision_prompt(ctx, encoder, tokenizer, "a<image>z", {&image, 1}, 128);
        std::vector<int32_t> expected{1, 6, 3};
        expected.insert(expected.end(), count, 0);
        expected.insert(expected.end(), {4, 7});
        if (prompt.tokens != expected || prompt.inputs_embeds.size() != 1 || prompt.inputs_embeds[0].start != 3 ||
            prompt.inputs_embeds[0].rows.shape[0] != count)
            throw std::runtime_error("Gemma 4 vision grid or image framing");
        const auto output = ctx.download(prompt.inputs_embeds[0].rows);
        for (int y = 0; y < grid; ++y) for (int x = 0; x < grid; ++x) {
            std::array<double, H> ref{image->rgb[0] > 0 ? 1.0 : -1.0, (x * 3 + 1.0) / side, (y * 3 + 1.0) / side,
                                      0.25 / std::sqrt(0.0625 + 1e-6)};
            const auto rms = std::sqrt(std::inner_product(ref.begin(), ref.end(), ref.begin(), 0.0) / H + 1e-6 / H);
            for (int d = 0; d < H; ++d) {
                const double want = ref[d] / rms;
                const double delta = output.data<float>()[(y * grid + x) * H + d] - want;
                diff += delta * delta;
                base += want * want;
            }
        }
    }
    const double rel = std::sqrt(diff / base);
    if (!(rel < 5e-4)) throw std::runtime_error("Gemma 4 vision projection relative error: " + std::to_string(rel));
    std::cout << "  [PASS] Gemma 4 vision resizing, RGB projection, pooling and image framing rel_l2=" << rel << '\n';
}
#endif

void test_stage7a_json() {
    std::cout << "Testing incremental JSON grammar and constrained sampling...\n";
    auto check = [](bool passed, const char* error) {
        if (!passed) throw std::runtime_error(error);
    };
    JsonGrammarState state;
    const std::vector<std::string> pieces = {
        " \r\n{\"utf8\":\"\xf0\x9f", "\x98\x83", "\\ud83d", "\\ude03",
        "\",\"list\":[-0.3e", "+2,true,false,null,{},[]]}\t"
    };
    std::string valid;
    for (const auto& piece : pieces) {
        check(!state.complete() && state.consume(piece), "A valid JSON token split was rejected");
        valid += piece;
    }
    check(state.complete() && JsonValue::parse(valid).is_object(), "Completed JSON object");
    for (const std::string_view invalid : {"[1,]", "{\"a\":}", "{\"a\":1,}", "00", "1 2",
                                           "\"\\udc00\"", "\"\\ud800x\"", "\"\xed\xa0\x80\"", "\vnull"}) {
        JsonGrammarState fresh;
        check(!fresh.consume(invalid) && fresh.consume("null") && fresh.complete(),
              "Invalid JSON token must be rejected without changing state");
    }
    for (const std::string_view partial : {"1.", "1e-", "-", "[true", "\"\\ud800\\u", "\"\xe2"}) {
        JsonGrammarState prefix;
        check(prefix.consume(partial) && !prefix.complete(), "Incomplete JSON prefix");
    }

    BpeTokenizer tok;
    tok.init_byte_fallback();
    const JsonConstraint constraint(tok, tok.vocab_size(), true);
    const auto invalid = tok.encode("]", false).front();
    std::vector<float> logits(tok.vocab_size());
    std::uniform_real_distribution<float> score(-20, 20);
    for (uint64_t seed = 0; seed < 48; ++seed) {
        auto grammar = constraint.initial_state();
        std::mt19937_64 rng(seed);
        SamplingParams params;
        params.temperature = seed % 2 ? 0.7f : 0.0f;
        std::vector<int32_t> ids;
        for (int budget = 32; budget > 0 && !grammar.sealed(); --budget) {
            for (auto& logit : logits) logit = score(rng);
            logits[tok.eos_id()] = logits[invalid] = std::numeric_limits<float>::infinity();
            constraint.mask(logits, grammar, budget);
            const auto token = Sampler::sample(logits.data(), tok.vocab_size(), ids, params, rng);
            check(constraint.accept(grammar, token), "Sampler chose a masked JSON token");
            ids.push_back(token);
        }
        check(grammar.complete() && JsonValue::parse(tok.decode(ids)).is_object(), "Constrained sample must parse");
    }

    using agent::Protocol;
    const auto parse = [](std::string_view json, Protocol protocol) {
        return agent::parse_request(JsonValue::parse(std::string(json)).as_object(), protocol).generation.json;
    };
    check(parse(R"({"messages":[{"role":"user","content":"test"}],"response_format":{"type":"json_object"}})",
                Protocol::chat) == JsonRoot::object, "Chat JSON object format");
    check(parse(R"({"input":"test","response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object"}}}})",
                Protocol::responses) == JsonRoot::object, "Responses JSON schema format");
    check(parse(R"({"input":"test","text":{"format":{"type":"json_schema","schema":{"type":"array"}}}})",
                Protocol::responses) == JsonRoot::array, "Responses native text format");
}

void test_review_input_validation() {
    using agent::Protocol;
    auto reject = [](auto operation) {
        try { operation(); }
        catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("Invalid input was accepted");
    };
    auto malformed = HostTensor::create({4}, DType::F32);
    malformed.storage.pop_back();
    reject([&] { (void)malformed.payload(); });
    malformed.desc.ndim = 5;
    reject([&] { (void)malformed.payload(); });
    for (const bool object : {false, true}) {
        std::string opening;
        for (int depth = 0; depth < 128; ++depth) opening += object ? "{\"k\":" : "[";
        const std::string closing(128, object ? '}' : ']');
        const auto valid = opening + "null" + closing;
        (void)JsonValue::parse(valid);
        const std::string nested = opening + (object ? "{}" : "[]") + closing;
        bool exceeds = false;
        try { (void)JsonValue::parse(nested); }
        catch (const std::runtime_error& e) { exceeds = std::string_view(e.what()) == "JSON nesting depth exceeded"; }
        JsonGrammarState grammar;
        if (!exceeds || grammar.consume(nested) || !grammar.consume(valid) || !grammar.complete())
            throw std::runtime_error("JSON nesting limit mismatch");
    }
    auto parse = [](const char* text, Protocol protocol) {
        return agent::parse_request(JsonValue::parse(text).as_object(), protocol);
    };
    const auto request = JsonValue::parse(R"({"model":"gpt-4o","n":1,"logprobs":false,"top_logprobs":null,"presence_penalty":0,"frequency_penalty":0,"logit_bias":{},"messages":[{"role":"user","content":"test"}]})").as_object();
    (void)agent::parse_request(request, Protocol::chat);
    for (const auto& [key, value] : JsonObject{{"n", 2}, {"logprobs", true}, {"top_logprobs", 0},
                                              {"presence_penalty", 2.5}, {"frequency_penalty", -0.5},
                                              {"logit_bias", JsonObject{{"42", 1}}}}) {
        auto unsupported = request;
        unsupported[key] = value;
        bool rejected = false;
        try { (void)agent::parse_request(unsupported, Protocol::chat); }
        catch (const std::invalid_argument& e) { rejected = std::string_view(e.what()).find(key) != std::string_view::npos; }
        if (!rejected) throw std::runtime_error("Expected a named bad-request error for " + key);
    }
    HybridModelConfig health_cfg;
    health_cfg.dense.max_seq_len = 4096;
    const auto health = http::health_body("local", health_cfg, 1, 128, {});
    if (health.at("max_seq").as_int() != 4096 || health.at("max_active_tokens").as_int() != 128)
        throw std::runtime_error("/health must include model context and active KV capacity");
    BpeTokenizer http_tokenizer;
    http_tokenizer.init_byte_fallback();
    try {
        (void)http::encode_prompt(http_tokenizer, std::string(4199, 'x'), 4096);
        throw std::runtime_error("HTTP accepted an oversized prompt");
    } catch (const std::invalid_argument& e) {
        if (std::string_view(e.what()) != "Prompt (4200 tokens) exceeds model context (4096)")
            throw std::runtime_error("HTTP context error must report actual token counts");
    }
    reject([&] { parse(R"({"input":"test","text":{"format":{"type":"json_schema","schema":{"type":"object","required":["x"]}}}})", Protocol::responses); });
    reject([&] { parse(R"({"messages":[{"role":"user","content":"test"}],"response_format":{"type":"json_object"},"tools":[{"type":"function","function":{"name":"demo"}}],"tool_choice":"auto"})", Protocol::chat); });
    const auto omitted = parse(R"({"messages":[{"role":"user","content":"test"}]})", Protocol::chat);
    const auto capped = parse(R"({"messages":[{"role":"user","content":"test"}],"max_completion_tokens":128})", Protocol::chat);
    if (agent::generation_limit(omitted.generation, static_cast<int>(health.at("max_active_tokens").as_int()), 127) != 1 ||
        agent::generation_limit(omitted.generation, 2048, 127) != 1921 ||
        agent::generation_limit(capped.generation, 2048, 127) != 128 ||
        agent::generation_limit(capped.generation, 200, 127) != 73)
        throw std::runtime_error("HTTP output limits must use remaining context and respect explicit caps");
    reject([&] { parse(R"({"messages":[{"role":"user","content":"test"}],"max_completion_tokens":-1})", Protocol::chat); });
    const auto zero = parse(R"({"messages":[{"role":"user","content":"test"}],"max_completion_tokens":0})", Protocol::chat);
    if (agent::generation_limit(zero.generation, 2048, 127) != 0)
        throw std::runtime_error("An explicit zero output limit must be preserved");
    auto params = parse(R"({"messages":[{"role":"user","content":"test"}],"response_format":{"type":"json_object"},"max_completion_tokens":0})", Protocol::chat).generation;
    for (const bool stream : {false, true}) {
        params.stream = stream;
        params.max_tokens = 0;
        reject([&] { (void)agent::generation_limit(params, 32, 10); });
        params.max_tokens = 5;
        reject([&] { (void)agent::generation_limit(params, 32, 32); });
        if (agent::generation_limit(params, 32, 31) != 1) throw std::runtime_error("Effective JSON output limit");
    }
    JsonGrammarState array(JsonRoot::array), integer(JsonRoot::integer);
    if (array.consume("{}") || !array.consume("[]") || !array.complete() ||
        integer.consume("1.5") || !integer.consume("-42") || !integer.complete())
        throw std::runtime_error("JSON schema root constraint");
    BpeTokenizer tok;
    tok.init_byte_fallback();
    JsonConstraint constraint(tok, tok.vocab_size(), JsonRoot::array);
    std::vector<float> logits(tok.vocab_size() - 1);
    reject([&] { constraint.mask(logits, constraint.initial_state(), 2); });
    logits.resize(tok.vocab_size(), 0.0f);
    auto grammar = constraint.initial_state();
    constraint.mask(logits, grammar, 2);
    if (logits[tok.encode("[", false).front()] != 0.0f || std::isfinite(logits[tok.encode("{", false).front()]))
        throw std::runtime_error("JSON array mask admits a different root");

    std::optional<Protocol> route;
    const auto accepted = http::parse_request_head("POST /v1/messages HTTP/1.1\r\nContent-Length: 67108864", route);
    if (accepted.content_length != 67108864 || route != Protocol::messages) throw std::runtime_error("HTTP body limit boundary");
    for (const auto* length : {"67108865", "18446744073709551616"}) {
        for (const auto* path : {"/v1/messages", "/v1/responses"}) {
            const bool anthropic = std::string_view(path) == "/v1/messages";
            bool oversized = false;
            try {
                (void)http::parse_request_head(std::string("POST ") + path + "?mode=test HTTP/1.1\r\nContent-Length: " + length, route);
            } catch (const http::PayloadTooLarge& e) {
                const auto body = http::error_body(e.status, e.what(), route);
                const auto& detail = body.at("error").as_object();
                oversized = std::string_view(e.status) == "413 Payload Too Large" &&
                    route == (anthropic ? Protocol::messages : Protocol::responses) &&
                    body.contains("type") == anthropic &&
                    detail.at("type").as_string() == (anthropic ? "request_too_large" : "invalid_request_error");
            }
            if (!oversized) throw std::runtime_error("HTTP 413 must preserve the route's error envelope");
        }
    }
    for (const auto* option : {"--spec-ngram", "--draft-tokens", "--max-seq", "--steps", "--port"}) {
        for (const auto* value : {"0junk", "4junk", "2147483648"})
            reject([&] { (void)cli::parse_integer(option, value); });
        if (cli::parse_integer(option, "4") != 4) throw std::runtime_error("CLI integer parser rejected a valid value");
    }
    cli::SpeculativeArgs speculative;
    if (!speculative.parse("--spec-ngram", "4")) throw std::runtime_error("Missing --spec-ngram");
    speculative.validate(true);
    const ServeSpeculation lookup{speculative.ngram};
    const InputEmbedding image{};
    const auto lookup_text = lookup.for_inputs({});
    const auto lookup_image = lookup.for_inputs({&image, 1});
    if (lookup_text.spec_ngram != 4 || lookup_image.spec_ngram != 0 || lookup_image.inputs_embeds.data() != &image)
        throw std::runtime_error("Serve prompt lookup must bypass image embeddings");
    if (!speculative.parse("--draft-model", "draft.gguf") || !speculative.parse("--draft-tokens", "6"))
        throw std::runtime_error("Missing serve draft arguments");
    reject([&] { speculative.validate(true); });
    speculative.parse("--spec-ngram", "0");
    reject([&] { speculative.validate(false); });
    speculative.validate(true);
    FusionModel draft(HybridModelConfig{});
    const ServeSpeculation companion{speculative.ngram, &draft, speculative.draft_tokens};
    const auto draft_text = companion.for_inputs({});
    const auto draft_image = companion.for_inputs({&image, 1});
    if (draft_text.draft_model != &draft || draft_text.draft_tokens != 6 ||
        draft_image.draft_model || draft_image.inputs_embeds.data() != &image)
        throw std::runtime_error("Serve draft model must bypass image embeddings");
    ServeSpeculation dflash2;
    dflash2.dflash2_checkpoint = "dflash2-dir";
    dflash2.draft_tokens = 7;
    dflash2.adaptive_draft = false;
    const auto dflash2_text = dflash2.for_inputs({});
    const auto dflash2_image = dflash2.for_inputs({&image, 1});
    if (!dflash2.enabled() || std::string_view(dflash2.mode()) != "dflash2" ||
        dflash2_text.dflash2_checkpoint != "dflash2-dir" || dflash2_text.draft_tokens != 7 ||
        dflash2_text.adaptive_draft != false || dflash2_image.adaptive_draft != false ||
        dflash2_image.dflash2_checkpoint != "dflash2-dir" || dflash2_image.draft_tokens != 7 ||
        dflash2_image.inputs_embeds.data() != &image || !dflash2.supports_images() ||
        lookup.supports_images() || companion.supports_images())
        throw std::runtime_error("Serve DFlash 2 must use features from the image-conditioned target");
    speculative.draft_path.clear();
    reject([&] { speculative.validate(true); });
    std::cout << "  [PASS] JSON nesting, schema/root and tool choice, JSON output budget, HTTP 413, and strict CLI integers\n";
    std::cout << "  [PASS] Serve speculative flags, mode validation and image-compatible drafts\n";
}

#ifdef FUSIONRT_ENABLE_CUDA
void test_cuda_graph_kv_headroom(CudaContext& ctx) {
    auto rewind = ctx.scratch_arena().scoped_rewind();
    const std::array layers{make_cuda_kv_view(ctx.scratch_arena(), DType::K8V4, 8 * kKvPageTokens, 1, 32)};
    CudaKvPool pool;
    CudaKvPool::Table table;
    const auto page = layers.front().page_bytes();
    pool.set_kv_vram_budget_bytes(8 * page);
    pool.ensure(ctx, layers, table, 0, kKvPageTokens + 1);
    const auto future = [&] { return pool.pending_growth_bytes(table, kKvPageTokens + 1, 3 * kKvPageTokens); };
    if (pool.reserved_bytes() != 2 * page || future() != page ||
        pool.pending_growth_bytes(table, 0, kKvPageTokens + 1) != 0)
        throw std::runtime_error("Graph admission must charge unallocated pages for this turn only");
    pool.ensure(ctx, layers, table, kKvPageTokens + 1, 3 * kKvPageTokens);
    pool.truncate(table, kKvPageTokens + 1);
    if (pool.reserved_bytes() != 3 * page || future() != 0)
        throw std::runtime_error("A rewound KV page stays physically allocated and can be reused without growth");
    ctx.synchronize();
    pool.release_unused_tail();
    if (future() != page) throw std::runtime_error("Released pages must count as future allocations again");
    ctx.synchronize();

    constexpr size_t MiB = 1024 * 1024;
    CudaMemoryBudget memory{1024 * MiB, 4096 * MiB, std::nullopt, true, 512 * MiB + page};
    if (!memory.has_graph_headroom(true, future()))
        throw std::runtime_error("Already-resident pages must not be charged against NVML free memory twice");
    --*memory.nvml_free;
    if (memory.has_graph_headroom(true, future()) || !memory.has_graph_headroom(true, 0))
        throw std::runtime_error("WDDM must reserve the one page this turn still needs");

    std::ostringstream logs;
    struct CaptureLog {
        std::streambuf* previous;
        ~CaptureLog() { std::clog.rdbuf(previous); }
    } capture_log{std::clog.rdbuf(logs.rdbuf())};
    CudaSpecGraphEntry draft, verify;
    int attempts = 0;
    const auto prepare = [&] {
        ++attempts;
        if (!memory.has_graph_headroom(true, future())) throw CudaGraphHeadroomError("intentional WDDM limit");
    };
    const auto body = [] { throw std::runtime_error("must not capture after the headroom guard fails"); };
    for (int turn = 0; turn < 2; ++turn) {
        CudaSpecGraphFallback fallback;
        for (uint64_t i = 0; i < 8; ++i) {
            for (auto* graph : {&draft, &verify})
                if (launch_cuda_spec_graph(ctx.stream(), *graph, {8 * turn + i, true}, i, true, body, prepare, &fallback))
                    throw std::runtime_error("Low WDDM headroom must use eager speculation");
        }
    }
    const auto warnings = logs.str();
    if (attempts != 2 || std::count(warnings.begin(), warnings.end(), '\n') != 2 ||
        warnings.find("intentional WDDM limit") == std::string::npos)
        throw std::runtime_error("WDDM capture denial must warn and retry at most once per turn");

    // A long session spills in logical order. The following short session must
    // not pin its last, large slab, and the archived bytes must still restore.
    constexpr int n = 6;
    pool.set_kv_host_budget_bytes((n + 1) * page);
    pool.ensure(ctx, layers, table, kKvPageTokens + 1, n * kKvPageTokens);
    std::array<uint8_t*, n> pointers{};
    const auto fetch = [&] {
        ctx.synchronize();
        FUSIONRT_CUDA_CHECK(cudaMemcpy(pointers.data(), layers.front().pages, sizeof(pointers), cudaMemcpyDeviceToHost));
    };
    fetch();
    for (int i = 0; i < n; ++i)
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(pointers[i], i + 1, page, ctx.stream()));
    if (!pool.spill_table_to_host(ctx, table) || pool.pages() || pool.host_pages() != n)
        throw std::runtime_error("Expected a fully archived KV session");
    CudaKvPool::Table short_turn;
    pool.ensure(ctx, layers, short_turn, 0, kKvPageTokens);
    ctx.synchronize();
    pool.release_unused_tail();
    if (pool.reserved_bytes() != 2 * page || pool.pages() != 1)
        throw std::runtime_error("Short turn pinned a released long-context slab");
    pool.truncate(short_turn, 0);
    pool.ensure(ctx, layers, table, n * kKvPageTokens, n * kKvPageTokens);
    fetch();
    std::vector<uint8_t> restored(page);
    for (int i = 0; i < n; ++i) {
        FUSIONRT_CUDA_CHECK(cudaMemcpy(restored.data(), pointers[i], page, cudaMemcpyDeviceToHost));
        if (!std::ranges::all_of(restored, [i](uint8_t value) { return value == i + 1; }))
            throw std::runtime_error("KV changed across tail release and restore");
    }
    // A shared short session beyond the long allocation keeps its address.
    CudaKvPool::Table peer, branch;
    pool.ensure(ctx, layers, peer, 0, kKvPageTokens);
    uint8_t* peer_data = nullptr;
    ctx.synchronize();
    FUSIONRT_CUDA_CHECK(cudaMemcpy(&peer_data, layers.front().pages, sizeof(peer_data), cudaMemcpyDeviceToHost));
    FUSIONRT_CUDA_CHECK(cudaMemsetAsync(peer_data, 42, page, ctx.stream()));
    pool.fork(branch, peer, kKvPageTokens);
    if (!pool.spill_table_to_host(ctx, table)) throw std::runtime_error("Cannot archive middle slab");
    pool.ensure(ctx, layers, short_turn, 0, kKvPageTokens);
    ctx.synchronize();
    std::array owners{&table, &short_turn, &peer, &branch};
    pool.release_empty_slabs(std::span(owners).first(3));
    if (pool.reserved_bytes() != 7 * page) throw std::runtime_error("Renumbered without all KV owners");
    pool.release_empty_slabs(owners);
    if (pool.reserved_bytes() != 3 * page || pool.pages() != 2)
        throw std::runtime_error("Idle interior KV slab was not released");
    pool.truncate(peer, 0);
    if (!pool.spill_table_to_host(ctx, branch)) throw std::runtime_error("Lost shared KV owner");
    pool.ensure(ctx, layers, branch, kKvPageTokens, kKvPageTokens);
    ctx.synchronize();
    uint8_t* data = nullptr;
    FUSIONRT_CUDA_CHECK(cudaMemcpy(&data, layers.front().pages, sizeof(data), cudaMemcpyDeviceToHost));
    FUSIONRT_CUDA_CHECK(cudaMemcpy(restored.data(), data, page, cudaMemcpyDeviceToHost));
    if (!std::ranges::all_of(restored, [](uint8_t value) { return value == 42; }))
        throw std::runtime_error("Shared KV changed across interior release");
    pool.truncate(branch, 0);
    pool.truncate(short_turn, 0);
    pool.truncate(table, 0);

    CudaKvPool fresh;
    CudaKvPool::Table imported;
    int calls = 0;
    const auto reclaim = [&](size_t target, bool failed) {
        if (failed || target != 2 * page || fresh.reserved_bytes() != 0)
            throw std::runtime_error("Disk import reclaimed KV space after allocation");
        ++calls;
    };
    const auto read_pages = [&](const auto& accept) {
        return calls == 1 && accept(restored) && accept(restored);
    };
    if (fresh.import_pages(ctx, layers, imported, 2 * kKvPageTokens,
                           [&](const auto& accept) { (void)read_pages(accept); return false; }, reclaim) ||
        fresh.pages() || calls != 1)
        throw std::runtime_error("Failed disk import leaked KV pages");
    if (!fresh.import_pages(ctx, layers, imported, 2 * kKvPageTokens, read_pages, reclaim) ||
        calls != 1 || fresh.pages() != 2)
        throw std::runtime_error("Disk retry reclaimed already available KV space");
    fresh.truncate(imported, 0);
}

void test_cuda_failed_graph_recapture(CudaContext& ctx) {
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    auto value = arena.alloc_tensor({1}, DType::I32);
    CudaGraphExec graph;
    auto capture = [&](int byte) {
        graph.capture(ctx.stream(), [&] {
            FUSIONRT_CUDA_CHECK(cudaMemsetAsync(value.ptr(), byte, value.nbytes(), ctx.stream()));
        });
    };
    auto check = [&](int pattern) {
        graph.launch(ctx.stream());
        if (*ctx.download(value).data<int32_t>() != pattern)
            throw std::runtime_error("CUDA Graph used an unexpected executable after recapture");
    };
    capture(1);
    check(0x01010101);
    auto& instantiate = CudaReviewTestAccess::instantiate(graph);
    auto real_instantiate = instantiate;
    instantiate = [](cudaGraphExec_t*, cudaGraph_t) { return cudaErrorInvalidValue; };
    bool failed = false;
    try { capture(2); } catch (const std::runtime_error&) { failed = true; }
    if (!failed || !graph.valid()) throw std::runtime_error("Failed recapture must preserve the previous CUDA Graph");
    check(0x01010101);
    instantiate = real_instantiate;
    capture(3);
    check(0x03030303);
    CudaSpecGraphEntry spec_entry;
    int captures = 0;
    for (bool fused : {true, false, false, true}) {
        const int byte = fused ? 4 : 5;
        if (!launch_cuda_spec_graph(ctx.stream(), spec_entry, {17, fused}, 1, true, [&] {
                ++captures;
                FUSIONRT_CUDA_CHECK(cudaMemsetAsync(value.ptr(), byte, value.nbytes(), ctx.stream()));
            }) || *ctx.download(value).data<int32_t>() != byte * 0x01010101) {
            throw std::runtime_error("Speculative graph replay used a previous execution mode");
        }
    }
    const auto failing = [] { throw std::runtime_error("intentional capture failure"); };
    if (launch_cuda_spec_graph(ctx.stream(), spec_entry, {18, true}, 1, true, failing) ||
        !launch_cuda_spec_graph(ctx.stream(), spec_entry, {17, true}, 1, true, failing))
        throw std::runtime_error("A failed speculative capture must preserve the previous key's graph");
    ctx.synchronize();
    if (captures != 3) throw std::runtime_error("Speculative graph key did not reuse exactly the matching mode");

    MiniGraph ir;
    ir.hidden_size = 32;
    ir.input_value = ir.new_value(32);
    const int boundary = ir.new_value(32);
    ir.output_value = ir.new_value(32);
    ir.add_node({.op = OpKind::MOE_FFN_BLOCK, .inputs = {ir.input_value}, .out = boundary, .output_cols = 32});
    ir.add_node({.op = OpKind::ADD_RESIDUAL, .inputs = {boundary, boundary}, .out = ir.output_value, .output_cols = 32});
    if (!cuda_ir_can_split(ir, 1, boundary))
        throw std::runtime_error("Valid single-activation MoE graph split rejected");
    ir.nodes.back().inputs.back() = ir.input_value;
    if (cuda_ir_can_split(ir, 1, boundary))
        throw std::runtime_error("MoE graph split lost a live input across the boundary");
    ir.nodes.back().inputs.back() = boundary;
    ir.values[boundary].cols = 16;
    if (cuda_ir_can_split(ir, 1, boundary))
        throw std::runtime_error("MoE graph split accepted a boundary with the wrong width");

    ctx.synchronize();
    graph.reset();
    arena.reset(mark);
    std::cout << "  [PASS] CUDA Graph preserves its executable after failed instantiation and supports recapture\n";
}
#endif

#ifdef FUSIONRT_ENABLE_CUDA
static void test_mtp_shortlist_mapping() {
    CudaModelWeights::NativeMtp mtp;
    constexpr int vocab = 2 * CudaModelWeights::NativeMtp::kShortlistCap + 1;
    alignas(16) uint8_t storage[16]{};
    Tensor head;
    head.data = storage;
    head.dtype = DType::Q4_K;
    const char* disabled = std::getenv("FUSIONRT_MTP_NO_SHORTLIST");
    if (mtp.output_rows(vocab) != vocab ||
        mtp.can_shortlist(head, 256, vocab) != !(disabled && disabled[0] == '1') ||
        mtp.can_shortlist(head, 256, vocab - 1) || mtp.can_shortlist(head, 32, vocab))
        throw std::runtime_error("MTP shortlist eligibility mismatch");
    mtp.d2t_host = {1, 0};
    if (mtp.can_shortlist(head, 256, vocab) || mtp.output_rows(vocab) != 2)
        throw std::runtime_error("Reduced MTP vocabulary must retain the sidecar map");
    for (int i = 2; i < vocab; ++i) mtp.d2t_host.push_back(i);
    if (mtp.can_shortlist(head, 256, vocab) || mtp.output_rows(vocab) != vocab)
        throw std::runtime_error("Full-size MTP permutation must retain the sidecar map");
}

void test_stage7a_speculative() {
    test_mtp_shortlist_mapping();
    std::cout << "Testing prompt lookup and draft model CUDA token parity...\n";
    CudaContext ctx(0, 32, 32);
    HybridModelConfig cfg;
    cfg.vocab_size = 8;
    cfg.num_layers = 4;
    cfg.dense.hidden_size = cfg.gdn.hidden_size = 128;
    cfg.dense.intermediate_size = cfg.gdn.intermediate_size = 192;
    cfg.dense.num_attention_heads = cfg.dense.num_key_value_heads = 2;
    cfg.gdn.num_k_heads = cfg.gdn.num_v_heads = 2;
    cfg.dense.max_seq_len = 256;
    std::vector<int32_t> prompt;
    for (int32_t a = 0; a < cfg.vocab_size; ++a) {
        for (int32_t b = 0; b < cfg.vocab_size; ++b) {
            prompt.push_back(a);
            prompt.push_back(b);
        }
    }
    constexpr int steps = 40;
    const std::vector<int32_t> repeated{1, 2, 3, 4, 1, 2, 3};
    std::vector<int32_t> input{3};
    std::atomic_bool cancel{true};
    lookup_draft(repeated, 1, input, &cancel);
    if (input.size() != 1) throw std::runtime_error("Cancelled prompt lookup must not emit a proposal");
    cancel = false;
    lookup_draft(repeated, 1, input, &cancel);
    if (input != std::vector<int32_t>{3, 4}) throw std::runtime_error("Prompt lookup lost the matching proposal");
    for (const char* arch : {"dense", "hybrid"}) {
        const auto mark = ctx.weight_arena().mark();
        {
            cfg.arch = arch;
            FusionModel target(cfg);
            target.init_synthetic(ctx, 505);
            const auto baseline = target.generate_cuda(ctx, prompt, steps, true, true);
            GenerationOptions options;
            options.spec_ngram = 4;
            GenerationStats stats;
            // Stream one token at a time so one AR measurement precedes the corpus match.
            options.on_token = [](int32_t) { return true; };
            const auto anchor = prompt.size() + 2;
            const auto prefix = std::span(baseline).first(anchor);
            const std::array<int32_t, 3> continuation{baseline[anchor],
                (baseline[anchor + 1] + 1) % cfg.vocab_size, 0};
            options.spec_corpus = sam_fixture(prefix, continuation);
            const auto actual = target.generate_cuda(ctx, prompt, steps, true, true, &stats, false, 0, -1, options);
            if (actual != baseline || stats.spec_accepted == 0 || stats.spec_accepted >= stats.spec_proposed ||
                stats.sam_verify_graph_steps == 0)
                throw std::runtime_error(std::string(arch) + " SAM graph must exercise partial rejection and match greedy IDs");

            options.reuse_prefix = true;
            const int first_steps = 5;
            const auto first_turn = target.generate_cuda(ctx, prompt, first_steps, true, true, &stats, false, 0, -1, options);
            if (!stats.spec_proposed || !std::ranges::equal(first_turn, std::span(baseline).first(first_turn.size())))
                throw std::runtime_error("SAM prefix fixture did not verify the first turn");
            const auto kept = std::span(first_turn).first(first_turn.size() - 1);
            const std::vector<int32_t> next_turn(kept.begin(), kept.end());
            GenerationOptions reuse_options;
            reuse_options.reuse_prefix = true;
            const auto resumed = target.generate_cuda(ctx, next_turn, steps - first_steps + 1, true, true,
                                                       &stats, false, 0, -1, reuse_options);
            if (resumed != baseline || stats.prefilled_tokens > 1)
                throw std::runtime_error("SAM retained the wrong prefix state or final logits");
            target.reset_kv_and_state(ctx);

            auto draft_cfg = cfg;
            draft_cfg.dense.max_seq_len = static_cast<int>(prompt.size()) + 8;
            FusionModel draft(draft_cfg);
            draft.init_synthetic(ctx, 505);
            options.spec_ngram = 0;
            options.spec_corpus.reset();
            options.on_token = {};
            options.draft_model = &draft;
            options.reuse_prefix = true;
            const auto run = [&](const std::vector<int32_t>& ids) {
                return target.generate_cuda(ctx, ids, steps, true, true, &stats, false, 0, -1, options);
            };
            const auto drafted = run(prompt);
            if (drafted != baseline || stats.spec_accepted == 0 ||
                stats.draft_prefilled_tokens != static_cast<int>(prompt.size()) || stats.draft_cached_tokens != 0 ||
                stats.draft_cutoff_position != draft_cfg.dense.max_seq_len || stats.draft_fallback != DraftFallback::context_limit)
                throw std::runtime_error(std::string(arch) + " draft cutoff must preserve accepted proposals and match greedy IDs" +
                    " (parity=" + std::to_string(drafted == baseline) + ", accepted=" + std::to_string(stats.spec_accepted) +
                    ", cached=" + std::to_string(stats.draft_cached_tokens) + ", prefilled=" +
                    std::to_string(stats.draft_prefilled_tokens) + ", cutoff=" + std::to_string(stats.draft_cutoff_position) + ")");
            if (run(prompt) != baseline || stats.draft_prefilled_tokens != 0 ||
                stats.draft_cached_tokens != static_cast<int>(prompt.size()))
                throw std::runtime_error(std::string(arch) + " draft replay must independently reuse the full prompt");

            auto oversized = prompt;
            oversized.resize(draft_cfg.dense.max_seq_len, 1);
            const auto expected = target.generate_cuda(ctx, oversized, steps, true, true);
            if (run(oversized) != expected || stats.speculative_active || stats.spec_proposed ||
                stats.draft_fallback != DraftFallback::context_limit || stats.draft_prefilled_tokens)
                throw std::runtime_error(std::string(arch) + " draft must skip prefill at its context limit");
            options.on_prefill = [](int, int) { return false; };
            options.on_token = [](int32_t) -> bool { throw std::runtime_error("Output after cancelled prefill"); };
            (void)run(prompt);
            if (!stats.cancelled) throw std::runtime_error("A false prefill callback must cancel generation");
            options.on_prefill = {};
            options.on_token = {};
            if (run(prompt) != baseline || stats.draft_cached_tokens != 0 || stats.prefilled_tokens != prompt.size())
                throw std::runtime_error("Cancelled target/draft histories must not be reused");
        }
        ctx.weight_arena().reset(mark);
    }
}

void test_review_speculation() {
    CudaContext ctx(0, 32, 8);
    constexpr int H = 256, V = 32;
    struct Fixture {
        std::string path = "test-review-speculation.gguf";
        ~Fixture() { std::error_code error; std::filesystem::remove(path, error); }
    } fixture;
    const std::map<std::string, GgufMetaValue> meta{
        {"general.architecture", std::string("qwen3")}, {"qwen3.block_count", uint32_t{1}},
        {"qwen3.embedding_length", uint32_t{H}}, {"qwen3.attention.head_count", uint32_t{4}},
        {"qwen3.attention.head_count_kv", uint32_t{1}}, {"qwen3.feed_forward_length", uint32_t{H}}
    };
    HostTensor embeddings({V,H}, DType::F32), lm_head({V,H}, DType::Q4_0);
    for (int i = 0; i < V; ++i) {
        auto* row = embeddings.data<float>() + i * H;
        row[0] = 1.0f;
        row[1] = 0.501f;
        row[2] = 0.5001f;
    }
    auto* blocks = lm_head.data<BlockQ4_0>();
    for (int i = 0; i < V * H / 32; ++i) {
        blocks[i].d = 0x3c00;
        std::fill_n(blocks[i].qs, 16, uint8_t{0x88});
    }
    // Token 1 wins in FP32, but channels 1 and 2 quantize to the same value in the decode activation.
    blocks[H / 32].qs[1] = 0x89;
    blocks[H / 32].qs[2] = 0x87;
    const std::vector<std::pair<std::string, HostTensor>> weights{
        {"token_embd.weight", std::move(embeddings)}, {"output.weight", std::move(lm_head)},
        {"output_norm.weight", make_ones_f32({H})},
        {"blk.0.attn_norm.weight", make_ones_f32({H})}, {"blk.0.ffn_norm.weight", make_ones_f32({H})},
        {"blk.0.attn_q.weight", HostTensor({H,H}, DType::F32)}, {"blk.0.attn_k.weight", HostTensor({64,H}, DType::F32)},
        {"blk.0.attn_v.weight", HostTensor({64,H}, DType::F32)}, {"blk.0.attn_output.weight", HostTensor({H,H}, DType::F32)},
        {"blk.0.ffn_gate.weight", HostTensor({H,H}, DType::F32)}, {"blk.0.ffn_up.weight", HostTensor({H,H}, DType::F32)},
        {"blk.0.ffn_down.weight", HostTensor({H,H}, DType::F32)}
    };
    std::string error;
    FusionModel target(HybridModelConfig{}), draft(HybridModelConfig{});
    if (!GgufFile::write_v3(fixture.path, meta, weights, &error) ||
        !target.load_gguf(ctx, fixture.path, &error, 64, true) ||
        !draft.load_gguf(ctx, fixture.path, &error, 64, true)) throw std::runtime_error(error);
    const std::vector<int32_t> invalid{-9, INT32_MAX, 0, INT32_MAX, -9, V - 1}, valid{0,V - 1,0,V - 1,0,V - 1};
    const auto baseline = target.generate_cuda(ctx, valid, 10, false, false);
    if (!std::all_of(baseline.begin() + valid.size(), baseline.end(), [](int32_t id) { return id == 0; }))
        throw std::runtime_error("Quantized speculative regression fixture must tie at token 0");
    GenerationStats stats;
    GenerationOptions options;
    options.draft_model = &draft;
    auto reject_invalid = [&] {
        try { (void)target.generate_cuda(ctx, invalid, 10, false, false, &stats, false, 0, -1, options); }
        catch (const std::invalid_argument& e) {
            if (std::string_view(e.what()).find("Token ID -9 at position 0 is outside vocabulary size 32") !=
                std::string_view::npos) return;
            throw;
        }
        throw std::runtime_error("Speculative generation accepted an invalid token");
    };
    reject_invalid();
    if (target.generate_cuda(ctx, valid, 10, false, false, &stats, false, 0, -1, options) != baseline ||
        stats.spec_proposed == 0 || stats.spec_accepted != stats.spec_proposed)
        throw std::runtime_error("Unfused draft verification changed quantized decode");
    options.draft_model = nullptr;
    options.spec_ngram = 4;
    options.spec_corpus = sam_fixture(std::span(baseline).first(valid.size() + 2), std::array<int32_t, 4>{});
    reject_invalid();
    if (target.generate_cuda(ctx, valid, 10, false, false, &stats, false, 0, -1, options) != baseline ||
        stats.spec_proposed == 0)
        throw std::runtime_error("Prompt lookup must preserve quantized decode");
    BpeTokenizer tok;
    tok.init_byte_fallback();
    JsonConstraint mismatched(tok, V + 1, true);
    options.json_constraint = &mismatched;
    bool rejected = false;
    try { (void)target.generate_cuda(ctx, valid, 10, false, false, nullptr, false, 0, -1, options); }
    catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("CUDA generation accepted a mismatched JSON vocabulary");

    HybridModelConfig cfg;
    cfg.vocab_size = 8192;
    cfg.num_layers = 1;
    cfg.dense.hidden_size = cfg.dense.head_dim = 64;
    cfg.dense.num_attention_heads = cfg.dense.num_key_value_heads = 1;
    cfg.dense.intermediate_size = 64;
    cfg.dense.max_seq_len = 64;
    FusionModel wide(cfg);
    wide.init_synthetic(ctx, 9);
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    ctx.set_prefill_batch(2);
    arena.alloc(arena.capacity() - arena.used() - 96 * 1024);
    const auto ordinary = wide.generate_cuda(ctx, valid, 4, true, false);
    options.spec_corpus = sam_fixture(std::span(ordinary).first(valid.size() + 2),
                                      std::span(ordinary).subspan(valid.size() + 2));
    options.json_constraint = nullptr;
    if (wide.prefill_batch_limit(ctx) != 2 || wide.prefill_batch_limit(ctx, true) != 1 ||
        wide.generate_cuda(ctx, valid, 4, true, false, &stats, false, 0, -1, options) != ordinary ||
        stats.spec_proposed != 0)
        throw std::runtime_error("Speculation must fall back when two verification logits rows do not fit");
    arena.reset(mark);
    std::cout << "  [PASS] Unfused quantized verification, clamped draft/lookup IDs, vocabulary guard and scratch fallback\n";
}
#endif

}  // namespace fusionrt::test
