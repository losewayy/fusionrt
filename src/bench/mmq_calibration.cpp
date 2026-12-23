#include "fusionrt/bench.h"
#include "fusionrt/cost_model.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/cuda_kernels.h"
#include "fusionrt/dit_ops.h"
#include "fusionrt/repack.h"

#include <cmath>
#include <random>
#include <stdexcept>

namespace fusionrt::bench {

std::vector<BenchmarkEntry> measure_mmq_calibration(CudaContext& ctx) {
    const auto device = ctx.activate();
    const auto& info = ctx.info();
    if (info.device_uuid.empty()) throw std::runtime_error("MMQ calibration requires a CUDA device UUID");

    constexpr int m = 256, n = 4096, k = 4096;
    constexpr auto type = DType::Q5_KA;
    const auto candidates = cuda_ops::mmq_calibration_candidates(type, m);
    if (candidates.empty()) throw std::runtime_error("No runnable Q5_KA MMQ tiles on the selected CUDA device");
    const std::string dtype = dtype_name(type);

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> activation(-1.0f, 1.0f);
    HostTensor input({m, k}, DType::F32);
    for (int i = 0; i < m * k; ++i) input.data<float>()[i] = activation(rng);
    HostTensor original({n, k}, DType::Q5_K);
    for (auto& value : original.storage) value = static_cast<uint8_t>(rng());
    for (int i = 0; i < n * (k / 256); ++i) {
        auto& block = original.data<BlockQ5_K>()[i];
        block.d = fp32_to_fp16(0.004f);
        block.dmin = fp32_to_fp16(0.06f);
    }
    HostTensor packed({n, k}, type);
    if (!repack::repack_matrix_blocks(original.data<BlockQ5_K>(), DType::Q5_K, packed.data<BlockQ5_KA>(), type, n, k))
        throw std::runtime_error("Q5_KA calibration weight repack failed");

    const auto x = ctx.upload(input, false);
    const auto w = ctx.upload(packed);
    auto q8 = ctx.scratch_arena().alloc_tensor({m, k}, DType::Q8_1);
    auto y = ctx.scratch_arena().alloc_tensor({m, n}, DType::F32);
    const auto stream = ctx.stream();
    cuda_ops::dit_quantize_x_q8_1(x.ptr<float>(), DType::F32, q8.ptr<BlockQ8_1>(), m, k, stream);
    ctx.synchronize();

    const bool l2_resident = q8.nbytes() + w.nbytes() + y.nbytes() <= info.l2_cache_bytes;
    const auto launch = [&](unsigned id) {
        cuda_ops::launch_mmq_calibration_candidate(type, id, q8.ptr<BlockQ8_1>(), w.ptr<BlockQ5_KA>(),
                                                   y.ptr<float>(), m, n, k, stream);
    };
    for (int warmup = 0; warmup < kMmqCalibrationWarmupIters; ++warmup) {
        for (const auto& candidate : candidates) launch(candidate.first);
    }
    ctx.synchronize();

    CudaTimingEvent start, stop;
    std::vector<std::vector<double>> samples(candidates.size());
    for (int round = 0; round < kMmqCalibrationMeasuredIters; ++round) {
        for (size_t offset = 0; offset < candidates.size(); ++offset) {
            // Rotate trials to distribute clocks and temperature changes.
            const auto index = (round + offset) % candidates.size();
            if (!l2_resident) ctx.flush_l2();
            start.record(stream);
            launch(candidates[index].first);
            stop.record(stream);
            FUSIONRT_CUDA_CHECK(cudaGetLastError());
            stop.synchronize();
            samples[index].push_back(stop.elapsed_since(start));
        }
    }

    std::vector<BenchmarkEntry> entries;
    entries.reserve(candidates.size());
    for (size_t index = 0; index < candidates.size(); ++index) {
        const auto [id, shared] = candidates[index];
        const auto key = cost_detail::mmq_tiles[id].id;
        BenchmarkEntry entry;
        entry.id = "cuda" + std::to_string(info.device_id) + ".mmq." + dtype + "." +
                   std::to_string(m) + "." + std::to_string(n) + "." + std::to_string(k) + "." +
                   (l2_resident ? "l2." : "cold.") + std::string(key);
        entry.suite = "mmq";
        entry.name = dtype + " INT8 MMQ " + std::string(key);
        entry.backend = "cuda";
        entry.device_index = info.device_id;
        entry.device_uuid = info.device_uuid;
        entry.dtype = dtype;
        entry.timing = compute_timing_stats(std::move(samples[index]));
        if (std::isfinite(entry.timing.median) && entry.timing.median > 0.0) {
            entry.achieved_tflops = 2.0 * m * n * k / (entry.timing.median * 1e9);
            entry.bottleneck = "compute_bound";
        } else {
            entry.status = "fail";
            entry.notes = "CUDA events did not produce a positive median";
        }
        entry.mmq_calibration = MmqMeasurement{type, m, n, k, id, shared, l2_resident, entry.timing.median * 1000.0};
        entries.push_back(std::move(entry));
    }
    return entries;
}

}  // namespace fusionrt::bench
#endif
