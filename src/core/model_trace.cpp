#include "fusionrt/models.h"
#include "fusionrt/json.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace fusionrt {
namespace {

void write_trace(const std::string& path, const JsonValue& document) {
    std::ofstream out(std::filesystem::path(std::u8string(path.begin(), path.end())), std::ios::binary);
    out << document.dump() << '\n';
    out.flush();
    out.close();
    if (!out) throw std::runtime_error("Cannot write trace: " + path);
}

int64_t add_counter(int64_t a, int64_t b) {
    if (a < 0 || b < 0) throw std::invalid_argument("Negative operator trace counter");
    return b > INT64_MAX - a ? INT64_MAX : a + b;
}

}  // namespace

void MoeTraceWork::add(const MoeTraceWork& other) {
    hot_routes = add_counter(hot_routes, other.hot_routes);
    borrowed_routes = add_counter(borrowed_routes, other.borrowed_routes);
    cold_routes = add_counter(cold_routes, other.cold_routes);
    grouped_routes = add_counter(grouped_routes, other.grouped_routes);
    gpu_bytes = add_counter(gpu_bytes, other.gpu_bytes);
    cpu_bytes = add_counter(cpu_bytes, other.cpu_bytes);
    pcie_d2h_bytes = add_counter(pcie_d2h_bytes, other.pcie_d2h_bytes);
    pcie_h2d_bytes = add_counter(pcie_h2d_bytes, other.pcie_h2d_bytes);
    streamed_routes = add_counter(streamed_routes, other.streamed_routes);
    cpu_routes = add_counter(cpu_routes, other.cpu_routes);
    cpu_tiles = add_counter(cpu_tiles, other.cpu_tiles);
    cpu_weight_bytes = add_counter(cpu_weight_bytes, other.cpu_weight_bytes);
    input_wait_ms += other.input_wait_ms;
    staging_ms += other.staging_ms;
    cpu_compute_ms += other.cpu_compute_ms;
    admission_ms += other.admission_ms;
}

void OpTrace::bind_device(DeviceIdentity identity) {
    if (!device.matches(identity)) throw std::invalid_argument("Operator trace spans different devices");
    device = std::move(identity);
}

void OpTrace::add(OpTiming work) {
    if (!std::isfinite(work.total_ms) || work.total_ms <= 0) return;
    auto op = std::find_if(ops.begin(), ops.end(), [&](const auto& row) {
        return row.name == work.name && row.kind == work.kind && row.compute_class == work.compute_class &&
               row.execution == work.execution;
    });
    if (op == ops.end()) {
        ops.push_back(std::move(work));
        return;
    }
    op->total_ms += work.total_ms;
    if (!std::isfinite(op->total_ms)) throw std::overflow_error("Operator trace time overflow");
    op->calls = add_counter(op->calls, work.calls);
    op->bytes = add_counter(op->bytes, work.bytes);
    op->flops = add_counter(op->flops, work.flops);
    op->working_set_bytes = std::max(op->working_set_bytes, work.working_set_bytes);
    if (work.moe) {
        if (!op->moe) op->moe.emplace();
        op->moe->add(*work.moe);
    }
}

void OpTrace::write(const std::string& path, const std::string& model, const DeviceProfile* profile) const {
    JsonArray rows;
    double total_ms = 0.0;
    for (const auto& op : ops) {
        if (!std::isfinite(op.total_ms) || op.total_ms <= 0) continue;
        total_ms += op.total_ms;
        JsonObject row{{"name", op.name}, {"kind", op.kind}, {"calls", op.calls},
                       {"total_ms", op.total_ms}, {"bytes", op.bytes}, {"flops", op.flops}};
        if (op.working_set_bytes > 0) row.emplace("working_set_bytes", op.working_set_bytes);
        if (device.backend) row.emplace("backend", backend_name(*device.backend));
        if (!op.compute_class.empty()) row.emplace("compute_class", op.compute_class);
        if (!op.execution.empty()) row.emplace("execution", op.execution);
        if (op.moe) {
            const auto& m = *op.moe;
            row.emplace("routes", JsonObject{{"hot", m.hot_routes}, {"borrowed", m.borrowed_routes},
                                             {"cold", m.cold_routes}, {"grouped", m.grouped_routes},
                                             {"streamed", m.streamed_routes}, {"cpu", m.cpu_routes}, {"cpu_tiles", m.cpu_tiles}});
            row.emplace("traffic_bytes", JsonObject{{"gpu", m.gpu_bytes}, {"cpu", m.cpu_bytes},
                                                     {"cpu_weight_scans", m.cpu_weight_bytes},
                                                     {"pcie_d2h", m.pcie_d2h_bytes}, {"pcie_h2d", m.pcie_h2d_bytes}});
            row.emplace("moe_host_ms", JsonObject{{"input_wait", m.input_wait_ms}, {"staging", m.staging_ms},
                                                 {"cpu_compute", m.cpu_compute_ms}, {"admission", m.admission_ms}});
        }
        rows.emplace_back(std::move(row));
    }
    if (rows.empty()) throw std::runtime_error("No operator timings were recorded");
    if (!std::isfinite(total_ms)) throw std::overflow_error("Operator trace total time overflow");
    JsonObject document{{"model", model}, {"mode", mode}, {"total_ms", total_ms}, {"ops", std::move(rows)},
                        {"timing_kind", "sum_of_operator_events"}, {"traffic_kind", "logical_estimate"}};
    if (device_batch_ms > 0) document.emplace("device_batch_ms", device_batch_ms);
    if (traced_wall_ms > 0) document.emplace("traced_wall_ms", traced_wall_ms);
    if (device.backend) {
        document.emplace("backend", backend_name(*device.backend));
        document.emplace("device_index", device.index);
        document.emplace("device_uuid", device.uuid);
    }
    if (profile) {
        JsonObject applied{{"loaded_from_file", profile->loaded_from_file}, {"calibrated", profile->calibrated},
                           {"recommend_cuda_graph", profile->recommend_cuda_graph},
                           {"measured_hbm_bw_gbps", profile->measured_hbm_bw_gbps},
                           {"cpu_q4_gemv_gbps", profile->cpu_q4_gemv_gbps},
                           {"pcie_h2d_gbps", profile->pcie_h2d_gbps},
                           {"mmq_measurement_count", static_cast<int64_t>(profile->mmq_measurements.size())}};
        if (!profile->generated_at.empty()) applied.emplace("generated_at", profile->generated_at);
        if (profile->device.backend) applied.emplace("backend", backend_name(*profile->device.backend));
        if (profile->device.index >= 0) applied.emplace("device_index", profile->device.index);
        if (!profile->device.uuid.empty()) applied.emplace("device_uuid", profile->device.uuid);
        document.emplace("applied_device_profile", std::move(applied));
    }
    write_trace(path, document);
}

void LayerTrace::write(const std::string& path, const std::string& model) const {
    JsonArray rows;
    for (size_t layer = 0; layer < outputs.size(); ++layer) {
        const auto& output = outputs[layer];
        if (output.empty()) throw std::runtime_error("Missing output for layer " + std::to_string(layer));
        double sum = 0.0, squares = 0.0, max_abs = 0.0;
        JsonArray sample;
        for (double value : output) {
            if (!std::isfinite(value)) throw std::runtime_error("Nonfinite activation in layer trace");
            sum += value;
            squares += value * value;
            max_abs = std::max(max_abs, std::abs(value));
            if (sample.size() < 16) sample.emplace_back(value);
        }
        rows.emplace_back(JsonObject{{"layer", static_cast<int64_t>(layer)}, {"op", "layer_out"},
                                     {"norm_l2", std::sqrt(squares)}, {"mean", sum / output.size()},
                                     {"max_abs", max_abs}, {"sample", std::move(sample)}});
    }
    write_trace(path, JsonObject{{"model", model}, {"layers", std::move(rows)}});
}

}  // namespace fusionrt
