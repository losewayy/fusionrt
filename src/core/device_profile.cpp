#include "fusionrt/device_profile.h"
#include "fusionrt/json.h"
#include "fusionrt/cost_model.h"

#include <climits>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace fusionrt {

static std::string cuda_uuid_key(std::string_view uuid) {
    if (uuid.size() >= 4 && (uuid[0] == 'G' || uuid[0] == 'g') &&
        (uuid[1] == 'P' || uuid[1] == 'p') && (uuid[2] == 'U' || uuid[2] == 'u') && uuid[3] == '-')
        uuid.remove_prefix(4);
    std::string key;
    for (unsigned char c : uuid) {
        if (c == '-') continue;
        key += static_cast<char>(c >= 'A' && c <= 'F' ? c + ('a' - 'A') : c);
    }
    return key;
}

bool DeviceIdentity::matches(const DeviceIdentity& actual) const {
    if (backend && backend != actual.backend) return false;
    if (actual.backend == Backend::CUDA && !uuid.empty())
        return !actual.uuid.empty() && cuda_uuid_key(uuid) == cuda_uuid_key(actual.uuid);
    if (index >= 0 && index != actual.index) return false;
    return uuid.empty() || std::ranges::equal(uuid, actual.uuid, [](unsigned char a, unsigned char b) {
        const auto lower = [](unsigned char c) { return c >= 'A' && c <= 'F' ? c + ('a' - 'A') : c; };
        return lower(a) == lower(b);
    });
}

std::string format_device_uuid(const void* bytes) {
    const auto* uuid = static_cast<const uint8_t*>(bytes);
    constexpr char hex[] = "0123456789abcdef";
    std::string result;
    result.reserve(36);
    for (size_t i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) result += '-';
        result += hex[uuid[i] >> 4];
        result += hex[uuid[i] & 15];
    }
    return result;
}

static DeviceIdentity read_identity(const JsonObject& fields, const char* uuid_key) {
    DeviceIdentity result;
    if (const auto it = fields.find("backend"); it != fields.end()) {
        const auto& value = it->second;
        if (!value.is_string()) throw std::runtime_error("Invalid calibration backend");
        for (const auto backend : {Backend::CPU, Backend::CUDA, Backend::Vulkan})
            if (value.as_string() == backend_name(backend)) result.backend = backend;
        if (!result.backend) throw std::runtime_error("Unknown calibration backend: " + value.as_string());
    }
    if (const auto it = fields.find("device_index"); it != fields.end()) {
        if (!it->second.is_int() || it->second.as_int() < 0 || it->second.as_int() > INT_MAX)
            throw std::runtime_error("Invalid calibration device index");
        result.index = static_cast<int>(it->second.as_int());
    }
    if (const auto it = fields.find(uuid_key); it != fields.end()) {
        if (!it->second.is_string()) throw std::runtime_error("Invalid calibration UUID");
        result.uuid = it->second.as_string();
    }
    return result;
}

static void read_storage_profile(const JsonValue& value, DeviceProfile& out) {
    if (value.is_null()) return;
    if (!value.is_object()) throw std::runtime_error("Invalid device profile field: storage");
    const auto& fields = value.as_object();
    const auto measurement = [&](const char* key, double& target) {
        const auto it = fields.find(key);
        if (it == fields.end() || it->second.is_null()) return;
        if (!it->second.is_number()) throw std::runtime_error(std::string("Invalid storage profile field: ") + key);
        const double number = it->second.as_double();
        if (!std::isfinite(number) || number < 0)
            throw std::runtime_error(std::string("Invalid storage profile field: ") + key);
        target = number;
    };
    measurement("rand4k_read_us", out.storage_rand4k_read_us);
    measurement("concurrent_read_64k_gbps", out.storage_read_64k_gbps);
    measurement("concurrent_read_256k_gbps", out.storage_read_256k_gbps);
    if (const auto it = fields.find("probe_bytes"); it != fields.end() && !it->second.is_null()) {
        if (it->second.is_int()) {
            if (it->second.as_int() < 0) throw std::runtime_error("Invalid storage profile field: probe_bytes");
            out.storage_probe_bytes = static_cast<uint64_t>(it->second.as_int());
        } else if (it->second.is_double()) {
            constexpr double kMaxExactDouble = 9007199254740992.0;
            const double number = it->second.as_double();
            if (!std::isfinite(number) || number < 0.0 || number > kMaxExactDouble)
                throw std::runtime_error("Invalid storage profile field: probe_bytes");
            out.storage_probe_bytes = static_cast<uint64_t>(number);
        } else {
            throw std::runtime_error("Invalid storage profile field: probe_bytes");
        }
    }
    if (const auto it = fields.find("direct_io"); it != fields.end() && !it->second.is_null()) {
        if (!it->second.is_bool()) throw std::runtime_error("Invalid storage profile field: direct_io");
        out.storage_direct_io = std::get<bool>(it->second.val);
    }
    out.has_storage_profile = out.storage_rand4k_read_us > 0.0 || out.storage_read_64k_gbps > 0.0 ||
                              out.storage_read_256k_gbps > 0.0;
}

DeviceProfile DeviceProfile::load(std::string path, DeviceIdentity device) {
    if (path.empty()) {
        if (const char* env = std::getenv("FUSIONRT_DEVICE_PROFILE")) path = env;
    }
    DeviceProfile out;
    if (path.empty()) return out;
    std::ifstream input(std::filesystem::path(std::u8string(path.begin(), path.end())), std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open device profile: " + path);
    std::ostringstream text;
    text << input.rdbuf();
    const auto root = JsonValue::parse(text.str());
    if (!root.is_object()) throw std::runtime_error("Expected a device_profile.v1 object");
    const auto& fields = root.as_object();
    out.loaded_from_file = true;
    if (const auto date = fields.find("generated_at"); date != fields.end() && date->second.is_string())
        out.generated_at = date->second.as_string();
    if (const auto it = fields.find("roofline_by_device"); it != fields.end()) {
        if (!it->second.is_array()) throw std::runtime_error("Expected per-device roofline measurements");
        const JsonObject* selected = nullptr;
        for (const auto& row : it->second.as_array()) {
            if (!row.is_object()) continue;
            const auto identity = read_identity(row.as_object(), "uuid");
            if (!identity.backend || identity.index < 0 || !device.matches(identity)) continue;
            if (selected) throw std::runtime_error("Multiple matching roofline device summaries");
            selected = &row.as_object();
            out.device = identity;
        }
        if (!selected) throw std::runtime_error("No matching roofline device summary");
        const auto number = [&](const char* key) {
            const auto value = selected->find(key);
            if (value == selected->end() || !value->second.is_number()) return 0.0;
            const auto n = value->second.as_double();
            if (!(std::isfinite(n) && n >= 0)) throw std::runtime_error("Invalid roofline measurement");
            return n;
        };
        const auto capacity = [&](const char* key) -> uint64_t {
            const auto value = selected->find(key);
            if (value == selected->end()) return 0;
            if (!value->second.is_int() || value->second.as_int() < 0)
                throw std::runtime_error("Invalid roofline cache capacity");
            return static_cast<uint64_t>(value->second.as_int());
        };
        out.measured_hbm_bw_gbps = number("hbm_bw_gbs");
        out.measured_l2_bw_gbps = number("l2_bw_gbs");
        out.measured_fp16_tc_tflops = number("fp16_tflops");
        out.measured_int8_tc_tflops = number("int8_tops");
        out.measured_vram_copy_bw_gbps = number("vram_copy_bw_gbs");
        out.measured_dp4a_gemv_gbps = number("dp4a_gemv_gbs");
        out.launch_floor_us = number("launch_floor_us");
        out.empirical_l2_bytes = capacity("empirical_l2_bytes");
        out.reported_l2_bytes = capacity("reported_l2_bytes");
        if (!out.empirical_l2_bytes && !out.reported_l2_bytes) {
            const auto heuristic = selected->find("l2_size_heuristic");
            if (heuristic == selected->end() || !(heuristic->second.is_bool() && std::get<bool>(heuristic->second.val)))
                out.reported_l2_bytes = capacity("l2_size_bytes");
        }
        if (const auto storage = selected->find("storage"); storage != selected->end())
            read_storage_profile(storage->second, out);
        else if (const auto root_storage = fields.find("storage"); root_storage != fields.end())
            read_storage_profile(root_storage->second, out);
        return out;
    }
    auto schema = fields.find("schema_version");
    if (schema == fields.end() || !schema->second.is_string() ||
        schema->second.as_string() != "device_profile.v1") {
        throw std::runtime_error("Expected schema_version device_profile.v1: " + path);
    }
    auto integer = [&](const char* name, int64_t fallback, int64_t min, int64_t max) {
        auto it = fields.find(name);
        if (it == fields.end() || it->second.is_null()) return fallback;
        const auto& value = it->second;
        if (!value.is_int() || value.as_int() < min || value.as_int() > max) {
            throw std::runtime_error(std::string("Invalid device profile field: ") + name);
        }
        return value.as_int();
    };
    auto measurement = [&](const char* name) {
        auto it = fields.find(name);
        if (it == fields.end() || it->second.is_null()) return 0.0;
        const auto& value = it->second;
        if (!value.is_number()) {
            throw std::runtime_error(std::string("Invalid device profile field: ") + name);
        }
        const double number = value.as_double();
        if (!std::isfinite(number) || number < 0) {
            throw std::runtime_error(std::string("Invalid device profile field: ") + name);
        }
        return number;
    };
    auto optional_string = [&](const char* name) -> std::string {
        auto it = fields.find(name);
        if (it == fields.end() || it->second.is_null()) return {};
        if (!it->second.is_string()) {
            throw std::runtime_error(std::string("Invalid device profile field: ") + name);
        }
        return it->second.as_string();
    };
    auto boolean = [&](const char* name) {
        auto it = fields.find(name);
        if (it == fields.end()) return false;
        if (!it->second.is_bool()) {
            throw std::runtime_error(std::string("Invalid device profile field: ") + name);
        }
        return std::get<bool>(it->second.val);
    };
    const auto crossover = integer("mmq_crossover_m", 0, 0, INT_MAX);
    if (crossover > 0) out.mmq_crossover_m = static_cast<int>(crossover);
    out.empirical_l2_bytes = static_cast<uint64_t>(integer("empirical_l2_bytes", 0, 0, INT64_MAX));
    out.preferred_gemv_warps = static_cast<int>(integer("preferred_gemv_warps", 0, 0, INT_MAX));
    out.preferred_gemv_rows_per_warp = static_cast<int>(integer("preferred_gemv_rows_per_warp", 0, 0, INT_MAX));
    out.sm_count = static_cast<int>(integer("sm_count", 0, 0, INT_MAX));
    out.vram_total_mb = measurement("vram_total_mb");
    out.measured_hbm_bw_gbps = measurement("measured_hbm_bw_gbps");
    out.measured_vram_copy_bw_gbps = measurement("measured_vram_copy_bw_gbps");
    out.measured_l2_bw_gbps = measurement("measured_l2_bw_gbps");
    out.measured_fp16_tc_tflops = measurement("measured_fp16_tc_tflops");
    out.measured_int8_tc_tflops = measurement("measured_int8_tc_tflops");
    out.measured_dp4a_gemv_gbps = measurement("measured_dp4a_gemv_gbps");
    out.launch_floor_us = measurement("launch_floor_us");
    out.graph_replay_us = measurement("graph_replay_us");
    out.empirical_l1_kb = static_cast<int>(integer("empirical_l1_kb", 0, 0, INT_MAX));
    out.reported_l2_bytes = static_cast<uint64_t>(integer("reported_l2_bytes", 0, 0, INT64_MAX));
    out.heuristic_l2_bytes = static_cast<uint64_t>(integer("heuristic_l2_bytes", 0, 0, INT64_MAX));
    if (out.reported_l2_bytes == 0 && out.heuristic_l2_bytes == 0) {
        const auto fallback_l2 = static_cast<uint64_t>(integer("l2_size_bytes", 0, 0, INT64_MAX));
        const auto h = fields.find("l2_size_heuristic");
        const bool is_heuristic = h != fields.end() && !h->second.is_null() &&
            (h->second.is_bool() ? std::get<bool>(h->second.val)
                                 : throw std::runtime_error("Invalid device profile field: l2_size_heuristic"));
        if (is_heuristic) out.heuristic_l2_bytes = fallback_l2;
        else out.reported_l2_bytes = fallback_l2;
    }
    out.host_ram_mb = measurement("host_ram_mb");
    out.cpu_ddr_bw_gbps = measurement("cpu_ddr_bw_gbps");
    out.cpu_q4_gemv_gbps = measurement("cpu_q4_gemv_gbps");
    out.pcie_h2d_gbps = measurement("pcie_h2d_gbps");
    out.pcie_d2h_gbps = measurement("pcie_d2h_gbps");
    out.pcie_latency_us = measurement("pcie_latency_us");
    out.pcie_h2d_latency_us = measurement("pcie_h2d_latency_us");
    out.pcie_d2h_latency_us = measurement("pcie_d2h_latency_us");
    out.pcie_latency_source = optional_string("pcie_latency_source");
    const bool has_graph_measurement = out.launch_floor_us > 0.0 || out.graph_replay_us > 0.0;
    const bool json_recommends_graph = boolean("recommend_cuda_graph");
    out.recommend_cuda_graph = has_graph_measurement ? json_recommends_graph : true;
    out.preferred_mmq_tile_m = static_cast<int>(integer("preferred_mmq_tile_m", 0, 0, INT_MAX));
    out.preferred_mmq_tile_n = static_cast<int>(integer("preferred_mmq_tile_n", 0, 0, INT_MAX));
    out.preferred_vk_gemv_rows = static_cast<int>(integer("preferred_vk_gemv_rows", 0, 0, INT_MAX));
    out.vk_supports_int_dot = boolean("vk_supports_int_dot");
    out.calibrated = boolean("calibrated");
    out.device = read_identity(fields, "device_uuid");
    const auto version = fields.find("mmq_implementation");
    const auto implementation = version != fields.end() && version->second.is_string()
        ? std::string_view(version->second.as_string()) : std::string_view{};
    const bool legacy_mmq = implementation == "fusionrt.codec-mmq-int8.v1";
    const auto measurements = fields.find("mmq_measurements");
    if (out.device.backend == Backend::CUDA && !out.device.uuid.empty() &&
        (legacy_mmq || implementation == kMmqCalibrationImplementation) &&
        measurements != fields.end() && measurements->second.is_array()) {

        for (const auto& row : measurements->second.as_array()) {
            if (!row.is_object()) continue;
            const auto field = [&](const char* key) -> const JsonValue& {
                static const JsonValue missing;
                const auto& object = row.as_object();
                const auto it = object.find(key);
                return it != object.end() ? it->second : missing;
            };
            const auto dimension = [&](const char* key, int min = 1) {
                const auto& value = field(key);
                return value.is_int() && value.as_int() >= min && value.as_int() <= INT_MAX
                    ? static_cast<int>(value.as_int()) : -1;
            };
            const auto& dtype = field("dtype");
            const auto& resident = field("l2_resident");
            const double us = field("median_us").as_double();
            const int m = dimension("m"), n = dimension("n"), k = dimension("k");
            std::optional<unsigned> id;
            bool valid = true;
            for (const auto* key : {"stable_candidate_id", "candidate_id", "candidate_key"}) {
                const auto& value = field(key);
                if (value.is_null()) continue;
                const auto resolved = value.is_string() ? cost_detail::mmq_candidate_id(value.as_string()) :
                    value.is_int() && std::string_view(key) == "candidate_id" && value.as_int() >= 0 &&
                    static_cast<uint64_t>(value.as_int()) < std::size(cost_detail::mmq_tiles)
                        ? std::optional<unsigned>(static_cast<unsigned>(value.as_int())) : std::nullopt;
                if (!resolved || (id && id != resolved)) { valid = false; break; }
                id = resolved;
            }
            const int shared = dimension("shared_bytes");
            if (!valid || !id || !dtype.is_string() || !resident.is_bool() || m < 0 || n < 0 || k < 0 ||
                shared < 0 || !std::isfinite(us) || us <= 0) continue;
            if (legacy_mmq && *id >= static_cast<unsigned>(MmqTileConfig::M128N128Expanded)) continue;
            for (const auto format : cost_detail::tuned_mmq_formats) {
                if (dtype.as_string() == dtype_name(format)) {
                    out.mmq_measurements.push_back({format, m, n, k, *id,
                                                   shared, std::get<bool>(resident.val), us});
                    break;
                }
            }
        }
    }
    if (const auto storage = fields.find("storage"); storage != fields.end())
        read_storage_profile(storage->second, out);
    return out;
}

}  // namespace fusionrt
