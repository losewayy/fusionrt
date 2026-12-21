#pragma once

#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <locale>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fusionrt {

struct LoopSpec {
    int start = -1;
    int end = -1;
    int repeats = 0;
    float lambda = 1.0f;
    bool pin_routes = false;

    bool active() const noexcept { return repeats > 0; }
    bool operator==(const LoopSpec&) const = default;

    static LoopSpec parse(std::string_view spec) {
        if (spec.empty()) return LoopSpec{};

        std::vector<std::string_view> parts;
        size_t pos = 0;
        while (true) {
            const size_t sep = spec.find(':', pos);
            if (sep == std::string_view::npos) {
                parts.push_back(spec.substr(pos));
                break;
            }
            parts.push_back(spec.substr(pos, sep - pos));
            pos = sep + 1;
        }

        if (parts.size() < 2 || parts.size() > 5) {
            throw std::invalid_argument(
                "Invalid loop spec '" + std::string(spec) +
                "': expected START:END[:REPEATS[:LAMBDA[:pin]]]");
        }

        auto parse_int = [&](std::string_view tok, const char* name) -> int {
            if (tok.empty()) {
                throw std::invalid_argument(
                    std::string("Empty ") + name + " in loop spec '" + std::string(spec) + "'");
            }
            int value = 0;
            const char* begin = tok.data();
            const char* finish = begin + tok.size();
            const auto [ptr, ec] = std::from_chars(begin, finish, value);
            if (ec != std::errc{} || ptr != finish) {
                throw std::invalid_argument(
                    std::string("Invalid ") + name + " '" + std::string(tok) +
                    "' in loop spec '" + std::string(spec) + "'");
            }
            return value;
        };

        auto parse_positive_float = [&](std::string_view tok) -> float {
            if (tok.empty() ||
                std::isspace(static_cast<unsigned char>(tok.front())) ||
                std::isspace(static_cast<unsigned char>(tok.back()))) {
                throw std::invalid_argument(
                    "Invalid lambda '" + std::string(tok) +
                    "' in loop spec '" + std::string(spec) + "'");
            }
            std::string buf(tok);
            std::istringstream iss(buf);
            iss.imbue(std::locale::classic());
            double parsed = 0.0;
            if (!(iss >> parsed) || iss.peek() != std::char_traits<char>::eof()) {
                throw std::invalid_argument(
                    "Invalid lambda '" + std::string(tok) +
                    "' in loop spec '" + std::string(spec) + "'");
            }
            const float value = static_cast<float>(parsed);
            if (!std::isfinite(value) || value <= 0.0f) {
                throw std::invalid_argument(
                    "Loop lambda must be finite and > 0 in loop spec '" + std::string(spec) + "'");
            }
            return value;
        };

        LoopSpec out;
        out.start = parse_int(parts[0], "start");
        out.end = parse_int(parts[1], "end");
        if (out.start < 0) {
            throw std::invalid_argument(
                "Loop start must be >= 0 in loop spec '" + std::string(spec) + "'");
        }
        if (out.end < out.start) {
            throw std::invalid_argument(
                "Loop end must be >= start in loop spec '" + std::string(spec) + "'");
        }

        out.repeats = (parts.size() >= 3) ? parse_int(parts[2], "repeats") : 1;
        if (out.repeats < 0) {
            throw std::invalid_argument(
                "Loop repeats must be >= 0 in loop spec '" + std::string(spec) + "'");
        }

        out.lambda = (parts.size() >= 4) ? parse_positive_float(parts[3]) : 1.0f;

        if (parts.size() == 5) {
            if (parts[4] != "pin") {
                throw std::invalid_argument(
                    "Invalid loop option '" + std::string(parts[4]) +
                    "' in loop spec '" + std::string(spec) + "': only 'pin' is allowed");
            }
            out.pin_routes = true;
        }
        return out;
    }

    std::string to_string() const {
        if (!active() && start < 0 && end < 0) return {};
        std::ostringstream oss;
        oss.imbue(std::locale::classic());
        oss << start << ':' << end << ':' << repeats << ':'
            << std::setprecision(std::numeric_limits<float>::max_digits10) << lambda;
        if (pin_routes) oss << ":pin";
        return oss.str();
    }
};

struct LoopLayerDesc {
    bool has_kv = false;
    bool has_shared_kv = false;
    int kv_source_layer = -1;
    size_t dense_index = 0;
    bool has_gdn = false;
    size_t gdn_index = 0;
    bool has_qsa = false;
    size_t qsa_index = 0;
    bool has_moe = false;
};

struct LoopStep {
    int physical_layer = -1;
    int kv_slot = -1;
    int gdn_slot = -1;
    int qsa_slot = -1;
    int pass_idx = 0;
    bool updates_temporal = true;
    bool is_loop_block_start = false;
    bool is_loop_block_end = false;
    float blend_lambda = 1.0f;
    int route_pin_from_step = -1;
    int route_pin_slot = -1;
    bool route_pin_write = false;
};

struct LoopPlan {
    LoopSpec spec{};
    int physical_layers = 0;
    std::vector<LoopStep> steps;
    std::vector<size_t> kv_slot_to_dense;
    std::vector<size_t> gdn_slot_to_gdn;
    std::vector<size_t> qsa_slot_to_qsa;
    int num_route_pin_slots = 0;

    bool enabled() const noexcept { return spec.repeats > 0 && !steps.empty(); }

    uint64_t signature() const noexcept {
        if (!enabled()) return 0;
        uint64_t h = 14695981039346656037ULL;
        const auto mix_u32 = [&](uint32_t v) noexcept {
            for (int shift = 0; shift < 32; shift += 8) {
                h ^= static_cast<uint64_t>((v >> shift) & 0xFFu);
                h *= 1099511628211ULL;
            }
        };
        mix_u32(static_cast<uint32_t>(spec.start));
        mix_u32(static_cast<uint32_t>(spec.end));
        mix_u32(static_cast<uint32_t>(spec.repeats));
        mix_u32(std::bit_cast<uint32_t>(spec.lambda));
        mix_u32(spec.pin_routes ? 1u : 0u);
        mix_u32(static_cast<uint32_t>(physical_layers));
        return h;
    }

    static LoopPlan build(const LoopSpec& spec, std::span<const LoopLayerDesc> layers) {
        LoopPlan plan;
        plan.spec = spec;
        plan.physical_layers = static_cast<int>(layers.size());

        std::vector<int> base_kv_slot(layers.size(), -1);
        std::vector<int> base_gdn_slot(layers.size(), -1);
        std::vector<int> base_qsa_slot(layers.size(), -1);

        for (size_t i = 0; i < layers.size(); ++i) {
            const auto& d = layers[i];
            if (d.has_kv && !d.has_shared_kv && d.kv_source_layer < 0) {
                base_kv_slot[i] = static_cast<int>(plan.kv_slot_to_dense.size());
                plan.kv_slot_to_dense.push_back(d.dense_index);
            }
            if (d.has_gdn) {
                base_gdn_slot[i] = static_cast<int>(plan.gdn_slot_to_gdn.size());
                plan.gdn_slot_to_gdn.push_back(d.gdn_index);
            }
            if (d.has_qsa) {
                base_qsa_slot[i] = static_cast<int>(plan.qsa_slot_to_qsa.size());
                plan.qsa_slot_to_qsa.push_back(d.qsa_index);
            }
        }

        if (!spec.active()) {
            return plan;
        }

        const int num_layers = static_cast<int>(layers.size());
        if (spec.start < 0 || spec.end < spec.start || spec.end >= num_layers) {
            throw std::invalid_argument(
                "Loop range [" + std::to_string(spec.start) + ", " + std::to_string(spec.end) +
                "] is out of bounds for model with " + std::to_string(num_layers) + " layers");
        }
        if (!std::isfinite(spec.lambda) || spec.lambda <= 0.0f) {
            throw std::invalid_argument("Loop lambda must be finite and > 0");
        }

        for (int l = spec.start; l <= spec.end; ++l) {
            const auto& d = layers[static_cast<size_t>(l)];
            if (d.has_shared_kv || d.kv_source_layer >= 0) {
                throw std::invalid_argument(
                    "Loop range [" + std::to_string(spec.start) + ", " + std::to_string(spec.end) +
                    "] cannot contain layer " + std::to_string(l) +
                    " with shared KV source layer " + std::to_string(d.kv_source_layer));
            }
        }
        for (int l = 0; l < num_layers; ++l) {
            const int src = layers[static_cast<size_t>(l)].kv_source_layer;
            if (src >= spec.start && src <= spec.end) {
                throw std::invalid_argument(
                    "Layer " + std::to_string(l) + " shares KV from layer " +
                    std::to_string(src) + " inside loop range [" +
                    std::to_string(spec.start) + ", " + std::to_string(spec.end) + "]");
            }
        }

        const size_t block_len = static_cast<size_t>(spec.end - spec.start + 1);
        plan.steps.reserve(static_cast<size_t>(num_layers) +
                           static_cast<size_t>(spec.repeats) * block_len);

        auto push_base_step = [&](int l, bool in_block) {
            const size_t idx = static_cast<size_t>(l);
            LoopStep step;
            step.physical_layer = l;
            step.kv_slot = base_kv_slot[idx];
            step.gdn_slot = base_gdn_slot[idx];
            step.qsa_slot = base_qsa_slot[idx];
            step.pass_idx = 0;
            step.updates_temporal = true;
            step.is_loop_block_start = in_block && (l == spec.start);
            step.is_loop_block_end = in_block && (l == spec.end);
            step.blend_lambda = 1.0f;
            plan.steps.push_back(step);
        };

        // Prefix: [0, start)
        for (int l = 0; l < spec.start; ++l) {
            push_base_step(l, false);
        }

        std::vector<int> pass0_step_idx(layers.size(), -1);
        std::vector<int> pass0_pin_slot(layers.size(), -1);

        // Pass 0 over [start, end]
        for (int l = spec.start; l <= spec.end; ++l) {
            const size_t idx = static_cast<size_t>(l);
            const int step_idx = static_cast<int>(plan.steps.size());
            push_base_step(l, true);
            if (spec.pin_routes && layers[idx].has_moe) {
                const int pin_slot = plan.num_route_pin_slots++;
                pass0_step_idx[idx] = step_idx;
                pass0_pin_slot[idx] = pin_slot;
                plan.steps.back().route_pin_slot = pin_slot;
                plan.steps.back().route_pin_write = true;
            }
        }

        // Loop passes 1..repeats over [start, end]
        for (int p = 1; p <= spec.repeats; ++p) {
            for (int l = spec.start; l <= spec.end; ++l) {
                const size_t idx = static_cast<size_t>(l);
                const auto& d = layers[idx];
                LoopStep step;
                step.physical_layer = l;
                if (base_kv_slot[idx] >= 0) {
                    step.kv_slot = static_cast<int>(plan.kv_slot_to_dense.size());
                    plan.kv_slot_to_dense.push_back(d.dense_index);
                }
                if (base_gdn_slot[idx] >= 0) {
                    step.gdn_slot = static_cast<int>(plan.gdn_slot_to_gdn.size());
                    plan.gdn_slot_to_gdn.push_back(d.gdn_index);
                }
                if (base_qsa_slot[idx] >= 0) {
                    step.qsa_slot = static_cast<int>(plan.qsa_slot_to_qsa.size());
                    plan.qsa_slot_to_qsa.push_back(d.qsa_index);
                }
                step.pass_idx = p;
                step.updates_temporal = false;
                step.is_loop_block_start = (l == spec.start);
                step.is_loop_block_end = (l == spec.end);
                step.blend_lambda = step.is_loop_block_end ? spec.lambda : 1.0f;
                if (spec.pin_routes && d.has_moe) {
                    step.route_pin_from_step = pass0_step_idx[idx];
                    step.route_pin_slot = pass0_pin_slot[idx];
                    step.route_pin_write = false;
                }
                plan.steps.push_back(step);
            }
        }

        // Suffix: (end, num_layers)
        for (int l = spec.end + 1; l < num_layers; ++l) {
            push_base_step(l, false);
        }

        return plan;
    }
};

}  // namespace fusionrt
