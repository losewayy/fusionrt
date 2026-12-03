#pragma once

#include "test_support.h"
#include "../src/core/moe_route_trace.h"

namespace fusionrt::test {

void test_moe_route_heat() {
    std::cout << "Testing MoE route heat (entropy + unique expert coverage)...\n";
    const auto check = [](bool ok, const char* message) {
        if (!ok) throw std::runtime_error(message);
    };

    // Route heat: entropy, unique expert coverage and the unknown-expert-count case.
    {
        std::map<int, int64_t> counts{{0, 3}, {1, 1}};
        const auto heat = MoeRouteTrace::route_heat(counts, 4, 8);
        check(std::abs(heat.entropy - 0.8112781244591328) < 1e-9, "Route entropy two-expert mix");
        check(heat.unique_experts == 2 && heat.expert_coverage == 0.25, "Route coverage two of eight");
    }
    {
        std::map<int, int64_t> counts{{0, 1}, {1, 1}, {2, 1}, {3, 1}};
        const auto heat = MoeRouteTrace::route_heat(counts, 4, 4);
        check(std::abs(heat.entropy - 2.0) < 1e-12 && heat.expert_coverage == 1.0, "Uniform route heat");
    }
    {
        std::map<int, int64_t> counts{{5, 7}};
        const auto heat = MoeRouteTrace::route_heat(counts, 7, 8);
        check(heat.entropy == 0.0 && heat.unique_experts == 1, "Collapsed route heat");
        const auto unknown = MoeRouteTrace::route_heat(counts, 7, 0);
        check(unknown.expert_coverage == 0.0, "Unknown expert count reports zero coverage");
    }

    // End-to-end trace: summary rows carry entropy, unique experts and coverage.
    {
        const std::string path = "host-budget-route-trace.jsonl";
        struct Fixture {
            std::string path;
            ~Fixture() {
                std::error_code error;
                std::filesystem::remove(path, error);
            }
        } fixture{path};
        int owner = 0;
        {
            MoeRouteTrace trace(path);
            trace.begin(&owner);
            trace.set_expert_count(0, 4);
            const int32_t prompt[2] = {0, 1};
            trace.record(0, 0, 1, 2, prompt);
            const int32_t rows[4][2] = {{0, 1}, {0, 2}, {0, 1}, {3, 0}};
            for (int pos = 0; pos < 4; ++pos) {
                trace.record(0, pos + 1, 1, 2, rows[pos]);
                trace.record(1, pos + 1, 1, 2, rows[pos]);
            }
            trace.finish(1, 5);
        }
        std::ifstream in(path);
        std::string line;
        int summaries = 0;
        while (std::getline(in, line)) {
            const auto row = JsonValue::parse(line).as_object();
            if (row.at("type").as_string() != "summary") continue;
            ++summaries;
            const int layer = static_cast<int>(row.at("layer").as_int());
            check(std::abs(row.at("H").as_double() - 1.75) < 1e-9, "Trace summary entropy");
            check(row.at("unique_experts").as_int() == 4, "Trace summary unique experts");
            if (layer == 0) {
                check(row.at("expert_coverage").as_double() == 1.0, "Trace summary coverage");
            } else {
                check(row.at("expert_coverage").is_null(), "Trace coverage null without expert count");
            }
        }
        check(summaries == 2, "Trace summary row count");
    }
    std::cout << "  [PASS] route heat entropy, coverage and trace summary\n";
}

}  // namespace fusionrt::test