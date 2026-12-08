#pragma once

#include "../src/models/sam_draft_runtime.h"
#include <utility>

namespace fusionrt::test {

struct ScopedSamCosts {
    bool previous = std::exchange(sam_test_fixed_costs, true);
    ~ScopedSamCosts() { sam_test_fixed_costs = previous; }
};

inline std::shared_ptr<SamDraftIndex> sam_fixture(std::span<const int32_t> history,
                                                  std::span<const int32_t> continuation) {
    auto index = std::make_shared<SamDraftIndex>();
    index->append(history);
    index->append(continuation);
    return index;
}

}  // namespace fusionrt::test
