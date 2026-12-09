#pragma once

#include "../src/core/sam_draft.h"

#include <memory>

namespace fusionrt::test {

inline std::shared_ptr<SamDraftIndex> sam_fixture(std::span<const int32_t> history,
                                                 std::span<const int32_t> continuation) {
    auto index = std::make_shared<SamDraftIndex>();
    index->append(history);
    index->append(continuation);
    return index;
}

}  // namespace fusionrt::test
