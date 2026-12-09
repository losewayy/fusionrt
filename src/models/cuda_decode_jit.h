#pragma once

#ifdef FUSIONRT_HAS_NVRTC
#include "../cuda/jit/decode_jit.h"
#include <array>
#include <vector>

namespace fusionrt {
struct CudaDecodeJitPlan {
    using Entry = std::array<cuda_jit::DecodeKernel, 2>;
    std::vector<Entry> nodes;
    std::shared_ptr<std::atomic_uint64_t> generation = std::make_shared<std::atomic_uint64_t>(0);

    bool empty() const { return nodes.empty(); }
    const Entry& operator[](size_t i) const { return nodes[i]; }
    void clear() {
        nodes.clear();
        generation->fetch_add(1, std::memory_order_relaxed);
    }
};
}
#endif
