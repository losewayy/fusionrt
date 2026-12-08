#pragma once

#ifdef FUSIONRT_HAS_NVRTC
#include "../cuda/jit/decode_jit.h"
#include <array>
#include <vector>

namespace fusionrt {
using CudaDecodeJitPlan = std::vector<std::array<cuda_jit::DecodeKernel, 2>>;
}
#endif
