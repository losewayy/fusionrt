#pragma once

#include <cuda.h>
#include <stdexcept>

namespace fusionrt::cuda_ops {

inline unsigned long long cuda_context_id() {
    CUcontext context = nullptr;
    unsigned long long id = 0;
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context ||
        cuCtxGetId(context, &id) != CUDA_SUCCESS)
        throw std::runtime_error("Cannot identify the current CUDA context");
    return id;
}

}  // namespace fusionrt::cuda_ops
