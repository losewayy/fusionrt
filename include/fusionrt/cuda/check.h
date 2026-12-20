#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

namespace fusionrt {

void check_cuda(cudaError_t err, const char* expr, const char* file, int line);
void check_cu(CUresult err, const char* expr, const char* file, int line);

#define FUSIONRT_CUDA_CHECK(expr) ::fusionrt::check_cuda((expr), #expr, __FILE__, __LINE__)
#define FUSIONRT_CU_CHECK(expr) ::fusionrt::check_cu((expr), #expr, __FILE__, __LINE__)

}  // namespace fusionrt
