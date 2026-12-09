#pragma once

#include "fusionrt/types.h"
#include <cuda.h>
#include <array>
#include <cstddef>
#include <optional>
#include <string>

namespace fusionrt {
class CudaContext;

namespace cuda_jit {

inline constexpr int mega_head_dim = 128;
inline constexpr int mega_max_splits = 128;

struct MegakernelSpec {
    int hidden, intermediate, heads, kv_heads, layers, vocab;
    DType embedding, head, kv;
    int context = 0;
    int threads = 128;
    int sm_count = 0;
    std::array<unsigned, 7> matrix_types{};
};

struct MegakernelWorkspace {
    size_t layers, projection, activation, partials, rope, bytes;
};

struct MegakernelMatrix {
    const void* data;
    int type;
};

struct MegakernelLayer {
    MegakernelMatrix q, k, v, out, gate, up, down;
    const float *attn_norm, *q_norm, *k_norm, *mlp_norm;
    unsigned char** pages;
};

struct MegakernelStep {
    const MegakernelLayer* layers;
    const void *embedding, *head;
    const float *final_norm, *rope;
    float *hidden, *logits, *projection, *partials;
    void* activation;
    unsigned* barrier;
    int *token, *position, *kv_length, *invalid;
    int history_capacity, greedy;
    float eps;
};

struct Megakernel {
    CUfunction function = nullptr;
    CUfunction rope = nullptr;
    int grid = 0, threads = 0, active = 0, registers = 0, local = 0, shared = 0;
};

bool megakernel_weight(DType type);
std::optional<MegakernelWorkspace> megakernel_workspace(const MegakernelSpec&);
std::string megakernel_source(const MegakernelSpec&);
Megakernel prewarm_megakernel(CudaContext&, const MegakernelSpec&);
CUresult launch_megakernel(const Megakernel&, CUstream, MegakernelStep);
CUresult prepare_megakernel_rope(const Megakernel&, CUstream, float* table, int context, float theta);

} // namespace cuda_jit
} // namespace fusionrt
