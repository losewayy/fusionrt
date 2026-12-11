#pragma once

#include "fusionrt/safetensors.h"

#include <filesystem>

namespace fusionrt {

// File geometry only. The target supplies its own embedding and output head.
struct DFlash2Geometry {
    int hidden, vocab, query_heads, kv_heads, head_dim, intermediate;
    int width, window, convolution_taps, convolution_group, selector_rank, selector_top_k;
    int32_t mask_id;
    float rms_eps, rope_theta;
    bool causal;
    std::vector<int> target_layers;
};

struct DFlash2Projection {
    HostTensor norm, out;
    HostTensor conv_projection, conv_kernel;
};

struct DFlash2Layer {
    DFlash2Projection attention, mlp;
    HostTensor q, k, v, q_norm, k_norm;
    HostTensor gate, up;
};

struct DFlash2Weights {
    DFlash2Geometry geometry;
    HostTensor context_projection, context_norm, output_norm;
    HostTensor selector_projection, predecessor_codebook, successor_codebook;
    std::vector<DFlash2Layer> layers;

    // Keeps the checkpoint's read-only mappings alive through the tensor views.
    static DFlash2Weights load(const std::filesystem::path& directory);
};

}  // namespace fusionrt
