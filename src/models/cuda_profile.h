#pragma once

#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/cuda_backend.h"
#include <deque>
#include <cstddef>
#include <functional>

namespace fusionrt {

struct OpTrace;

struct ProfAccum {
    bool enabled = false;
    double x16_ms = 0, w16_ms = 0, cublas_ms = 0, attn_ms = 0, gdn_ms = 0, other_ms = 0, lm_ms = 0;
    int calls_cublas = 0;
    void reset() { x16_ms = w16_ms = cublas_ms = attn_ms = gdn_ms = other_ms = lm_ms = 0; calls_cublas = 0; }
};
ProfAccum& prof_acc();
double time_cuda_fn(cudaStream_t s, const std::function<void()>& fn);

struct DecodeStepProf {
    struct LayerEvents {
        cudaEvent_t pre_a = nullptr, pre_b = nullptr;
        cudaEvent_t qsa_a = nullptr, qsa_b = nullptr;
        cudaEvent_t post_a = nullptr, post_b = nullptr;
        cudaEvent_t moe_start = nullptr, moe_router = nullptr, moe_hot = nullptr;
        cudaEvent_t moe_pcie = nullptr, moe_merge = nullptr, moe_end = nullptr;
        bool has_pre = false, has_qsa = false, has_post = false;
        bool has_moe = false, has_moe_pcie = false, has_moe_admit = false;
        bool is_qsa = false;
    };

    bool enabled = false;
    bool active = false;
    int target_step = 16;
    int step_index = 0;
    int printed = 0;
    bool graph_mode = false;
    int gdn_layers = 0;
    int qsa_layers = 0;
    int moe_layers = 0;

    cudaEvent_t ev_step_start = nullptr, ev_embed_done = nullptr;
    cudaEvent_t ev_ple_a = nullptr, ev_ple_b = nullptr;
    cudaEvent_t ev_tail_a = nullptr, ev_tail_b = nullptr;
    cudaEvent_t ev_argmax_a = nullptr, ev_argmax_b = nullptr;
    bool has_ple_h2d = false, has_tail = false, has_argmax = false;
    // Layer events can be referenced while the MoE observer adds another slot.
    std::deque<LayerEvents> layers;

    double step_wall_ms = 0;
    double ple_lookup_ms = 0;
    double ple_gpu_ms = 0;
    double hc_ms = 0;
    double gdn_ms = 0;
    double moe_wall_ms = 0;
    double moe_doorbell_wait_ms = 0;
    double moe_pcie_host_ms = 0;
    double moe_cpu_fallback_ms = 0;
    double moe_admit_host_ms = 0;
    double argmax_wall_ms = 0;
    int moe_vram_hits = 0;
    int moe_pcie_hits = 0;
    int moe_cpu_misses = 0;
    int moe_admit_moves = 0;
    size_t moe_admit_bytes = 0;

    void begin_step_if_enabled(bool tracing = false);
    void finish_step(cudaStream_t stream, const char* caller, OpTrace* trace = nullptr);
    LayerEvents& layer(int idx);
    ~DecodeStepProf();
};
DecodeStepProf& decode_step_prof();

}  // namespace fusionrt
#endif
