#pragma once

#include "fusionrt/packed_weight_source.h"
#include <array>
#include <cstddef>
#include <memory>
#include <span>

namespace fusionrt {

enum class CpuMoeMode { Parallel, Scalar, ParallelF32, ParallelQ8, ParallelQ8_1 };

// A prompt group shares weights across tokens but keeps one FP32 projection
// per rank. This is the storage bound for the compact, eight-way schedule.
struct MappedRankWorkspace {
    static constexpr int rows = 320;
    static constexpr int routes = rows * 8;
    static constexpr size_t bytes = static_cast<size_t>(routes) * 2048 * sizeof(float);
};

// CUDA's indexed integer MoE uses one activation scale per 32 values even
// when these native weight formats store their codes in 256-value blocks.
template<class Visitor>
auto visit_native_moe_q8_1(DType type, Visitor visit) -> decltype(visit.template operator()<DType::Q4_K>()) {
    switch (type) {
        case DType::Q4_K: return visit.template operator()<DType::Q4_K>();
        case DType::Q5_K: return visit.template operator()<DType::Q5_K>();
        case DType::Q6_K: return visit.template operator()<DType::Q6_K>();
        default: return {};
    }
}

struct CpuQ8K {
    float scale;
    int8_t values[256];
    int16_t sums[16];
};

struct CpuQ8Small {
    float scale;
    int8_t values[32];
    int16_t sum;
};

class CpuWorkers {
public:
    explicit CpuWorkers(int threads = 0, bool spread_affinity = false);
    ~CpuWorkers();
    int count() const;

    template<class Job>
    void run(int64_t rows, const Job& job) {
        run_impl(rows, &job, [](const void* self, int64_t begin, int64_t end) {
            (*static_cast<const Job*>(self))(begin, end);
        });
    }

    // Completion-driven dynamic dispatch for callers that steal work from their
    // own atomic cursors. Returns as soon as the caller and all workers that
    // actually entered have finished, without waiting for OS-preempted workers
    // that have not woken up yet.
    template<class Job>
    void run_dynamic(const Job& job) {
        run_dynamic_impl(&job, [](const void* self, int64_t worker_id, int64_t total_workers) {
            (*static_cast<const Job*>(self))(worker_id, total_workers);
        });
    }

private:
    using Work = void (*)(const void*, int64_t, int64_t);
    void run_impl(int64_t rows, const void* job, Work work);
    void run_dynamic_impl(const void* job, Work work);
    struct State;
    std::unique_ptr<State> state_;
};

struct CpuMoeWorkspace {
    struct Job {
        int row;
        const uint8_t* gate;
        const uint8_t* up;
        const uint8_t* down;
    };
    // Written through atomic_ref only while the worker job is published.
    struct alignas(64) DecodeJobState {
        int pending, ready, down_cursor, waiters;
        std::byte padding[64 - 4 * sizeof(int)]{};
    };
    std::vector<Job> jobs;
    std::vector<DecodeJobState> decode_jobs;
    std::vector<int> offsets, grouped, tiles, expert_offsets;
    std::vector<float> activation, down_dots;
    std::vector<CpuQ8K> input_q8, activation_q8;
    std::vector<CpuQ8Small> input_q8_small, activation_q8_small;
    struct {
        std::vector<uint8_t> data;
        std::vector<int32_t> slots, ids;
        std::array<std::vector<const uint8_t*>, 3> planes;
    } expert_staging;
};

struct CpuMoePreparedWeights;

struct CpuMoeTraffic {
    int64_t weight_bytes = 0; // Logical weight scans, not cache misses.
    int tile_count = 0;
};

// Optional disjoint slab storage for L2 experts kept outside per-layer HostTensors.
struct CpuMoeL2Slabs {
    int slab_slots = 0;
    size_t unit_gate = 0;
    size_t unit_up = 0;
    size_t unit_down = 0;
    std::span<const uint8_t* const> gate_slabs;
    std::span<const uint8_t* const> up_slabs;
    std::span<const uint8_t* const> down_slabs;
    const int32_t* expert_to_l2_slot = nullptr;
    int num_experts = 0;
};

// Read-only projections indexed by checkpoint expert ID. The original mmap
// outlives the worker job; GPU slot ownership is independent of these views.
struct CpuMoeMappedNvfp4 {
    using Dot = float (*)(const uint8_t*, const uint8_t*, float, const CpuQ8Small*, int);
    using Rows = void (*)(const uint8_t*, const uint8_t*, float, const CpuQ8Small* const*, int, int, float*);
    using GateUpChunk = void (*)(
        const uint8_t* g_val, const uint8_t* g_scl, float g_glob,
        const uint8_t* u_val, const uint8_t* u_scl, float u_glob,
        const CpuQ8Small* const* inputs, int cols, int count,
        int row_begin, int row_end, int up_row_offset,
        bool geglu, float g_proj_scale, float u_proj_scale,
        float* const* acts);
    using DownChunk = void (*)(
        const uint8_t* d_val, const uint8_t* d_scl, float d_glob,
        const CpuQ8Small* const* inputs, int cols, int count,
        int row_begin, int row_end,
        float* const* outs);

    std::span<const MappedQuantizedMatrix> gate, up, down;
    Dot dot = nullptr;
    Rows rows = nullptr;
    GateUpChunk gate_up_chunk = nullptr;
    DownChunk down_chunk = nullptr;

    explicit operator bool() const { return dot != nullptr; }
};

CpuMoeMappedNvfp4::Dot cpu_moe_mapped_nvfp4_dot(CpuMoeMode mode);
CpuMoeMappedNvfp4::Rows cpu_moe_mapped_nvfp4_rows(CpuMoeMode mode);
CpuMoeMappedNvfp4::GateUpChunk cpu_moe_mapped_nvfp4_gate_up_chunk(CpuMoeMode mode);
CpuMoeMappedNvfp4::GateUpChunk cpu_moe_ranked_gate_up(CpuMoeMode mode);
CpuMoeMappedNvfp4::DownChunk cpu_moe_mapped_nvfp4_down_chunk(CpuMoeMode mode);

// Read-only ChannelFp8 projections indexed by checkpoint expert ID
// or staged in L2 (block_packed == false, cols bytes per row + separate FP32 scales)
// or legacy block-packed F8_E4M3_SCALED rows (block_packed == true,
// 132B per 128-element block with the row scale stored at offset +128).
struct CpuMoeMappedFp8 {
    using Dot = float (*)(const uint8_t* w, const float* row_scale,
                          const float* input, int cols, bool block_packed);
    using Rows = void (*)(const uint8_t* w, const float* row_scale,
                          const float* const* inputs, int cols, int count,
                          float* out, bool block_packed);
    using GateUpChunk = void (*)(
        const uint8_t* g_w, const float* g_scales,
        const uint8_t* u_w, const float* u_scales,
        const float* const* inputs, int cols, int count,
        int row_begin, int row_end, int up_row_offset,
        bool geglu, float g_proj_scale, float u_proj_scale,
        float* const* acts, bool block_packed);
    using DownChunk = void (*)(
        const uint8_t* d_w, const float* d_scales,
        const float* const* inputs, int cols, int count,
        int row_begin, int row_end,
        float* const* outs, bool block_packed);

    std::span<const MappedQuantizedMatrix> gate, up, down;
    Dot dot = nullptr;
    Rows rows = nullptr;
    GateUpChunk gate_up_chunk = nullptr;
    DownChunk down_chunk = nullptr;

    explicit operator bool() const { return dot != nullptr; }
};

CpuMoeMappedFp8::Dot cpu_moe_scalar_mapped_fp8_dot();
CpuMoeMappedFp8::Dot cpu_moe_mapped_fp8_dot(CpuMoeMode mode);
CpuMoeMappedFp8::Rows cpu_moe_mapped_fp8_rows(CpuMoeMode mode);
CpuMoeMappedFp8::GateUpChunk cpu_moe_mapped_fp8_gate_up_chunk(CpuMoeMode mode);
CpuMoeMappedFp8::GateUpChunk cpu_moe_ranked_fp8_gate_up(CpuMoeMode mode);
CpuMoeMappedFp8::DownChunk cpu_moe_mapped_fp8_down_chunk(CpuMoeMode mode);

using CpuMoeBlockNvfp4GateUpChunk = void (*)(
    const uint8_t* g_blk, const uint8_t* u_blk,
    const CpuQ8Small* const* inputs, int cols, int count,
    int row_begin, int row_end,
    bool geglu, float g_proj_scale, float u_proj_scale,
    float* const* acts);
using CpuMoeBlockNvfp4DownChunk = void (*)(
    const uint8_t* d_blk,
    const CpuQ8Small* const* inputs, int cols, int count,
    int row_begin, int row_end,
    float* const* outs);
CpuMoeBlockNvfp4GateUpChunk cpu_moe_block_nvfp4_gate_up_chunk(CpuMoeMode mode);
CpuMoeBlockNvfp4GateUpChunk cpu_moe_block_nvfp4_ranked_gate_up(CpuMoeMode mode);
CpuMoeBlockNvfp4DownChunk cpu_moe_block_nvfp4_down_chunk(CpuMoeMode mode);

// Routes are token-major and ordered by the router within each token.
// Nonnegative slots in offloaded_slots identify cold experts handled by another device.
int cpu_moe_accumulate_layer(CpuWorkers* workers, CpuMoeWorkspace& scratch,
    const HostTensor& gate, const HostTensor& up, const HostTensor& down,
    const int32_t* indices, const float* weights, int first_cold, int host_first, int rows, int top_k,
    const float* input, float* output, CpuMoeMode mode = CpuMoeMode::Parallel,
    bool geglu = false, const float* gate_scale = nullptr, const float* up_scale = nullptr,
    const int32_t* expert_to_slot = nullptr, const CpuMoePreparedWeights* prepared = nullptr,
    CpuMoeTraffic* traffic = nullptr, std::span<const int32_t> offloaded_slots = {},
    const CpuMoeL2Slabs* l2_slabs = nullptr, const CpuMoeMappedNvfp4& mapped = {},
    // For short mapped batches, emit unweighted [row, rank, hidden] instead
    // of a CPU reduction. Resident ranks are left for the device to fill.
    std::span<float> rank_output = {},
    const CpuMoeMappedFp8& mapped_fp8 = {});

// The gate tensor also holds up when the separate up tensor is empty.
void cpu_moe_accumulate(const HostTensor& gate, const HostTensor& up, const HostTensor& down,
                        int expert, const float* input, float weight, float* output,
                        CpuMoeMode mode = CpuMoeMode::ParallelF32);

using CpuMoeDot = float (*)(const uint8_t*, const float*, int);
using CpuMoeF32Rows = void (*)(const uint8_t*, const float* const*, int, int, float*);
using CpuMoeQ8Dot = float (*)(const uint8_t*, const CpuQ8K*, int);
using CpuMoeQ8Rows = void (*)(const uint8_t*, const CpuQ8K* const*, int, int, float*);
using CpuMoeQ8SmallDot = float (*)(const uint8_t*, const CpuQ8Small*, int);
using CpuMoeQ8SmallRows = void (*)(const uint8_t*, const CpuQ8Small* const*, int, int, float*);
CpuMoeQ8Dot cpu_moe_q8_dot(DType dtype);
CpuMoeQ8Dot cpu_moe_avx2_integer_dot(DType dtype);
CpuMoeQ8Rows cpu_moe_q8_rows(DType dtype);
CpuMoeQ8Dot cpu_moe_vnni_dot(DType dtype, bool wide = false);
CpuMoeQ8SmallDot cpu_moe_vnni_small_dot(DType dtype);
CpuMoeQ8SmallDot cpu_moe_basis_q8_dot(DType dtype);
CpuMoeQ8SmallRows cpu_moe_vnni_basis_q8_rows(DType dtype);
CpuMoeQ8SmallRows cpu_moe_basis_q8_rows(DType dtype);
void cpu_moe_quantize_q8(const float* input, CpuQ8K* output, int cols);
void cpu_moe_quantize_q8_small(const float* input, CpuQ8Small* output, int cols);
#ifdef FUSIONRT_CPU_MOE_AVX2
CpuMoeMappedNvfp4::Dot cpu_moe_avx2_mapped_nvfp4_dot();
CpuMoeMappedNvfp4::Rows cpu_moe_avx2_mapped_nvfp4_rows();
CpuMoeDot cpu_moe_avx2_dot(DType dtype);
CpuMoeF32Rows cpu_moe_avx2_f32_rows(DType dtype);
CpuMoeQ8SmallDot cpu_moe_avx2_basis_q8_dot(DType dtype);
CpuMoeQ8SmallRows cpu_moe_avx2_basis_q8_rows(DType dtype);
CpuMoeQ8Dot cpu_moe_avx2_q8_dot(DType dtype);
CpuMoeQ8Rows cpu_moe_avx2_q8_rows(DType dtype);
void cpu_moe_avx2_quantize_q8(const float* input, CpuQ8K* output, int cols);
void cpu_moe_avx2_quantize_q8_small(const float* input, CpuQ8Small* output, int cols, bool match_q8_1);
#endif
#ifdef FUSIONRT_CPU_MOE_AVX512
CpuMoeMappedNvfp4::Dot cpu_moe_avx512_mapped_nvfp4_dot();
CpuMoeMappedNvfp4::Rows cpu_moe_avx512_mapped_nvfp4_rows();
CpuMoeMappedNvfp4::GateUpChunk cpu_moe_avx512_mapped_nvfp4_gate_up_chunk();
CpuMoeMappedNvfp4::GateUpChunk cpu_moe_avx512_ranked_gate_up();
CpuMoeMappedNvfp4::DownChunk cpu_moe_avx512_mapped_nvfp4_down_chunk();
CpuMoeBlockNvfp4GateUpChunk cpu_moe_avx512_block_nvfp4_gate_up_chunk();
CpuMoeBlockNvfp4GateUpChunk cpu_moe_avx512_block_nvfp4_ranked_gate_up();
CpuMoeBlockNvfp4DownChunk cpu_moe_avx512_block_nvfp4_down_chunk();
CpuMoeQ8Dot cpu_moe_avx512_q8_dot(DType dtype, bool wide);
CpuMoeQ8Rows cpu_moe_avx512_q8_rows(DType dtype);
CpuMoeQ8SmallDot cpu_moe_avx512_small_dot(DType dtype);
CpuMoeQ8SmallRows cpu_moe_avx512_basis_q8_rows(DType dtype);
CpuMoeQ8SmallDot cpu_moe_vbmi_small_dot(DType dtype);
CpuMoeQ8SmallRows cpu_moe_vbmi_basis_q8_rows(DType dtype);
#endif
#if defined(__x86_64__) || defined(_M_X64)
CpuMoeMappedFp8::Dot cpu_moe_avx2_mapped_fp8_dot();
CpuMoeMappedFp8::Rows cpu_moe_avx2_mapped_fp8_rows();
CpuMoeMappedFp8::Dot cpu_moe_avx512_mapped_fp8_dot();
CpuMoeMappedFp8::Rows cpu_moe_avx512_mapped_fp8_rows();
CpuMoeMappedFp8::GateUpChunk cpu_moe_avx512_mapped_fp8_gate_up_chunk();
CpuMoeMappedFp8::GateUpChunk cpu_moe_avx512_ranked_fp8_gate_up();
CpuMoeMappedFp8::DownChunk cpu_moe_avx512_mapped_fp8_down_chunk();
#endif

}  // namespace fusionrt
