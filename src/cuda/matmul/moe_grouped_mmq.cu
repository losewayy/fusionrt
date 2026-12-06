#include "moe_grouped_mmq.cuh"
#include "moe_window_mmq.h"
#include "nvfp4_sm120.cuh"
#include "fusionrt/cuda_kernels.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <cstdlib>

namespace fusionrt::cuda_ops {
namespace {

__device__ int resident_slot(int id, const int32_t* map, int experts, int first, int slots) {
    if (id < 0 || id >= experts) return -1;
    const int slot = (map ? map[id] : id) - first;
    return slot >= 0 && slot < slots ? slot : -1;
}

template<bool Scatter>
__global__ void k_bin_moe_routes(const int32_t* ids, const int32_t* map, int* counts,
                                 const int* offsets, int32_t* order, int routes,
                                 int experts, int first, int slots) {
    const int route = blockIdx.x * blockDim.x + threadIdx.x;
    if (route >= routes) return;
    const int slot = resident_slot(ids[route], map, experts, first, slots);
    if (slot < 0) return;
    const int row = atomicAdd(counts + slot, 1);
    if constexpr (Scatter) order[offsets[slot] + row] = route;
}

constexpr int plan_warps = 4;

template<int TileRows = kMoeTileRows>
__global__ void k_plan_moe_tiles(int* counts, int* offsets, MoeExpertTile* tiles, int* total_tiles, int slots) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ int warp_rows[plan_warps], warp_tiles[plan_warps];
    int rows_before = 0, tiles_before = 0;
    for (int base = 0; base < slots; base += blockDim.x) {
        const int slot = base + threadIdx.x;
        const int count = slot < slots ? counts[slot] : 0;
        const int blocks = count ? (count - 1) / TileRows + 1 : 0;
        int rows = count, tasks = blocks;
        #pragma unroll
        for (int step = 1; step < 32; step *= 2) {
            const int r = __shfl_up_sync(0xffffffffu, rows, step);
            const int t = __shfl_up_sync(0xffffffffu, tasks, step);
            if (lane >= step) { rows += r; tasks += t; }
        }
        if (lane == 31) { warp_rows[warp] = rows; warp_tiles[warp] = tasks; }
        __syncthreads();
        int first = rows_before + rows - count, first_tile = tiles_before + tasks - blocks;
        #pragma unroll
        for (int i = 0; i < plan_warps; ++i) {
            const int r = warp_rows[i], t = warp_tiles[i];
            if (i < warp) { first += r; first_tile += t; }
            rows_before += r;
            tiles_before += t;
        }
        if (slot < slots) {
            offsets[slot] = first;
            counts[slot] = 0; // Reuse as the scatter cursor.
            for (int i = 0; i < blocks; ++i)
                tiles[first_tile + i] = {slot, first + i * TileRows,
                    min(TileRows, count - i * TileRows)};
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *total_tiles = tiles_before;
}

__global__ void k_sum_moe_routes(const float* projected, const float* weights, const int32_t* ids,
                                 const int32_t* map, float* out, int rows, int hidden, int top_k,
                                 int experts, int first, int slots) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * hidden) return;
    const int token = i / hidden, column = i % hidden;
    const int64_t start = static_cast<int64_t>(token) * top_k;
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const auto route = start + k;
        if (resident_slot(ids[route], map, experts, first, slots) >= 0)
            sum = fmaf(weights[route], projected[route * hidden + column], sum);
    }
    out[i] = sum;
}

auto grouped_workspace(int rows, int hidden, int inter, int routes, int slots, int capacity) {
    return std::array<Tensor, 9>{
        Tensor::make_contiguous({slots}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({slots}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({routes}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({capacity, static_cast<int64_t>(sizeof(MoeExpertTile) / sizeof(int))}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({1}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({rows, hidden}, DType::Q8_1, Backend::CUDA),
        Tensor::make_contiguous({routes, 2LL * inter}, DType::F32, Backend::CUDA),
        Tensor::make_contiguous({routes, inter}, DType::Q8_1, Backend::CUDA),
        Tensor::make_contiguous({routes, hidden}, DType::F32, Backend::CUDA),
    };
}

int tile_capacity(int routes, int slots) {
    return static_cast<int>(std::min<int64_t>(routes, int64_t{routes / kMoeTileRows} + slots));
}

bool fits(const CudaArena& arena, const std::array<Tensor, 9>& work) {
    auto offset = arena.used();
    for (const auto& t : work) {
        offset = fusionrt::detail::checked_align_up(offset, size_t{256});
        if (offset > arena.capacity() || t.nbytes() > arena.capacity() - offset) return false;
        offset += t.nbytes();
    }
    return true;
}

}  // namespace

void accumulate_moe_route_counts(const int32_t* ids, int routes, int32_t* counts, int experts, cudaStream_t stream) {
    constexpr int threads = 256;
    k_bin_moe_routes<false><<<1 + (routes - 1) / threads, threads, 0, stream>>>(
        ids, nullptr, counts, nullptr, nullptr, routes, experts, 0, experts);
    FUSIONRT_CUDA_CHECK(cudaGetLastError());
}

bool moe_grouped_mmq_fits(const CudaArena& arena, int rows, int hidden, int inter, int top_k, int slots) {
    // The Q8 activation kernel uses routes as its grid-Y dimension.
    if (rows <= 0 || top_k <= 0 || slots <= 0 || rows > 65535 / top_k) return false;
    const int routes = rows * top_k;
    const int capacity = tile_capacity(routes, slots);
    if (int64_t{capacity} * ((std::max<int64_t>(hidden, 2LL * inter) - 1) / 64 + 1) > INT_MAX) return false;
    return fits(arena, grouped_workspace(rows, hidden, inter, routes, slots, capacity));
}

static bool moe_grouped_mmq(const float* x, const int32_t* ids, const float* route_weights,
                            const int32_t* expert_to_slot, const Tensor& gate, const Tensor& up,
                            const Tensor& down, float* output, int rows, int hidden, int inter,
                            int top_k, int experts, bool geglu, CudaArena& arena, cudaStream_t stream,
                            int first_slot, const MoeWindowBank* window) {
    const int slots = window ? experts : static_cast<int>(gate.shape[0]);
#ifdef FUSIONRT_NVFP4_SM120
    if (!window && (gate.dtype == DType::NVFP4 || gate.dtype == DType::NVFP4_SCALED) &&
        (!up.data || up.dtype == gate.dtype) && down.dtype == gate.dtype &&
        hidden > 0 && hidden % 64 == 0 && inter > 0 && inter % 64 == 0 &&
        rows > 0 && top_k > 0 && slots > 0 && rows <= 65535 / top_k &&
        reinterpret_cast<uintptr_t>(x) % 16 == 0 && reinterpret_cast<uintptr_t>(gate.ptr()) % 4 == 0 &&
        (!up.data || reinterpret_cast<uintptr_t>(up.ptr()) % 4 == 0) &&
        reinterpret_cast<uintptr_t>(down.ptr()) % 4 == 0 &&
        nvfp4_native_supported()) {
        const int routes = rows * top_k;
        const int tile_rows = rows >= 512 ? 32 : 16;
        const int capacity = static_cast<int>(std::min<int64_t>(routes, int64_t{routes / tile_rows} + slots));
        if (capacity <= 65535) {
            const size_t act_x_bytes = nvfp4_sm120::act_bytes(rows, hidden);
            const size_t act_i_bytes = nvfp4_sm120::act_bytes(routes, inter);
            const size_t act_bytes = std::max(act_x_bytes, act_i_bytes);
            auto t_counts = Tensor::make_contiguous({slots}, DType::I32, Backend::CUDA);
            auto t_offsets = Tensor::make_contiguous({slots}, DType::I32, Backend::CUDA);
            auto t_order = Tensor::make_contiguous({routes}, DType::I32, Backend::CUDA);
            auto t_tiles = Tensor::make_contiguous({capacity, static_cast<int64_t>(sizeof(MoeExpertTile) / sizeof(int))}, DType::I32, Backend::CUDA);
            auto t_total = Tensor::make_contiguous({1}, DType::I32, Backend::CUDA);
            auto t_gu = Tensor::make_contiguous({routes, 2LL * inter}, DType::F32, Backend::CUDA);
            const size_t work_bytes = t_gu.nbytes();
            size_t need = 0;
            for (const size_t b : {t_counts.nbytes(), t_offsets.nbytes(), t_order.nbytes(),
                                   t_tiles.nbytes(), t_total.nbytes(), act_bytes, work_bytes}) {
                need = fusionrt::detail::checked_align_up(need, size_t{256}) + b;
            }
            const size_t base_used = fusionrt::detail::checked_align_up(arena.used(), size_t{256});
            if (base_used <= arena.capacity() && need <= arena.capacity() - base_used) {
                static const bool pprof = []() {
                    const char* e = std::getenv("FUSIONRT_PREFILL_PROFILE");
                    return e && e[0] == '1';
                }();
                static int logged_mask = 0;
                const int bit = (rows == 2048) ? 1 : (rows == 1024 ? 2 : (rows == 512 ? 4 : 0));
                const bool log_sub = pprof && bit != 0 && ((logged_mask & bit) == 0);
                if (log_sub) logged_mask |= bit;
                cudaEvent_t ev[7]{};
                if (log_sub) {
                    for (auto& e : ev) FUSIONRT_CUDA_CHECK(cudaEventCreate(&e));
                    FUSIONRT_CUDA_CHECK(cudaEventRecord(ev[0], stream));
                }
                auto rewind = arena.scoped_rewind();
                void* p_counts = arena.alloc(t_counts.nbytes());
                void* p_offsets = arena.alloc(t_offsets.nbytes());
                void* p_order = arena.alloc(t_order.nbytes());
                void* p_tiles = arena.alloc(t_tiles.nbytes());
                void* p_total = arena.alloc(t_total.nbytes());
                void* p_act = arena.alloc(act_bytes);
                float* p_work = static_cast<float*>(arena.alloc(work_bytes));

                const int blocks = (routes + 255) / 256;
                auto* tasks = static_cast<MoeExpertTile*>(p_tiles);
                FUSIONRT_CUDA_CHECK(cudaMemsetAsync(p_counts, 0, t_counts.nbytes(), stream));
                k_bin_moe_routes<false><<<blocks, 256, 0, stream>>>(
                    ids, expert_to_slot, static_cast<int*>(p_counts), nullptr, nullptr, routes, experts, first_slot, slots);
                if (tile_rows == 32) {
                    k_plan_moe_tiles<32><<<1, plan_warps * 32, 0, stream>>>(
                        static_cast<int*>(p_counts), static_cast<int*>(p_offsets), tasks, static_cast<int*>(p_total), slots);
                } else {
                    k_plan_moe_tiles<16><<<1, plan_warps * 32, 0, stream>>>(
                        static_cast<int*>(p_counts), static_cast<int*>(p_offsets), tasks, static_cast<int*>(p_total), slots);
                }
                k_bin_moe_routes<true><<<blocks, 256, 0, stream>>>(
                    ids, expert_to_slot, static_cast<int*>(p_counts), static_cast<int*>(p_offsets),
                    static_cast<int32_t*>(p_order), routes, experts, first_slot, slots);
                if (log_sub) FUSIONRT_CUDA_CHECK(cudaEventRecord(ev[1], stream));
                // Lifetime 1: quantize x -> p_act, gate/up -> p_work
                nvfp4_sm120::quantize_f32(x, nullptr, 0.0f, p_act, rows, hidden, stream);
                if (log_sub) FUSIONRT_CUDA_CHECK(cudaEventRecord(ev[2], stream));
                const auto* indices = static_cast<const int32_t*>(p_order);
                const auto* sizes = static_cast<const int*>(p_total);
                if (!up.data) {
                    nvfp4_sm120::gemm_grouped_moe(p_act, rows, gate, p_work, tasks, sizes, indices,
                                                  tile_rows, capacity, 2 * inter, hidden, top_k, 2 * inter, stream);
                } else {
                    nvfp4_sm120::gemm_grouped_moe(p_act, rows, gate, p_work, tasks, sizes, indices,
                                                  tile_rows, capacity, inter, hidden, top_k, 2 * inter, stream);
                    nvfp4_sm120::gemm_grouped_moe(p_act, rows, up, p_work + inter, tasks, sizes, indices,
                                                  tile_rows, capacity, inter, hidden, top_k, 2 * inter, stream);
                }
                if (log_sub) FUSIONRT_CUDA_CHECK(cudaEventRecord(ev[3], stream));
                // Lifetime 2: SwiGLU/GeGLU reads p_work -> overwrites dead p_act; down scatter-adds into output.
                nvfp4_sm120::swiglu_quantize_f32(p_work, p_act, routes, inter, geglu, stream);
                if (log_sub) FUSIONRT_CUDA_CHECK(cudaEventRecord(ev[4], stream));
                FUSIONRT_CUDA_CHECK(cudaMemsetAsync(output, 0, static_cast<size_t>(rows) * hidden * sizeof(float), stream));
                nvfp4_sm120::gemm_grouped_moe(p_act, routes, down, output, tasks, sizes, indices,
                                              tile_rows, capacity, hidden, inter, 1, hidden, stream,
                                              route_weights, top_k);
                if (log_sub) FUSIONRT_CUDA_CHECK(cudaEventRecord(ev[5], stream));
                if (log_sub) {
                    FUSIONRT_CUDA_CHECK(cudaEventRecord(ev[6], stream));
                    FUSIONRT_CUDA_CHECK(cudaEventSynchronize(ev[6]));
                    float ms[6]{};
                    for (int i = 0; i < 6; ++i) FUSIONRT_CUDA_CHECK(cudaEventElapsedTime(&ms[i], ev[i], ev[i + 1]));
                    for (auto& e : ev) FUSIONRT_CUDA_CHECK(cudaEventDestroy(e));
                    std::fprintf(stderr,
                                 "[MOE_MMQ rows=%d cap=%d slots=%d] plan=%.3f quant=%.3f gu=%.3f swiglu=%.3f down=%.3f sum=%.3fms\n",
                                 rows, capacity, slots, ms[0], ms[1], ms[2], ms[3], ms[4], ms[5]);
                }
                return true;
            }
        }
    }
#endif
    if (!moe_grouped_mmq_fits(arena, rows, hidden, inter, top_k, slots)) return false;
    const int routes = rows * top_k;
    // Number of nonempty tiles is at most one tail per slot plus full tiles.
    const int capacity = tile_capacity(routes, slots);
    auto work = grouped_workspace(rows, hidden, inter, routes, slots, capacity);
    auto rewind = arena.scoped_rewind();
    for (auto& t : work) t.data = arena.alloc(t.nbytes());
    auto& [counts, offsets, order, tiles, total, qx, gate_up, activated, projected] = work;
    const int blocks = (routes + 255) / 256;
    auto* tasks = tiles.ptr<MoeExpertTile>();
    FUSIONRT_CUDA_CHECK(cudaMemsetAsync(counts.ptr(), 0, counts.nbytes(), stream));
    k_bin_moe_routes<false><<<blocks, 256, 0, stream>>>(
        ids, expert_to_slot, counts.ptr<int>(), nullptr, nullptr, routes, experts, first_slot, slots);
    k_plan_moe_tiles<<<1, plan_warps * 32, 0, stream>>>(counts.ptr<int>(), offsets.ptr<int>(), tasks, total.ptr<int>(), slots);
    k_bin_moe_routes<true><<<blocks, 256, 0, stream>>>(
        ids, expert_to_slot, counts.ptr<int>(), offsets.ptr<int>(), order.ptr<int32_t>(), routes, experts, first_slot, slots);
    quantize_x_q8_1(x, nullptr, nullptr, nullptr, qx.ptr(), rows, hidden, 0.f, stream);
    const auto* indices = order.ptr<int32_t>();
    const auto* sizes = total.ptr<int>();
    auto* gu = gate_up.ptr<float>();
    // Inactive routes must not read stale gate/up data in the activation kernel.
    FUSIONRT_CUDA_CHECK(cudaMemsetAsync(gu, 0, gate_up.nbytes(), stream));
    const auto* locations = window ? window->locations : nullptr;
    launch_mmq_expert_tiles(qx.ptr<BlockQ8_1>(), gate, gu, tasks, sizes, capacity, indices, top_k,
                            2 * inter, stream, locations, window ? window->gate : nullptr);
    if (up.data)
        launch_mmq_expert_tiles(qx.ptr<BlockQ8_1>(), up, gu + inter, tasks, sizes, capacity, indices, top_k,
                                2 * inter, stream, locations, window ? window->up : nullptr);
    (geglu ? geglu_interleaved_q8_1 : swiglu_interleaved_q8_1)(gu, activated.ptr(), routes, inter, stream);
    launch_mmq_expert_tiles(activated.ptr<BlockQ8_1>(), down, projected.ptr<float>(), tasks, sizes,
                            capacity, indices, 1, hidden, stream, locations, window ? window->down : nullptr);
    k_sum_moe_routes<<<(rows * hidden + 255) / 256, 256, 0, stream>>>(projected.ptr<float>(), route_weights,
        ids, expert_to_slot, output, rows, hidden, top_k, experts, first_slot, slots);
    return true;
}

bool moe_grouped_mmq_f32(const float* x, const int32_t* ids, const float* route_weights,
                          const int32_t* expert_to_slot, const Tensor& gate, const Tensor& up,
                          const Tensor& down, float* output, int rows, int hidden, int inter,
                          int top_k, int experts, bool geglu, CudaArena& arena, cudaStream_t stream,
                          int first_slot) {
    return moe_grouped_mmq(x, ids, route_weights, expert_to_slot, gate, up, down, output, rows, hidden,
                           inter, top_k, experts, geglu, arena, stream, first_slot, nullptr);
}

bool moe_grouped_window_mmq_f32(const float* x, const int32_t* ids, const float* route_weights,
                                const Tensor& gate, const Tensor& up, const Tensor& down,
                                const MoeWindowBank& window, float* output, int rows, int hidden, int inter,
                                int top_k, int experts, bool geglu, CudaArena& arena, cudaStream_t stream) {
    return moe_grouped_mmq(x, ids, route_weights, nullptr, gate, up, down, output, rows, hidden,
                           inter, top_k, experts, geglu, arena, stream, 0, &window);
}

}  // namespace fusionrt::cuda_ops
