#include "moe_grouped_mmq.cuh"
#include "moe_window_mmq.h"
#include "nvfp4_sm120.cuh"
#include "../epilogue/epilogue_common.cuh"
#include "../epilogue/q8_1_store.cuh"
#include "fusionrt/cuda_kernels.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <optional>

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

template<bool Preweighted = false>
__global__ void k_sum_moe_routes(const float* projected, const float* weights, const int32_t* ids,
                                 const int32_t* map, float* out, int rows, int hidden, int top_k,
                                 int experts, int first, int slots, int first_column, int width, bool add_output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    const int token = i / width, column = i % width;
    const int64_t start = static_cast<int64_t>(token) * top_k;
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const auto route = start + k;
        if (resident_slot(ids[route], map, experts, first, slots) >= 0) {
            const float value = projected[route * width + column];
            if constexpr (Preweighted) sum += value;
            else sum = fmaf(weights[route], value, sum);
        }
    }
    auto& value = out[static_cast<int64_t>(token) * hidden + first_column + column];
    value = add_output ? sum + value : sum;
}

__device__ int task_route(int row, int first_task, const MoeExpertTile* tiles, const int* total,
                           const int32_t* order) {
    const int task = first_task + row / kMoeChunkTileRows;
    if (task >= *total) return -1;
    const auto tile = tiles[task];
    const int local = row % kMoeChunkTileRows;
    return local < tile.count ? order[tile.first + local] : -1;
}

__global__ void k_pack_moe_wave(const float* x, BlockQ8_1* packed, int hidden, int top_k,
                                int first_task, const MoeExpertTile* tiles, const int* total,
                                const int32_t* order) {
    const int row = blockIdx.x;
    const int route = task_route(row, first_task, tiles, total, order);
    if (route < 0) return;
    const auto* source = reinterpret_cast<const float4*>(x + static_cast<int64_t>(route / top_k) * hidden);
    auto* output = packed + static_cast<int64_t>(row) * (hidden / 32);
    for (int column = threadIdx.x; column < hidden / 4; column += blockDim.x)
        store_q8_1x4(source[column], output + column / 8);
}

template<bool Gelu>
__global__ void k_quantize_gate_panel(const float* gate_up, BlockQ8_1* activated,
                                      const int32_t* ids, int experts, int rows, int inter, int first_column,
                                      int width, int first_task, const MoeExpertTile* tiles, const int* total,
                                      const int32_t* order) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int vectors = width / 4;
    const int row = i / vectors, column = (i % vectors) * 4;
    if (row >= rows) return;
    const int route = first_task >= 0 ? task_route(row, first_task, tiles, total, order)
        : (ids[row] >= 0 && ids[row] < experts ? row : -1);
    if (route < 0) return;
    const auto* panel = gate_up + static_cast<int64_t>(row) * 2 * width + column;
    const auto g = *reinterpret_cast<const float4*>(panel);
    const auto u = *reinterpret_cast<const float4*>(panel + width);
    store_q8_1x4(make_float4(gated_activation<Gelu>(g.x, u.x), gated_activation<Gelu>(g.y, u.y),
                             gated_activation<Gelu>(g.z, u.z), gated_activation<Gelu>(g.w, u.w)),
               activated + static_cast<int64_t>(route) * (inter / 32) + (first_column + column) / 32);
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

int tile_capacity(int routes, int slots, int tile_rows = kMoeTileRows) {
    return static_cast<int>(std::min<int64_t>(routes, int64_t{routes / tile_rows} + slots));
}

template<size_t Size>
std::optional<size_t> workspace_end(const CudaArena& arena, const std::array<Tensor, Size>& work) {
    auto offset = arena.used();
    for (const auto& t : work) {
        offset = fusionrt::detail::checked_align_up(offset, size_t{256});
        if (offset > arena.capacity() || t.nbytes() > arena.capacity() - offset) return std::nullopt;
        offset += t.nbytes();
    }
    return offset;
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
    return workspace_end(arena, grouped_workspace(rows, hidden, inter, routes, slots, capacity)).has_value();
}

static bool moe_grouped_mmq(const float* x, const int32_t* ids, const float* route_weights,
                            const int32_t* expert_to_slot, const Tensor& gate, const Tensor& up,
                            const Tensor& down, float* output, int rows, int hidden, int inter,
                            int top_k, int experts, bool geglu, CudaArena& arena, cudaStream_t stream,
                            int first_slot, const MoeWindowBank* window, MoeProjectionScales scales) {
    const int slots = window ? experts : static_cast<int>(gate.shape[0]);
#ifdef FUSIONRT_NVFP4_SM120
    if (native_fp4_moe(gate.dtype) &&
        (!up.data || up.dtype == gate.dtype) && down.dtype == gate.dtype &&
        ((!scales.gate && !scales.up) || (up.data && gate.dtype == DType::NVFP4)) &&
        (!window || (window->locations && window->gate && (!up.data || window->up) && window->down)) &&
        hidden > 0 && hidden % 64 == 0 && inter > 0 && inter % 64 == 0 &&
        rows > 0 && top_k > 0 && slots > 0 && rows <= 65535 / top_k && int64_t{rows} * hidden <= INT_MAX - 255 &&
        reinterpret_cast<uintptr_t>(x) % 16 == 0 && reinterpret_cast<uintptr_t>(gate.ptr()) % 4 == 0 &&
        (!up.data || reinterpret_cast<uintptr_t>(up.ptr()) % 4 == 0) &&
        reinterpret_cast<uintptr_t>(down.ptr()) % 4 == 0) {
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
                const auto* locations = window ? window->locations : nullptr;
                const nvfp4_sm120::GroupedProjection gate_source{ids, scales.gate, locations, window ? window->gate : nullptr};
                const nvfp4_sm120::GroupedProjection up_source{ids, scales.up, locations, window ? window->up : nullptr};
                if (!up.data) {
                    nvfp4_sm120::gemm_grouped_moe(p_act, rows, gate, p_work, tasks, sizes, indices,
                                                  tile_rows, capacity, 2 * inter, hidden, top_k, 2 * inter, stream,
                                                  gate_source);
                } else {
                    nvfp4_sm120::gemm_grouped_moe(p_act, rows, gate, p_work, tasks, sizes, indices,
                                                  tile_rows, capacity, inter, hidden, top_k, 2 * inter, stream,
                                                  gate_source);
                    nvfp4_sm120::gemm_grouped_moe(p_act, rows, up, p_work + inter, tasks, sizes, indices,
                                                  tile_rows, capacity, inter, hidden, top_k, 2 * inter, stream,
                                                  up_source);
                }
                if (log_sub) FUSIONRT_CUDA_CHECK(cudaEventRecord(ev[3], stream));
                // SwiGLU/GeGLU consumes gate/up before the same workspace is
                // reused for preweighted down panels. Sum in route order.
                nvfp4_sm120::swiglu_quantize_f32(p_work, p_act, routes, inter, geglu, stream);
                if (log_sub) FUSIONRT_CUDA_CHECK(cudaEventRecord(ev[4], stream));
                nvfp4_sm120::GroupedProjection down_source{ids, nullptr, locations, window ? window->down : nullptr, route_weights};
                const int panel = std::min(hidden, 2 * inter);
                for (int column = 0; column < hidden; column += panel) {
                    const int width = std::min(panel, hidden - column);
                    down_source.first_column = column;
                    nvfp4_sm120::gemm_grouped_moe(p_act, routes, down, p_work, tasks, sizes, indices,
                                                  tile_rows, capacity, width, inter, 1, width, stream, down_source);
                    k_sum_moe_routes<true><<<(rows * width + 255) / 256, 256, 0, stream>>>(
                        p_work, nullptr, ids, expert_to_slot, output, rows, hidden, top_k, experts,
                        first_slot, slots, column, width, false);
                }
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
    if (scales.gate || scales.up) return false;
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
        ids, expert_to_slot, output, rows, hidden, top_k, experts, first_slot, slots, 0, hidden, false);
    return true;
}

MoeWindowChunk reserve_moe_window_chunk(CudaArena& arena, const Tensor& staging, int rows, int hidden, int inter,
                                        int top_k, int experts, int row_tile) {
    if (rows <= 0 || rows > 65535 || row_tile < kMoeChunkTileRows ||
        hidden <= 0 || hidden % 32 || inter <= 0 || inter % 32 || top_k <= 0 ||
        experts < top_k || rows > (INT_MAX - 255) / std::max<int64_t>(hidden, top_k * 32LL))
        return {};

    const int routes = rows * top_k;
    const int capacity = tile_capacity(routes, experts, kMoeChunkTileRows);
    std::array live{
        Tensor::make_contiguous({routes}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({capacity, static_cast<int64_t>(sizeof(MoeExpertTile) / sizeof(int))}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({1}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({routes, inter}, DType::Q8_1, Backend::CUDA),
    };
    const auto end = workspace_end(arena, live);
    if (!end) return {};
    const auto start = fusionrt::detail::checked_align_up(*end, size_t{256});
    // Leave room for two ordinary activation row tiles. This also keeps the
    // long-chunk path from consuming the last free bytes of the shared arena.
    const size_t reserve = static_cast<size_t>(row_tile) * hidden * 2 * sizeof(float) + 512;
    const size_t free_bytes = start <= arena.capacity() ? arena.capacity() - start : 0;
    const size_t workspace = free_bytes > reserve ? free_bytes - reserve : 0;
    const size_t reusable = staging.data ? staging.nbytes() : 0;
    const size_t fp32_column = static_cast<size_t>(routes) * sizeof(float);
    int down_columns = 2 * kMoeMmqColumns;
    while (down_columns > 0 && fp32_column * down_columns > std::max(workspace, reusable)) down_columns /= 2;
    down_columns = std::min(hidden, down_columns);

    const size_t qx_stride = row_nbytes(DType::Q8_1, hidden);
    const size_t qx_bytes = qx_stride * static_cast<size_t>(rows);
    int gate_columns = std::min(inter, kMoeMmqColumns);
    int wave_tiles = 0;
    if (qx_bytes + 2 * fp32_column * gate_columns > workspace) {
        gate_columns = 32;
        if (qx_bytes + 2 * fp32_column * gate_columns > workspace) {
            // Process consecutive tiles from the chunk-wide expert plan, not
            // input row slices. No expert plan or weight window is recreated.
            const size_t wave_tile_bytes = static_cast<size_t>(kMoeChunkTileRows) *
                (qx_stride + 64 * sizeof(float));
            wave_tiles = static_cast<int>(std::min<size_t>(row_tile / kMoeChunkTileRows, workspace / wave_tile_bytes));
            gate_columns = 0;
            if (wave_tiles != 0) {
                const size_t wave_rows = static_cast<size_t>(wave_tiles) * kMoeChunkTileRows;
                const auto product_row_bytes = std::max(workspace - wave_rows * qx_stride, reusable) / wave_rows;
                const auto columns = std::min<size_t>(inter, product_row_bytes / (2 * sizeof(float)));
                gate_columns = static_cast<int>(columns / 32 * 32);
            }
        }
    }
    // The plan's counters and offsets are transient and obey the same budget.
    if (down_columns < 8 || gate_columns == 0 ||
        static_cast<size_t>(experts) * 2 * sizeof(int) + 256 > workspace) return {};
    for (auto& t : live) t.data = arena.alloc(t.nbytes());
    auto& [order, tiles, total, activated] = live;
    return {order, tiles, total, activated, staging, capacity, gate_columns, down_columns, wave_tiles};
}

void moe_window_chunk_gate(const MoeWindowChunk& chunk, const float* x, const int32_t* ids,
                            const Tensor& gate, const Tensor& up, const MoeWindowBank& window,
                            int rows, int hidden, int inter, int top_k, int experts, bool geglu,
                            CudaArena& arena, cudaStream_t stream) {
    const int routes = rows * top_k;
    const auto* tasks = chunk.tiles.ptr<MoeExpertTile>();
    const auto* order = chunk.order.ptr<int32_t>();
    const auto* total = chunk.tile_count.ptr<int>();
    constexpr int threads = 256;
    {
        auto rewind = arena.scoped_rewind();
        const size_t bytes = static_cast<size_t>(experts) * sizeof(int);
        auto* counts = static_cast<int*>(arena.alloc(bytes));
        auto* offsets = static_cast<int*>(arena.alloc(bytes));
        const int blocks = (routes + threads - 1) / threads;
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(counts, 0, bytes, stream));
        k_bin_moe_routes<false><<<blocks, threads, 0, stream>>>(
            ids, nullptr, counts, nullptr, nullptr, routes, experts, 0, experts);
        k_plan_moe_tiles<kMoeChunkTileRows><<<1, plan_warps * 32, 0, stream>>>(
            counts, offsets, chunk.tiles.ptr<MoeExpertTile>(), chunk.tile_count.ptr<int>(), experts);
        k_bin_moe_routes<true><<<blocks, threads, 0, stream>>>(
            ids, nullptr, counts, offsets, chunk.order.ptr<int32_t>(), routes, experts, 0, experts);
    }
    auto rewind = arena.scoped_rewind();
    const bool compact = chunk.wave_tiles != 0;
    const int tile_step = compact ? chunk.wave_tiles : chunk.capacity;
    const int packed_rows = compact ? tile_step * kMoeChunkTileRows : rows;
    const int panel_rows = compact ? packed_rows : routes;
    auto* packed = static_cast<BlockQ8_1*>(arena.alloc(static_cast<size_t>(packed_rows) * row_nbytes(DType::Q8_1, hidden)));
    const size_t product_bytes = static_cast<size_t>(panel_rows) * 2 * chunk.gate_columns * sizeof(float);
    auto* product = product_bytes <= chunk.staging.nbytes() && chunk.staging.data
        ? chunk.staging.ptr<float>() : static_cast<float*>(arena.alloc(product_bytes));
    if (!compact) quantize_x_q8_1(x, nullptr, nullptr, nullptr, packed, rows, hidden, 0.0f, stream);
    for (int tile = 0; tile < chunk.capacity; tile += tile_step) {
        const int task_count = std::min(tile_step, chunk.capacity - tile);
        const int first_task = compact ? tile : -1;
        const int active_rows = compact ? task_count * kMoeChunkTileRows : routes;
        if (compact)
            k_pack_moe_wave<<<active_rows, 128, 0, stream>>>(x, packed, hidden, top_k, tile, tasks, total, order);

        for (int column = 0; column < inter; column += chunk.gate_columns) {
            const int width = std::min(chunk.gate_columns, inter - column);
            launch_mmq_expert_panel(packed, gate, product, tasks, total, task_count, order, top_k,
                                    2 * width, column, width, stream, window.locations, window.gate, first_task);
            launch_mmq_expert_panel(packed, up.data ? up : gate, product + width, tasks, total, task_count, order, top_k,
                                    2 * width, up.data ? column : inter + column, width, stream, window.locations,
                                    up.data ? window.up : window.gate, first_task);
            const int blocks = (active_rows * (width / 4) + threads - 1) / threads;
            if (geglu)
                k_quantize_gate_panel<true><<<blocks, threads, 0, stream>>>(product, chunk.activated.ptr<BlockQ8_1>(),
                    ids, experts, active_rows, inter, column, width, first_task, tasks, total, order);
            else
                k_quantize_gate_panel<false><<<blocks, threads, 0, stream>>>(product, chunk.activated.ptr<BlockQ8_1>(),
                    ids, experts, active_rows, inter, column, width, first_task, tasks, total, order);
        }
    }
    FUSIONRT_CUDA_CHECK(cudaGetLastError());
}

void moe_window_chunk_down(const MoeWindowChunk& chunk, const int32_t* ids, const float* route_weights,
                            const Tensor& down, const MoeWindowBank& window, float* output,
                            int rows, int hidden, int top_k, int experts, bool add_output,
                            CudaArena& arena, cudaStream_t stream) {
    auto rewind = arena.scoped_rewind();
    const size_t product_bytes = static_cast<size_t>(rows) * top_k * chunk.down_columns * sizeof(float);
    auto* product = product_bytes <= chunk.staging.nbytes() && chunk.staging.data
        ? chunk.staging.ptr<float>() : static_cast<float*>(arena.alloc(product_bytes));
    constexpr int threads = 256;
    // Each stripe consumes distinct weight rows. Sum in routing-rank order,
    // not expert order, to keep the original FP32 accumulation.
    for (int column = 0; column < hidden; column += chunk.down_columns) {
        const int width = std::min(chunk.down_columns, hidden - column);
        launch_mmq_expert_panel(chunk.activated.ptr<BlockQ8_1>(), down, product, chunk.tiles.ptr<MoeExpertTile>(),
            chunk.tile_count.ptr<int>(), chunk.capacity, chunk.order.ptr<int32_t>(), 1, width, column, width,
            stream, window.locations, window.down);
        k_sum_moe_routes<<<(rows * width + threads - 1) / threads, threads, 0, stream>>>(
            product, route_weights, ids, nullptr, output, rows, hidden, top_k, experts, 0, experts, column, width, add_output);
    }
    FUSIONRT_CUDA_CHECK(cudaGetLastError());
}

bool moe_grouped_mmq_f32(const float* x, const int32_t* ids, const float* route_weights,
                          const int32_t* expert_to_slot, const Tensor& gate, const Tensor& up,
                          const Tensor& down, float* output, int rows, int hidden, int inter,
                          int top_k, int experts, bool geglu, CudaArena& arena, cudaStream_t stream,
                          int first_slot) {
    return moe_grouped_mmq_f32(x, ids, route_weights, expert_to_slot, gate, up, down, output, rows,
                               hidden, inter, top_k, experts, geglu, arena, stream, first_slot, {});
}

bool moe_grouped_mmq_f32(const float* x, const int32_t* ids, const float* route_weights,
                          const int32_t* expert_to_slot, const Tensor& gate, const Tensor& up,
                          const Tensor& down, float* output, int rows, int hidden, int inter,
                          int top_k, int experts, bool geglu, CudaArena& arena, cudaStream_t stream,
                          int first_slot, MoeProjectionScales scales) {
    return moe_grouped_mmq(x, ids, route_weights, expert_to_slot, gate, up, down, output, rows, hidden,
                           inter, top_k, experts, geglu, arena, stream, first_slot, nullptr, scales);
}

bool moe_grouped_window_mmq_f32(const float* x, const int32_t* ids, const float* route_weights,
                                const Tensor& gate, const Tensor& up, const Tensor& down,
                                const MoeWindowBank& window, float* output, int rows, int hidden, int inter,
                                int top_k, int experts, bool geglu, CudaArena& arena, cudaStream_t stream,
                                MoeProjectionScales scales) {
    return moe_grouped_mmq(x, ids, route_weights, nullptr, gate, up, down, output, rows, hidden,
                           inter, top_k, experts, geglu, arena, stream, 0, &window, scales);
}

}  // namespace fusionrt::cuda_ops
