#include "moe_grouped_mmq.cuh"

#include <algorithm>
#include <array>
#include <climits>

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

__global__ void k_plan_moe_tiles(int* counts, int* offsets, MoeExpertTile* tiles, int* total_tiles, int slots) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ int warp_rows[plan_warps], warp_tiles[plan_warps];
    int rows_before = 0, tiles_before = 0;
    for (int base = 0; base < slots; base += blockDim.x) {
        const int slot = base + threadIdx.x;
        const int count = slot < slots ? counts[slot] : 0;
        const int blocks = count ? (count - 1) / kMoeTileRows + 1 : 0;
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
                tiles[first_tile + i] = {slot, first + i * kMoeTileRows,
                    min(kMoeTileRows, count - i * kMoeTileRows)};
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

bool moe_grouped_mmq_fits(const CudaArena& arena, int rows, int hidden, int inter, int top_k, int slots) {
    // The Q8 activation kernel uses routes as its grid-Y dimension.
    if (rows <= 0 || top_k <= 0 || slots <= 0 || rows > 65535 / top_k) return false;
    const int routes = rows * top_k;
    const int capacity = tile_capacity(routes, slots);
    if (int64_t{capacity} * ((std::max<int64_t>(hidden, 2LL * inter) - 1) / 64 + 1) > INT_MAX) return false;
    return fits(arena, grouped_workspace(rows, hidden, inter, routes, slots, capacity));
}

bool moe_grouped_mmq_f32(const float* x, const int32_t* ids, const float* route_weights,
                          const int32_t* expert_to_slot, const Tensor& gate, const Tensor& up,
                          const Tensor& down, float* output, int rows, int hidden, int inter,
                          int top_k, int experts, bool geglu, CudaArena& arena, cudaStream_t stream,
                          int first_slot) {
    const int slots = static_cast<int>(gate.shape[0]);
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
    launch_mmq_expert_tiles(qx.ptr<BlockQ8_1>(), gate, gu, tasks, sizes, capacity, indices, top_k, 2 * inter, stream);
    if (up.data)
        launch_mmq_expert_tiles(qx.ptr<BlockQ8_1>(), up, gu + inter, tasks, sizes, capacity, indices, top_k, 2 * inter, stream);
    (geglu ? geglu_interleaved_q8_1 : swiglu_interleaved_q8_1)(gu, activated.ptr(), routes, inter, stream);
    launch_mmq_expert_tiles(activated.ptr<BlockQ8_1>(), down, projected.ptr<float>(), tasks, sizes,
                           capacity, indices, 1, hidden, stream);
    k_sum_moe_routes<<<(rows * hidden + 255) / 256, 256, 0, stream>>>(projected.ptr<float>(), route_weights,
        ids, expert_to_slot, output, rows, hidden, top_k, experts, first_slot, slots);
    return true;
}

}  // namespace fusionrt::cuda_ops
