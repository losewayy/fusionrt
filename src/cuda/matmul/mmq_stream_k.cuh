#pragma once

namespace fusionrt::cuda_ops {

namespace {

struct MmqStreamKPlan {
    int cols;
    int rows;
    int stages;
    int workers;

    __device__ int64_t boundary(int worker) const {
        return int64_t{rows} * cols * stages * worker / workers;
    }
};

template<class Tile, class Activation>
__global__ __launch_bounds__(Tile::threads)
void k_mmq_stream_k(const Activation* x, const typename Tile::Weight* w, float* y, float* partial,
                    int M, int N, int K, MmqStreamKPlan plan) {
    __shared__ typename Tile::Storage storage;
    const int worker = blockIdx.x;
    const int64_t end = plan.boundary(worker + 1);
    for (int64_t first = plan.boundary(worker); first < end;) {
        const int64_t tile = first / plan.stages;
        const int first_stage = static_cast<int>(first % plan.stages);
        const int last_stage = static_cast<int>(min(int64_t{plan.stages}, end - tile * plan.stages));
        int mt = static_cast<int>(tile / plan.cols), nt = static_cast<int>(tile % plan.cols);
        Tile::swizzle(mt, nt, plan.rows, plan.cols);
        float* part = last_stage < plan.stages ? partial + worker * (Tile::m * Tile::n) : nullptr;
        Tile::run(x, w, y, M, N, K, mt, nt, storage, part, first_stage, last_stage);
        first = tile * plan.stages + last_stage;
        // The next tile reuses the shared buffers after every warp finishes this tile.
        if (first < end) __syncthreads();
    }
}

template<class Tile>
__global__ void k_mmq_stream_k_fixup(float* y, const float* partial, int M, int N, MmqStreamKPlan plan) {
    const int worker = blockIdx.x;
    const auto end = plan.boundary(worker + 1);
    const auto tile = end / plan.stages;
    if (end % plan.stages == 0) return;
    const auto begin = plan.boundary(worker);
    if (begin / plan.stages == tile && begin % plan.stages != 0) return;
    int mt = static_cast<int>(tile / plan.cols), nt = static_cast<int>(tile % plan.cols);
    Tile::swizzle(mt, nt, plan.rows, plan.cols);
    int last = worker + 1;
    while (plan.boundary(last + 1) / plan.stages == tile && plan.boundary(last + 1) % plan.stages != 0)
        ++last;
    constexpr int tile_values = Tile::m * Tile::n;
    for (int i = threadIdx.x; i < tile_values; i += blockDim.x) {
        const int row = mt * Tile::m + i / Tile::n;
        const int col = nt * Tile::n + i % Tile::n;
        if (row >= M || col >= N) continue;
        float value = partial[worker * tile_values + i];
        for (int preceding = worker + 1; preceding < last; ++preceding)
            value += partial[preceding * tile_values + i];
        y[int64_t{row} * N + col] += value;
    }
}

}  // namespace
}  // namespace fusionrt::cuda_ops
