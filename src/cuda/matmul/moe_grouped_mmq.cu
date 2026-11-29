#include "moe_grouped_mmq.cuh"

#include <array>

namespace fusionrt::cuda_ops {

namespace {

__global__ void k_bin_moe_routes(const int32_t* ids, const int32_t* expert_to_slot, int* counts, int32_t* order,
                                 int rows, int top_k, int experts) {
    const int route = blockIdx.x * blockDim.x + threadIdx.x;
    if (route >= rows * top_k) return;
    const int expert = ids[route];
    if (expert < 0 || expert >= experts) return;
    const int slot = expert_to_slot ? expert_to_slot[expert] : expert;
    if (slot < 0 || slot >= experts) return;
    const int row = atomicAdd(counts + slot, 1);
    if (row < rows) order[static_cast<int64_t>(slot) * rows + row] = route;
}

__global__ void k_sum_moe_routes(const float* projected, const float* weights, float* out,
                                 int rows, int hidden, int top_k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * hidden) return;
    const int token = i / hidden, column = i % hidden;
    const int64_t first = static_cast<int64_t>(token) * top_k;
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k)
        sum = fmaf(weights[first + k], projected[(first + k) * hidden + column], sum);
    out[i] = sum;
}

}  // namespace

bool moe_grouped_mmq_f32(const float* x, const int32_t* ids, const float* route_weights,
                          const int32_t* expert_to_slot, const Tensor& gate, const Tensor& up,
                          const Tensor& down, float* output, int rows, int hidden, int inter,
                          int top_k, int experts, bool geglu, CudaArena& arena, cudaStream_t stream) {
    const int routes = rows * top_k;
    std::array<Tensor, 6> work{
        Tensor::make_contiguous({experts}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({experts, rows}, DType::I32, Backend::CUDA),
        Tensor::make_contiguous({rows, hidden}, DType::Q8_1, Backend::CUDA),
        Tensor::make_contiguous({routes, 2LL * inter}, DType::F32, Backend::CUDA),
        Tensor::make_contiguous({routes, inter}, DType::Q8_1, Backend::CUDA),
        Tensor::make_contiguous({routes, hidden}, DType::F32, Backend::CUDA),
    };
    auto offset = arena.used();
    for (const auto& t : work) {
        offset = fusionrt::detail::checked_align_up(offset, size_t{256});
        if (offset > arena.capacity() || t.nbytes() > arena.capacity() - offset) return false;
        offset += t.nbytes();
    }
    auto rewind = arena.scoped_rewind();
    for (auto& t : work) t.data = arena.alloc(t.nbytes());
    auto& [counts, order, qx, gate_up, activated, projected] = work;
    FUSIONRT_CUDA_CHECK(cudaMemsetAsync(counts.ptr(), 0, counts.nbytes(), stream));
    k_bin_moe_routes<<<(routes + 255) / 256, 256, 0, stream>>>(
        ids, expert_to_slot, counts.ptr<int>(), order.ptr<int32_t>(), rows, top_k, experts);
    quantize_x_q8_1(x, nullptr, nullptr, nullptr, qx.ptr(), rows, hidden, 0.f, stream);
    const auto* indices = order.ptr<int32_t>();
    const auto* sizes = counts.ptr<int>();
    auto* gu = gate_up.ptr<float>();
    launch_mmq_expert_tiles(qx.ptr<BlockQ8_1>(), gate, gu, sizes, indices, rows, top_k, 2 * inter, stream);
    if (up.data) launch_mmq_expert_tiles(qx.ptr<BlockQ8_1>(), up, gu + inter, sizes, indices, rows, top_k, 2 * inter, stream);
    (geglu ? geglu_interleaved_q8_1 : swiglu_interleaved_q8_1)(gu, activated.ptr(), routes, inter, stream);
    launch_mmq_expert_tiles(activated.ptr<BlockQ8_1>(), down, projected.ptr<float>(), sizes, indices, rows, 1, hidden, stream);
    k_sum_moe_routes<<<(rows * hidden + 255) / 256, 256, 0, stream>>>(
        projected.ptr<float>(), route_weights, output, rows, hidden, top_k);
    return true;
}

}  // namespace fusionrt::cuda_ops
