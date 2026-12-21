#include "qsa_verify.h"
#include "flash_attention.h"

#include <stdexcept>

namespace fusionrt::cuda_ops {
namespace {

__global__ void k_dense_verify_rows(CudaPagedDecodeRow* rows, uint8_t** pages, int first, int splits, int count) {
    const int i = threadIdx.x;
    if (i < count) rows[i] = {pages, first + i, first + i + 1, splits};
}

}  // namespace

void qsa_verify_dense_f32(CudaContext& ctx, const float* q, int q_stride, CudaKvView kv,
                          float* out, int rows, int q_heads, int kv_heads, int head_dim,
                          int first, int capacity, int max_seq, float scale, int max_splits,
                          const int* kv_len_dev) {
    if (!q || !out || !kv.pages || kv.latent || rows < 1 || rows > kQsaVerifyMaxRows ||
        first < 0 || capacity < rows || first > capacity - rows || capacity > max_seq || max_splits < 1 ||
        kv_heads < 1 || q_heads < kv_heads || q_heads % kv_heads != 0 || head_dim < 1 ||
        q_stride < int64_t{q_heads} * head_dim) {
        throw std::invalid_argument("Invalid QSA dense verification range or layout");
    }

    auto& scratch = ctx.scratch_arena();
    auto frame = scratch.scoped_rewind();
    const auto stream = ctx.stream();
    // Use the same Split-K capacity as the single-token dense decode graph.
    const int splits = gqa_decode_split_capacity(ctx.cost_hardware(), capacity, q_heads,
                                                 kv_heads, head_dim, kv.dtype, max_splits);
    auto partial = scratch.alloc_tensor({rows, q_heads, splits, head_dim}, DType::F32);
    auto stats = scratch.alloc_tensor({rows, q_heads, splits, 2}, DType::F32);
    CudaPagedDecodeBatch batch{};
    if (rows > 1) {
        if (kv_len_dev) {
            batch = {nullptr, rows, q_stride};
        } else {
            auto* metadata = static_cast<CudaPagedDecodeRow*>(scratch.alloc(rows * sizeof(CudaPagedDecodeRow)));
            k_dense_verify_rows<<<1, 32, 0, stream>>>(metadata, kv.pages, first, splits, rows);
            FUSIONRT_CUDA_CHECK(cudaPeekAtLastError());
            batch = {metadata, rows, q_stride};
        }
    }
    gqa_splitk_decode_f32(q, nullptr, nullptr, out, partial.ptr<float>(), stats.ptr<float>(),
                          q_heads, kv_heads, head_dim, kv_len_dev, rows == 1 ? first + 1 : capacity,
                          max_seq, scale, splits, stream, true, kv.dtype, nullptr, nullptr, kv, 0, batch);
}

}  // namespace fusionrt::cuda_ops
