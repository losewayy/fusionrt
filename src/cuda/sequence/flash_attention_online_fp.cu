#include "flash_attention_impl.cuh"
#include "flash_attention_online.cuh"
#include "fusionrt/cuda_context.h"

namespace fusionrt::cuda_ops {

namespace {

__global__ void k_gqa_merge_wide_f16_prefill(const float* partial, const float2* stats, float* out, int row_count) {
    __shared__ float weights[flash_detail::kWideF16Splits], inv;
    const int row = blockIdx.x;
    if (threadIdx.x == 0) {
        float max_score = -INFINITY, mass = 0.0f;
        #pragma unroll
        for (int s = 0; s < flash_detail::kWideF16Splits; ++s) {
            const auto v = stats[int64_t{s} * row_count + row];
            if (v.y > 0.0f) max_score = fmaxf(max_score, v.x);
        }
        #pragma unroll
        for (int s = 0; s < flash_detail::kWideF16Splits; ++s) {
            const auto v = stats[int64_t{s} * row_count + row];
            weights[s] = v.y > 0.0f ? attention_exp2(v.x - max_score) : 0.0f;
            mass = fmaf(weights[s], v.y, mass);
        }
        inv = mass > 0.0f ? 1.0f / mass : 0.0f;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < flash_detail::kWideF16HeadDim; d += blockDim.x) {
        float value = 0.0f;
        #pragma unroll
        for (int s = 0; s < flash_detail::kWideF16Splits; ++s) {
            value = fmaf(weights[s], partial[(int64_t{s} * row_count + row) * flash_detail::kWideF16HeadDim + d], value);
        }
        out[int64_t{row} * flash_detail::kWideF16HeadDim + d] = value * inv;
    }
}

}  // namespace

using namespace flash_detail;

void gqa_prefill_online_f32(const float* q, int q_stride, CudaKvView cache, float* out,
                            int rows, int q_heads, int kv_heads, int head_dim, int start_pos,
                            float scale, cudaStream_t stream, int sliding_window, const int* image_bounds,
                            const void* k_cache, const void* v_cache, int max_seq, bool causal) {
    if (rows == 0) return;
    if (head_dim != 64 && head_dim != 128 && head_dim != 256 && head_dim != 512)
        throw std::invalid_argument("Online GQA prefill requires head_dim 64, 128, 256, or 512");
    const int64_t q_width = int64_t{q_heads} * head_dim;
    const int64_t page_elements = int64_t{kKvPageTokens} * kv_heads * head_dim;
    const int64_t last = int64_t{start_pos} + rows - 1;
    const bool bad_cache = cache.pages
        ? cache.latent || page_elements != cache.elements ||
          cache.plane_bytes != row_nbytes(kv_key_dtype(cache.dtype), cache.elements) ||
          last / kKvPageTokens >= cache.max_pages
        : !k_cache || !v_cache || last >= max_seq;
    if (rows < 0 || start_pos < 0 || q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0 ||
        q_stride < q_width || !q || !out || bad_cache || last >= INT_MAX - kKvPageTokens)
        throw std::invalid_argument("Invalid online GQA prefill geometry");
    const int64_t plane_elements = int64_t{max_seq} * kv_heads * head_dim;
    const KvTileSource source{cache, k_cache, v_cache, plane_elements};
    if (image_bounds) causal = true;
    if (!causal) sliding_window = 0;
    if (reinterpret_cast<uintptr_t>(out) % alignof(float2) != 0)
        throw std::invalid_argument("Online GQA prefill requires an 8-byte-aligned output");

    const float scale2 = scale * 1.4426950408889634f;
    if (cache.dtype == DType::Q8_0 || cache.dtype == DType::K8V4) {
        gqa_prefill_online_quant8(cache.dtype, head_dim, q, q_stride, cache, k_cache, v_cache, plane_elements, out, rows, q_heads, kv_heads,
                                  start_pos, scale2, sliding_window, image_bounds, causal, stream);
        return;
    }
    if (cache.dtype == DType::K4V4 || cache.dtype == DType::NVFP4 || cache.dtype == DType::TQ3) {
        gqa_prefill_online_quant4(cache.dtype, head_dim, q, q_stride, cache, k_cache, v_cache, plane_elements, out, rows, q_heads, kv_heads,
                                  start_pos, scale2, sliding_window, image_bounds, causal, stream);
        return;
    }
    if (head_dim == 512 && !gqa_tile_dtype(cache.dtype)) {
        gqa_prefill_causal_f32(q, k_cache, v_cache, out, rows, q_heads, kv_heads, head_dim, start_pos, max_seq,
                               scale, stream, q_stride, cache.dtype, cache, sliding_window, causal, image_bounds);
        return;
    }

    auto launch_fp = [&]<int HD, int Warps, typename Cache>() {
        if constexpr (std::is_same_v<Cache, half>) {
            if (cache.pages && causal && use_fp32_f16_prefill(cache.dtype, start_pos, rows, image_bounds)) {
                constexpr int staged = 4 * (HD == 512 ? 8 : 16) * HD * sizeof(half);
                const auto grouped_rows = int64_t{rows} * (q_heads / kv_heads);
                const dim3 grid(static_cast<unsigned>((grouped_rows + 7) / 8), kv_heads);
                auto precise = [&]<bool Windowed, bool ImageMask = false>() {
                    k_gqa_prefill_tiled<HD, half, 8, false, Windowed, true, ImageMask, true>
                        <<<grid, 256, staged, stream>>>(q, q_stride, nullptr, nullptr, out, rows, q_heads, kv_heads,
                            start_pos, scale, cache, sliding_window, image_bounds);
                };
                if (image_bounds) precise.template operator()<true, true>();
                else if (sliding_window > 0) precise.template operator()<true>();
                else precise.template operator()<false>();
                return;
            }
        }
        launch_gqa_prefill_online_typed<HD, Warps, Cache>(q, q_stride, source, out, rows, q_heads, kv_heads,
                                                          start_pos, scale2, sliding_window, image_bounds, causal, stream);
    };
    auto dispatch_fp = [&]<int HD, int Warps>() {
        if (cache.dtype == DType::F16) launch_fp.template operator()<HD, Warps, half>();
        else if (cache.dtype == DType::BF16) launch_fp.template operator()<HD, Warps, __nv_bfloat16>();
        else if (cache.dtype == DType::F8_E4M3) launch_fp.template operator()<HD, Warps, __nv_fp8_e4m3>();
        else if constexpr (HD < 512) launch_fp.template operator()<HD, Warps, float>();
    };
    if (head_dim == 64) dispatch_fp.template operator()<64, 4>();
    else if (head_dim == 128) dispatch_fp.template operator()<128, 4>();
    else if (head_dim == 256) dispatch_fp.template operator()<256, 4>();
    else dispatch_fp.template operator()<512, 4>();
}

int try_gqa_prefill_hd512_f16_split(CudaContext& ctx, const float* q, int q_stride, CudaKvView cache,
                                   float* out, int rows, int nq, int nkv, int start, float scale,
                                   int sliding_window, const int* image_bounds) {
    const auto& device = ctx.info();
    constexpr int HD = kWideF16HeadDim;
    const int64_t last = int64_t{start} + rows - 1;
    const int64_t q_rows = int64_t{rows} * nq;
    if (device.shared_mem_per_block_optin < static_cast<int>(WideF16Tile::Bytes) ||
        rows <= 0 || start < 0 || nq <= 0 || nkv <= 0 || nq % nkv || !q || !out ||
        q_stride < int64_t{nq} * HD || q_rows > INT_MAX || reinterpret_cast<uintptr_t>(out) % alignof(float2) ||
        !cache.pages || cache.latent || cache.dtype != DType::F16 || cache.elements != int64_t{kKvPageTokens} * nkv * HD ||
        cache.plane_bytes != row_nbytes(DType::F16, cache.elements) || last >= INT_MAX - kKvPageTokens ||
        last / kKvPageTokens >= cache.max_pages)
        return 0;
    const int64_t tiles = (int64_t{rows} * (nq / nkv) + WideF16Tile::Q - 1) / WideF16Tile::Q;
    const int shortest = sliding_window > 0 ? std::min(start + 1, sliding_window) : start + 1;
    // Amortize the merge over enough KV tiles and give every SM a wide query tile.
    if (shortest < std::max(rows, 8 * WideF16Tile::K) || tiles > 65535 ||
        tiles * nkv < device.multi_processor_count) return 0;
    auto& scratch = ctx.scratch_arena();
    constexpr size_t alignment_margin = 2 * 256;
    const size_t needed = static_cast<size_t>(q_rows) * kWideF16Splits * (HD + 2) * sizeof(float);
    if (needed + alignment_margin > scratch.capacity() - scratch.used()) return 0;

    auto release = scratch.scoped_rewind();
    auto part = scratch.alloc_tensor({kWideF16Splits, rows, nq, HD}, DType::F32);
    auto stats = scratch.alloc_tensor({kWideF16Splits, rows, nq, 2}, DType::F32);
    const dim3 grid(nkv, static_cast<unsigned>(tiles), kWideF16Splits);
    auto run = [&]<bool Windowed, bool ImageMask = false>() {
        constexpr auto kernel = k_gqa_prefill_hd512_f16_parts<Windowed, ImageMask>;
        static thread_local unsigned long long configured = 0;
        const auto context = cuda_context_id();
        if (configured != context) {
            FUSIONRT_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(WideF16Tile::Bytes)));
            configured = context;
        }
        kernel<<<grid, 32 * kWideF16Warps, WideF16Tile::Bytes, ctx.stream()>>>(q, q_stride, cache,
            part.ptr<float>(), stats.ptr<float2>(), rows, nq, nkv, start, scale * 1.4426950408889634f,
            sliding_window, image_bounds);
    };
    if (image_bounds) run.template operator()<false, true>();
    else if (sliding_window > 0) run.template operator()<true>();
    else run.template operator()<false>();
    k_gqa_merge_wide_f16_prefill<<<static_cast<unsigned>(q_rows), 256, 0, ctx.stream()>>>(part.ptr<float>(),
        stats.ptr<float2>(), out, static_cast<int>(q_rows));
    return kWideF16Splits;
}


}  // namespace fusionrt::cuda_ops
