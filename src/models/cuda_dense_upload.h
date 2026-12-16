#pragma once

#if defined(FUSIONRT_ENABLE_CUDA) && defined(_WIN32)
#include "fusionrt/cuda_backend.h"
#include "../cuda/matmul/quantize_upload.h"
#include "../io/mapped_reads.h"
#include "../io/packed_weights.h"

#include <algorithm>

namespace fusionrt::resident_upload {

// The slab must fit the unaligned first sector and possible padding of its
// own base. Split evenly so an almost full slab never creates a tiny tail.
inline constexpr size_t dense_tile_bytes = io_detail::MappedReads::tile_bytes;

inline bool use_device_quantization(CudaContext& ctx, const HostTensor& src, DType type) {
    const auto* reads = io_detail::MappedReads::current;
    if (!reads || !reads->available() ||
        (type != DType::Q4_A && type != DType::Q6_A && type != DType::Q8_A)) return false;
    const auto& d = src.desc;
    auto& scratch = ctx.scratch_arena();
    const auto start = detail::checked_align_up(scratch.used(), size_t{256});
    return d.dtype == DType::BF16 && d.ndim == 2 && d.shape[0] > 0 &&
           d.shape[1] > 0 && d.shape[1] % 256 == 0 && d.shape[1] <= int64_t(dense_tile_bytes / 2) &&
           !d.byte_offset && !d.hadamard_block && !src.hadamard_signs && d.is_contiguous() &&
           scratch.capacity() >= start && scratch.capacity() - start >= dense_tile_bytes;
}

inline void upload_dense_rows(CudaContext& ctx, const HostTensor& src, DType type, uint8_t* dst) {
    const auto rows = src.desc.shape[0], cols = src.desc.shape[1];
    const auto limit = static_cast<int64_t>(dense_tile_bytes / row_nbytes(DType::BF16, cols));
    const int64_t tiles = 1 + (rows - 1) / limit;
    const int64_t batch = 1 + (rows - 1) / tiles;
    const auto stride = row_nbytes(type, cols);
    auto& reads = *io_detail::MappedReads::current;
    auto submit = [&](const HostTensor& chunk) {
        const int64_t n = chunk.desc.shape[0];
        const size_t bytes = n * stride;
        auto* cache = io_detail::PackedWeights::current;
        if (cache && chunk.is_file_backed()) {
            if (auto data = cache->find(chunk.payload(), n, cols, static_cast<uint64_t>(type), bytes)) {
                auto target = Tensor::make_contiguous({n, cols}, type, Backend::CUDA);
                target.data = dst;
                ctx.upload_into(HostTensor::owned({n, cols}, type, std::move(data), bytes), target);
                dst += bytes;
                return;
            }
        }
        // Upload, quantization and subsequent scratch reuse are stream ordered.
        auto& scratch = ctx.scratch_arena();
        auto mark = scratch.scoped_rewind();
        auto tile = scratch.alloc_tensor({n, cols}, DType::BF16);
        io_detail::MappedReads::Request request(reads, chunk.is_file_backed() ? chunk.payload().data() : nullptr);
        ctx.upload_into(chunk, tile);
        cuda_ops::quantize_bf16_upload(tile.ptr<uint16_t>(), dst, type, static_cast<int>(n * cols / 256), ctx.stream());
        FUSIONRT_CUDA_CHECK(cudaGetLastError());
        if (cache && chunk.is_file_backed()) {
            if (auto* storage = cache->capture()) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(storage, dst, bytes, cudaMemcpyDeviceToHost, ctx.stream()));
                FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
                cache->append();
            }
        }
        dst += bytes;
    };
    if (rows <= limit) {
        // In particular, keep already combined HC and shared gate/up rows in place.
        submit(src);
    } else {
        for (int64_t first = 0; first < rows; first += batch)
            submit(src.slice_dim0(first, std::min(batch, rows - first)));
    }
}

}  // namespace fusionrt::resident_upload
#endif
