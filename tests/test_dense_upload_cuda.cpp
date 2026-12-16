#include "test_support.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "../src/cuda/matmul/quantize_upload.h"

namespace fusionrt::test {

void test_dense_upload(CudaContext& ctx) {
    auto& arena = ctx.scratch_arena();
    auto frame = arena.scoped_rewind();
    constexpr int block = 256, cols = 4 * block;
    auto src = HostTensor::create({1, cols}, DType::BF16);
    auto* bits = src.data<uint16_t>();
    // All-zero block, alternating empty half-warps, signed ties, then varied magnitudes.
    for (int i = 0; i < block; ++i) {
        bits[i] = fp32_to_bf16(i % 2 ? -0.f : 0.f);
        const float value = static_cast<float>((i * 73) % 251 - 125) / 127.f;
        bits[block + i] = fp32_to_bf16((i / 16 + i / 32) % 2 ? value : 0.f);
        const float peak = i / 32 % 2 ? -2.f : 2.f;
        const int lane = i % 32;
        const bool tied = lane == 1 || lane == 30 || (i < block / 2 && (lane == 14 || lane == 17));
        bits[2 * block + i] = fp32_to_bf16(tied ? (lane % 16 == 1 ? peak : -peak) : value);
        bits[3 * block + i] = fp32_to_bf16(value * static_cast<float>(1 + i / 16));
    }
    float row[cols];
    convert_bf16_to_f32(bits, row, cols);
    const auto input = ctx.upload(src, false);
    for (DType type : {DType::Q4_A, DType::Q8_A, DType::Q6_A}) {
        auto ref = HostTensor::create({1, cols}, type);
        if (type == DType::Q4_A) {
            BlockQ4_0 tmp[cols / 32];
            quantize_row_q4_0(row, tmp, cols);
            repack_q4_0_to_q4_a(tmp, ref.data<BlockQ4_A>(), cols);
        } else if (type == DType::Q8_A) {
            BlockQ8_0 tmp[cols / 32];
            quantize_row_q8_0(row, tmp, cols);
            repack_q8_0_to_q8_a(tmp, ref.data<BlockQ8_A>(), cols);
        } else {
            quantize_row_q6_a(row, ref.data<BlockQ6_A>(), cols);
        }
        auto dst = arena.alloc_tensor({1, cols}, type);
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(dst.ptr(), 0xa5, ref.storage.size(), ctx.stream()));
        cuda_ops::quantize_bf16_upload(input.ptr<uint16_t>(), dst.ptr(), type, cols / block, ctx.stream());
        FUSIONRT_CUDA_CHECK(cudaGetLastError());
        const auto actual = ctx.download(dst);
        if (actual.storage != ref.storage)
            throw std::runtime_error(std::string(dtype_name(type)) + " BF16 upload differs from CPU quantization");
    }
}

}  // namespace fusionrt::test
#endif
