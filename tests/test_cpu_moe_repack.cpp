#include "../src/core/cpu_moe_repack.h"
#include "fusionrt/weight_codec.h"

#include <array>
#include <bit>
#include <iostream>
#include <random>

using namespace fusionrt;

namespace {
constexpr std::array formats{DType::IQ3_XXS, DType::IQ3_S, DType::IQ4_XS, DType::Q3_K, DType::Q4_K};

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void equal(float got, float expected) {
    if (std::bit_cast<uint32_t>(got) != std::bit_cast<uint32_t>(expected)) {
        std::cerr << "got " << got << ", expected " << expected << '\n';
        throw std::runtime_error("repacked result differs from GGUF path");
    }
}

HostTensor fixture(std::initializer_list<int64_t> shape, DType type, std::mt19937& rng) {
    HostTensor weights(shape, type);
    const size_t block = dtype_type_size(type);
    for (size_t i = 0; i < weights.storage.size(); i += block) {
        auto* raw = weights.storage.data() + i;
        for (size_t j = 0; j < block; ++j) raw[j] = static_cast<uint8_t>(rng());
        auto half = [&](int offset) {
            // Vary sign, subnormals, and mantissa; avoid NaN and excessive magnitudes.
            const auto bits = (rng() & 0x87ffu) | ((rng() % 6) << 10);
            raw[offset] = static_cast<uint8_t>(bits);
            raw[offset + 1] = static_cast<uint8_t>(bits >> 8);
        };
        half(type == DType::Q3_K ? 108 : 0);
        if (type == DType::Q4_K) half(2);
    }
    return weights;
}

void test_dots(CpuWorkers& workers, std::mt19937& rng, DType type, int cols) {
    constexpr int count = 19;
    auto weights = fixture({count, cols}, type, rng);
    const auto raw_stride = row_nbytes(type, cols);
    const auto packed = cpu_moe_repack_decode(workers, weights);
    const auto k = cpu_moe_repacked_q8_dot(type);
    const auto small = cpu_moe_repacked_small_dot(type);
    if (!k && !small) {
        require(!packed.data, "unexpected repack on a CPU without the matching SIMD kernel");
        return;
    }
    require(packed.data && packed.stride % 64 == 0 && packed.bytes == count * packed.stride, "invalid repacked layout");
    const size_t used = (cols / 256) * (128 + cpu_moe_repack::metadata_bytes(type));
    require(packed.stride >= used && packed.stride - used < 64, "repacked layout exceeds one row of padding");
    std::vector<float> x(cols);
    std::vector<CpuQ8Small> sx(cols / 32);
    std::vector<CpuQ8K> kx(cols / 256);
    for (int i = 0; i < count; ++i) {
        for (auto& a : x) a = static_cast<float>(static_cast<int>(rng() % 2049) - 1024) / (937.f + i);
        // Include all-zero groups and negative activation codes at full scale.
        if (i % 3 == 0) std::fill_n(x.begin(), 32, 0.f);
        const auto* raw = weights.bytes().data() + i * raw_stride;
        const auto* row = packed.row(i);
        require(reinterpret_cast<uintptr_t>(row) % 64 == 0, "misaligned code plane");
        if (k) {
            cpu_moe_quantize_q8(x.data(), kx.data(), cols);
            const auto expected = cpu_moe_q8_dot(type)(raw, kx.data(), cols);
            for (auto isa : {CpuMoeRepackIsa::Avx2, CpuMoeRepackIsa::Vnni}) {
                if (const auto dot = cpu_moe_repacked_q8_dot(type, isa)) equal(dot(row, kx.data(), cols), expected);
            }
            if (const auto dot = cpu_moe_vnni_dot(type, true)) equal(dot(raw, kx.data(), cols), expected);
            if (const auto dot = cpu_moe_avx2_integer_dot(type)) equal(dot(raw, kx.data(), cols), expected);
        } else {
            cpu_moe_quantize_q8_small(x.data(), sx.data(), cols);
            const float expected = cpu_moe_basis_q8_dot(type)(raw, sx.data(), cols);
            for (auto isa : {CpuMoeRepackIsa::Avx2, CpuMoeRepackIsa::Vnni}) {
                if (const auto dot = cpu_moe_repacked_small_dot(type, isa)) equal(dot(row, sx.data(), cols), expected);
            }
            if (auto raw_avx2 = cpu_moe_basis_q8_rows(type)) {
                const CpuQ8Small* in = sx.data();
                float out;
                raw_avx2(raw, &in, cols, 1, &out);
                equal(out, expected);
            }
        }
    }
}

void test_layer(CpuWorkers& workers, std::mt19937& rng, bool fused, bool mapped_slots) {
    constexpr int hidden = 512, inter = 256, experts = 4, top_k = 3;
    const int host_first = mapped_slots ? 0 : 1;
    auto gate = fixture({experts - host_first, fused ? 2 * inter : inter, hidden}, DType::IQ3_XXS, rng);
    auto up = fused ? HostTensor{} : fixture({experts - host_first, inter, hidden}, DType::Q4_K, rng);
    auto down = fixture({experts - host_first, hidden, inter}, DType::IQ4_XS, rng);
    CpuMoeDecodeWeights decode{cpu_moe_repack_decode(workers, gate), cpu_moe_repack_decode(workers, up),
                               cpu_moe_repack_decode(workers, down)};
    constexpr auto policy = CpuMoeRepackPolicy::IfFaster;
    CpuMoeDecodeWeights tuned{cpu_moe_repack_decode(workers, gate, policy), cpu_moe_repack_decode(workers, up, policy),
                              cpu_moe_repack_decode(workers, down, policy)};
    int32_t ids[] = {2, 0, 3, 1, 2, 3};
    int32_t mapping[] = {-1, -1, 0, -1};
    float routes[] = {0.25f, 0.5f, 0.25f, 0.35f, 0.25f, 0.4f};
    std::array<float, 2 * hidden> x, out, reference;
    for (auto& a : x) a = static_cast<float>(static_cast<int>(rng() % 1000) - 500) / 777.f;
    CpuMoeWorkspace work;
    for (int rows : {1, 2}) {
        for (auto mode : {CpuMoeMode::ParallelQ8, CpuMoeMode::ParallelF32}) {
            const auto run = [&](const CpuMoeDecodeWeights* repacked, float* y) {
                return cpu_moe_accumulate_layer(&workers, work, gate, up, down, ids, routes, 1, host_first,
                    rows, top_k, x.data(), y, mode, false, nullptr, nullptr, mapped_slots ? mapping : nullptr, repacked);
            };
            const int expected_count = run(nullptr, reference.data());
            require(expected_count >= 2, "missing cold routes in fixture");
            for (const auto* prepared : {&decode, &tuned}) {
                require(run(prepared, out.data()) == expected_count, "repacked routing differs");
                for (int i = 0; i < rows * hidden; ++i) equal(out[i], reference[i]);
            }
        }
    }
}
}  // namespace

int main() {
    try {
        CpuWorkers workers(3);
        std::mt19937 rng(601);
        for (auto type : formats) {
            for (int cols : {256, 768, 2048}) test_dots(workers, rng, type, cols);
        }
        test_layer(workers, rng, true, false);
        test_layer(workers, rng, false, true);
        std::cout << "CPU repack parity: AVX2=" << (cpu_moe_repacked_q8_dot(DType::Q4_K, CpuMoeRepackIsa::Avx2) != nullptr)
                  << " VNNI=" << (cpu_moe_repacked_q8_dot(DType::Q4_K, CpuMoeRepackIsa::Vnni) != nullptr)
                  << "\nALL TESTS PASSED!\n";
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
