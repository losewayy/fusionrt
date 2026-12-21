#include "test_temp_directory.h"
#include "test_support.h"
#include "extended_codec_fixture.h"
#include "../src/models/cuda_moe_prefill.h"
#include "../src/models/cuda_moe_window.h"
#include "../src/cuda/matmul/mxfp4_scale.h"
#include "fusionrt/repack.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "../src/cuda/matmul/fp8_moe_tile.cuh"
#include "../src/cuda/matmul/moe_window_mmq.h"
#include "../src/models/cuda_layer_prefill.h"
#endif

namespace fusionrt::test {

// Packed blocks and expected FP32 fingerprints from the ggml reference decoder.
struct CodecFixture {
    DType type;
    int elements, bytes, scale_offset;
    uint64_t hash;
};

constexpr CodecFixture codec_fixtures[] = {
    {DType::Q3_K,   256, 110, 108, 0xb9b5b8f40b5f9aa5ull},
    {DType::IQ2_XXS,256,  66,   0, 0xace5e35ee5c54bedull},
    {DType::IQ2_XS, 256,  74,   0, 0x4d509c24a3554e1dull},
    {DType::IQ3_XXS,256,  98,   0, 0x22cb41796a0613edull},
    {DType::IQ4_NL,  32,  18,   0, 0x86d46fe0aacde9e5ull},
    {DType::IQ3_S,  256, 110,   0, 0x0fb884f038702015ull},
    {DType::IQ4_XS, 256, 136,   0, 0x65c86b925a03a197ull},
    {DType::TQ1_0,  256,  54,  52, 0x77701590e1236325ull},
    {DType::TQ2_0,  256,  66,  64, 0x365290aba4c06325ull},
    {DType::MXFP4,   32,  17,   0, 0x71a10ada5b054b25ull},
    {DType::Q2_0,    64,  18,   0, 0xa6cb4cc8f0073325ull},
    {DType::PQ2_0,  128,  34,   0, 0xab129627b52e2325ull},
    {DType::PTQ1_0, 128,  28,  26, 0x6b64a37572418325ull},
    {DType::IQ2_S,  256,  82,   0, 0x4ac955ba6cd5eb25ull},
    {DType::IQ1_S, 256, 50, 0, 0xd5dc469b42bcc525ull},
    {DType::IQ1_M, 256, 56, 0, 0x716e3775d1b07a5ull},
    {DType::Q8_K, 256, 292, 0, 0xfeae4179561d16a5ull},
    {DType::NVFP4, 64, 36, 0, 0xa1948f7340707325ull},
    {DType::NVFP4_SCALED, 64, 40, 0, 0xf8acedd2fcbe7325ull},
    {DType::F8_E4M3_SCALED, 128, 132, 128, 0x5d5cea8e2a6c325ull},
    {DType::F8_E4M3, 1, 1, 0, 0x1ffc6db36a2f6465ull},
    {DType::F8_E5M2, 1, 1, 0, 0x743a6f0c34df6465ull},
};

HostTensor packed_fixture(const CodecFixture& f, const std::vector<int64_t>& shape, bool reference_bits = false) {
    auto result = HostTensor::create(shape, f.type);
    constexpr uint16_t reference_scales[] = {0x2c00, 0xa800, 0, 0x3555};
    constexpr uint16_t op_scales[] = {0x1800, 0x9400, 0, 0x1400};
    constexpr uint8_t reference_exponents[] = {0, 1, 127, 131};
    constexpr uint8_t op_exponents[] = {119, 117, 118, 120};
    for (int64_t j = 0; j < result.desc.numel() / f.elements; ++j) {
        auto* b = result.storage.data() + j * f.bytes;
        // Repeat the block pattern to keep the fixture independent of the row shape.
        const int seed = static_cast<int>(j % 16);
        for (int i = 0; i < f.bytes; ++i)
            b[i] = static_cast<uint8_t>((i * 73 + seed * 29) ^ ((i + 17 * seed) * (i + seed) >> 3));
        if (!reference_bits && f.type == DType::IQ4_XS) {
            // Restrict subscales to [-16, 15] so the tile path is exactly representable in FP16.
            b[2] = 0x99;
            b[3] = 0x66;
        }
        if (!reference_bits && f.type == DType::Q3_K) {
            // The first Q3 weight has value -4 and subgroup scale -32.
            b[0] &= 0xfe;
            b[32] &= 0xfc;
            b[96] &= 0xf0;
            b[104] &= 0xfc;
        }
        if (f.type == DType::MXFP4) b[0] = (reference_bits ? reference_exponents : op_exponents)[j % 4];
        else {
            const uint16_t h = (reference_bits ? reference_scales : op_scales)[j % 4];
            if (set_extended_codec_scales(f.type, b, h, seed)) continue;
            b[f.scale_offset] = static_cast<uint8_t>(h);
            b[f.scale_offset + 1] = static_cast<uint8_t>(h >> 8);
        }
    }
    return result;
}

std::vector<float> codec_reference_moe(const HostTensor& gate, const HostTensor& up, const HostTensor& down,
                                       std::span<const float> x, std::span<const int32_t> ids,
                                       std::span<const float> routes, int rows, int top_k) {
    const auto g = model_io::to_f32_host(gate), u = model_io::to_f32_host(up), d = model_io::to_f32_host(down);
    const int H = static_cast<int>(gate.desc.shape[2]), I = static_cast<int>(gate.desc.shape[1]);
    std::vector<float> out(static_cast<size_t>(rows) * H);
    std::vector<float> act(I);
    for (int m = 0; m < rows; ++m) for (int k = 0; k < top_k; ++k) {
        const int expert = ids[m * top_k + k];
        const auto* input = x.data() + static_cast<size_t>(m) * H;
        for (int i = 0; i < I; ++i) {
            const int index = (expert * I + i) * H;
            const double a = codec_reference_dot(g.data<float>() + index, input, H);
            const double b = codec_reference_dot(u.data<float>() + index, input, H);
            act[i] = static_cast<float>(a / (1.0 + std::exp(-a)) * b);
        }
        for (int h = 0; h < H; ++h)
            out[m * H + h] += routes[m * top_k + k] *
                static_cast<float>(codec_reference_dot(d.data<float>() + (expert * H + h) * I, act.data(), I));
    }
    return out;
}

static void check_q8_basis_dot(DType dtype, const uint8_t* packed, const float* weights, int cols) {
    const auto avx2 = cpu_moe_basis_q8_rows(dtype);
    const auto vnni = cpu_moe_vnni_basis_q8_rows(dtype);
    if (!avx2 && !vnni) return;
    constexpr int rows = 4;
    const auto fp = codec_input(rows, cols);
    std::vector<CpuQ8Small> q8(static_cast<size_t>(rows) * cols / 32);
    const CpuQ8Small* input[rows];
    for (int m = 0; m < rows; ++m) {
        auto* row = q8.data() + static_cast<size_t>(m) * cols / 32;
        cpu_moe_quantize_q8_small(fp.data() + m * cols, row, cols);
        input[m] = row;
    }
    double expected[rows]{}, magnitude[rows]{};
    for (int m = 0; m < rows; ++m) {
        for (int k = 0; k < cols; ++k) {
            const auto& a = input[m][k / 32];
            const double term = static_cast<double>(weights[k]) * a.scale * a.values[k % 32];
            expected[m] += term;
            magnitude[m] += std::abs(term);
        }
    }
    const auto check = [&](float actual, int m) {
        if (!(std::abs(actual - expected[m]) <= 4e-6 * magnitude[m]))
            throw std::runtime_error(std::string(dtype_name(dtype)) + " CPU integer dot versus Q8 reference");
    };
    for (const auto dot : {avx2, vnni}) {
        if (!dot) continue;
        for (int count = 1; count <= rows; ++count) {
            float actual[rows];
            dot(packed, input, cols, count, actual);
            for (int m = 0; m < count; ++m) check(actual[m], m);
        }
    }
    if (const auto dot = cpu_moe_basis_q8_dot(dtype)) {
        for (int m = 0; m < rows; ++m) check(dot(packed, input[m], cols), m);
    }
}

static void test_integer_basis() {
    auto check_native = []<DType Format, class Block>(Block& b, void (*dequant)(const Block*, float*, int64_t),
                                                     std::initializer_list<int> scales) {
        using Basis = IntegerWeightBasis<Format>;
        float expected[Basis::kBlockSize];
        auto* bytes = reinterpret_cast<uint8_t*>(&b);
        for (int i = 0; i < Basis::kBlockBytes; ++i) bytes[i] = static_cast<uint8_t>(i * 179 + i * i);
        for (const int offset : scales) {
            bytes[offset] = 0x12;
            bytes[offset + 1] = offset % 4 == 0 ? 0x31 : 0xb1;
        }
        dequant(&b, expected, Basis::kBlockSize);
        check_q8_basis_dot(Format, bytes, expected, Basis::kBlockSize);
        for (int i = 0; i < Basis::kBlockSize; i += 4) {
            const auto g = Basis::group_params(bytes, i);
            const auto word = Basis::decode_word(bytes, i / 4);
            for (int lane = 0; lane < 4; ++lane)
                if (g.scale * static_cast<float>(codec_detail::signed_byte(word >> (8 * lane))) + g.offset != expected[i + lane])
                    throw std::runtime_error(std::string(dtype_name(Format)) + " integer basis");
        }
    };
    BlockQ4_0 q4_0; BlockQ8_0 q8_0; BlockQ4_1 q4_1; BlockQ2_K q2_k;
    BlockQ4_K q4_k; BlockQ5_K q5_k; BlockQ6_K q6_k; BlockQ4_KA q4_ka; BlockQ6_A q6_a;
    BlockQ4_A q4_a; BlockQ8_A q8_a;
    check_native.template operator()<DType::Q4_0>(q4_0, dequantize_row_q4_0, {0});
    check_native.template operator()<DType::Q8_0>(q8_0, dequantize_row_q8_0, {0});
    check_native.template operator()<DType::Q4_1>(q4_1, dequantize_row_q4_1, {0, 2});
    check_native.template operator()<DType::Q2_K>(q2_k, dequantize_row_q2_k, {80, 82});
    check_native.template operator()<DType::Q4_K>(q4_k, dequantize_row_q4_k, {0, 2});
    check_native.template operator()<DType::Q5_K>(q5_k, dequantize_row_q5_k, {0, 2});
    check_native.template operator()<DType::Q6_K>(q6_k, dequantize_row_q6_k, {208});
    check_native.template operator()<DType::Q4_KA>(q4_ka, dequantize_row_q4_ka, {128, 130});
    check_native.template operator()<DType::Q6_A>(q6_a, dequantize_row_q6_a, {208});
    check_native.template operator()<DType::Q4_A>(q4_a, dequantize_row_q4_a, {0, 2, 4, 6, 8, 10, 12, 14});
    check_native.template operator()<DType::Q8_A>(q8_a, dequantize_row_q8_a, {0, 2, 4, 6, 8, 10, 12, 14});

    constexpr int powers[] = {1, 3, 9, 27, 81};
    for (int b = 0; b < 256; ++b) for (int t = 0; t < 5; ++t) {
        const int x = b * powers[t];
        const int expected = 3 * x / 256 - 3 * (x / 256) - 1;
        if (codec_detail::ternary(static_cast<uint8_t>(b), t) != expected)
            throw std::runtime_error("Base-3 packed weight digit");
    }
    // Cover every possible packed byte in the primary, secondary and tail regions.
    constexpr int blocks = 256;
    using Ptq = WeightCodec<DType::PTQ1_0>;
    auto ternary = HostTensor::create({1, blocks * Ptq::kBlockSize}, DType::PTQ1_0);
    for (int block = 0; block < blocks; ++block) {
        auto* dst = ternary.storage.data() + block * Ptq::kBlockBytes;
        for (int i = 0; i < 26; ++i) dst[i] = static_cast<uint8_t>(block + 193 * i);
        dst[26] = 0;
        dst[27] = 0x30;
    }
    const auto ternary_reference = model_io::to_f32_host(ternary);
    check_q8_basis_dot(DType::PTQ1_0, ternary.storage.data(), ternary_reference.data<float>(), blocks * Ptq::kBlockSize);

    using Codec = WeightCodec<DType::IQ2_S>;
    uint64_t hash = 14695981039346656037ull;
    for (int block = 0; block < 32; ++block) {
        uint8_t bytes[Codec::kBlockBytes]{};
        bytes[1] = block % 2 ? 0xac : 0x28;
        for (int slot = 0; slot < 32; ++slot) {
            const int index = block * 32 + slot;
            bytes[2 + slot] = static_cast<uint8_t>(index);
            bytes[34 + slot] = static_cast<uint8_t>(block * 13 + slot * 17);
            bytes[66 + slot / 4] |= static_cast<uint8_t>((index >> 8) << (2 * (slot % 4)));
            bytes[74 + slot / 4] = static_cast<uint8_t>((block + slot / 4) * 37);
        }
        for (int i = 0; i < Codec::kBlockSize; i += 4) {
            auto word = Codec::decode_word(bytes, i / 4);
            auto group = Codec::group_params(bytes, i);
            for (int lane = 0; lane < 4; ++lane) {
                const int q = codec_detail::signed_byte(word >> (8 * lane));
                const float value = group.scale * static_cast<float>(q) + group.offset;
                if (value != Codec::value(bytes, i + lane)) throw std::runtime_error("IQ2_S word order");
                hash = (hash ^ std::bit_cast<uint32_t>(value)) * 1099511628211ull;
            }
        }
    }
    // Independent GGML decoder, all 1024 grid indices, both subscales and both scale signs.
    if (hash != 0x67be787fc95b6325ull) throw std::runtime_error("IQ2_S exhaustive GGML fingerprint");
}

// Independent double-precision oracle: search the actual finite UE8M0 grid.
static unsigned reference_mxfp4_exponent(double amax) {
    if (amax == 0.0) return 127;
    int lo = 0, hi = 254;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (amax <= std::ldexp(6.0, mid - 127)) hi = mid;
        else lo = mid + 1;
    }
    return static_cast<unsigned>(lo);
}

static void test_mxfp4_activation_scale() {
    using cuda_ops::mxfp4_sm120::activation_scale;
    for (uint32_t e = 0; e < 255; ++e) {
        for (uint32_t bits : {1u, 0x1abcdeu, 0x2aaaabu, 0x3fffffu, 0x400000u, 0x400001u, 0x7fffffu}) {
            for (uint32_t sign : {0u, 0x80000000u}) {
                const float d = std::bit_cast<float>(sign | (e << 23) | bits);
                for (int q = 0; q <= 128; ++q) {
                    const auto expected = reference_mxfp4_exponent(q * std::abs(static_cast<double>(d)));
                    const auto got = activation_scale(d, q);
                    if (got.exponent != expected || got.multiplier != (q ? std::ldexp(d, 127 - int(expected)) : 0.f))
                        throw std::runtime_error("MXFP4 activation scale disagrees with the finite UE8M0 grid");
                }
            }
        }
    }
    for (float d : {0.f, -0.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        const auto [e, multiplier] = activation_scale(d, 127);
        if (e != 127 || multiplier != 0.f) throw std::runtime_error("MXFP4 zero/nonfinite source encoding changed");
    }
    std::cout << "  [PASS] MXFP4 finite UE8M0 activation-scale grid and FP32 overflow\n";
}

void test_universal_weight_codecs() {
#ifdef FUSIONRT_ENABLE_CUDA
    {
        CudaDenseGQALayer layer{};
        auto& cfg = layer.cfg;
        cfg.intermediate_size = 19968;
        cfg.num_attention_heads = 32;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 128;
        const auto bytes = [&] { return cuda_dense_prefill_floats_per_row(cfg, {&layer, 1}) * sizeof(float); };
        layer.down_proj.dtype = DType::F16;
        const auto plain = bytes();
        layer.down_proj.dtype = DType::NVFP4_SCALED;
        if (plain != 3 * 19968 * sizeof(float) || bytes() - plain != 19968 / 32 * sizeof(BlockQ8_1))
            throw std::runtime_error("Dense prefill must budget the packed down-projection input");
    }
#endif
    test_mxfp4_activation_scale();
    test_integer_basis();
    struct FixtureFile {
        const char* path = "test-weight-codecs.gguf";
        ~FixtureFile() { std::error_code ec; std::filesystem::remove(path, ec); }
    } file;
    std::vector<std::pair<std::string, HostTensor>> weights;
    constexpr int rows = 5, top_k = 2;
    const int32_t ids[] = {0, 1, 0, 1, 1, 0, 0, 1, 0, 1};
    const float routes[] = {0.75f, 0.25f, 0.625f, 0.375f, 0.5f, 0.5f, 0.125f, 0.875f, 0.25f, 0.75f};
    CpuMoeWorkspace scratch;
    for (const auto& f : codec_fixtures) {
        const auto bits = packed_fixture(f, {16, f.elements}, true);
        if (dtype_block_size(f.type) != static_cast<size_t>(f.elements) ||
            dtype_type_size(f.type) != static_cast<size_t>(f.bytes) ||
            bits.desc.nbytes() != static_cast<size_t>(16 * f.bytes))
            throw std::runtime_error("Universal packed tensor geometry");
        const auto unpacked = model_io::to_f32_host(bits);
        check_q8_basis_dot(f.type, bits.storage.data(), unpacked.data<float>(), static_cast<int>(bits.desc.numel()));
        uint64_t hash = 14695981039346656037ull;
        for (int i = 0; i < bits.desc.numel(); ++i) {
            const float v = unpacked.data<float>()[i];
            hash = (hash ^ (v == 0.0f ? 0u : std::bit_cast<uint32_t>(v))) * 1099511628211ull;
        }
        if (hash != f.hash) throw std::runtime_error(std::string(dtype_name(f.type)) + " ggml reference fingerprint");
        visit_weight_codec(f.type, [&]<class Codec> {
            if constexpr (!Codec::kFloatOnly) for (int block = 0; block < 16; ++block) {
                const auto* packed = bits.storage.data() + block * Codec::kBlockBytes;
                for (int i = 0; i < Codec::kBlockSize; i += 4) {
                    const unsigned word = Codec::decode_word(packed, i / 4);
                    const auto group = Codec::group_params(packed, i);
                    for (int lane = 0; lane < 4; ++lane) {
                        const float q = static_cast<float>(codec_detail::signed_byte(word >> (8 * lane)));
                        if (q * group.scale + group.offset != unpacked.data<float>()[block * Codec::kBlockSize + i + lane])
                            throw std::runtime_error(std::string(dtype_name(f.type)) + " exact integer basis");
                    }
                }
            }
        });
        if (f.type != DType::F8_E5M2 && f.type != DType::NVFP4_SCALED && f.type != DType::F8_E4M3_SCALED)
            weights.emplace_back(dtype_name(f.type), bits);

        const int H = f.elements * 2, I = f.elements;
        const auto gate = packed_fixture(f, {2, I, H}), up = packed_fixture(f, {2, I, H});
        const auto down = packed_fixture(f, {2, H, I});
        const auto input = codec_input(rows, H);
        const auto expected = codec_reference_moe(gate, up, down, input, ids, routes, rows, top_k);
        std::vector<float> output(expected.size()), scalar(expected.size());
        cpu_moe_accumulate_layer(nullptr, scratch, gate, up, down, ids, routes, 0, 0, rows, top_k,
                                  input.data(), scalar.data(), CpuMoeMode::Scalar);
        cpu_moe_accumulate_layer(nullptr, scratch, gate, up, down, ids, routes, 0, 0, rows, top_k,
                                  input.data(), output.data(), CpuMoeMode::Parallel);
        require_codec_close(f.type, "CPU cold experts", output, expected);
        if (output != scalar) throw std::runtime_error(std::string(dtype_name(f.type)) + " CPU F32 basis changed reduction");
        if (cpu_moe_basis_q8_dot(f.type)) {
            std::vector<float> batch(output.size()), singles(output.size());
            cpu_moe_accumulate_layer(nullptr, scratch, gate, up, down, ids, routes, 0, 0, rows, top_k,
                                      input.data(), batch.data(), CpuMoeMode::ParallelQ8);
            for (int row = 0; row < rows; ++row)
                cpu_moe_accumulate_layer(nullptr, scratch, gate, up, down, ids + row * top_k, routes + row * top_k,
                    0, 0, 1, top_k, input.data() + row * H, singles.data() + row * H, CpuMoeMode::ParallelQ8);
            if (!(codec_rel_l2(batch, singles) < 1e-6 && codec_rel_l2(batch, output) < 0.06))
                throw std::runtime_error(std::string(dtype_name(f.type)) + " CPU codec integer MoE parity");
        }

        MoeLayerCost placement{2, 1, H, {gate.desc.nbytes() / 2, up.desc.nbytes() / 2, down.desc.nbytes() / 2}};
        const auto bytes = placement.gpu_bytes(1);
        CostHardware hardware;
        hardware.hbm_bw_gbps = 512;
        hardware.cpu_q4_gemv_gbps = 25;
        const std::array costs{placement};
        if (select_moe_placement(costs, bytes - 1, hardware, 1).gpu_experts[0] != 0 ||
            select_moe_placement(costs, placement.gpu_bytes(2), hardware, 1).gpu_experts[0] != 2)
            throw std::runtime_error("Universal codec expert byte budget");
    }
    for (const auto f : {CodecFixture{DType::Q4_1, 32, 20, 0, 0}, CodecFixture{DType::Q5_K, 256, 176, 0, 0}}) {
        const int H = 3 * f.elements, I = 2 * f.elements;
        auto g = packed_fixture(f, {2, 2 * I, H}), d = packed_fixture(f, {2, H, I});
        for (auto* w : {&g, &d}) for (size_t b = 0; b < w->storage.size(); b += f.bytes) {
            w->storage[b + 2] = 0x53;
            w->storage[b + 3] = 0x10;
        }
        const auto x = codec_input(rows, H);
        std::vector<float> scalar(rows * H), simd(rows * H);
        cpu_moe_accumulate_layer(nullptr, scratch, g, {}, d, ids, routes, 0, 0, rows, top_k,
                                  x.data(), scalar.data(), CpuMoeMode::Scalar);
        cpu_moe_accumulate_layer(nullptr, scratch, g, {}, d, ids, routes, 0, 0, rows, top_k,
                                  x.data(), simd.data(), CpuMoeMode::ParallelF32);
        if (scalar != simd) throw std::runtime_error(std::string(dtype_name(f.type)) + " CPU affine basis changed reduction");
    }
    std::string error;
    GgufFile mapped;
    if (!GgufFile::write_v3(file.path, {}, weights, &error) || !mapped.load(file.path, &error))
        throw std::runtime_error(error);
    for (const auto& [name, weight] : weights) {
        const auto actual = mapped.view_tensor(name);
        if (actual.desc.dtype != weight.desc.dtype || !std::ranges::equal(actual.bytes(), weight.bytes()))
            throw std::runtime_error("Universal codec GGUF roundtrip");
    }
    std::cout << "  [PASS] GGML codec fingerprints, integer basis, mapped GGUF, CPU multi-row MoE and placement\n";
}

void test_hadamard_cpu() {
    double max_orthogonal = 0.0;
    for (const int block : {64, 128, 256, 512, 1024}) {
        std::vector<int8_t> signs(block);
        auto weight = codec_input(1, block);
        for (int i = 0; i < block; ++i) signs[i] = (i % 3) ? 1 : -1;
        std::vector<float> basis(static_cast<size_t>(block) * block);
        for (int i = 0; i < block; ++i) basis[i * block + i] = 1.f;
        blockwise_hadamard_f32(basis.data(), signs.data(), basis.data(), block, block, block);
        blockwise_hadamard_f32(basis.data(), signs.data(), basis.data(), block, block, block, true);
        for (int i = 0; i < block * block; ++i)
            max_orthogonal = std::max(max_orthogonal, std::abs(static_cast<double>(basis[i]) - (i % (block + 1) == 0)));

        const auto x = codec_input(1, block);
        auto rx = x, rw = weight, fused = x, unfused = x;
        blockwise_hadamard_f32(x.data(), signs.data(), rx.data(), 1, block, block);
        blockwise_hadamard_f32(weight.data(), signs.data(), rw.data(), 1, block, block);
        const auto reference = codec_reference_dot(weight.data(), x.data(), block);
        if (!(std::abs(codec_reference_dot(rw.data(), rx.data(), block) - reference) < 1e-5 * std::abs(reference)))
            throw std::runtime_error("Rotated linear equivalence");

        constexpr float eps = 1e-5f;
        const auto inv = 1.0 / std::sqrt(codec_reference_dot(x.data(), x.data(), block) / block + eps);
        for (int i = 0; i < block; ++i) unfused[i] = static_cast<float>(x[i] * inv * weight[i]);
        blockwise_hadamard_f32(unfused.data(), signs.data(), unfused.data(), 1, block, block);
        fused_rmsnorm_hadamard_f32(x.data(), weight.data(), signs.data(), fused.data(), 1, block, block, eps);
        require_codec_close(DType::F32, "CPU fused FWHT", fused, unfused);
    }
    if (!(max_orthogonal < 1e-6)) throw std::runtime_error("Hadamard basis is not orthogonal");
    std::cout << "  [PASS] FWHT 64-1024 CPU orthogonality max_err=" << max_orthogonal << '\n';
}

#ifdef FUSIONRT_ENABLE_CUDA
static void test_cuda_cold_codec_batch(CudaContext& ctx) {
    constexpr int H = 64, I = 64, E = 2, rows = 5;
    constexpr CodecFixture fixture{DType::IQ4_NL, 32, 18, 0, 0};
    const auto scratch = ctx.scratch_arena().scoped_rewind();
    CudaSparseMoELayer layer;
    layer.cfg.hidden_size = H;
    layer.cfg.intermediate_size = I;
    layer.cfg.num_experts = layer.cfg.top_k = E;
    layer.cfg.gpu_resident_experts = 0;
    layer.cfg.has_shared_expert = false;
    layer.norm_w = ctx.upload(model_io::make_ones_f32({H}), false);
    layer.router_w = ctx.upload(model_io::make_zeros_f32({E, H}), false);
    layer.cpu_gate_up_w = packed_fixture(fixture, {E, 2 * I, H});
    layer.cpu_down_w = packed_fixture(fixture, {E, H, I});

    const auto input = codec_input(rows, H);
    auto src = HostTensor::create({rows, H}, DType::F32);
    std::copy(input.begin(), input.end(), src.data<float>());
    auto x = ctx.upload(src, false);
    std::array<int32_t, rows * E> ids{};
    std::array<float, rows * E> weights{};
    weights.fill(0.5f);
    auto normalized = input;
    for (int m = 0; m < rows; ++m) {
        ids[m * E + 1] = 1;
        auto* row = normalized.data() + m * H;
        const float squared = std::inner_product(row, row + H, row, 0.f);
        const float scale = 1.f / std::sqrt(squared / H + layer.cfg.rms_norm_eps);
        for (int h = 0; h < H; ++h) row[h] *= scale;
    }
    CpuMoeWorkspace ws;
    for (const auto mode : {CpuMoeMode::ParallelQ8, CpuMoeMode::ParallelF32}) {
        std::vector<float> out(input.size());
        const int cold = cpu_moe_accumulate_layer(nullptr, ws, layer.cpu_gate_up_w, {}, layer.cpu_down_w,
            ids.data(), weights.data(), 0, 0, rows, E, normalized.data(), out.data(), mode);
        if (cold != rows * E) throw std::runtime_error("Invalid CUDA cold codec fixture");
        const bool integer = mode == CpuMoeMode::ParallelQ8;
        const bool previous = ctx.cpu_moe_q8();
        ctx.set_cpu_moe_q8(integer);
        auto y = x;
        ctx.upload_into(src, y);
        layer.forward_prefill_cuda(ctx, y, rows);
        auto actual = ctx.download(y);
        ctx.set_cpu_moe_q8(previous);
        for (size_t i = 0; i < out.size(); ++i) actual.data<float>()[i] -= input[i];
        const auto error = codec_rel_l2({actual.data<float>(), out.size()}, out);
        if (!(error < 5e-4))
            throw std::runtime_error(std::string("CUDA batched CPU experts (") + (integer ? "Q8" : "F32") +
                " activation) relative L2=" + std::to_string(error));
    }
    std::cout << "  [PASS] CUDA cold codec batch, integer and explicit F32 activation paths\n";
}

#include "test_cuda_streamed_experts.inc"
#include "test_moe_window.h"

static void test_indexed_moe_tiny_activation(CudaContext& ctx) {
    // With unit weights each projection sums 32 copies of 2^-66. SiLU rounds
    // to half the gate, so the product is 2^-123 and 127 / peak overflows.
    constexpr int width = 32;
    auto& arena = ctx.scratch_arena();
    const auto rewind = arena.scoped_rewind();
    HostTensor ones({width, width}, DType::Q8_0);
    for (int i = 0; i < width; ++i) {
        auto& block = ones.data<BlockQ8_0>()[i];
        block.d = fp32_to_fp16(1.f);
        std::fill_n(block.qs, width, 1);
    }
    const auto weights = ctx.upload(ones, false);
    HostTensor slots({2}, DType::I32);
    slots.data<int32_t>()[0] = -1;
    slots.data<int32_t>()[1] = 0;
    const auto map = ctx.upload(slots, false);
    // Exercise both gate kernels with a hot route, a cold route and padding.
    for (int rows : {1, 2}) {
        const auto route = ctx.upload(model_io::make_ones_f32({rows, 3}), false);
        HostTensor id({rows, 3}, DType::I32);
        for (int r = 0; r < rows; ++r) {
            id.data<int32_t>()[3 * r] = 0;
            id.data<int32_t>()[3 * r + 1] = 1;
            id.data<int32_t>()[3 * r + 2] = -1;
        }
        const auto index = ctx.upload(id, false);
        const auto act = arena.alloc_tensor({rows, 3, width}, DType::F32);
        const auto out = arena.alloc_tensor({rows, width}, DType::F32);
        // Include the neighboring power of two with a finite reciprocal.
        for (float value : {0x1p-65f, 0x1p-66f}) {
            HostTensor input({rows, width}, DType::F32);
            std::fill_n(input.data<float>(), rows * width, value);
            const auto x = ctx.upload(input, false);
            for (int hot : {0, 1}) {
                cudaMemsetAsync(act.ptr(), 0xff, act.nbytes(), ctx.stream());
                cuda_ops::moe_indexed_swiglu_gemv(x.ptr<float>(), index.ptr<int32_t>(), weights.ptr(), DType::Q8_0,
                    weights.ptr(), DType::Q8_0, weights.ptr(), DType::Q8_0, route.ptr<float>(), out.ptr<float>(),
                    act.ptr<float>(), width, width, 3, 1, ctx.stream(), 0, false, nullptr, nullptr,
                    hot ? map.ptr<int32_t>() : nullptr, rows, &arena);
                const auto result = ctx.download(out);
                const auto scratch = ctx.download(act);
                const float gate = value * width;
                const float expected = ((gate * 0.5f * gate) * (1.f / 127.f)) * (127 * width);
                for (int i = 0; i < rows * width; ++i)
                    if (result.data<float>()[i] != expected)
                        throw std::runtime_error("Indexed MoE lost a finite Q8_1 activation near reciprocal overflow");
                for (int i = 0; i < rows * 3 * width; ++i)
                    if (i / width % 3 != hot && scratch.data<float>()[i] != 0.f)
                        throw std::runtime_error("Indexed MoE left stale activations for Q8_1 quantization");
            }
        }
    }
}

static void test_fp8_moe_tile_decode(CudaContext& ctx) {
    auto& arena = ctx.scratch_arena();
    const auto rewind = arena.scoped_rewind();

    constexpr int E = 6;
    constexpr int K = 4;
    const std::array<DType, 3> fmts = {
        DType::F8_E4M3_SCALED,
        DType::F8_E4M3,
        DType::F8_E5M2,
    };

    for (DType fmt : fmts) {
        const auto* fit = std::find_if(std::begin(codec_fixtures), std::end(codec_fixtures),
            [fmt](const CodecFixture& fx) { return fx.type == fmt; });
        if (fit == std::end(codec_fixtures))
            throw std::runtime_error("Missing FP8 codec fixture");

        // Use non-128-multiple dimensions for E4M3/E5M2 to cover the tail loop.
        const int H = (fmt == DType::F8_E4M3_SCALED) ? 256 : 160;
        const int I = (fmt == DType::F8_E4M3_SCALED) ? 128 : 132;
        const int max_resident = 4;

        const auto gate_split_h = packed_fixture(*fit, {max_resident, I, H});
        const auto up_split_h = packed_fixture(*fit, {max_resident, I, H});
        const auto gate_merged_h = packed_fixture(*fit, {max_resident, 2 * I, H});
        const auto down_h = packed_fixture(*fit, {max_resident, H, I});

        const auto d_gate_split = ctx.upload(gate_split_h, false);
        const auto d_up_split = ctx.upload(up_split_h, false);
        const auto d_gate_merged = ctx.upload(gate_merged_h, false);
        const auto d_down = ctx.upload(down_h, false);

        HostTensor gs_h({E}, DType::F32), us_h({E}, DType::F32);
        for (int e = 0; e < E; ++e) {
            gs_h.data<float>()[e] = 0.25f + 0.125f * static_cast<float>(e);
            us_h.data<float>()[e] = 1.5f - 0.125f * static_cast<float>(e);
        }
        const auto d_gs = ctx.upload(gs_h, false);
        const auto d_us = ctx.upload(us_h, false);

        HostTensor map_h({E}, DType::I32);
        // Permuted mapping testing eid != slot, raw < first_expert, raw - first_expert >= resident, and -1.
        const int32_t perm_map[E] = {0, 2, 3, -1, 1, 4};
        std::copy(std::begin(perm_map), std::end(perm_map), map_h.data<int32_t>());
        const auto d_map = ctx.upload(map_h, false);

        const auto x_vals = codec_input(8, H);
        HostTensor x_h({8, H}, DType::F32);
        std::copy(x_vals.begin(), x_vals.end(), x_h.data<float>());
        const auto d_x = ctx.upload(x_h, false);

        for (int rows : {2, 4, 8}) {
            HostTensor ids_h({rows, K}, DType::I32);
            HostTensor rw_h({rows, K}, DType::F32);
            for (int r = 0; r < rows; ++r) {
                for (int k = 0; k < K; ++k) {
                    int32_t eid = 0;
                    if (r == 0) {
                        // Mix of hot, cold, invalid -1, and duplicate hot expert.
                        constexpr int32_t row0[K] = {1, -1, 3, 1};
                        eid = row0[k];
                    } else if (r == 1) {
                        // All-cold row (raw < first_expert, raw == -1, raw >= first_expert + resident).
                        constexpr int32_t row1[K] = {0, 3, 5, -1};
                        eid = row1[k];
                    } else {
                        // Repeat hot expert 1 across tokens so rows==8 exceeds 8 hits for one group.
                        eid = (k == 0 || k == 1) ? 1 : ((k == 2) ? 2 : 4);
                    }
                    ids_h.data<int32_t>()[r * K + k] = eid;
                    rw_h.data<float>()[r * K + k] = 0.125f * static_cast<float>(k + 1 + (r % 3));
                }
            }
            const auto d_ids = ctx.upload(ids_h, false);
            const auto d_rw = ctx.upload(rw_h, false);

            const auto inter_ref = arena.alloc_tensor({rows, K, I}, DType::F32);
            const auto out_ref = arena.alloc_tensor({rows, H}, DType::F32);
            auto out_tile = arena.alloc_tensor({rows, H}, DType::F32);

            for (bool merged : {false, true}) {
                for (bool geglu : {false, true}) {
                    for (bool use_scales : {false, true}) {
                        const void* g_ptr = merged ? d_gate_merged.ptr() : d_gate_split.ptr();
                        const void* u_ptr = merged ? nullptr : d_up_split.ptr();
                        const float* gs_ptr = use_scales ? d_gs.ptr<float>() : nullptr;
                        const float* us_ptr = use_scales ? d_us.ptr<float>() : nullptr;
                        constexpr int resident = 3;
                        constexpr int first_expert = 1;

                        cuda_ops::moe_indexed_swiglu_gemv(
                            d_x.ptr<float>(), d_ids.ptr<int32_t>(),
                            g_ptr, fmt, u_ptr, fmt, d_down.ptr(), fmt,
                            d_rw.ptr<float>(), out_ref.ptr<float>(), inter_ref.ptr<float>(),
                            H, I, K, resident, ctx.stream(), first_expert, geglu,
                            gs_ptr, us_ptr, d_map.ptr<int32_t>(), rows);

                        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(out_tile.ptr(), 0x5a, out_tile.nbytes(), ctx.stream()));
                        if (!cuda_ops::try_fp8_moe_tile_decode(
                                d_x.ptr<float>(), d_ids.ptr<int32_t>(),
                                g_ptr, fmt, u_ptr, fmt, d_down.ptr(), fmt,
                                d_rw.ptr<float>(), out_tile.ptr<float>(),
                                H, I, K, E, resident, first_expert, geglu,
                                gs_ptr, us_ptr, d_map.ptr<int32_t>(), rows,
                                arena, ctx.stream(), /*accumulate_out=*/false)) {
                            throw std::runtime_error("try_fp8_moe_tile_decode rejected supported geometry");
                        }

                        const auto ref_dl = ctx.download(out_ref);
                        const auto tile_dl = ctx.download(out_tile);
                        const size_t n = static_cast<size_t>(rows) * H;
                        const double rel = codec_rel_l2({tile_dl.data<float>(), n}, {ref_dl.data<float>(), n});
                        if (!(rel < 1e-6)) {
                            throw std::runtime_error(
                                std::string(dtype_name(fmt)) + " fp8_moe_tile rel_l2=" + std::to_string(rel));
                        }
                        // All-cold row (row 1) must be exact zero.
                        for (int h = 0; h < H; ++h) {
                            if (tile_dl.data<float>()[H + h] != 0.0f)
                                throw std::runtime_error("fp8_moe_tile did not zero all-cold token");
                        }
                    }
                }
            }

            if (rows == 4) {
                // Verify accumulate_out = true and unmapped (expert_to_slot == nullptr) path.
                HostTensor init_h({rows, H}, DType::F32);
                for (int i = 0; i < rows * H; ++i) init_h.data<float>()[i] = -0.25f + 0.01f * static_cast<float>(i % 17);
                HostTensor ids_unmapped_h({rows, K}, DType::I32);
                for (int r = 0; r < rows; ++r) {
                    for (int k = 0; k < K; ++k) {
                        // first_expert=1, resident=3 -> eids {1,2,3} hot; {0,4,5} cold.
                        ids_unmapped_h.data<int32_t>()[r * K + k] = (r == 1) ? 0 : ((r + k) % E);
                    }
                }
                const auto d_ids_un = ctx.upload(ids_unmapped_h, false);
                ctx.upload_into(init_h, out_tile);

                cuda_ops::moe_indexed_swiglu_gemv(
                    d_x.ptr<float>(), d_ids_un.ptr<int32_t>(),
                    d_gate_split.ptr(), fmt, d_up_split.ptr(), fmt, d_down.ptr(), fmt,
                    d_rw.ptr<float>(), out_ref.ptr<float>(), inter_ref.ptr<float>(),
                    H, I, K, 3, ctx.stream(), 1, false, nullptr, nullptr, nullptr, rows);
                if (!cuda_ops::try_fp8_moe_tile_decode(
                        d_x.ptr<float>(), d_ids_un.ptr<int32_t>(),
                        d_gate_split.ptr(), fmt, d_up_split.ptr(), fmt, d_down.ptr(), fmt,
                        d_rw.ptr<float>(), out_tile.ptr<float>(),
                        H, I, K, E, 3, 1, false, nullptr, nullptr, nullptr, rows,
                        arena, ctx.stream(), /*accumulate_out=*/true)) {
                    throw std::runtime_error("try_fp8_moe_tile_decode rejected unmapped accumulate_out case");
                }
                const auto ref_dl = ctx.download(out_ref);
                const auto tile_dl = ctx.download(out_tile);
                std::vector<float> expected(static_cast<size_t>(rows) * H);
                for (size_t i = 0; i < expected.size(); ++i)
                    expected[i] = init_h.data<float>()[i] + ref_dl.data<float>()[i];
                const double rel = codec_rel_l2({tile_dl.data<float>(), expected.size()}, expected);
                if (!(rel < 1e-6)) {
                    throw std::runtime_error("fp8_moe_tile accumulate_out rel_l2=" + std::to_string(rel));
                }

                // Verify guard rejections: rows == 1 and insufficient arena.
                if (cuda_ops::try_fp8_moe_tile_decode(
                        d_x.ptr<float>(), d_ids_un.ptr<int32_t>(),
                        d_gate_split.ptr(), fmt, d_up_split.ptr(), fmt, d_down.ptr(), fmt,
                        d_rw.ptr<float>(), out_tile.ptr<float>(),
                        H, I, K, E, 3, 1, false, nullptr, nullptr, nullptr, 1,
                        arena, ctx.stream())) {
                    throw std::runtime_error("try_fp8_moe_tile_decode must reject rows == 1");
                }
                CudaArena tiny;
                tiny.init(256);
                if (cuda_ops::try_fp8_moe_tile_decode(
                        d_x.ptr<float>(), d_ids_un.ptr<int32_t>(),
                        d_gate_split.ptr(), fmt, d_up_split.ptr(), fmt, d_down.ptr(), fmt,
                        d_rw.ptr<float>(), out_tile.ptr<float>(),
                        H, I, K, E, 3, 1, false, nullptr, nullptr, nullptr, rows,
                        tiny, ctx.stream())) {
                    throw std::runtime_error("try_fp8_moe_tile_decode must reject tiny arena");
                }
            }
        }

        // CUDA Graph capture once, then replay twice with mutated topk_idx routes.
        {
            constexpr int rows = 4;
            HostTensor ids_a({rows, K}, DType::I32), ids_b({rows, K}, DType::I32), rw_g({rows, K}, DType::F32);
            for (int r = 0; r < rows; ++r) {
                for (int k = 0; k < K; ++k) {
                    ids_a.data<int32_t>()[r * K + k] = (r == 0 && k == 2) ? -1 : ((r == 1) ? 0 : (1 + ((r + k) % 2) * 3));
                    ids_b.data<int32_t>()[r * K + k] = (r == 2) ? 3 : ((r == 3 && k == 0) ? -1 : ((k & 1) ? 2 : 4));
                    rw_g.data<float>()[r * K + k] = 0.25f * static_cast<float>(1 + (k % 2));
                }
            }
            auto d_ids_g = ctx.upload(ids_a, false);
            const auto d_rw_g = ctx.upload(rw_g, false);
            const auto inter_ref = arena.alloc_tensor({rows, K, I}, DType::F32);
            const auto out_ref = arena.alloc_tensor({rows, H}, DType::F32);
            auto out_tile = arena.alloc_tensor({rows, H}, DType::F32);

            CudaGraphExec graph;
            graph.capture(ctx.stream(), [&] {
                if (!cuda_ops::try_fp8_moe_tile_decode(
                        d_x.ptr<float>(), d_ids_g.ptr<int32_t>(),
                        d_gate_merged.ptr(), fmt, nullptr, fmt, d_down.ptr(), fmt,
                        d_rw_g.ptr<float>(), out_tile.ptr<float>(),
                        H, I, K, E, 3, 1, false, d_gs.ptr<float>(), d_us.ptr<float>(),
                        d_map.ptr<int32_t>(), rows, arena, ctx.stream())) {
                    throw std::runtime_error("try_fp8_moe_tile_decode failed during graph capture");
                }
            });

            auto check_replay = [&](const HostTensor& cur_ids, const char* label) {
                FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(d_ids_g.ptr(), cur_ids.bytes().data(),
                                                    cur_ids.bytes().size(), cudaMemcpyHostToDevice, ctx.stream()));
                graph.launch(ctx.stream());
                const auto tile_dl = ctx.download(out_tile);
                cuda_ops::moe_indexed_swiglu_gemv(
                    d_x.ptr<float>(), d_ids_g.ptr<int32_t>(),
                    d_gate_merged.ptr(), fmt, nullptr, fmt, d_down.ptr(), fmt,
                    d_rw_g.ptr<float>(), out_ref.ptr<float>(), inter_ref.ptr<float>(),
                    H, I, K, 3, ctx.stream(), 1, false, d_gs.ptr<float>(), d_us.ptr<float>(),
                    d_map.ptr<int32_t>(), rows);
                const auto ref_dl = ctx.download(out_ref);
                const size_t n = static_cast<size_t>(rows) * H;
                const double rel = codec_rel_l2({tile_dl.data<float>(), n}, {ref_dl.data<float>(), n});
                if (!(rel < 1e-6)) {
                    throw std::runtime_error(
                        std::string(dtype_name(fmt)) + " fp8_moe_tile graph " + label +
                        " rel_l2=" + std::to_string(rel));
                }
            };
            check_replay(ids_a, "replay A");
            check_replay(ids_b, "replay B");
        }
    }
    std::cout << "  [PASS] FP8 cross-token deduplicated MoE verify tile (eager + CUDA Graph replay)\n";
}

void test_cuda_weight_codecs(CudaContext& ctx) {
    test_indexed_moe_tiny_activation(ctx);
    test_fp8_moe_tile_decode(ctx);
    test_cuda_cold_codec_batch(ctx);
    test_cuda_streamed_codec_experts(ctx);
    test_cuda_moe_window(ctx);
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    const int crossover = ctx.mmq_crossover_m();
    ctx.set_mmq_crossover_m(2);
    double max_gemv = 0, max_gemm = 0, max_moe = 0;
    for (const auto& f : codec_fixtures) {
        constexpr int M = 23, N = 131;
        const int K = 2 * f.elements;
        const auto src = packed_fixture(f, {N, K});
        const auto fp = model_io::to_f32_host(src);
        const auto values = codec_input(M, K);
        HostTensor x({M, K}, DType::F32);
        std::copy(values.begin(), values.end(), x.data<float>());
        const auto dx = ctx.upload(x, false), w = ctx.upload(src, false);
        auto out = arena.alloc_tensor({M, N}, DType::F32);
        const auto check = [&](bool gemm) {
            if (has_weight_codec_int8(f.type)) return;
            model_io::vision_linear_cuda(ctx, dx, w, out, gemm ? M : 1);
            const auto read = ctx.download(out);
            const auto length = static_cast<size_t>((gemm ? M : 1) * N);
            std::vector<float> ref(length);
            for (int m = 0; m < (gemm ? M : 1); ++m) for (int n = 0; n < N; ++n) {
                ref[m * N + n] = static_cast<float>(codec_reference_dot(fp.data<float>() + n * K, values.data() + m * K, K));
            }
            const std::span<const float> actual(read.data<float>(), length);
            require_codec_close(f.type, gemm ? "tiled cuBLAS" : "CUDA GEMV", actual, ref);
            auto& max_error = gemm ? max_gemm : max_gemv;
            max_error = std::max(max_error, codec_rel_l2(actual, ref));
        };
        check(false);
        check(true);
        if (!has_weight_codec_int8(f.type)) {
            for (int rows : {1, 3, 8}) {
                cuda_ops::codec_gemv_f32(dx.ptr<float>(), w.ptr(), f.type, out.ptr<float>(), rows, N, K, ctx.stream());
                const auto actual = ctx.download(out);
                std::vector<float> expected(rows * N);
                for (int m = 0; m < rows; ++m) for (int n = 0; n < N; ++n)
                    expected[m * N + n] = static_cast<float>(codec_reference_dot(
                        fp.data<float>() + n * K, values.data() + m * K, K));
                require_codec_close(f.type, "CUDA FP32 packed decode", {actual.data<float>(), expected.size()}, expected);
            }
        }

        HostTensor ids({3}, DType::I32);
        ids.data<int32_t>()[0] = N - 1;
        ids.data<int32_t>()[1] = 3;
        ids.data<int32_t>()[2] = 0;
        const auto dev_ids = ctx.upload(ids, false);
        const auto emb = arena.alloc_tensor({3, K}, DType::F32);
        cuda_ops::embed_lookup_f32(w.ptr(), f.type, dev_ids.ptr<int32_t>(), emb.ptr<float>(), 3, K, N, ctx.stream());
        const auto embedded = ctx.download(emb);
        for (int i = 0; i < 3; ++i)
            require_codec_close(f.type, "CUDA packed embedding",
                {embedded.data<float>() + i * K, static_cast<size_t>(K)},
                {fp.data<float>() + ids.data<int32_t>()[i] * K, static_cast<size_t>(K)});

        const int I = f.elements;
        const auto gate = packed_fixture(f, {2, I, K}), up = packed_fixture(f, {2, I, K});
        const auto down = packed_fixture(f, {2, K, I});
        auto dg = ctx.upload(gate, false), du = ctx.upload(up, false), dd = ctx.upload(down, false);
        HostTensor route_ids({2}, DType::I32), route_weights({2}, DType::F32);
        route_ids.data<int32_t>()[0] = 1;
        route_ids.data<int32_t>()[1] = 0;
        route_weights.data<float>()[0] = 0.625f;
        route_weights.data<float>()[1] = 0.375f;
        const auto rid = ctx.upload(route_ids, false), rw = ctx.upload(route_weights, false);
        const auto act = arena.alloc_tensor({2, I}, DType::F32);
        const auto moe_out = arena.alloc_tensor({1, K}, DType::F32);
        const auto ref = codec_reference_moe(gate, up, down, values, {route_ids.data<int32_t>(), 2},
                                             {route_weights.data<float>(), 2}, 1, 2);
        std::vector<float> q8_resident;
        for (int resident : {2, 1}) {
            cuda_ops::moe_indexed_swiglu_gemv(dx.ptr<float>(), rid.ptr<int32_t>(), dg.ptr(), f.type,
                du.ptr(), f.type, dd.ptr(), f.type, rw.ptr<float>(), moe_out.ptr<float>(),
                act.ptr<float>(), K, I, 2, resident, ctx.stream());
            const auto moe_host = ctx.download(moe_out);
            std::vector<float> mixed(moe_host.data<float>(), moe_host.data<float>() + K);
            if (resident < 2) {
                std::vector<float> cold(K);
                CpuMoeWorkspace workspace;
                cpu_moe_accumulate_layer(nullptr, workspace, gate, up, down, route_ids.data<int32_t>(),
                    route_weights.data<float>(), resident, 0, 1, 2, values.data(), cold.data(), CpuMoeMode::Parallel);
                for (int i = 0; i < K; ++i) mixed[i] += cold[i];
            }
            require_codec_close(f.type, "CUDA indexed or hybrid MoE", mixed, ref);
            max_moe = std::max(max_moe, codec_rel_l2(mixed, ref));

            if (K % 32 == 0 && I % 32 == 0 &&
                (cuda_ops::supports_packed_gemv_q8_1(f.type) || f.type == DType::Q4_K || f.type == DType::Q6_K)) {
                cuda_ops::moe_indexed_swiglu_gemv(dx.ptr<float>(), rid.ptr<int32_t>(), dg.ptr(), f.type,
                    du.ptr(), f.type, dd.ptr(), f.type, rw.ptr<float>(), moe_out.ptr<float>(),
                    act.ptr<float>(), K, I, 2, resident, ctx.stream(), 0, false, nullptr, nullptr, nullptr, 1,
                    &arena);
                const auto q8_host = ctx.download(moe_out);
                if (f.type == DType::IQ4_NL && resident == 2) {
                    // Only the larger projection fits. Gate/up finishes reading its
                    // input before the down projection needs its activation.
                    CudaArena tight;
                    tight.init(std::max(K, 2 * I) / 32 * sizeof(BlockQ8_1));
                    for (int rows : {1, 3}) {
                        HostTensor indices({rows, 2}, DType::I32), weights({rows, 2}, DType::F32);
                        for (int r = 0; r < rows; ++r) {
                            indices.data<int32_t>()[2 * r] = r % 2;
                            indices.data<int32_t>()[2 * r + 1] = 1 - r % 2;
                            weights.data<float>()[2 * r] = (r + 1) * 0.25f;
                            weights.data<float>()[2 * r + 1] = 1.f - weights.data<float>()[2 * r];
                        }
                        auto ids_gpu = ctx.upload(indices, false), weights_gpu = ctx.upload(weights, false);
                        auto intermediate = arena.alloc_tensor({rows, 2, I}, DType::F32);
                        auto output = arena.alloc_tensor({rows, K}, DType::F32);
                        auto run = [&](CudaArena& workspace) {
                            cuda_ops::moe_indexed_swiglu_gemv(dx.ptr<float>(), ids_gpu.ptr<int32_t>(), dg.ptr(), f.type,
                                du.ptr(), f.type, dd.ptr(), f.type, weights_gpu.ptr<float>(), output.ptr<float>(),
                                intermediate.ptr<float>(), K, I, 2, resident, ctx.stream(), 0, false,
                                nullptr, nullptr, nullptr, rows, &workspace);
                            return ctx.download(output).storage;
                        };
                        const auto expected = run(arena);
                        if (run(tight) != expected || tight.used() != 0)
                            throw std::runtime_error("Indexed MoE changed Q8_1 math under scratch pressure");
                    }
                }
                std::vector<float> q8_mixed(q8_host.data<float>(), q8_host.data<float>() + K);
                if (resident < 2) {
                    std::vector<float> cold(K);
                    CpuMoeWorkspace workspace;
                    cpu_moe_accumulate_layer(nullptr, workspace, gate, up, down, route_ids.data<int32_t>(),
                        route_weights.data<float>(), resident, 0, 1, 2, values.data(), cold.data(), CpuMoeMode::ParallelQ8_1);
                    for (int i = 0; i < K; ++i) q8_mixed[i] += cold[i];
                    // Compare placement directly, before the looser FP32 quantization check.
                    // Without a Q8 CPU dot the cold path falls back to FP32.
                    if (cpu_moe_basis_q8_dot(f.type) && !(codec_rel_l2(q8_mixed, q8_resident) < 1e-6))
                        throw std::runtime_error(std::string(dtype_name(f.type)) + " Q8_1 resident/cold mismatch");
                } else {
                    q8_resident = q8_mixed;
                }
                const double rel = codec_rel_l2(q8_mixed, ref);
                if (!(rel < 0.025))
                    throw std::runtime_error(std::string(dtype_name(f.type)) + " Q8_1 MoE rel_l2=" + std::to_string(rel));
            }
        }
        arena.reset(mark);
    }
    ctx.set_mmq_crossover_m(crossover);
    std::cout << "  [PASS] packed CUDA codecs max_rel_l2 GEMV=" << max_gemv
              << " tiled cuBLAS=" << max_gemm << " indexed/hybrid MoE=" << max_moe << '\n';
}

static void test_legacy_k32_mmq(CudaContext& ctx) {
    constexpr int M = 17, N = 19, K = 5 * 32;
    HostTensor input({M, K}, DType::F32);
    const auto values = codec_input(M, K);
    std::copy(values.begin(), values.end(), input.data<float>());
    std::fill_n(input.data<float>(), 32, 0.0f);
    const auto x = ctx.upload(input, false);
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    const auto q = arena.alloc_tensor({M, K}, DType::Q8_1);
    const auto out = arena.alloc_tensor({M, N}, DType::F32);
    cuda_ops::quantize_x_q8_1(x.ptr<float>(), nullptr, nullptr, nullptr, q.ptr(), M, K, 0, ctx.stream());
    const auto qhost = ctx.download(q);
    std::vector<float> rounded(M * K);
    for (int i = 0; i < M * K; ++i) {
        const auto& block = qhost.data<BlockQ8_1>()[i / 32];
        rounded[i] = block.d * reinterpret_cast<const int8_t*>(block.qs)[i % 32];
    }
    auto check = [&]<class W>(DType dtype) {
        auto packed = HostTensor::create({N, K}, dtype);
        for (int i = 0; i < N * (K / 32); ++i) {
            auto& block = packed.data<W>()[i];
            for (size_t j = 0; j < sizeof(block.qs); ++j)
                reinterpret_cast<uint8_t*>(block.qs)[j] = static_cast<uint8_t>(i * 31 + j * 73);
            constexpr uint16_t scales[] = {0x0001, 0x8000, 0x2c00, 0xb000};
            block.d = scales[i % 4];
            if constexpr (std::is_same_v<W, BlockQ4_1>) block.m = scales[(i + 2) % 4];
        }
        const auto weights = model_io::to_f32_host(packed);
        const auto w = ctx.upload(packed, false);
        cuda_ops::codec_mmq_q8_1(q.ptr(), w.ptr(), dtype, out.ptr<float>(), M, N, K, ctx.stream());
        const auto actual = ctx.download(out);
        std::vector<float> expected(M * N);
        for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n)
            expected[m * N + n] = static_cast<float>(
                codec_reference_dot(weights.data<float>() + n * K, rounded.data() + m * K, K));
        require_codec_close(dtype, "legacy K32 MMQ with K/M/N tails", {actual.data<float>(), M * N}, expected);
        constexpr int batch = 7;
        if (!cuda_ops::packed_gemv_q8_1(q.ptr(), w.ptr(), dtype, out.ptr<float>(), batch, N, K, ctx.stream(), {4, 2}))
            throw std::runtime_error("Packed K32 GEMV rejected a complete Q8_1 input");
        const auto gemv = ctx.download(out);
        require_codec_close(dtype, "legacy K32 packed GEMV with an odd output width",
                            {gemv.data<float>(), batch * N}, {expected.data(), batch * N});
    };
    check.template operator()<BlockQ4_0>(DType::Q4_0);
    check.template operator()<BlockQ4_1>(DType::Q4_1);
    check.template operator()<BlockQ8_0>(DType::Q8_0);
    arena.reset(mark);
}

static void test_wide_ptq_mmq(CudaContext& ctx) {
    constexpr int M = 129, N = 257, K = 384;
    const auto fixture = std::find_if(std::begin(codec_fixtures), std::end(codec_fixtures),
                                      [](const auto& f) { return f.type == DType::PTQ1_0; });
    auto& arena = ctx.scratch_arena();
    auto mark = arena.scoped_rewind();
    const auto w = ctx.upload(packed_fixture(*fixture, {N, K}), false);
    HostTensor host({M, K}, DType::F32);
    const auto values = codec_input(M, K);
    std::copy(values.begin(), values.end(), host.data<float>());
    const auto x = ctx.upload(host, false);
    const auto q = arena.alloc_tensor({M, K}, DType::Q8_1);
    const auto narrow = arena.alloc_tensor({M, N}, DType::F32), wide = arena.alloc_tensor({M, N}, DType::F32);
    auto hw = ctx.cost_hardware();
    hw.sm_count = 0;
    if (use_wide_codec_mmq(DType::PTQ1_0, M, N, hw))
        throw std::runtime_error("Wide PTQ tile selection requires a known SM count");
    cuda_ops::quantize_x_q8_1(x.ptr<float>(), nullptr, nullptr, nullptr, q.ptr(), M, K, 0.f, ctx.stream());
    cuda_ops::codec_mmq_q8_1(q.ptr(), w.ptr(), DType::PTQ1_0, narrow.ptr<float>(), M, N, K, ctx.stream(), hw);
    hw.sm_count = 2;
    CudaGraphExec graph;
    graph.capture(ctx.stream(), [&] {
        cuda_ops::codec_mmq_q8_1(q.ptr(), w.ptr(), DType::PTQ1_0, wide.ptr<float>(), M, N, K, ctx.stream(), hw);
    });
    graph.launch(ctx.stream());
    const auto a = ctx.download(narrow), b = ctx.download(wide);
    if (!std::equal(a.bytes().begin(), a.bytes().end(), b.bytes().begin()))
        throw std::runtime_error("Wide PTQ1_0 MMQ must round like the narrow tile");
    constexpr int block = 128;
    auto* d4 = static_cast<cuda_ops::BlockQ8MmqD4*>(arena.alloc(M * (K / block) * sizeof(cuda_ops::BlockQ8MmqD4)));
    cuda_ops::blockwise_hadamard_q8_1(x.ptr<float>(), nullptr, q.ptr(), M, K, block, ctx.stream(), false, 0, 0);
    cuda_ops::hadamard_pack_mmq_q8(x.ptr<float>(), nullptr, nullptr, d4, M, K, block, 0.f, 0, 0, ctx.stream());
    cuda_ops::codec_mmq_q8_1(q.ptr(), w.ptr(), DType::PTQ1_0, narrow.ptr<float>(), M, N, K, ctx.stream(), hw);
    cuda_ops::codec_mmq_q8_1(d4, w.ptr(), DType::PTQ1_0, wide.ptr<float>(), M, N, K, ctx.stream(), hw, Q8Layout::MmqD4);
    if (ctx.download(narrow).storage != ctx.download(wide).storage)
        throw std::runtime_error("Wide PTQ1_0 D4 MMQ must round like its AoS reference");
}

static void test_native_mxfp4(CudaContext& ctx, int M, int N, int K) {
    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();
    const auto fixture = std::find_if(std::begin(codec_fixtures), std::end(codec_fixtures),
        [](const CodecFixture& f) { return f.type == DType::MXFP4; });
    const auto w = ctx.upload(packed_fixture(*fixture, {N, K}), false);
    HostTensor input({M, K}, DType::Q8_1);
    HostTensor reference({M, K}, DType::Q8_1);
    constexpr int8_t values[] = {0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6};
    for (int i = 0; i < M * (K / 32); ++i) {
        auto& a = input.data<BlockQ8_1>()[i];
        auto& b = reference.data<BlockQ8_1>()[i];
        a.d = b.d = 0.5f * (1 << (i % 3));
        for (int j = 0; j < 32; ++j) {
            const int8_t v = values[(i * 7 + j * 3) % std::size(values)];
            reinterpret_cast<int8_t*>(a.qs)[j] = v;
            // E2M1 rounds 5 to 4 (nearest even) with the scale chosen by maxq=6.
            reinterpret_cast<int8_t*>(b.qs)[j] = v == 5 ? 4 : v == -5 ? -4 : v;
        }
    }
    const auto x = ctx.upload(input, false), ref = ctx.upload(reference, false);
    auto actual = arena.alloc_tensor({M, N}, DType::F32);
    auto expected = arena.alloc_tensor({M, N}, DType::F32);
    if (!cuda_ops::try_mxfp4_native_q8_1(x.ptr(), w.ptr(), actual.ptr<float>(), M, N, K, arena, ctx.stream()))
        throw std::runtime_error("Native MXFP4 rejected a supported tile");
    cuda_ops::codec_mmq_q8_1(ref.ptr(), w.ptr(), DType::MXFP4, expected.ptr<float>(), M, N, K, ctx.stream());
    const auto a = ctx.download(actual), e = ctx.download(expected);
    const size_t count = static_cast<size_t>(M) * N;
    require_codec_close(DType::MXFP4, "native FP4 MMA with rounded activations and tail tiles",
                        {a.data<float>(), count}, {e.data<float>(), count});
    auto* packed = arena.alloc(cuda_ops::mxfp4_native_weight_bytes(N, K));
    cuda_ops::pack_mxfp4_native_weights(w.ptr(), packed, N, K, ctx.stream());
    if (!cuda_ops::try_mxfp4_native_q8_1(x.ptr(), nullptr, actual.ptr<float>(), M, N, K,
                                         arena, ctx.stream(), packed) || ctx.download(actual).storage != a.storage)
        throw std::runtime_error("Prepacked MXFP4 changes the native projection output");
}

static double mxfp4_round_reference(double x) {
    constexpr double grid[] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    int i = 0;
    for (; i < 7; ++i) {
        const double midpoint = (grid[i] + grid[i + 1]) * 0.5;
        if (std::abs(x) < midpoint || (std::abs(x) == midpoint && i % 2 == 0)) break;
    }
    return std::copysign(grid[i], x);
}

static void test_native_mxfp4_extreme(CudaContext& ctx) {
    constexpr int M = 19, N = 11, K = 224, blocks = K / 32;
    HostTensor input({M, K}, DType::Q8_1), weight({N, K}, DType::MXFP4);
    const float d[] = {0x1p-130f, 0x1p126f, std::numeric_limits<float>::max(), -0x1p125f, 0.f};
    // For the bottom exponent use a large weight scale so the mathematical
    // result is normal FP32; for overflowing activation maxima do the reverse.
    constexpr uint8_t ew[] = {252, 1, 1, 2, 127};
    for (int n = 0; n < N; ++n) for (int b = 0; b < blocks; ++b) {
        auto* dst = weight.storage.data() + (n * blocks + b) * 17;
        dst[0] = ew[b % 5];
        for (int j = 0; j < 16; ++j) {
            // First isolate each K32 result so a lost tiny block cannot hide
            // in the sum. The remaining output columns exercise accumulation.
            if (n < blocks && n != b) dst[1 + j] = 0;
            else dst[1 + j] = static_cast<uint8_t>(((j + n + b) % 3) | (((j + 2*n + b) % 3 + 8) << 4));
        }
    }
    std::vector<float> expected(M * N);
    for (int m = 0; m < M; ++m) for (int b = 0; b < blocks; ++b) {
        const int kind = b % 5;
        auto& x = input.data<BlockQ8_1>()[m * blocks + b];
        x.d = d[kind];
        int maxq = 0;
        auto* qs = reinterpret_cast<int8_t*>(x.qs);
        for (int j = 0; j < 32; ++j) {
            const int q = ((j + m + 5*b) % 9 - 4) * (kind == 2 ? 31 : 1);
            qs[j] = static_cast<int8_t>(q);
            maxq = std::max(maxq, std::abs(q));
        }
        const int e = static_cast<int>(reference_mxfp4_exponent(maxq * std::abs(double(x.d))));
        for (int n = 0; n < N; ++n) {
            const auto* w = weight.storage.data() + (n * blocks + b) * 17;
            constexpr int twice_e2m1[] = {0, 1, 2, 3, 4, 6, 8, 12};
            double dot = 0;
            for (int j = 0; j < 32; ++j) {
                const auto qx = mxfp4_round_reference(std::ldexp(double(qs[j]) * x.d, 127 - e));
                const int code = (w[1 + j%16] >> (4*(j/16))) & 15;
                dot += qx * twice_e2m1[code & 7] * (code & 8 ? -0.5 : 0.5);
            }
            expected[m * N + n] += static_cast<float>(std::ldexp(dot, e + int(w[0]) - 254));
        }
    }
    const auto x = ctx.upload(input, false), w = ctx.upload(weight, false);
    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();
    const auto y = arena.alloc_tensor({M, N}, DType::F32);
    if (!cuda_ops::try_mxfp4_native_q8_1(x.ptr(), w.ptr(), y.ptr<float>(), M, N, K, arena, ctx.stream()))
        throw std::runtime_error("Native MXFP4 rejected the extreme-range regression fixture");
    const auto actual = ctx.download(y);
    require_codec_close(DType::MXFP4, "native FP4 MMA vs exact dyadic extreme-range reference",
                        {actual.data<float>(), expected.size()}, expected);
    std::cout << "  [PASS] native sm_120f MXFP4 extreme scales, saturation and unpaired K32 tail\n";
}

static void test_wide_codec_mmq(CudaContext& ctx) {
    constexpr int M = 641, N = 4097, reference_rows = 65;
    constexpr int first_reference_row = M - reference_rows;
    const auto check = [&](const CodecFixture& f) {
        auto& arena = ctx.scratch_arena();
        auto rewind = arena.scoped_rewind();
        const int K = 3 * f.elements;
        auto weights = packed_fixture(f, {N, K});
        if (f.type == DType::Q4_K) {
            for (int i = 0; i < N * (K / 256); ++i) weights.data<BlockQ4_K>()[i].dmin = 0x1400;
        }
        const auto w = ctx.upload(weights, false);
        const void* packed = w.ptr();
        if (f.type == DType::IQ2_XS) {
            auto* odd = static_cast<uint8_t*>(arena.alloc(weights.storage.size() + 1)) + 1;
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(odd, w.ptr(), weights.storage.size(), cudaMemcpyDeviceToDevice, ctx.stream()));
            packed = odd;
        }
        HostTensor input({M, K}, DType::F32);
        const auto values = codec_input(M, K);
        std::copy(values.begin(), values.end(), input.data<float>());
        const auto x = ctx.upload(input, false);
        auto q = arena.alloc_tensor({M, K}, DType::Q8_1);
        auto wide = arena.alloc_tensor({M, N}, DType::F32);
        auto narrow = arena.alloc_tensor({reference_rows, N}, DType::F32);
        cuda_ops::quantize_x_q8_1(x.ptr<float>(), nullptr, nullptr, nullptr, q.ptr(), M, K, 0, ctx.stream());
        const auto launch = [&](const void* in, float* out, int rows) {
            const auto& hw = ctx.cost_hardware();
            if (f.type == DType::Q4_K || f.type == DType::Q6_K)
                cuda_ops::mmq_tuned_q8_1(in, packed, f.type, out, rows, N, K, ctx.stream(), hw, nullptr);
            else cuda_ops::codec_mmq_q8_1(in, packed, f.type, out, rows, N, K, ctx.stream(), hw);
        };
        CudaGraphExec graph;
        graph.capture(ctx.stream(), [&] { launch(q.ptr(), wide.ptr<float>(), M); });
        graph.launch(ctx.stream());
        launch(q.ptr<BlockQ8_1>() + first_reference_row * (K / 32), narrow.ptr<float>(), reference_rows);
        const auto actual = ctx.download(wide), expected = ctx.download(narrow);
        constexpr size_t count = reference_rows * N;
        require_codec_close(f.type, "wide MMQ vs narrow MMQ with tail tile",
                            {actual.data<float>() + first_reference_row * N, count}, {expected.data<float>(), count});
    };
    for (const auto& f : codec_fixtures) {
        if (f.type == DType::IQ4_NL || f.type == DType::Q3_K || f.type == DType::IQ2_XXS ||
            f.type == DType::IQ2_XS || f.type == DType::IQ2_S || f.type == DType::IQ3_XXS || f.type == DType::IQ3_S)
            check(f);
    }
    check({DType::Q4_K, 256, sizeof(BlockQ4_K), offsetof(BlockQ4_K, d), 0});
    check({DType::Q6_K, 256, sizeof(BlockQ6_K), offsetof(BlockQ6_K, d), 0});
}

static void test_ptq_bulk_copy_mmq(CudaContext& ctx) {
    if (ctx.info().sm_major < 9) return;
    constexpr int M = 256, N = 193, K = 7 * 128;
    const auto fixture = std::find_if(std::begin(codec_fixtures), std::end(codec_fixtures),
                                      [](const auto& f) { return f.type == DType::PTQ1_0; });
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.scoped_rewind();
    const auto w = ctx.upload(packed_fixture(*fixture, {N, K}), false);
    HostTensor host({M, K}, DType::F32);
    const auto values = codec_input(M, K);
    std::copy(values.begin(), values.end(), host.data<float>());
    const auto x = ctx.upload(host, false);
    auto* d4 = static_cast<cuda_ops::BlockQ8MmqD4*>(arena.alloc(M * (K / 128) * sizeof(cuda_ops::BlockQ8MmqD4)));
    const auto ref = arena.alloc_tensor({M, N}, DType::F32);
    const auto tiled = arena.alloc_tensor({M, N}, DType::F32);
    const auto split = arena.alloc_tensor({M, N}, DType::F32);
    const auto s = ctx.stream();
    auto hw = ctx.cost_hardware();
    // Eight output tiles with seven stages each; force split tiles spanning workers.
    hw.sm_count = 12;
    cuda_ops::hadamard_pack_mmq_q8(x.ptr<float>(), nullptr, nullptr, d4, M, K, 128, 0.f, 0, 0, s);
    cuda_ops::codec_mmq_q8_1(d4, w.ptr(), DType::PTQ1_0, ref.ptr<float>(), M, N, K, s, hw, Q8Layout::MmqD4);
    CudaGraphExec graph;
    graph.capture(s, [&] {
        cuda_ops::hadamard_pack_mmq_q8(x.ptr<float>(), nullptr, nullptr, d4, M, K, 128, 0.f, 0, 0, s, true);
        cuda_ops::ptq_mmq_d4_k_major(d4, w.ptr(), tiled.ptr<float>(), M, N, K, s, hw, nullptr);
        cuda_ops::ptq_mmq_d4_k_major(d4, w.ptr(), split.ptr<float>(), M, N, K, s, hw, &arena);
    });
    graph.launch(s);
    const auto a = ctx.download(ref), b = ctx.download(tiled), c = ctx.download(split);
    if (a.storage != b.storage) throw std::runtime_error("PTQ bulk copy changed tiled FP32 output");
    for (int i = 0; i < M * N; ++i) {
        const float expected = a.data<float>()[i], actual = c.data<float>()[i];
        if (!(std::abs(actual - expected) <= 2e-5f * std::max(1.f, std::abs(expected))))
            throw std::runtime_error("PTQ Stream-K changed output beyond FP32 accumulation tolerance");
    }
}

static void test_iq_decode_dispatch(CudaContext& ctx) {
    constexpr int N = 4097, K = 1024;
    constexpr float eps = 1e-5f;
    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();
    std::mt19937_64 rng(91);
    const auto a = ctx.upload(rand_f32({1, K}, rng), false);
    const auto b = ctx.upload(rand_f32({1, K}, rng), false);
    const auto norm = ctx.upload(rand_f32({K}, rng), false);
    const auto q8 = arena.alloc_tensor({1, K}, DType::Q8_1);
    const auto reference = arena.alloc_tensor({1, N}, DType::F32);
    const auto actual = arena.alloc_tensor({1, N}, DType::F32);
    const auto sum = arena.alloc_tensor({1, K}, DType::F32);
    const auto sum_ref = arena.alloc_tensor({1, K}, DType::F32);
    for (const auto& f : codec_fixtures) {
        if (f.type != DType::IQ2_S && f.type != DType::IQ3_S) continue;
        const auto w = ctx.upload(packed_fixture(f, {N, K}), false);
        for (int mode = 0; mode < 3; ++mode) {
            cuda_ops::quantize_x_q8_1(a.ptr<float>(), mode == 2 ? b.ptr<float>() : nullptr,
                mode ? norm.ptr<float>() : nullptr, mode == 2 ? sum_ref.ptr<float>() : nullptr,
                q8.ptr(), 1, K, eps, ctx.stream());
            if (!cuda_ops::packed_gemv_q8_1(q8.ptr(), w.ptr(), f.type, reference.ptr<float>(), 1, N, K,
                                           ctx.stream(), {8, 1}))
                throw std::runtime_error("IQ decode reference did not launch");
            CudaLinearObservation observed;
            auto run = [&] {
                if (mode == 0) dispatch_linear(ctx, a.ptr<float>(), w, actual.ptr<float>(), 1, N, K, true, false, &observed);
                else if (mode == 1) dispatch_rmsnorm_linear(ctx, a.ptr<float>(), norm, w, actual.ptr<float>(),
                                                           1, N, K, eps, true, false, &observed);
                else dispatch_add_rmsnorm_linear(ctx, a.ptr<float>(), b.ptr<float>(), norm, w, sum.ptr<float>(),
                                                 actual.ptr<float>(), 1, N, K, eps, true, false, &observed);
            };
            CudaGraphExec graph;
            graph.capture(ctx.stream(), run);
            graph.launch(ctx.stream());
            if (observed.execution != CudaLinearExecution::Dp4a || observed.batched ||
                ctx.download(actual).storage != ctx.download(reference).storage ||
                (mode == 2 && ctx.download(sum).storage != ctx.download(sum_ref).storage))
                throw std::runtime_error(std::string(dtype_name(f.type)) + " single-token Q8_1 dispatch mismatch");
        }
        // Speculative verification (verify=true) must retain the exact same
        // Q8_1 DP4A path and bitwise parity as M=1 decode, for both M=1 and M>1.
        CudaLinearObservation verify1;
        dispatch_linear(ctx, a.ptr<float>(), w, actual.ptr<float>(), 1, N, K, true, true, &verify1);
        if (verify1.execution != CudaLinearExecution::Dp4a)
            throw std::runtime_error("IQ verify M=1 must use DP4A path");
        for (int rows : {2, 3, 4, 5, 6, 7, 8}) {
            auto batch = arena.scoped_rewind();
            const auto x = ctx.upload(rand_f32({rows, K}, rng), false);
            const auto y = arena.alloc_tensor({rows, N}, DType::F32);
            const auto expected = arena.alloc_tensor({rows, N}, DType::F32);
            for (bool normalized : {false, true}) {
                auto project = [&](int offset, int count, float* output, bool verify, CudaLinearObservation* obs) {
                    const float* input = x.ptr<float>() + offset * K;
                    if (normalized)
                        dispatch_rmsnorm_linear(ctx, input, norm, w, output, count, N, K, eps, true, verify, obs);
                    else
                        dispatch_linear(ctx, input, w, output, count, N, K, true, verify, obs);
                };
                CudaLinearObservation obs;
                project(0, rows, y.ptr<float>(), true, &obs);
                for (int r = 0; r < rows; ++r)
                    project(r, 1, expected.ptr<float>() + r * N, false, nullptr);
                if (obs.execution != CudaLinearExecution::Dp4a || !obs.batched ||
                    ctx.download(y).storage != ctx.download(expected).storage)
                    throw std::runtime_error(std::string(dtype_name(f.type)) + " verify M=" +
                        std::to_string(rows) + (normalized ? " normalized" : " plain") + " differs from decode");
            }
        }
    }
    std::cout << "  [PASS] IQ2_S/IQ3_S Q8_1 decode & batched verify parity (plain, normalized and residual)\n";
}

void test_cuda_codec_int8(CudaContext& ctx) {
    test_iq_decode_dispatch(ctx);
    test_legacy_k32_mmq(ctx);
    test_wide_ptq_mmq(ctx);
    test_wide_codec_mmq(ctx);
    if (cuda_ops::mxfp4_native_supported()) {
        for (int M = 1; M <= 17; ++M) {
            test_native_mxfp4(ctx, M, 9, 32);
            test_native_mxfp4(ctx, M, 17, 96);
        }
        test_native_mxfp4(ctx, 67, 73, 192);
        test_native_mxfp4(ctx, 129, 131, 192);
        test_native_mxfp4(ctx, 129, 131, 224);
        std::cout << "  [PASS] native sm_120f MXFP4 MMA vs rounded activation reference\n";
        test_native_mxfp4_extreme(ctx);
    }
    test_ptq_bulk_copy_mmq(ctx);
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    const int crossover = ctx.mmq_crossover_m();
    ctx.set_mmq_crossover_m(16);
    double max_gemv = 0.0, max_mmq = 0.0, max_integer = 0.0;
    for (const auto& f : codec_fixtures) {
        if (dtype_is_fp8(f.type)) continue;
        const bool has_gemv = has_weight_codec_int8(f.type);
        constexpr int N = 71, max_rows = 256;
        const int K = 3 * f.elements;
        const auto src = packed_fixture(f, {N, K});
        const auto w32 = model_io::to_f32_host(src);
        auto values = codec_input(max_rows, K);
        // Include a completely zero activation block and exercise general Q8 rounding.
        std::fill_n(values.begin(), 32, 0.0f);
        HostTensor input({max_rows, K}, DType::F32);
        std::copy(values.begin(), values.end(), input.data<float>());
        const auto x = ctx.upload(input, false), w = ctx.upload(src, false);
        const auto q = arena.alloc_tensor({max_rows, K}, DType::Q8_1);
        cuda_ops::quantize_x_q8_1(x.ptr<float>(), nullptr, nullptr, nullptr, q.ptr(),
                                 max_rows, K, 0, ctx.stream());
        const auto qhost = ctx.download(q);
        const auto* qblocks = qhost.data<BlockQ8_1>();
        std::vector<float> rounded(values.size());
        for (size_t i = 0; i < rounded.size(); ++i) {
            const auto& b = qblocks[i / 32];
            const float d = f.type == DType::PTQ1_0 ? fp16_to_fp32(fp32_to_fp16(b.d)) : b.d;
            rounded[i] = d * reinterpret_cast<const int8_t*>(b.qs)[i % 32];
        }
        uint8_t* unaligned = nullptr;
        if (f.type == DType::IQ2_XXS || f.type == DType::IQ2_XS || f.type == DType::IQ2_S ||
            f.type == DType::IQ3_XXS || f.type == DType::IQ3_S) {
            unaligned = static_cast<uint8_t*>(arena.alloc(src.storage.size() + 1)) + 1;
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(unaligned, w.ptr(), src.storage.size(),
                                               cudaMemcpyDeviceToDevice, ctx.stream()));
        }
        double format_gemv = 0.0, format_mmq = 0.0;
        for (const int rows : {1, 2, 3, 4, 8, 16, 17, 37, 129, 256}) {
            const bool check_packed = rows <= 8 && cuda_ops::supports_packed_gemv_q8_1(f.type);
            if (!has_gemv && !check_packed && rows != 1 && rows != 17 && rows != 37 && rows != 129) continue;
            const auto saved = arena.mark();
            auto out = arena.alloc_tensor({rows, N}, DType::F32);
            auto linear = [&] {
                if (has_gemv) model_io::vision_linear_cuda(ctx, x, w, out, rows);
                else cuda_ops::codec_mmq_q8_1(q.ptr(), w.ptr(), f.type, out.ptr<float>(), rows, N, K, ctx.stream());
            };
            linear();
            const auto eager = ctx.download(out);
            CudaGraphExec graph;
            graph.capture(ctx.stream(), linear);
            graph.launch(ctx.stream());
            const auto replay = ctx.download(out);
            const size_t count = static_cast<size_t>(rows) * N;
            if (!std::equal(eager.data<float>(), eager.data<float>() + count, replay.data<float>()))
                throw std::runtime_error(std::string(dtype_name(f.type)) + " INT8 graph differs from eager");
            if (has_gemv && rows > 1 && rows <= 8) {
                auto single = arena.alloc_tensor({1, N}, DType::F32);
                for (int row = 0; row < rows; ++row) {
                    const auto x_row = x.slice_dim0(row, 1);
                    model_io::vision_linear_cuda(ctx, x_row, w, single, 1);
                    const auto ref = ctx.download(single);
                    require_codec_close(f.type, "single-pass GEMV versus single row",
                        {eager.data<float>() + row * N, N}, {ref.data<float>(), N});
                }
            }
            std::vector<float> ref(count), int_ref(count);
            for (int m = 0; m < rows; ++m) for (int n = 0; n < N; ++n) {
                const auto* weights = w32.data<float>() + n * K;
                ref[m * N + n] = static_cast<float>(codec_reference_dot(weights, values.data() + m * K, K));
                int_ref[m * N + n] = static_cast<float>(codec_reference_dot(weights, rounded.data() + m * K, K));
            }
            std::span<const float> actual(eager.data<float>(), count);
            const double error = codec_rel_l2(actual, ref);
            if (!(error < 0.009))
                throw std::runtime_error(std::string(dtype_name(f.type)) + " INT8 relative L2 vs FP32=" +
                                         std::to_string(error) + " at M=" + std::to_string(rows));
            require_codec_close(f.type, "INT8 vs dequantized Q8_1 reference", actual, int_ref);
            max_integer = std::max(max_integer, codec_rel_l2(actual, int_ref));
            if (check_packed) {
                auto run_packed = [&] {
                    if (!cuda_ops::packed_gemv_q8_1(q.ptr(), w.ptr(), f.type, out.ptr<float>(), rows, N, K,
                                                     ctx.stream(), {4, 2}))
                        throw std::runtime_error("Packed codec GEMV rejected a complete Q8_1 input");
                };
                CudaGraphExec packed_graph;
                packed_graph.capture(ctx.stream(), run_packed);
                packed_graph.launch(ctx.stream());
                const auto result = ctx.download(out);
                require_codec_close(f.type, "DP4A packed decode vs dequantized Q8_1",
                                    {result.data<float>(), count}, int_ref);
                if (unaligned && (rows == 1 || rows == 8)) {
                    if (!cuda_ops::packed_gemv_q8_1(q.ptr(), unaligned, f.type, out.ptr<float>(), rows, N, K,
                                                     ctx.stream(), {4, 2}))
                        throw std::runtime_error("Unaligned IQ GEMV did not launch");
                    const auto fallback = ctx.download(out);
                    // The streaming single-row path reduces integer K16/K32
                    // dots first, so it need not round like the byte fallback.
                    if (rows == 1)
                        require_codec_close(f.type, "Unaligned IQ GEMV vs Q8_1 reference",
                                            {fallback.data<float>(), count}, int_ref);
                    else if (fallback.storage != result.storage)
                        throw std::runtime_error("Unaligned batched IQ GEMV changed output");
                }
            }
            if (unaligned && rows == 37) {
                cuda_ops::codec_mmq_q8_1(q.ptr(), unaligned, f.type, out.ptr<float>(), rows, N, K, ctx.stream());
                if (ctx.download(out).storage != eager.storage)
                    throw std::runtime_error("Unaligned IQ MMQ changed output");
            }
            auto& max_error = has_gemv && rows < 16 ? format_gemv : format_mmq;
            max_error = std::max(max_error, error);
            arena.reset(saved);
        }
        max_gemv = std::max(max_gemv, format_gemv);
        max_mmq = std::max(max_mmq, format_mmq);
        std::cout << "    " << dtype_name(f.type) << " FP32 rel_l2 GEMV=" << format_gemv
                  << " MMQ=" << format_mmq << '\n';
        arena.reset(mark);
    }
    if (ctx.info().sm_major >= 8) {
        constexpr int rows = 4, cols = 4097, width = 512;
        std::mt19937_64 rng(89);
        const auto input = ctx.upload(rand_f32({rows, width}, rng), false);
        const auto q = arena.alloc_tensor({rows, width}, DType::Q8_1);
        const auto ref = arena.alloc_tensor({rows, cols}, DType::F32);
        const auto got = arena.alloc_tensor({rows, cols}, DType::F32);
        cuda_ops::quantize_x_q8_1(input.ptr<float>(), nullptr, nullptr, nullptr, q.ptr(), rows, width, 0.f, ctx.stream());
        for (auto type : {DType::IQ4_NL, DType::IQ4_XS, DType::MXFP4}) {
            const auto f = std::find_if(std::begin(codec_fixtures), std::end(codec_fixtures),
                                         [&](const auto& entry) { return entry.type == type; });
            const auto w = ctx.upload(packed_fixture(*f, {cols, width}), false);
            if (!cuda_ops::packed_gemv_q8_1(q.ptr(), w.ptr(), type, ref.ptr<float>(), rows, cols, width,
                                             ctx.stream(), {4, 2}))
                throw std::runtime_error("Packed nibble grid reference did not launch");
            CudaLinearObservation decode;
            dispatch_linear(ctx, input.ptr<float>(), w, got.ptr<float>(), rows, cols, width, true, false, &decode);
            if (decode.execution != CudaLinearExecution::Dp4a || !decode.batched ||
                ctx.download(ref).storage != ctx.download(got).storage)
                throw std::runtime_error("Large nibble-grid projection did not select the paired decode path");
        }
        arena.reset(mark);
    }
    ctx.set_mmq_crossover_m(crossover);
    std::cout << "  [PASS] 13 integer MMQ codecs, legacy INT8 GEMV rel_l2=" << max_gemv << " MMQ rel_l2=" << max_mmq
              << " exact Q8_1 reference rel_l2=" << max_integer << " and exact graph replay\n";
}

void test_cuda_codec_model(CudaContext& ctx) {
    struct File {
        const char* path = "test-codec-model.gguf";
        ~File() { std::error_code ec; std::filesystem::remove(path, ec); }
    } file;
    const std::vector<int32_t> ids{1, 9, 2};
    for (const auto& f : codec_fixtures) {
        if (f.type == DType::F8_E5M2 || f.type == DType::NVFP4_SCALED || f.type == DType::F8_E4M3_SCALED) continue;
        const int H = std::max(64, f.elements * 2);
        constexpr int V = 37;
        const bool folded = f.type == DType::PTQ1_0;
        constexpr int block = 128;
        const std::vector<int8_t> signs = [&] {
            std::vector<int8_t> result(H);
            for (int i = 0; i < H; ++i) result[i] = (i % 3) ? 1 : -1;
            return result;
        }();

        std::map<std::string, GgufMetaValue> meta{
            {"general.architecture", std::string("llama")}, {"llama.block_count", 1u},
            {"llama.embedding_length", static_cast<uint32_t>(H)}, {"llama.feed_forward_length", static_cast<uint32_t>(H)},
            {"llama.attention.head_count", static_cast<uint32_t>(H / 64)},
            {"llama.context_length", 96u}
        };
        std::vector<std::pair<std::string, HostTensor>> weights{
            {"token_embd.weight", packed_fixture(f, {V, H})},
            {"output_norm.weight", model_io::make_ones_f32({H})},
            {"output.weight", packed_fixture(f, {V, H})},
            {"blk.0.attn_norm.weight", model_io::make_ones_f32({H})},
            {"blk.0.ffn_norm.weight", model_io::make_ones_f32({H})},
            {"blk.0.attn_q.weight", model_io::make_zeros_f32({H, H})},
            {"blk.0.attn_k.weight", model_io::make_zeros_f32({H, H})},
            {"blk.0.attn_v.weight", model_io::make_zeros_f32({H, H})},
            {"blk.0.attn_output.weight", model_io::make_zeros_f32({H, H})},
            {"blk.0.ffn_gate.weight", packed_fixture(f, {H, H})},
            {"blk.0.ffn_up.weight", packed_fixture(f, {H, H})},
            {"blk.0.ffn_down.weight", packed_fixture(f, {H, H})},
        };
        const std::vector<std::string> names{"output.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_down.weight"};
        const auto actual_logits = [&] {
            std::string error;
            auto model_meta = meta;
            if (folded) {
                model_meta["prism.hadamard.version"] = 1u;
                model_meta["prism.hadamard.block_size"] = static_cast<uint32_t>(block);
                model_meta["prism.hadamard.transform"] = std::string("normalized-sylvester-walsh-hadamard");
                model_meta["prism.hadamard.axis"] = std::string("input-last-dimension");
                model_meta["prism.hadamard.sign_mode"] = std::string("explicit");
                model_meta["prism.hadamard.sign_widths"] = std::vector<uint32_t>{static_cast<uint32_t>(H)};
                model_meta["prism.hadamard.sign_values"] = std::vector<uint32_t>(signs.begin(), signs.end());
                model_meta["prism.hadamard.weight_names"] = names;
                model_meta["prism.hadamard.inverse_weight_names"] = std::vector<std::string>{"token_embd.weight"};
            }
            if (folded) {
                auto bad = model_meta;
                bad["prism.hadamard.sign_mode"] = std::string("seeded");
                model_io::LoadedModelRaw raw;
                if (!GgufFile::write_v3(file.path, bad, weights, &error) ||
                    model_io::parse_gguf_model_raw(file.path, 96, raw, &error) ||
                    error.find("sign mode") == std::string::npos)
                    throw std::runtime_error("Unknown Prism sign mode should be rejected");
            }
            if (!GgufFile::write_v3(file.path, model_meta, weights, &error)) throw std::runtime_error(error);
            FusionModel model(HybridModelConfig{});
            if (!model.load_gguf(ctx, file.path, &error, 96)) throw std::runtime_error(error);
            const auto logits = model.forward_prefill_cuda(ctx, ids, 0);
            if (model.generate_cuda(ctx, ids, 2, true, false).size() != ids.size() + 2)
                throw std::runtime_error(std::string(dtype_name(f.type)) + " generation returned too few tokens");
            return logits;
        }();

        for (auto& [name, weight] : weights) {
            if (!is_weight_codec_dtype(weight.desc.dtype)) continue;
            weight = model_io::to_f32_host(weight);
            if (folded && (name == "token_embd.weight" || std::ranges::find(names, name) != names.end()))
                blockwise_hadamard_f32(weight.data<float>(), signs.data(), weight.data<float>(),
                                        static_cast<int>(weight.desc.shape[0]), H, block, true);
        }
        std::string error;
        FusionModel reference(HybridModelConfig{});
        if (!GgufFile::write_v3(file.path, meta, weights, &error) ||
            !reference.load_gguf(ctx, file.path, &error, 96)) throw std::runtime_error(error);
        const auto expected = reference.forward_prefill_cuda(ctx, ids, 0);
        const double tolerance = has_weight_codec_int8(f.type) ? 0.015 : 1e-5;
        if (!(codec_rel_l2(actual_logits, expected) < tolerance))
            throw std::runtime_error(std::string(dtype_name(f.type)) + " loaded CUDA model logits relative L2=" +
                                     std::to_string(codec_rel_l2(actual_logits, expected)));
    }
    std::cout << "  [PASS] GGUF codec models, embeddings/LM head and Prism explicit rotation\n";
}

void test_cuda_hadamard(CudaContext& ctx) {
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    double max_error = 0;
    for (const auto block : {64, 128, 256, 512, 1024}) {
        constexpr int M = 3;
        const int cols = 2 * block;
        HostTensor x({M, cols}, DType::F32), weight({cols}, DType::F32), signs({cols}, DType::U8);
        const auto input = codec_input(M, cols);
        std::copy(input.begin(), input.end(), x.data<float>());
        for (int i = 0; i < cols; ++i) {
            signs.data<int8_t>()[i] = (i % 3) ? 1 : -1;
            weight.data<float>()[i] = 0.75f + i % 8 / 16.f;
        }
        const auto dx = ctx.upload(x, false), dw = ctx.upload(weight, false), ds = ctx.upload(signs, false);
        const auto y = arena.alloc_tensor({M, cols}, DType::F32);
        std::vector<float> ref(input.size());
        for (const bool fused : {false, true}) {
            if (fused) {
                fused_rmsnorm_hadamard_f32(input.data(), weight.data<float>(), signs.data<int8_t>(), ref.data(), M, cols, block, 1e-5f);
                cuda_ops::fused_rmsnorm_hadamard_f32(dx.ptr<float>(), dw.ptr<float>(), ds.ptr<int8_t>(), y.ptr<float>(),
                                                       M, cols, block, 1e-5f, ctx.stream());
            } else {
                blockwise_hadamard_f32(input.data(), signs.data<int8_t>(), ref.data(), M, cols, block);
                cuda_ops::blockwise_hadamard_f32(dx.ptr<float>(), ds.ptr<int8_t>(), y.ptr<float>(),
                                                  M, cols, block, ctx.stream());
            }
            const auto h = ctx.download(y);
            const std::span<const float> actual(h.data<float>(), input.size());
            require_codec_close(DType::F32, "CUDA FWHT", actual, ref);
            max_error = std::max(max_error, codec_rel_l2(actual, ref));
        }
        const auto q8 = arena.alloc_tensor({1, cols}, DType::Q8_1);
        const auto q8_ref = arena.alloc_tensor({1, cols}, DType::Q8_1);
        cuda_ops::fused_rmsnorm_hadamard_f32(dx.ptr<float>(), dw.ptr<float>(), ds.ptr<int8_t>(), y.ptr<float>(),
                                             1, cols, block, 1e-5f, ctx.stream());
        cuda_ops::quantize_x_q8_1(y.ptr<float>(), nullptr, nullptr, nullptr, q8_ref.ptr(), 1, cols, 0.f, ctx.stream());
        cuda_ops::fused_rmsnorm_hadamard_q8_1(dx.ptr<float>(), dw.ptr<float>(), ds.ptr<int8_t>(), q8.ptr(),
                                              1, cols, block, 1e-5f, ctx.stream());
        if (ctx.download(q8).storage != ctx.download(q8_ref).storage)
            throw std::runtime_error("Single-row RMSNorm and FWHT changed Q8_1 activation");
        const int head_dim = block / 4;
        constexpr int key_heads = 2, repeats = 4;
        auto grouped = input;
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < key_heads; ++k) {
                for (int r = 0; r < repeats; ++r) {
                    const int src = m * cols + (r * key_heads + k) * head_dim;
                    const int dst = m * cols + (k * repeats + r) * head_dim;
                    std::copy_n(input.data() + src, head_dim, grouped.data() + dst);
                }
            }
        }
        blockwise_hadamard_f32(grouped.data(), signs.data<int8_t>(), ref.data(), M, cols, block);
        cuda_ops::blockwise_hadamard_f32(dx.ptr<float>(), ds.ptr<int8_t>(), y.ptr<float>(), M, cols,
                                          block, ctx.stream(), false, head_dim, key_heads);
        const auto h = ctx.download(y);
        require_codec_close(DType::F32, "CUDA grouped GDN FWHT", {h.data<float>(), input.size()}, ref);
        arena.reset(mark);
    }
    constexpr int K = 1152, N = 5, rows = 8, B = 128;
    const auto fixture = std::find_if(std::begin(codec_fixtures), std::end(codec_fixtures),
                                      [](const auto& f) { return f.type == DType::PTQ1_0; });
    auto packed_w = ctx.upload(packed_fixture(*fixture, {N, K}), false);
    HostTensor host({rows, K}, DType::F32), hsigns({K}, DType::U8), hnorm({K}, DType::F32);
    const auto values = codec_input(rows, K);
    std::copy(values.begin(), values.end(), host.data<float>());
    for (int i = 0; i < K; ++i) {
        hsigns.data<int8_t>()[i] = i % 3 == 0 ? -1 : 1;
        hnorm.data<float>()[i] = 0.625f + (i % 7) / 16.f;
    }
    const auto x = ctx.upload(host, false), sign = ctx.upload(hsigns, false), norm = ctx.upload(hnorm, false);
    const auto rotated = arena.alloc_tensor({rows, K}, DType::F32);
    auto* scratch = static_cast<int32_t*>(arena.alloc(cuda_ops::codec_verify_scratch_bytes(rows, K)));
    auto* planar = static_cast<int32_t*>(arena.alloc(cuda_ops::codec_verify_scratch_bytes(rows, K)));
    for (int m = 2; m <= rows; ++m) for (const bool rms : {false, true}) {
        const auto checkpoint = arena.mark();
        const auto expected = arena.alloc_tensor({m, N}, DType::F32);
        const auto actual = arena.alloc_tensor({m, N}, DType::F32);
        auto stream = ctx.stream();
        const auto* n = rms ? norm.ptr<float>() : nullptr;
        const int key_heads = rms ? 0 : 3;
        if (rms) {
            cuda_ops::fused_rmsnorm_hadamard_f32(x.ptr<float>(), n, sign.ptr<int8_t>(), rotated.ptr<float>(), m, K, B, 1e-6f, stream);
        } else {
            cuda_ops::blockwise_hadamard_f32(x.ptr<float>(), sign.ptr<int8_t>(), rotated.ptr<float>(), m, K, B, stream, false, 64, key_heads);
        }
        cuda_ops::codec_gemv_q8_1(nullptr, packed_w.ptr(), DType::PTQ1_0, expected.ptr<float>(), m, N, K,
                                  stream, scratch, rotated.ptr<float>());
        const Q8ActivationSpec spec{Q8Layout::TokenPlanar, Q8ScaleEncoding::F16RoundedF32, Q8Rounding::NearestEven, 32};
        cuda_ops::hadamard_pack_decode_q8(x.ptr<float>(), n, sign.ptr<int8_t>(), planar, m, K, B,
                                         1e-6f, 64, key_heads, spec, stream);
        cuda_ops::ptq_gemv_packed_decode_q8(planar, packed_w.ptr(), actual.ptr<float>(), m, N, K, stream);
        const auto reference = ctx.download(expected);
        if (ctx.download(actual).storage != reference.storage)
            throw std::runtime_error("PTQ1_0 packed decode changed FP32 output");
        for (const auto geometry : {GemvGeometry{4, 1}, GemvGeometry{4, 2}}) {
            cuda_ops::ptq_gemv_planar_q8(planar, packed_w.ptr(), actual.ptr<float>(), m, N, K, stream, geometry);
            if (ctx.download(actual).storage != reference.storage)
                throw std::runtime_error("PTQ1_0 planar DP4A changed FP32 output");
        }
        arena.reset(checkpoint);
    }
    constexpr int wide = 4098;
    const auto w = ctx.upload(packed_fixture(*fixture, {wide, K}), false);
    const auto q = arena.alloc_tensor({1, K}, DType::Q8_1);
    const auto wide_actual = arena.alloc_tensor({1, wide}, DType::F32);
    const auto wide_reference = arena.alloc_tensor({1, wide}, DType::F32);
    cuda_ops::blockwise_hadamard_q8_1(x.ptr<float>(), sign.ptr<int8_t>(), q.ptr(), 1, K, B, ctx.stream(), false, 0, 0);
    cuda_ops::codec_gemv_q8_1(q.ptr(), w.ptr(), DType::PTQ1_0, wide_actual.ptr<float>(), 1, wide, K, ctx.stream(), nullptr,
                              nullptr, true);
    for (int start = 0; start < wide;) {
        const int count = std::min(2048, wide - start);
        const auto slice = w.slice_dim0(start, count);
        cuda_ops::codec_gemv_q8_1(q.ptr(), slice.ptr(), DType::PTQ1_0, wide_reference.ptr<float>() + start, 1, count, K,
                                  ctx.stream(), nullptr);
        start += count;
    }
    if (ctx.download(wide_actual).storage != ctx.download(wide_reference).storage)
        throw std::runtime_error("PTQ1_0 activation reuse changed FP32 output");
    auto* soa = arena.alloc(cuda_ops::ptq_decode_activation_bytes(K));
    for (const float* norm_w : {static_cast<const float*>(nullptr), static_cast<const float*>(norm.ptr<float>())}) {
        if (norm_w)
            cuda_ops::fused_rmsnorm_hadamard_q8_1(x.ptr<float>(), norm_w, sign.ptr<int8_t>(), q.ptr(),
                                                  1, K, B, 1e-6f, ctx.stream());
        cuda_ops::codec_gemv_q8_1(q.ptr(), w.ptr(), DType::PTQ1_0, wide_reference.ptr<float>(), 1, wide, K,
                                  ctx.stream(), nullptr);
        cuda_ops::hadamard_pack_ptq_decode(x.ptr<float>(), norm_w, sign.ptr<int8_t>(), soa, K, B, 1e-6f, 0, 0, ctx.stream());
        cuda_ops::ptq_gemv_soa(soa, w.ptr(), wide_actual.ptr<float>(), wide, K, ctx.stream());
        if (ctx.download(wide_actual).storage != ctx.download(wide_reference).storage)
            throw std::runtime_error("PTQ1_0 exact-sum decode changed FP32 output");
    }
    {
        const auto checkpoint = arena.mark();
        constexpr int width = 3072, out_cols = 7;
        std::mt19937_64 rng(77);
        const auto input = ctx.upload(rand_f32({1, width}, rng), false);
        const auto packed = ctx.upload(packed_fixture(*fixture, {out_cols, width}), false);
        auto q8 = arena.alloc_tensor({1, width}, DType::Q8_1);
        auto expected = arena.alloc_tensor({1, out_cols}, DType::F32);
        auto actual = arena.alloc_tensor({1, out_cols}, DType::F32);
        auto* grouped_soa = arena.alloc(cuda_ops::ptq_decode_activation_bytes(width));
        for (int block : {128, 256, 512, 1024}) {
            cuda_ops::blockwise_hadamard_q8_1(input.ptr<float>(), nullptr, q8.ptr(), 1, width, block,
                                              ctx.stream(), false, 64, 3);
            cuda_ops::codec_gemv_q8_1(q8.ptr(), packed.ptr(), DType::PTQ1_0, expected.ptr<float>(),
                                      1, out_cols, width, ctx.stream(), nullptr);
            cuda_ops::hadamard_pack_ptq_decode(input.ptr<float>(), nullptr, nullptr, grouped_soa, width, block,
                                               0.f, 64, 3, ctx.stream());
            cuda_ops::ptq_gemv_soa(grouped_soa, packed.ptr(), actual.ptr<float>(), out_cols, width, ctx.stream());
            if (ctx.download(actual).storage != ctx.download(expected).storage)
                throw std::runtime_error("Warp PTQ decode FWHT changed the grouped projection");
        }
        const auto b = ctx.upload(rand_f32({1, width}, rng), false);
        const auto weight = ctx.upload(rand_f32({width}, rng), false);
        auto residual = arena.alloc_tensor({1, width}, DType::F32);
        auto reference_residual = arena.alloc_tensor({1, width}, DType::F32);
        auto normalized = arena.alloc_tensor({1, width}, DType::F32);
        const auto stream = ctx.stream();
        constexpr auto eps = 1e-6f;
        cuda_ops::add_rmsnorm_f32(input.ptr<float>(), b.ptr<float>(), weight.ptr<float>(), reference_residual.ptr<float>(),
                                   normalized.ptr<float>(), 1, width, eps, stream);
        cuda_ops::hadamard_pack_ptq_decode(normalized.ptr<float>(), nullptr, nullptr, grouped_soa, width, 1024,
                                           0.f, 64, 3, stream);
        cuda_ops::ptq_gemv_soa(grouped_soa, packed.ptr(), expected.ptr<float>(), out_cols, width, stream);
        if (!cuda_ops::try_add_rmsnorm_pack_ptq_decode(input.ptr<float>(), b.ptr<float>(), weight.ptr<float>(), residual.ptr<float>(),
                nullptr, grouped_soa, width, 1024, eps, 64, 3, stream))
            throw std::runtime_error("Non-aliasing PTQ residual failed to fuse");
        cuda_ops::ptq_gemv_soa(grouped_soa, packed.ptr(), actual.ptr<float>(), out_cols, width, stream);
        if (ctx.download(residual).storage != ctx.download(reference_residual).storage ||
            ctx.download(actual).storage != ctx.download(expected).storage)
            throw std::runtime_error("Fused residual PTQ decode did not match the separate operations");
        if (cuda_ops::try_add_rmsnorm_pack_ptq_decode(input.ptr<float>(), b.ptr<float>(), weight.ptr<float>(), input.ptr<float>(),
                nullptr, grouped_soa, width, 1024, eps, 64, 3, stream))
            throw std::runtime_error("Fused residual PTQ decode accepted aliasing across CTAs");
        const auto gate_up = ctx.upload(rand_f32({1, 2 * width}, rng), false);
        for (bool gelu : {false, true}) {
            auto folded = packed;
            folded.hadamard_block = 1024;
            MiniGraph graph;
            graph.hidden_size = 2 * width;
            const int gates = graph.input_value = graph.new_value(2 * width);
            const int activated = graph.new_value(width);
            const int projected = graph.output_value = graph.new_value(out_cols);
            graph.add_node({.op = gelu ? OpKind::GEGLU_INTERLEAVED : OpKind::SWIGLU_INTERLEAVED,
                            .inputs = {gates}, .out = activated, .output_cols = width});
            graph.add_node({.op = OpKind::LINEAR, .inputs = {activated}, .out = projected,
                            .output_cols = out_cols, .input_cols = width, .weight = &folded});
            optimize_graph(graph);
            if (graph.nodes.size() != 1 ||
                graph.nodes.front().op != (gelu ? OpKind::GEGLU_Q8_LINEAR : OpKind::SWIGLU_Q8_LINEAR))
                throw std::runtime_error("PTQ gate and rotated projection were not folded");
            graph.validate();
            (gelu ? cuda_ops::geglu_interleaved_f32 : cuda_ops::swiglu_interleaved_f32)(
                gate_up.ptr<float>(), normalized.ptr<float>(), 1, width, stream);
            cuda_ops::hadamard_pack_ptq_decode(normalized.ptr<float>(), nullptr, nullptr, grouped_soa, width, 1024,
                                               0.f, 64, 3, stream);
            cuda_ops::ptq_gemv_soa(grouped_soa, packed.ptr(), expected.ptr<float>(), out_cols, width, stream);
            if (!cuda_ops::try_gated_pack_ptq_decode(gate_up.ptr<float>(), nullptr, grouped_soa, width, 1024, 64, 3, gelu, stream))
                throw std::runtime_error("PTQ decode rejected gated activations");
            cuda_ops::ptq_gemv_soa(grouped_soa, packed.ptr(), actual.ptr<float>(), out_cols, width, stream);
            if (ctx.download(actual).storage != ctx.download(expected).storage)
                throw std::runtime_error("Fused gated PTQ decode changed the projection");
        }
        arena.reset(checkpoint);
    }
    constexpr int prefill = 19;
    std::mt19937_64 rng(74);
    const auto prefill_input = ctx.upload(rand_f32({prefill, K}, rng), false);
    const auto aos_prefill = arena.alloc_tensor({prefill, K}, DType::Q8_1);
    auto* packed_d4 = static_cast<cuda_ops::BlockQ8MmqD4*>(arena.alloc(
        prefill * (K / 128) * sizeof(cuda_ops::BlockQ8MmqD4)));
    const auto out_aos = arena.alloc_tensor({prefill, N}, DType::F32);
    const auto out_d4 = arena.alloc_tensor({prefill, N}, DType::F32);
    cuda_ops::blockwise_hadamard_q8_1(prefill_input.ptr<float>(), sign.ptr<int8_t>(), aos_prefill.ptr(), prefill, K, B,
                                      ctx.stream(), false, 64, 3);
    cuda_ops::hadamard_pack_mmq_q8(prefill_input.ptr<float>(), nullptr, sign.ptr<int8_t>(), packed_d4, prefill, K, B,
                                   0.f, 64, 3, ctx.stream());
    cuda_ops::codec_mmq_q8_1(aos_prefill.ptr(), packed_w.ptr(), DType::PTQ1_0, out_aos.ptr<float>(), prefill, N, K, ctx.stream());
    cuda_ops::codec_mmq_q8_1(packed_d4, packed_w.ptr(), DType::PTQ1_0, out_d4.ptr<float>(), prefill, N, K,
                             ctx.stream(), {}, Q8Layout::MmqD4);
    if (ctx.download(out_aos).storage != ctx.download(out_d4).storage)
        throw std::runtime_error("PTQ1_0 D4 MMQ changed FP32 output");
    arena.reset(mark);
    std::cout << "  [PASS] FWHT 64-1024 CUDA and exact PTQ activation layouts max_rel_l2=" << max_error << '\n';
}
#endif
void test_q2_k_format() {
    constexpr int rows = 3, cols = 512;
    HostTensor weights({rows, cols}, DType::Q2_K);
    std::vector<float> decoded(rows * cols);
    std::vector<double> reference(rows * cols);
    for (int b = 0; b < rows * cols / 256; ++b) {
        auto& block = weights.data<BlockQ2_K>()[b];
        block.d = fp32_to_fp16(0.125f);
        block.dmin = fp32_to_fp16(0.0625f);
        std::fill_n(block.qs, 32, uint8_t{0xe4});
        std::fill_n(block.qs + 32, 32, uint8_t{0x1b});
        for (int s = 0; s < 16; ++s) {
            const int scale = 1 + (s + b) % 15, minimum = (2 * s + b) % 16;
            block.scales[s] = static_cast<uint8_t>(scale + 16 * minimum);
            const int q = s < 8 ? s / 2 : 7 - s / 2;
            for (int i = 0; i < 16; ++i) reference[b * 256 + s * 16 + i] = scale * q / 8.0 - minimum / 16.0;
        }
    }
    dequantize_row_q2_k(weights.data<BlockQ2_K>(), decoded.data(), rows * cols);
    if (!std::equal(decoded.begin(), decoded.end(), reference.begin()))
        throw std::runtime_error("Q2_K block packing mismatch");

    std::mt19937_64 rng(2027);
    const auto input = rand_f32({cols}, rng);
    std::array<CpuQ8K, cols / 256> activation;
    cpu_moe_quantize_q8(input.data<float>(), activation.data(), cols);
    std::array<float, cols> x{};
    for (int i = 0; i < cols; ++i) x[i] = activation[i / 256].scale * activation[i / 256].values[i % 256];
    for (const auto& [name, dot] : std::array{
             std::pair{"AVX2", cpu_moe_avx2_integer_dot(DType::Q2_K)},
             std::pair{"VNNI-256", cpu_moe_vnni_dot(DType::Q2_K)},
             std::pair{"VNNI-512", cpu_moe_vnni_dot(DType::Q2_K, true)}}) {
        if (!dot) continue;
        std::vector<double> expected;
        std::vector<float> actual;
        for (int r = 0; r < rows; ++r) {
            expected.push_back(std::inner_product(x.begin(), x.end(), reference.begin() + r * cols, 0.0));
            actual.push_back(dot(weights.bytes().data() + r * row_nbytes(DType::Q2_K, cols), activation.data(), cols));
        }
        expect_close(actual, expected, 1e-5, 1e-6, std::string("Q2_K x Q8_K ") + name);
    }

    HostTensor source({1, 256}, DType::F32);
    for (int i = 0; i < 256; ++i) source.data<float>()[i] = static_cast<float>(i % 4 - 2);
    auto encoded = model_io::quantize_host_matrix(source, DType::Q2_K);
    const auto roundtrip = model_io::to_f32_host(encoded);
    expect_close({roundtrip.data<float>(), roundtrip.data<float>() + 256},
                 {source.data<float>(), source.data<float>() + 256}, 0.001, 0.001, "Q2_K quantize/dequantize");
    struct Fixture {
        std::filesystem::path path = "test-q2-k.gguf";
        ~Fixture() { std::error_code ec; std::filesystem::remove(path, ec); }
    } fixture;
    std::string error;
    if (!GgufFile::write_v3(fixture.path.string(), {}, {{"weights", weights}}, &error)) throw std::runtime_error(error);
    GgufFile gguf;
    if (!gguf.load(fixture.path.string(), &error)) throw std::runtime_error(error);
    const auto view = gguf.view_tensor("weights");
    if (!view.storage.empty() || view.desc.dtype != DType::Q2_K ||
        !std::equal(view.bytes().begin(), view.bytes().end(), weights.bytes().begin(), weights.bytes().end()))
        throw std::runtime_error("Q2_K mapped GGUF roundtrip differs");
}

static void test_host_repacking() {
    constexpr int rows = 32, cols = 512;
    std::mt19937_64 rng(102);
    auto check = [&]<typename Src, typename Dst>(DType src_dtype, DType dst_dtype,
                                                 void (*legacy)(const Src*, Dst*, int64_t)) {
        HostTensor src({rows, cols}, src_dtype);
        for (auto& byte : src.storage) byte = static_cast<uint8_t>(rng());
        HostTensor expected({rows, cols}, dst_dtype);
        legacy(src.data<Src>(), expected.data<Dst>(), rows * cols);
        HostTensor actual({rows, cols}, dst_dtype);
        std::fill(actual.storage.begin(), actual.storage.end(), uint8_t{0xff});
        if (!repack::can_repack_for_mmq(src_dtype, rows, cols) ||
            repack::repacked_dtype_for(src_dtype, rows, cols, true) != dst_dtype ||
            repack::repacked_nbytes(dst_dtype, rows, cols) != actual.storage.size() ||
            !repack::repack_matrix_blocks(src.storage.data(), src_dtype, actual.storage.data(), dst_dtype, rows, cols) ||
            actual.storage != expected.storage) {
            throw std::runtime_error("Host repacking differs from the block codec");
        }
    };
    check(DType::Q4_0, DType::Q4_A, repack_q4_0_to_q4_a);
    check(DType::Q8_0, DType::Q8_A, repack_q8_0_to_q8_a);
    check(DType::Q4_K, DType::Q4_KA, repack_q4_k_to_q4_ka);
    check(DType::Q6_K, DType::Q6_A, repack_q6_k_to_q6_a);

    if (repack::repacked_dtype_for(DType::Q6_K, rows, cols) != DType::Q6_K ||
        repack::can_repack_for_mmq(DType::Q4_0, rows - 1, cols) ||
        repack::can_repack_for_mmq(DType::Q8_0, rows, cols - 32) ||
        repack::can_repack_for_mmq(DType::F16, rows, cols) ||
        repack::repacked_nbytes(DType::Q4_A, 0, cols) != 0) {
        throw std::runtime_error("Host repacking accepted an unsuitable MMQ format or shape");
    }

    HostTensor src({1, cols}, DType::Q4_K);
    HostTensor dst({1, cols}, DType::Q4_KA);
    if (repack::repack_matrix_blocks(src.storage.data(), DType::Q6_K, dst.storage.data(), DType::Q4_KA, 1, cols) ||
        repack::repack_matrix_blocks(src.storage.data(), DType::Q4_K, dst.storage.data(), DType::Q4_KA, 1, cols - 32) ||
        !repack::repack_matrix_blocks(src.storage.data(), DType::Q4_K, dst.storage.data(), DType::Q4_KA, 1, cols)) {
        throw std::runtime_error("Host repacking mishandled a caller-owned buffer");
    }
}

static void test_tensor_bounds() {
    const auto rejects = [](auto&& operation) {
        try {
            operation();
        } catch (const std::exception&) {
            return;
        }
        throw std::runtime_error("Tensor accepted an invalid shape or view");
    };
    constexpr auto limit = std::numeric_limits<int64_t>::max();
    rejects([] { Tensor::make_contiguous({-1, -1}, DType::F32, Backend::CPU); });
    rejects([] { Tensor::make_contiguous({limit, 2}, DType::U8, Backend::CPU); });
    rejects([] { Tensor::make_contiguous({limit}, DType::F32, Backend::CPU); });
    rejects([] { Tensor::make_contiguous({2, 0}, DType::Q8_0, Backend::CPU); });
    rejects([] { Tensor::make_contiguous({2, 33}, DType::Q8_0, Backend::CPU); });
    const HostTensor tensor({4, 32}, DType::Q8_0);
    rejects([&] { tensor.desc.view({1, 1, 1, 4, 32}); });
    rejects([&] { tensor.desc.view({1, 32}); });
    rejects([&] { tensor.desc.view({8, 16}); });
    rejects([&] { tensor.desc.slice_dim0(1, -1); });
    rejects([&] { tensor.desc.slice_dim0(2, limit); });
    if (tensor.desc.view({2, 2, 32}).nbytes() != tensor.storage.size() ||
        tensor.slice_dim0(4, 0).desc.nbytes() != 0 ||
        tensor.slice_dim0(2, 2).bytes().size() != 2 * sizeof(BlockQ8_0))
        throw std::runtime_error("Valid tensor views must preserve their byte ranges");

    auto truncated = tensor;
    truncated.storage.pop_back();
    rejects([&] { truncated.slice_dim0(3, 1); });
    auto backing = std::make_shared<const std::vector<uint8_t>>(tensor.storage);
    auto mapped = HostTensor::mapped(tensor.desc, {backing, backing->data()}, backing->size());
    mapped.desc = Tensor::make_contiguous({5, 32}, DType::Q8_0, Backend::CPU);
    rejects([&] { mapped.slice_dim0(4, 1); });
    if (mapped.bytes().size() != backing->size())
        throw std::runtime_error("Mapped tensor must retain its backing size");
}

void test_quant_and_io() {
    std::cout << "[1/7] Testing Q8_0 / Q4_0 quantization, GGUF v3, Safetensors, BPE...\n";
    test_tensor_bounds();
    test_host_repacking();
    std::mt19937_64 rng(101);
    HostTensor src = rand_f32({4, 128}, rng, 0.5f);
    std::vector<BlockQ8_0> q8(4 * 4);
    std::vector<BlockQ4_0> q4(4 * 4);
    std::vector<float> dq8(512), dq4(512);
    for (int r = 0; r < 4; ++r) {
        quantize_row_q8_0(src.data<float>() + r * 128, q8.data() + r * 4, 128);
        dequantize_row_q8_0(q8.data() + r * 4, dq8.data() + r * 128, 128);
        quantize_row_q4_0(src.data<float>() + r * 128, q4.data() + r * 4, 128);
        dequantize_row_q4_0(q4.data() + r * 4, dq4.data() + r * 128, 128);
    }
    std::vector<double> ref(src.data<float>(), src.data<float>() + 512);
    expect_close(dq8, ref, 0.03, 0.02, "Q8_0 roundtrip");
    expect_close(dq4, ref, 0.35, 0.15, "Q4_0 roundtrip");

    const TestTempDirectory fixture("quant-io");
    const auto& tmp_dir = fixture.dir;
    std::string gguf_path = (tmp_dir / "fusionrt_test.gguf").string();
    std::string st_path = (tmp_dir / "fusionrt_test.safetensors").string();

    std::map<std::string, GgufMetaValue> meta;
    meta["general.architecture"] = std::string("dense");
    meta["tokenizer.ggml.tokens"] = std::vector<std::string>{"<pad>", "<bos>", "<eos>", "<unk>", "h", "e", "l", "o", "he", "ll", "hello"};
    meta["tokenizer.ggml.merges"] = std::vector<std::string>{"h e", "l l", "he ll", "hell o"};
    std::string err;
    if (!GgufFile::write_v3(gguf_path, meta, {{"test.weight", src}}, &err)) {
        throw std::runtime_error("GGUF write failed: " + err);
    }
    GgufFile gf;
    if (!gf.load(gguf_path, &err)) throw std::runtime_error("GGUF load failed: " + err);
    HostTensor gf_w = gf.read_tensor("test.weight");
    expect_close(std::vector<float>(gf_w.data<float>(), gf_w.data<float>() + 512), ref, 1e-6, 1e-6, "GGUF v3 roundtrip");
    {
        GgufFile file;
        if (!file.load(gguf_path, &err, false)) throw std::runtime_error(err);
        auto view = file.view_tensor("test.weight");
        const auto* bytes = view.bytes().data();
        const size_t row_bytes = view.bytes().size() / view.desc.shape[0];
        const auto slice = view.slice_dim0(1, 1);
        file = {};
        view = {};
        if (!slice.storage.empty() || slice.bytes().data() != bytes + row_bytes ||
            std::memcmp(slice.bytes().data(), gf_w.bytes().data() + row_bytes, row_bytes) != 0) {
            throw std::runtime_error("GGUF mapped slice must retain its owner and alias file bytes");
        }
    }

    BpeTokenizer tok;
    if (!tok.load_from_gguf(gf)) throw std::runtime_error("Tokenizer load from GGUF failed");
    auto ids = tok.encode("hello", true);
    if (ids.empty() || ids[0] != 1) throw std::runtime_error("Tokenizer BOS check failed");
    {
        const auto path = (tmp_dir / "fusionrt_spm_scores.gguf").string();
        const std::map<std::string, GgufMetaValue> spm{
            {"tokenizer.ggml.model", std::string("llama")},
            {"tokenizer.ggml.add_space_prefix", false},
            {"tokenizer.ggml.tokens", std::vector<std::string>{
                "<unk>", "<bos>", "<eos>", "a", "b", "c", "aa", "ab", "bc", "aab", "ca"}},
            {"tokenizer.ggml.scores", std::vector<float>{0, 0, 0, -9, -9, -9, -3, -2, -1, -4, 0}},
            {"tokenizer.ggml.token_type", std::vector<int32_t>{2, 3, 3, 1, 1, 1, 1, 1, 1, 1, 5}}
        };
        GgufFile file;
        BpeTokenizer tokenizer;
        if (!GgufFile::write_v3(path, spm, {{"test.weight", src}}, &err) ||
            !file.load(path, &err) || !tokenizer.load_from_gguf(file)) throw std::runtime_error(err);
        file = {};
        std::filesystem::remove(path);
        // bc beats ab, tied aa pairs merge leftmost, and a + ab must be reconsidered.
        if (tokenizer.encode("abc", false) != std::vector<int32_t>{3, 8} ||
            tokenizer.encode("aaa", false) != std::vector<int32_t>{6, 3} ||
            tokenizer.encode("aab", false) != std::vector<int32_t>{9} ||
            tokenizer.encode("ca", false) != std::vector<int32_t>{5, 3})
            throw std::runtime_error("SentencePiece score order, overlap or unused token regression");
    }
    {
        const auto path = (tmp_dir / "fusionrt_gemma4_vocab.gguf").string();
        const std::string space = "\xe2\x96\x81";
        const std::map<std::string, GgufMetaValue> gemma{
            {"tokenizer.ggml.model", std::string("gemma4")},
            {"tokenizer.ggml.tokens", std::vector<std::string>{
                "<pad>", "<bos>", "<unk>", "<|turn>", "<turn|>", "\n", "\n\n", "a", "b", space, space + "b", "<0x09>"}},
            {"tokenizer.ggml.merges", std::vector<std::string>{space + " b"}},
            {"tokenizer.ggml.bos_token_id", uint32_t{1}},
            {"tokenizer.ggml.eos_token_id", uint32_t{4}},
            {"tokenizer.ggml.unknown_token_id", uint32_t{2}},
            {"tokenizer.ggml.add_bos_token", true}
        };
        GgufFile file;
        BpeTokenizer tokenizer;
        if (!GgufFile::write_v3(path, gemma, {{"test.weight", src}}, &err) ||
            !file.load(path, &err) || !tokenizer.load_from_gguf(file)) throw std::runtime_error(err);
        file = {};
        std::filesystem::remove(path);
        const std::vector<int32_t> expected{1, 7, 10, 6, 11};
        if (tokenizer.encode("a b\n\n\t") != expected || tokenizer.decode(expected) != "a b\n\n\t" ||
            !tokenizer.is_end_of_generation(4) ||
            tokenizer.format_chat_messages({{"user", " a "}}) != "<|turn>user\na<turn|>\n<|turn>model\n") {
            throw std::runtime_error("Gemma 4 metaspace BPE and turn format");
        }
    }

    // GPT-2 / Qwen byte-level BPE + special token regression test
    {
        std::string gpt2_path = (tmp_dir / "fusionrt_gpt2_test.gguf").string();
        std::map<std::string, GgufMetaValue> gmeta;
        gmeta["general.architecture"] = std::string("qwen3");
        gmeta["tokenizer.ggml.model"] = std::string("gpt2");
        gmeta["tokenizer.ggml.eos_token_id"] = int32_t(8);
        gmeta["tokenizer.ggml.add_bos_token"] = false;
        gmeta["tokenizer.ggml.tokens"] = std::vector<std::string>{
            "h", "e", "l", "o", "\xC4\xA0", "\xC4\xA0o", "ll", "<|im_start|>", "<|im_end|>"
        };
        gmeta["tokenizer.ggml.merges"] = std::vector<std::string>{"l l", "\xC4\xA0 o"};
        if (!GgufFile::write_v3(gpt2_path, gmeta, {{"test.weight", src}}, &err)) {
            throw std::runtime_error("GPT2 GGUF write failed: " + err);
        }
        GgufFile ggf;
        if (!ggf.load(gpt2_path, &err)) throw std::runtime_error("GPT2 GGUF load failed: " + err);
        BpeTokenizer gtok;
        if (!gtok.load_from_gguf(ggf)) throw std::runtime_error("GPT2 tokenizer load failed");
        auto gids = gtok.encode("<|im_start|>hello o<|im_end|>", true);
        // Should NOT prepend BOS, should match <|im_start|>=7, h=0,e=1,ll=6,o=3,鑷搊=5,<|im_end|>=8
        std::vector<int32_t> expect_gids = {7, 0, 1, 6, 3, 5, 8};
        if (gids != expect_gids) {
            throw std::runtime_error("GPT2 byte BPE encode mismatch");
        }
        if (gtok.decode(gids) != "<|im_start|>hello o") {
            throw std::runtime_error("GPT2 byte BPE decode mismatch: " + gtok.decode(gids));
        }
        ggf = {};
        std::filesystem::remove(gpt2_path);

        gmeta["tokenizer.ggml.pre"] = std::string("smollm");
        gmeta["tokenizer.ggml.tokens"] = std::vector<std::string>{
            "a", "'", "s", "'s", "\xC4\x8A", "\xC4\x8A\xC4\x8A", "1", "2", "<|im_end|>"
        };
        gmeta["tokenizer.ggml.merges"] = std::vector<std::string>{"' s", "\xC4\x8A \xC4\x8A"};
        if (!GgufFile::write_v3(gpt2_path, gmeta, {{"test.weight", src}}, &err) ||
            !ggf.load(gpt2_path, &err) || !gtok.load_from_gguf(ggf) ||
            gtok.encode("a's\n\n12\n\na") != std::vector<int32_t>{0, 3, 5, 6, 7, 4, 4, 0}) {
            throw std::runtime_error("SmolLM pre-tokenization mismatch");
        }
        ggf = {};
        std::filesystem::remove(gpt2_path);
    }

    if (!SafetensorsFile::write(st_path, {{"format", "pt"}}, {{"test.weight", src}}, &err)) {
        throw std::runtime_error("Safetensors write failed: " + err);
    }
    SafetensorsFile sf;
    if (!sf.load(st_path, &err)) throw std::runtime_error("Safetensors load failed: " + err);
    HostTensor sf_w = sf.read_tensor("test.weight");
    expect_close(std::vector<float>(sf_w.data<float>(), sf_w.data<float>() + 512), ref, 1e-6, 1e-6, "Safetensors roundtrip");
    gf = {};
    sf = {};
}

#ifdef FUSIONRT_ENABLE_CUDA
void test_cuda_q2_k(CudaContext& ctx) {
    constexpr int rows = 19, width = 512, out = 35;
    std::mt19937_64 rng(2027);
    const auto x = rand_f32({rows, width}, rng);
    const auto w = model_io::quantize_host_matrix(rand_f32({out, width}, rng), DType::Q2_K);
    const auto w_f32 = model_io::to_f32_host(w);
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    const auto dx = ctx.upload(x, false), dw = ctx.upload(w, false);
    auto check = [&](int m, double tol, const char* name) {
        auto y = arena.alloc_tensor({m, out}, DType::F32);
        cuda_ops::linear_q2_k_f32(dx.ptr<float>(), dw.ptr(), y.ptr<float>(), m, out, width, ctx.stream());
        const auto actual = ctx.download(y);
        std::vector<double> expected(m * out);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < out; ++j) {
                const auto* xv = x.data<float>() + i * width;
                expected[i * out + j] = std::inner_product(xv, xv + width, w_f32.data<float>() + j * width, 0.0);
            }
        expect_close({actual.data<float>(), actual.data<float>() + m * out}, expected, tol * 6, tol, name);
    };
    check(1, 1e-6, "Q2_K CUDA decode vs FP64");
    check(rows, 0.001, "Q2_K CUDA prefill vs FP64");
    const auto q = arena.alloc_tensor({rows, width}, DType::Q8_1);
    cuda_ops::quantize_x_q8_1(dx.ptr<float>(), nullptr, nullptr, nullptr, q.ptr(), rows, width, 0.f, ctx.stream());
    const auto qh = ctx.download(q);
    const auto y = arena.alloc_tensor({rows, out}, DType::F32);
    CudaLinearObservation observed;
    dispatch_linear(ctx, dx.ptr<float>(), dw, y.ptr<float>(), rows, out, width, true, false, &observed);
    if (observed.execution != CudaLinearExecution::Int8Tensor)
        throw std::runtime_error("Q2_K dense prefill did not select INT8 MMQ");
    const auto dots = ctx.download(y);
    std::vector<float> reference(rows * out);
    for (int r = 0; r < rows; ++r) for (int c = 0; c < out; ++c) {
        double value = 0.0;
        for (int k = 0; k < width; ++k) {
            const auto& a = qh.data<BlockQ8_1>()[(r * width + k) / 32];
            const auto act = a.d * reinterpret_cast<const int8_t*>(a.qs)[k % 32];
            value += static_cast<double>(act) * w_f32.data<float>()[c * width + k];
        }
        reference[r * out + c] = static_cast<float>(value);
    }
    require_codec_close(DType::Q2_K, "affine K16 MMQ versus Q8 reference", {dots.data<float>(), reference.size()}, reference);
    for (int m : {1, 2, 3, 4, 5, 6, 7, 8}) {
        const size_t count = static_cast<size_t>(m) * out;
        if (!cuda_ops::packed_gemv_q8_1(q.ptr(), dw.ptr(), DType::Q2_K, y.ptr<float>(), m, out, width,
                                         ctx.stream(), {4, m % 2 ? 1 : 2}))
            throw std::runtime_error("Packed Q2_K GEMV rejected a complete Q8_1 input");
        const auto actual = ctx.download(y);
        require_codec_close(DType::Q2_K, "affine K16 packed GEMV versus Q8 reference",
                            {actual.data<float>(), count}, {reference.data(), count});
    }
    if (ctx.info().sm_major >= 8) {
        constexpr int batch = 4, cols = 4097, k = 1024;
        const auto input = ctx.upload(rand_f32({batch, k}, rng), false);
        const auto weights = ctx.upload(model_io::quantize_host_matrix(rand_f32({cols, k}, rng), DType::Q2_K), false);
        const auto norm = ctx.upload(rand_f32({k}, rng), false);
        auto a8 = arena.alloc_tensor({batch, k}, DType::Q8_1);
        auto actual = arena.alloc_tensor({batch, cols}, DType::F32);
        auto expected = arena.alloc_tensor({batch, cols}, DType::F32);
        constexpr float eps = 1e-5f;
        cuda_ops::quantize_x_q8_1(input.ptr<float>(), nullptr, norm.ptr<float>(), nullptr, a8.ptr(), batch, k, eps, ctx.stream());
        if (!cuda_ops::packed_gemv_q8_1(a8.ptr(), weights.ptr(), DType::Q2_K, expected.ptr<float>(), batch, cols, k,
                                         ctx.stream(), {8, 1}))
            throw std::runtime_error("Packed Q2_K reference was not launched");
        CudaLinearObservation decode;
        dispatch_rmsnorm_linear(ctx, input.ptr<float>(), norm, weights, actual.ptr<float>(), batch, cols, k,
                                eps, true, false, &decode);
        if (decode.execution != CudaLinearExecution::Dp4a || !decode.batched ||
            ctx.download(actual).storage != ctx.download(expected).storage)
            throw std::runtime_error("Large Q2_K decode did not use the packed Q8_1 input with RMSNorm");
    }
    auto ids = arena.alloc_tensor({1}, DType::I32);
    const int32_t id = 4;
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(ids.ptr(), &id, sizeof(id), cudaMemcpyHostToDevice, ctx.stream()));
    auto embedding = arena.alloc_tensor({1, width}, DType::F32);
    cuda_ops::embed_lookup_f32(dw.ptr(), DType::Q2_K, ids.ptr<int32_t>(), embedding.ptr<float>(), 1, width, out, ctx.stream());
    const auto downloaded = ctx.download(embedding);
    if (!std::equal(downloaded.data<float>(), downloaded.data<float>() + width, w_f32.data<float>() + id * width))
        throw std::runtime_error("Q2_K embedding lookup differs from scalar");
    arena.reset(mark);
}
#endif

#ifdef FUSIONRT_ENABLE_CUDA
void test_repacked_quants(CudaContext& ctx) {
    constexpr int M = 129, N = 4097, K = 256;
    std::mt19937_64 rng(91);
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    const auto x = ctx.upload(rand_f32({M, K}, rng), false);
    const auto qx = arena.alloc_tensor({M, K}, DType::Q8_1);
    const auto y = arena.alloc_tensor({M, N}, DType::F32);
    cuda_ops::quantize_x_q8_1(x.ptr<float>(), nullptr, nullptr, nullptr, qx.ptr(), M, K, 0, ctx.stream());
    const auto activation = ctx.download(qx);
    std::vector<float> full_x(M * K);
    for (int i = 0; i < M * K; ++i) {
        const auto& blk = activation.data<BlockQ8_1>()[i / 32];
        full_x[i] = blk.d * reinterpret_cast<const int8_t*>(blk.qs)[i % 32];
    }
    auto ids = HostTensor::create({2}, DType::I32);
    ids.data<int32_t>()[0] = N - 1;
    ids.data<int32_t>()[1] = 0;
    const auto d_ids = ctx.upload(ids, false);
    const auto embeddings = arena.alloc_tensor({2, K}, DType::F32);
    auto check = [&]<typename Raw, typename Packed>(DType raw_type, DType packed_type,
        void (*repack)(const Raw*, Packed*, int64_t), void (*dequant)(const Raw*, float*, int64_t),
        void (*unpack)(const Packed*, float*, int64_t), auto gemv, auto mmq) {
        auto raw = HostTensor::create({N, K}, raw_type);
        auto packed = HostTensor::create({N, K}, packed_type);
        for (auto& byte : raw.storage) byte = static_cast<uint8_t>(rng());
        for (size_t n = 0; n < static_cast<size_t>(raw.desc.numel()) / dtype_block_size(raw_type); ++n) {
            raw.data<Raw>()[n].d = fp32_to_fp16(0.00021f);
            if constexpr (std::is_same_v<Raw, BlockQ4_K>) raw.data<Raw>()[n].dmin = fp32_to_fp16(0.00031f);
        }
        std::vector<float> reference(N * K), restored(N * K);
        repack(raw.data<Raw>(), packed.data<Packed>(), N * K);
        dequant(raw.data<Raw>(), reference.data(), N * K);
        unpack(packed.data<Packed>(), restored.data(), N * K);
        if (reference != restored) throw std::runtime_error("K-quant repacking changed dequantized weights");

        const std::string label = dtype_name(packed_type);
        const auto w = ctx.upload(packed, false);
        cuda_ops::embed_lookup_f32(w.ptr(), packed_type, d_ids.ptr<int32_t>(), embeddings.ptr<float>(), 2, K, N, ctx.stream());
        const auto embed = ctx.download(embeddings);
        std::vector<double> expect_embed(reference.end() - K, reference.end());
        expect_embed.insert(expect_embed.end(), reference.begin(), reference.begin() + K);
        expect_close({embed.data<float>(), embed.data<float>() + 2 * K}, expect_embed, 1e-6, 1e-6, label + " embedding");

        std::vector<double> expected(M * N);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                for (int k = 0; k < K; ++k) expected[m * N + n] += double(full_x[m * K + k]) * reference[n * K + k];
            }
        }
        gemv(qx.ptr(), w.ptr(), y.ptr<float>(), N, K, ctx.stream(), GemvGeometry{4, 2});
        auto got = ctx.download(y);
        expect_close({got.data<float>(), got.data<float>() + N}, {expected.begin(), expected.begin() + N},
                     3e-5, 1e-5, label + " GEMV");
        mmq(qx.ptr(), w.ptr(), y.ptr<float>(), M, N, K, ctx.stream(), ctx.cost_hardware());
        got = ctx.download(y);
        expect_close({got.data<float>(), got.data<float>() + M * N}, expected, 3e-5, 1e-5, label + " MMQ");
    };
    check(DType::Q4_0, DType::Q4_A, repack_q4_0_to_q4_a, dequantize_row_q4_0, dequantize_row_q4_a,
          cuda_ops::gemv_q4_a_q8_1, cuda_ops::mmq_q4_a_q8_1);
    check(DType::Q4_K, DType::Q4_KA, repack_q4_k_to_q4_ka, dequantize_row_q4_k, dequantize_row_q4_ka,
          cuda_ops::gemv_q4_ka_q8_1, cuda_ops::mmq_q4_ka_q8_1);
    std::cout << "  [PASS] TileQ4_144 Q4_A and Q4_KA GEMV/MMQ parity\n";
    check(DType::Q6_K, DType::Q6_A, repack_q6_k_to_q6_a, dequantize_row_q6_k, dequantize_row_q6_a,
          cuda_ops::gemv_q6_a_q8_1, cuda_ops::mmq_q6_a_q8_1);
    {
        // Direct F32 -> Q6_A quantization round-trip and zero-padding check.
        constexpr int64_t cols = 512;
        std::vector<float> src(cols), dec(cols);
        for (int64_t i = 0; i < cols; ++i) {
            src[static_cast<size_t>(i)] = (i >= 16 && i < 32) ? 0.0f
                : std::sin(static_cast<float>(i) * 0.137f) * 2.5f + std::cos(static_cast<float>(i) * 0.041f) * 0.7f;
        }
        std::vector<BlockQ6_A> blocks(cols / 256);
        quantize_row_q6_a(src.data(), blocks.data(), cols);
        for (const auto& blk : blocks) {
            for (uint8_t pad : blk.padding) {
                if (pad != 0) throw std::runtime_error("quantize_row_q6_a left non-zero padding bytes");
            }
        }
        dequantize_row_q6_a(blocks.data(), dec.data(), cols);
        double sq_err = 0.0, sq_ref = 0.0;
        for (int64_t i = 0; i < cols; ++i) {
            const double d = static_cast<double>(dec[static_cast<size_t>(i)]) - static_cast<double>(src[static_cast<size_t>(i)]);
            sq_err += d * d;
            sq_ref += static_cast<double>(src[static_cast<size_t>(i)]) * static_cast<double>(src[static_cast<size_t>(i)]);
        }
        const double rel_l2 = std::sqrt(sq_err / sq_ref);
        if (!(rel_l2 < 0.015)) {
            throw std::runtime_error("quantize_row_q6_a rel_l2 too high: " + std::to_string(rel_l2));
        }
        std::cout << "  [PASS] quantize_row_q6_a round-trip (rel_l2=" << rel_l2 << ")\n";
    }
    arena.reset(mark);
}
#endif

}  // namespace fusionrt::test
