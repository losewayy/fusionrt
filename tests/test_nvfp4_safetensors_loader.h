#pragma once

#include "../src/core/cpu_moe.h"
#include "../src/core/ngram_table.h"
#include "../src/io/direct_mapped_reader.h"
#include "../src/io/ssd_pager.h"
#include "../src/models/expert_store.h"
#include "../src/models/model_loader.h"
#include "../src/models/mapped_expert_batch.h"
#include "fusionrt/safetensors.h"
#include "fusionrt/weight_codec.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

namespace fusionrt::test {

namespace nvfp4_loader_detail {

inline void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error("NVFP4 Safetensors loader test: " + message);
}

inline std::filesystem::path unique_temp_dir() {
    static std::mt19937_64 rng(std::random_device{}());
    for (int attempt = 0; attempt < 64; ++attempt) {
        const auto path = std::filesystem::temp_directory_path() /
                          ("fusionrt_nvfp4_loader_" + std::to_string(rng()));
        std::error_code error;
        if (!std::filesystem::exists(path, error) && std::filesystem::create_directory(path, error))
            return path;
    }
    throw std::runtime_error("Could not create a temporary directory");
}

struct TempDir {
    std::filesystem::path path = unique_temp_dir();
    bool active = true;
    TempDir() = default;
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    ~TempDir() { cleanup(); }
    void cleanup() {
        if (!active) return;
        std::error_code error;
        std::filesystem::remove_all(path, error);
        active = false;
    }
};

// Positive E2M1 magnitudes for nibble values 0..7; bit 3 is the sign.
inline float e2m1(unsigned nibble) {
    constexpr float magnitudes[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float magnitude = magnitudes[nibble & 7u];
    return (nibble & 8u) ? -magnitude : magnitude;
}

// Unsigned E4M3 used by NVFP4 block scales.
inline float e4m3(uint8_t encoded) {
    const unsigned u = encoded & 0x7fu;
    if (u == 0x7fu) return 0.0f;
    const unsigned exponent = u >> 3, mantissa = u & 7u;
    return exponent ? std::ldexp(1.0f + static_cast<float>(mantissa) / 8.0f, static_cast<int>(exponent) - 7)
                    : std::ldexp(static_cast<float>(mantissa), -9);
}

}  // namespace nvfp4_loader_detail

inline void test_nvfp4_safetensors_loader() {
    {
        using nvfp4_loader_detail::check;
        CpuWorkers team(2);
        model_io::MappedExpertBatch batch(&team);
        int visits[4]{};
        std::vector<int> fallback;
        for (int i = 0; i < 4; ++i) {
            batch.load(true, [&, i](CpuWorkers* inner) {
                check(inner == nullptr, "bank mapping must not reenter its worker team");
                ++visits[i];
                return i % 2 == 0;
            }, [&, i] { fallback.push_back(i); });
        }
        batch.finish();
        for (int n : visits) check(n == 1, "each mapped bank should be visited once");
        check(fallback == std::vector<int>({1, 3}), "materialize only missing banks in layer order");
        batch.load(false, [&](CpuWorkers* inner) { return inner == &team; }, [&] { fallback.push_back(4); });
        check(fallback.size() == 2, "unbatched layer must retain its worker team");
        for (int i = 0; i < 2; ++i)
            batch.load(true, [i](CpuWorkers*) -> bool { throw std::runtime_error(std::to_string(i)); },
                       [&] { fallback.push_back(5); });
        bool rejected = false;
        try { batch.finish(); }
        catch (const std::runtime_error& e) { rejected = std::string(e.what()) == "0"; }
        check(rejected && fallback.size() == 2, "invalid scale must report the first failing layer");
    }
    using namespace nvfp4_loader_detail;
    using model_io::TensorAccessClass;

    // Exercise each access class and the shared-vs-routed naming boundary.
    const std::pair<const char*, TensorAccessClass> access_cases[] = {
        {"blk.2.ffn_gate_shexp.weight", TensorAccessClass::AlwaysHotDense},
        {"blk.2.ffn_gate_exps.weight", TensorAccessClass::SparseZipfExpert},
        {"blk.0.linear_attn.recurrent_state", TensorAccessClass::ElasticState},
        {"ngram_embedding.weight", TensorAccessClass::ColdTable},
        {"model.language_model.layers.0.ple_key.weight", TensorAccessClass::ColdTable},
        {"model.layers.0.self_attn.q_proj.weight", TensorAccessClass::AlwaysHotDense},
        {"model.language_model.layers.0.mlp.experts.0.gate_proj.weight", TensorAccessClass::SparseZipfExpert},
        {"model.embed_tokens_per_layer.weight", TensorAccessClass::ColdTable},
    };
    for (const auto& [name, expected] : access_cases)
        check(model_io::classify_tensor_access(name) == expected, name);

    // 2. A tiny sharded RadixArk / ModelOpt NVFP4 checkpoint with the block scales
    //    present in the shard but omitted from model.safetensors.index.json.
    TempDir dir;
    const auto dir_path = dir.path;
    constexpr int64_t rows = 128, cols = 128;
    const std::string prefix = "model.language_model.layers.0.mlp.experts.0.gate_proj";
    const std::string shard_name = "model-00001-of-00001.safetensors";
    constexpr float global = 0.75f;

    HostTensor packed = HostTensor::create({rows, cols / 2}, DType::U8);
    HostTensor block_scales = HostTensor::create({rows, cols / 16}, DType::F8_E4M3);
    HostTensor global_scale = HostTensor::create({1}, DType::F32);
    auto* nibbles = packed.data<uint8_t>();
    for (int64_t i = 0; i < packed.desc.numel(); ++i) {
        // Exercise both nibble positions, including the negative half of E2M1.
        const auto low = static_cast<unsigned>((i * 7 + 1) & 15);
        const auto high = static_cast<unsigned>((i * 11 + 3) & 15);
        nibbles[i] = static_cast<uint8_t>(low | (high << 4));
    }
    auto* scale_bytes = block_scales.data<uint8_t>();
    for (int64_t i = 0; i < block_scales.desc.numel(); ++i)
        scale_bytes[i] = static_cast<uint8_t>(0x28 + (i * 7) % 0x30);  // positive UE4M3 values
    global_scale.data<float>()[0] = global;

    std::string error;
    // Build the shard by hand so it can also carry I64/U32/F64 bookkeeping
    // tensors, which real RadixArk checkpoints embed next to the weights.
    struct RawTensor {
        std::string name, dtype, shape;
        std::vector<uint8_t> bytes;
    };
    std::vector<RawTensor> raw;
    const auto add_raw = [&](std::string name, std::string dtype, std::string shape,
                             const uint8_t* data, size_t size) {
        raw.push_back({std::move(name), std::move(dtype), std::move(shape),
                       std::vector<uint8_t>(data, data + size)});
    };
    add_raw(prefix + ".weight", "U8",
            "[" + std::to_string(rows) + "," + std::to_string(cols / 2) + "]",
            packed.bytes().data(), packed.bytes().size());
    add_raw(prefix + ".weight_scale", "F8_E4M3",
            "[" + std::to_string(rows) + "," + std::to_string(cols / 16) + "]",
            block_scales.bytes().data(), block_scales.bytes().size());
    add_raw(prefix + ".weight_scale_2", "F32", "[1]",
            global_scale.bytes().data(), global_scale.bytes().size());
    const std::string packed_prefix = "model.language_model.layers.0.mlp.experts.0.up_proj";
    const float inverse = 2.f;
    add_raw(packed_prefix + ".weight_packed", "U8", raw[0].shape, packed.bytes().data(), packed.bytes().size());
    add_raw(packed_prefix + ".weight_scale", "F8_E4M3", raw[1].shape,
            block_scales.bytes().data(), block_scales.bytes().size());
    add_raw(packed_prefix + ".weight_global_scale", "F32", "[1]",
            reinterpret_cast<const uint8_t*>(&inverse), sizeof(inverse));
    add_raw("table.shard_0.weight", "U8", raw[0].shape, packed.bytes().data(), packed.bytes().size());
    add_raw("table.shard_0.weight_scale", "F8_E4M3", raw[1].shape,
            block_scales.bytes().data(), block_scales.bytes().size());
    add_raw("table.weight_scale_2", "F32", "[1]", global_scale.bytes().data(), global_scale.bytes().size());
    std::vector<uint8_t> channels(2 * 256, 0x38); // E4M3 +1
    channels.back() = 0xc0; // -2
    const float multipliers[]{0.75f, 1.000001f};
    add_raw("channels.weight", "F8_E4M3", "[2,256]", channels.data(), channels.size());
    add_raw("channels.weight_scale", "F32", "[2,1]",
            reinterpret_cast<const uint8_t*>(multipliers), sizeof(multipliers));
    const uint8_t i64_meta[16] = {};
    const uint8_t u32_meta[12] = {};
    const uint8_t f64_meta[8] = {};
    add_raw("meta.i64", "I64", "[2]", i64_meta, sizeof(i64_meta));
    add_raw("meta.u32", "U32", "[3]", u32_meta, sizeof(u32_meta));
    add_raw("meta.f64", "F64", "[1]", f64_meta, sizeof(f64_meta));

    std::string header = "{";
    std::vector<uint8_t> payload;
    uint64_t offset = 0;
    for (size_t i = 0; i < raw.size(); ++i) {
        const auto& t = raw[i];
        if (i) header += ',';
        header += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":" + t.shape +
                  ",\"data_offsets\":[" + std::to_string(offset) + "," +
                  std::to_string(offset + t.bytes.size()) + "]}";
        payload.insert(payload.end(), t.bytes.begin(), t.bytes.end());
        offset += t.bytes.size();
    }
    header += "}";
    while (header.size() % 8) header += ' ';
    {
        std::ofstream shard((dir_path / shard_name), std::ios::binary);
        const uint64_t header_size = header.size();
        shard.write(reinterpret_cast<const char*>(&header_size), sizeof(header_size));
        shard.write(header.data(), static_cast<std::streamsize>(header.size()));
        if (!payload.empty())
            shard.write(reinterpret_cast<const char*>(payload.data()),
                        static_cast<std::streamsize>(payload.size()));
    }
    {
        std::ofstream config(dir_path / "config.json");
        config << R"({"model_type":"qwen4_moe","architectures":["Qwen4MoeForConditionalGeneration"],)"
                  R"("text_config":{"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,)"
                  R"("num_key_value_heads":1,"head_dim":16,"intermediate_size":64,"vocab_size":32,)"
                  R"("hc_count":4,"hc_lowrank":16,"indexer_budget":2048,"indexer_compress_ratio":4,)"
                  R"("indexer_head_dim":32,"indexer_kv_heads":1,"indexer_n_heads":4,"heads_per_ngram":8,)"
                  R"("full_attention_interval":4,"layer_types":["linear_attention","full_attention"]}})";
    }
    {
        std::ofstream index(dir_path / "model.safetensors.index.json");
        index << R"({"weight_map":{")" << prefix << R"(.weight":")" << shard_name
              << R"(","meta.i64":")" << shard_name << R"("}})";
    }

    SafetensorsCheckpoint checkpoint;
    if (!checkpoint.load(dir_path.string(), &error))
        throw std::runtime_error("Cannot load NVFP4 checkpoint fixture: " + error);
    check(checkpoint.find_tensor(prefix + ".weight_scale") != nullptr,
          "index.json must resolve sibling scale tensors stored only in the shard");
    check(checkpoint.find_tensor(prefix + ".weight_scale_2") != nullptr,
          "index.json must resolve sibling global scales stored only in the shard");
    check(checkpoint.find_tensor("meta.i64") == nullptr && checkpoint.find_tensor("meta.u32") == nullptr &&
              checkpoint.find_tensor("meta.f64") == nullptr,
          "I64/U32/F64 bookkeeping tensors must parse without crashing and stay out of the weight map");

    {
        const auto matrix = map_channel_fp8(checkpoint, "channels.weight", 2, 256);
        const auto src = matrix.source();
        constexpr size_t val_bytes = 2u * 256u;
        constexpr size_t scl_bytes = 2u * sizeof(float);
        const size_t expected_total = channel_fp8_planar_bytes(2, 256);
        check(expected_total == val_bytes + 128u && (expected_total % 128u) == 0,
              "FP8 planar byte size rounds scale tail to 128B");
        check(src.file_backed && src.planar_concat && src.encode == nullptr &&
              src.block_bytes == expected_total && src.size() == expected_total &&
              src.values_bytes == val_bytes && src.scales_bytes == scl_bytes,
              "FP8 planar mapped geometry");
        std::vector<uint8_t> full(src.size(), 0xaau);
        src.pack(full.data(), 0, full.size());
        check(std::memcmp(full.data(), channels.data(), val_bytes) == 0, "FP8 planar values bytes");
        check(std::memcmp(full.data() + val_bytes, multipliers, scl_bytes) == 0,
              "FP8 exact FP32 channel scales");
        check(std::all_of(full.begin() + static_cast<ptrdiff_t>(val_bytes + scl_bytes), full.end(),
                          [](uint8_t b) { return b == 0; }),
              "FP8 planar scale tail must be zero-padded");
        DirectMappedReader reader;
        DirectMappedReader::ThreadScratch scratch;
        std::vector<uint8_t> direct(src.size(), 0x55u);
        check(!reader.pack_source(src, direct.data(), 0, src.size() / 2, scratch),
              "FP8 planar direct I/O must reject partial slices");
        (void)reader.pack_source_or_fallback(src, direct.data(), 0, src.size(), scratch);
        check(direct == full, "FP8 planar DirectMappedReader roundtrip");
        bool rejected = false;
        try { (void)map_channel_fp8(checkpoint, "channels.weight", 2, 128); }
        catch (const std::runtime_error&) { rejected = true; }
        check(rejected, "FP8 mismatched source shape");
    }
    {
#if defined(__x86_64__) || defined(_M_X64)
        auto cpu_has_avx2 = []() {
#if defined(_MSC_VER)
            int regs[4];
            __cpuid(regs, 0);
            if (regs[0] < 7) return false;
            __cpuid(regs, 1);
            constexpr int mask = (1 << 12) | (1 << 27) | (1 << 28);
            if ((regs[2] & mask) != mask || (_xgetbv(0) & 6) != 6) return false;
            __cpuidex(regs, 7, 0);
            return (regs[1] & (1 << 5)) != 0;
#else
            return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
        };
        auto cpu_has_avx512 = []() {
#if defined(_MSC_VER)
            int regs[4];
            __cpuid(regs, 0);
            if (regs[0] < 7) return false;
            __cpuid(regs, 1);
            if (!(regs[2] & (1 << 27)) || (_xgetbv(0) & 0xe6) != 0xe6) return false;
            __cpuidex(regs, 7, 0);
            constexpr unsigned mask = (1u << 16) | (1u << 30) | (1u << 31);
            return (static_cast<unsigned>(regs[1]) & mask) == mask && (regs[2] & (1 << 11));
#else
            return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                   __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni");
#endif
        };

#endif
        auto check_all_fp8_codes = [&](const char* label, CpuMoeMappedFp8::Dot dot_fn) {
            constexpr int kCols = 128;
            alignas(64) std::array<uint8_t, kCols> raw_row{};
            alignas(64) std::array<uint8_t, 132> packed_row{};
            alignas(64) std::array<float, kCols> unit{};
            const float one = 1.0f;
            for (bool blk : {false, true}) {
                for (int code = 0; code < 256; ++code) {
                    const float expected = codec_detail::fp8_value<DType::F8_E4M3>(static_cast<uint8_t>(code));
                    const uint32_t expected_bits = std::bit_cast<uint32_t>(expected);
                    for (int lane : {0, 7, 15, 127}) {
                        raw_row.fill(0x00);
                        raw_row[static_cast<size_t>(lane)] = static_cast<uint8_t>(code);
                        unit.fill(0.0f);
                        unit[static_cast<size_t>(lane)] = 1.0f;
                        const uint8_t* w = raw_row.data();
                        if (blk) {
                            std::copy_n(raw_row.data(), kCols, packed_row.data());
                            std::memcpy(packed_row.data() + kCols, &one, sizeof(float));
                            w = packed_row.data();
                        }
                        const float actual = dot_fn(w, blk ? nullptr : &one, unit.data(), kCols, blk);
                        const uint32_t actual_bits = std::bit_cast<uint32_t>(actual);
                        if (code == 0x80) {
                            // Accumulator starts at +0.0f, so (-0.0f) + (+0.0f) = +0.0f per IEEE 754.
                            check(actual == 0.0f && expected_bits == 0x80000000u,
                                  std::string(label) + " -0.0f mismatch");
                        } else {
                            check(actual_bits == expected_bits,
                                  std::string(label) + " bitwise mismatch for code=" + std::to_string(code) +
                                  " lane=" + std::to_string(lane) +
                                  " blk=" + std::to_string(blk ? 1 : 0));
                        }
                    }
                }
                // Extreme scale overflow protection: scale = 1e37f must stay finite and exact.
                raw_row.fill(0x00);
                raw_row[0] = 0x38;  // E4M3 +1.0f
                unit.fill(0.0f);
                unit[0] = 1.0f;
                const float huge_scale = 1e37f;
                const uint8_t* w = raw_row.data();
                if (blk) {
                    std::copy_n(raw_row.data(), kCols, packed_row.data());
                    std::memcpy(packed_row.data() + kCols, &huge_scale, sizeof(float));
                    w = packed_row.data();
                }
                const float huge = dot_fn(w, blk ? nullptr : &huge_scale, unit.data(), kCols, blk);
                check(std::isfinite(huge) && std::fabs(huge - huge_scale) <= huge_scale * 1e-6f,
                      std::string(label) + " extreme scale overflow");
            }
        };

        check_all_fp8_codes("Scalar FP8", cpu_moe_scalar_mapped_fp8_dot());
#if defined(__x86_64__) || defined(_M_X64)
        if (cpu_has_avx512()) {
            const auto d512 = cpu_moe_avx512_mapped_fp8_dot();
            check(d512 != nullptr, "AVX-512 FP8 dot available");
            check_all_fp8_codes("AVX-512 FP8", d512);

            auto rel_l2_vec = [](const std::vector<float>& a, const std::vector<float>& b) {
                double num = 0.0, den = 0.0;
                for (size_t idx = 0; idx < a.size(); ++idx) {
                    const double d = static_cast<double>(a[idx]) - static_cast<double>(b[idx]);
                    num += d * d;
                    den += static_cast<double>(b[idx]) * static_cast<double>(b[idx]);
                }
                return std::sqrt(num / std::max(den, 1e-30));
            };
            auto ref_glu = [](float g, float u, bool geglu, float gs, float us) {
                g *= gs;
                u *= us;
                if (geglu)
                    return (0.5f * g) * (1.0f + std::tanh(0.7978845608f * g * (1.0f + 0.044715f * g * g))) * u;
                return (g / (1.0f + std::exp(-g))) * u;
            };

            // Direct AVX-512 NT=5..8 tests for ChannelFp8 (both planar mmap and 132B block-packed),
            // exercising R=2 paired rows, odd R=1 tail rows, and inner streaming prefetch.
            {
                const auto fp8_gu = cpu_moe_avx512_mapped_fp8_gate_up_chunk();
                const auto fp8_dn = cpu_moe_avx512_mapped_fp8_down_chunk();
                check(fp8_gu != nullptr && fp8_dn != nullptr, "AVX-512 FP8 chunk kernels available");
                constexpr int kCols = 1152; // 9 FP8 blocks (1152B > 256B prefetch distance)
                constexpr int kMaxRows = 9; // test even (8) and odd (7) row slices with offset
                constexpr int kNBlocks = kCols / 128;
                constexpr size_t kBlkRowStride = static_cast<size_t>(kNBlocks) * 132u;
                struct Fp8Mat {
                    std::vector<uint8_t> planar;
                    std::vector<float> scales;
                    std::vector<uint8_t> packed;
                    std::vector<float> deq;
                };
                auto make_fp8_mat = [&](int nrows, uint32_t seed) -> Fp8Mat {
                    std::vector<uint8_t> planar(static_cast<size_t>(nrows) * kCols);
                    std::vector<float> scales(static_cast<size_t>(nrows));
                    std::vector<uint8_t> packed(static_cast<size_t>(nrows) * kBlkRowStride);
                    std::vector<float> deq(static_cast<size_t>(nrows) * kCols);
                    for (int r = 0; r < nrows; ++r) {
                        seed = seed * 1664525u + 1013904223u;
                        scales[static_cast<size_t>(r)] =
                            0.05f + 0.25f * static_cast<float>((seed >> 24) & 0x3fu) / 63.0f;
                        for (int c = 0; c < kCols; ++c) {
                            seed = seed * 1664525u + 1013904223u;
                            uint8_t b = static_cast<uint8_t>(seed >> 24);
                            if ((b & 0x7fu) == 0x7fu) b = 0x38;
                            planar[static_cast<size_t>(r) * kCols + static_cast<size_t>(c)] = b;
                            deq[static_cast<size_t>(r) * kCols + static_cast<size_t>(c)] =
                                codec_detail::fp8_value<DType::F8_E4M3>(b) * scales[static_cast<size_t>(r)];
                        }
                        for (int b = 0; b < kNBlocks; ++b) {
                            uint8_t* dst = packed.data() + static_cast<size_t>(r) * kBlkRowStride +
                                           static_cast<size_t>(b) * 132u;
                            std::memcpy(dst, planar.data() + static_cast<size_t>(r) * kCols +
                                             static_cast<size_t>(b) * 128u, 128u);
                            std::memcpy(dst + 128u, &scales[static_cast<size_t>(r)], sizeof(float));
                        }
                    }
                    return {std::move(planar), std::move(scales), std::move(packed), std::move(deq)};
                };
                auto [g_p, g_s, g_b, g_f] = make_fp8_mat(kMaxRows, 101u);
                auto [u_p, u_s, u_b, u_f] = make_fp8_mat(kMaxRows, 202u);
                auto [d_p, d_s, d_b, d_f] = make_fp8_mat(kMaxRows, 303u);
                std::vector<uint8_t> gu_p(g_p.size() + u_p.size());
                std::copy(g_p.begin(), g_p.end(), gu_p.begin());
                std::copy(u_p.begin(), u_p.end(), gu_p.begin() + static_cast<ptrdiff_t>(g_p.size()));
                std::vector<float> gu_s(g_s.size() + u_s.size());
                std::copy(g_s.begin(), g_s.end(), gu_s.begin());
                std::copy(u_s.begin(), u_s.end(), gu_s.begin() + static_cast<ptrdiff_t>(g_s.size()));
                std::vector<uint8_t> gu_b(g_b.size() + u_b.size());
                std::copy(g_b.begin(), g_b.end(), gu_b.begin());
                std::copy(u_b.begin(), u_b.end(), gu_b.begin() + static_cast<ptrdiff_t>(g_b.size()));

                std::array<std::vector<float>, 8> xs;
                std::array<const float*, 8> x_ptrs{};
                for (int t = 0; t < 8; ++t) {
                    xs[static_cast<size_t>(t)].resize(kCols);
                    for (int c = 0; c < kCols; ++c)
                        xs[static_cast<size_t>(t)][static_cast<size_t>(c)] =
                            static_cast<float>(((t * 53 + c * 17) % 251) - 125) / 128.0f;
                    x_ptrs[static_cast<size_t>(t)] = xs[static_cast<size_t>(t)].data();
                }
                constexpr float kGs = 0.875f, kUs = 1.125f;
                for (bool blk : {false, true}) {
                    for (bool fused : {false, true}) {
                        const int up_off = fused ? kMaxRows : 0;
                        const uint8_t* gp = blk ? (fused ? gu_b.data() : g_b.data()) : (fused ? gu_p.data() : g_p.data());
                        const float* gs = blk ? nullptr : (fused ? gu_s.data() : g_s.data());
                        const uint8_t* up = blk ? (fused ? gu_b.data() : u_b.data()) : (fused ? gu_p.data() : u_p.data());
                        const float* us = blk ? nullptr : (fused ? gu_s.data() : u_s.data());
                        const uint8_t* dp = blk ? d_b.data() : d_p.data();
                        const float* ds = blk ? nullptr : d_s.data();
                        for (int nt : {5, 6, 7, 8}) {
                            for (int row_end : {7, 8}) {
                                const bool geglu = (nt % 2 == 0);
                                std::vector<float> got_gu(static_cast<size_t>(nt) * row_end, 0.0f);
                                std::vector<float> ref_gu(static_cast<size_t>(nt) * row_end, 0.0f);
                                std::vector<float> got_dn(static_cast<size_t>(nt) * row_end, 0.0f);
                                std::vector<float> ref_dn(static_cast<size_t>(nt) * row_end, 0.0f);
                                std::array<float*, 8> gu_ptrs{}, dn_ptrs{};
                                for (int t = 0; t < nt; ++t) {
                                    gu_ptrs[static_cast<size_t>(t)] = got_gu.data() + static_cast<size_t>(t) * row_end;
                                    dn_ptrs[static_cast<size_t>(t)] = got_dn.data() + static_cast<size_t>(t) * row_end;
                                }
                                fp8_gu(gp, gs, up, us, x_ptrs.data(), kCols, nt, 0, row_end, up_off, geglu, kGs, kUs,
                                       gu_ptrs.data(), blk);
                                fp8_dn(dp, ds, x_ptrs.data(), kCols, nt, 0, row_end, dn_ptrs.data(), blk);
                                for (int t = 0; t < nt; ++t) {
                                    for (int r = 0; r < row_end; ++r) {
                                        double dg = 0.0, du = 0.0, dd = 0.0;
                                        for (int c = 0; c < kCols; ++c) {
                                            const double xv = xs[static_cast<size_t>(t)][static_cast<size_t>(c)];
                                            dg += g_f[static_cast<size_t>(r) * kCols + c] * xv;
                                            du += u_f[static_cast<size_t>(r) * kCols + c] * xv;
                                            dd += d_f[static_cast<size_t>(r) * kCols + c] * xv;
                                        }
                                        ref_gu[static_cast<size_t>(t) * row_end + r] =
                                            ref_glu(static_cast<float>(dg), static_cast<float>(du), geglu, kGs, kUs);
                                        ref_dn[static_cast<size_t>(t) * row_end + r] = static_cast<float>(dd);
                                    }
                                }
                                check(rel_l2_vec(got_gu, ref_gu) < 1e-5,
                                      "AVX-512 FP8 gate_up NT=" + std::to_string(nt) +
                                      " rows=" + std::to_string(row_end) + " blk=" + std::to_string(blk ? 1 : 0));
                                check(rel_l2_vec(got_dn, ref_dn) < 1e-5,
                                      "AVX-512 FP8 down NT=" + std::to_string(nt) +
                                      " rows=" + std::to_string(row_end) + " blk=" + std::to_string(blk ? 1 : 0));
                            }
                        }
                    }
                }
            }

#ifdef FUSIONRT_CPU_MOE_AVX512
            // Direct AVX-512 NT=5..8 tests for NVFP4 (both BlockLayout=true 36B fast perm_dup path
            // and BlockLayout=false planar mmap path), exercising R=2 paired rows, odd R=1 tail rows,
            // and inner streaming weight/scale prefetch (nb=18 > 16).
            {
                const auto blk_gu = cpu_moe_avx512_block_nvfp4_gate_up_chunk();
                const auto blk_dn = cpu_moe_avx512_block_nvfp4_down_chunk();
                const auto map_gu = cpu_moe_avx512_mapped_nvfp4_gate_up_chunk();
                const auto map_dn = cpu_moe_avx512_mapped_nvfp4_down_chunk();
                check(blk_gu && blk_dn && map_gu && map_dn, "AVX-512 NVFP4 chunk kernels available");
                constexpr int kCols = 1152; // 18 NVFP4 64-elem blocks (> 16 for weight & scale prefetch)
                constexpr int kNb = kCols / 64;
                constexpr int kMaxRows = 9;
                constexpr size_t kValStride = static_cast<size_t>(kCols / 2);
                constexpr size_t kSclStride = static_cast<size_t>(kCols / 16);
                constexpr size_t kBlkStride = static_cast<size_t>(kNb) * 36u;
                struct Nvfp4Mat {
                    std::vector<uint8_t> vals;
                    std::vector<uint8_t> scls;
                    std::vector<uint8_t> blks;
                    std::vector<float> deq;
                };
                auto make_nvfp4_mat = [&](int nrows, uint32_t seed) -> Nvfp4Mat {
                    std::vector<uint8_t> vals(static_cast<size_t>(nrows) * kValStride);
                    std::vector<uint8_t> scls(static_cast<size_t>(nrows) * kSclStride);
                    std::vector<uint8_t> blks(static_cast<size_t>(nrows) * kBlkStride);
                    std::vector<float> deq(static_cast<size_t>(nrows) * kCols);
                    for (int r = 0; r < nrows; ++r) {
                        for (size_t i = 0; i < kValStride; ++i) {
                            seed = seed * 1664525u + 1013904223u;
                            vals[static_cast<size_t>(r) * kValStride + i] = static_cast<uint8_t>(seed >> 24);
                        }
                        for (size_t i = 0; i < kSclStride; ++i) {
                            seed = seed * 1664525u + 1013904223u;
                            scls[static_cast<size_t>(r) * kSclStride + i] =
                                static_cast<uint8_t>(0x24u + ((seed >> 24) % 0x30u));
                        }
                        const uint8_t* rv = vals.data() + static_cast<size_t>(r) * kValStride;
                        const uint8_t* rs = scls.data() + static_cast<size_t>(r) * kSclStride;
                        for (int b = 0; b < kNb; ++b) {
                            uint8_t* dst = blks.data() + static_cast<size_t>(r) * kBlkStride +
                                           static_cast<size_t>(b) * 36u;
                            for (int g = 0; g < 4; ++g) {
                                dst[g] = rs[b * 4 + g];
                                const float sc = e4m3(dst[g]);
                                for (int i = 0; i < 8; ++i) {
                                    const unsigned shift = 4u * static_cast<unsigned>(i & 1);
                                    const uint8_t lo = (rv[b * 32 + g * 8 + i / 2] >> shift) & 15u;
                                    const uint8_t hi = (rv[b * 32 + g * 8 + 4 + i / 2] >> shift) & 15u;
                                    dst[4 + g * 8 + i] = static_cast<uint8_t>(lo | (hi << 4));
                                    deq[static_cast<size_t>(r) * kCols + static_cast<size_t>(b * 64 + g * 16 + i)] =
                                        e2m1(lo) * sc;
                                    deq[static_cast<size_t>(r) * kCols + static_cast<size_t>(b * 64 + g * 16 + 8 + i)] =
                                        e2m1(hi) * sc;
                                }
                            }
                        }
                    }
                    return {std::move(vals), std::move(scls), std::move(blks), std::move(deq)};
                };
                auto [g_v, g_s, g_b, g_f] = make_nvfp4_mat(kMaxRows, 401u);
                auto [u_v, u_s, u_b, u_f] = make_nvfp4_mat(kMaxRows, 502u);
                auto [d_v, d_s, d_b, d_f] = make_nvfp4_mat(kMaxRows, 603u);
                std::vector<uint8_t> gu_v(g_v.size() + u_v.size());
                std::copy(g_v.begin(), g_v.end(), gu_v.begin());
                std::copy(u_v.begin(), u_v.end(), gu_v.begin() + static_cast<ptrdiff_t>(g_v.size()));
                std::vector<uint8_t> gu_s(g_s.size() + u_s.size());
                std::copy(g_s.begin(), g_s.end(), gu_s.begin());
                std::copy(u_s.begin(), u_s.end(), gu_s.begin() + static_cast<ptrdiff_t>(g_s.size()));

                std::array<std::vector<CpuQ8Small>, 8> q8s;
                std::array<std::vector<float>, 8> x_deq;
                std::array<const CpuQ8Small*, 8> q8_ptrs{};
                for (int t = 0; t < 8; ++t) {
                    std::vector<float> xf(kCols);
                    for (int c = 0; c < kCols; ++c)
                        xf[static_cast<size_t>(c)] =
                            static_cast<float>(((t * 41 + c * 23) % 251) - 125) / 64.0f;
                    q8s[static_cast<size_t>(t)].resize(kCols / 32);
                    cpu_moe_quantize_q8_small(xf.data(), q8s[static_cast<size_t>(t)].data(), kCols);
                    q8_ptrs[static_cast<size_t>(t)] = q8s[static_cast<size_t>(t)].data();
                    x_deq[static_cast<size_t>(t)].resize(kCols);
                    for (int c = 0; c < kCols; ++c) {
                        const auto& blk = q8s[static_cast<size_t>(t)][static_cast<size_t>(c / 32)];
                        x_deq[static_cast<size_t>(t)][static_cast<size_t>(c)] =
                            static_cast<float>(blk.values[c % 32]) * blk.scale;
                    }
                }
                constexpr float kGGlob = 0.75f, kUGlob = 1.25f, kDGlob = 0.5f;
                constexpr float kGs = 0.875f, kUs = 1.125f;
                for (int nt : {5, 6, 7, 8}) {
                    for (int row_end : {7, 8}) {
                        const bool geglu = (nt % 2 == 1);
                        std::vector<float> got_bgu(static_cast<size_t>(nt) * row_end, 0.0f);
                        std::vector<float> got_bdn(static_cast<size_t>(nt) * row_end, 0.0f);
                        std::vector<float> got_mgu_sep(static_cast<size_t>(nt) * row_end, 0.0f);
                        std::vector<float> got_mgu_fus(static_cast<size_t>(nt) * row_end, 0.0f);
                        std::vector<float> got_mdn(static_cast<size_t>(nt) * row_end, 0.0f);
                        std::vector<float> ref_bgu(static_cast<size_t>(nt) * row_end, 0.0f);
                        std::vector<float> ref_bdn(static_cast<size_t>(nt) * row_end, 0.0f);
                        std::vector<float> ref_mgu(static_cast<size_t>(nt) * row_end, 0.0f);
                        std::vector<float> ref_mdn(static_cast<size_t>(nt) * row_end, 0.0f);
                        std::array<float*, 8> p_bgu{}, p_bdn{}, p_ms{}, p_mf{}, p_mdn{};
                        for (int t = 0; t < nt; ++t) {
                            const size_t off = static_cast<size_t>(t) * row_end;
                            p_bgu[static_cast<size_t>(t)] = got_bgu.data() + off;
                            p_bdn[static_cast<size_t>(t)] = got_bdn.data() + off;
                            p_ms[static_cast<size_t>(t)] = got_mgu_sep.data() + off;
                            p_mf[static_cast<size_t>(t)] = got_mgu_fus.data() + off;
                            p_mdn[static_cast<size_t>(t)] = got_mdn.data() + off;
                        }
                        blk_gu(g_b.data(), u_b.data(), q8_ptrs.data(), kCols, nt, 0, row_end, geglu, kGs, kUs, p_bgu.data());
                        blk_dn(d_b.data(), q8_ptrs.data(), kCols, nt, 0, row_end, p_bdn.data());
                        map_gu(g_v.data(), g_s.data(), kGGlob, u_v.data(), u_s.data(), kUGlob,
                               q8_ptrs.data(), kCols, nt, 0, row_end, 0, geglu, kGs, kUs, p_ms.data());
                        map_gu(gu_v.data(), gu_s.data(), kGGlob, gu_v.data(), gu_s.data(), kUGlob,
                               q8_ptrs.data(), kCols, nt, 0, row_end, kMaxRows, geglu, kGs, kUs, p_mf.data());
                        map_dn(d_v.data(), d_s.data(), kDGlob, q8_ptrs.data(), kCols, nt, 0, row_end, p_mdn.data());
                        for (int t = 0; t < nt; ++t) {
                            for (int r = 0; r < row_end; ++r) {
                                double dg = 0.0, du = 0.0, dd = 0.0;
                                for (int c = 0; c < kCols; ++c) {
                                    const double xv = x_deq[static_cast<size_t>(t)][static_cast<size_t>(c)];
                                    dg += g_f[static_cast<size_t>(r) * kCols + c] * xv;
                                    du += u_f[static_cast<size_t>(r) * kCols + c] * xv;
                                    dd += d_f[static_cast<size_t>(r) * kCols + c] * xv;
                                }
                                const size_t idx = static_cast<size_t>(t) * row_end + r;
                                ref_bgu[idx] = ref_glu(static_cast<float>(dg), static_cast<float>(du), geglu, kGs, kUs);
                                ref_bdn[idx] = static_cast<float>(dd);
                                ref_mgu[idx] = ref_glu(static_cast<float>(dg) * kGGlob,
                                                       static_cast<float>(du) * kUGlob, geglu, kGs, kUs);
                                ref_mdn[idx] = static_cast<float>(dd) * kDGlob;
                            }
                        }
                        check(rel_l2_vec(got_bgu, ref_bgu) < 1e-5,
                              "AVX-512 block NVFP4 gate_up NT=" + std::to_string(nt) + " rows=" + std::to_string(row_end));
                        check(rel_l2_vec(got_bdn, ref_bdn) < 1e-5,
                              "AVX-512 block NVFP4 down NT=" + std::to_string(nt) + " rows=" + std::to_string(row_end));
                        check(rel_l2_vec(got_mgu_sep, ref_mgu) < 1e-5,
                              "AVX-512 mapped NVFP4 gate_up sep NT=" + std::to_string(nt) + " rows=" + std::to_string(row_end));
                        check(rel_l2_vec(got_mgu_fus, ref_mgu) < 1e-5,
                              "AVX-512 mapped NVFP4 gate_up fused NT=" + std::to_string(nt) + " rows=" + std::to_string(row_end));
                        check(rel_l2_vec(got_mdn, ref_mdn) < 1e-5,
                              "AVX-512 mapped NVFP4 down NT=" + std::to_string(nt) + " rows=" + std::to_string(row_end));
                    }
                }
            }
#endif
        }
        if (cpu_has_avx2()) {
            const auto d2 = cpu_moe_avx2_mapped_fp8_dot();
            check(d2 != nullptr, "AVX2 FP8 dot available");
            check_all_fp8_codes("AVX2 FP8", d2);
        }

#endif
        {
            // Dual-layout + mixed pinned_l2 hit/miss consistency test for ChannelFp8.
            constexpr int64_t fp8_h = 256, fp8_i = 128;
            const auto make_fp8_raw = [&](int64_t r, int64_t c, uint32_t seed) {
                std::vector<uint8_t> w(static_cast<size_t>(r * c));
                std::vector<float> s(static_cast<size_t>(r));
                for (size_t idx = 0; idx < w.size(); ++idx) {
                    seed = seed * 1664525u + 1013904223u;
                    uint8_t b = static_cast<uint8_t>(seed >> 24);
                    if ((b & 0x7fu) == 0x7fu) b = 0x38;  // finite weights
                    w[idx] = b;
                }
                for (int64_t row = 0; row < r; ++row) {
                    seed = seed * 1664525u + 1013904223u;
                    s[static_cast<size_t>(row)] = 0.05f + 0.25f * static_cast<float>((seed >> 24) & 0x3fu) / 63.0f;
                }
                return std::pair{std::move(w), std::move(s)};
            };
            std::vector<RawTensor> fp8_tensors;
            const auto add_fp8_pair = [&](const std::string& base, int64_t r, int64_t c, uint32_t seed) {
                auto [w, s] = make_fp8_raw(r, c, seed);
                const std::string ws = "[" + std::to_string(r) + "," + std::to_string(c) + "]";
                const std::string ss = "[" + std::to_string(r) + ",1]";
                fp8_tensors.push_back({base + ".weight", "F8_E4M3", ws, std::move(w)});
                std::vector<uint8_t> sb(s.size() * sizeof(float));
                std::memcpy(sb.data(), s.data(), sb.size());
                fp8_tensors.push_back({base + ".weight_scale", "F32", ss, std::move(sb)});
            };
            for (int e = 0; e < 3; ++e) {
                const std::string ep = "fp8e." + std::to_string(e);
                add_fp8_pair(ep + ".gate", fp8_i, fp8_h, 100u + static_cast<uint32_t>(e) * 11u);
                add_fp8_pair(ep + ".up", fp8_i, fp8_h, 200u + static_cast<uint32_t>(e) * 13u);
                add_fp8_pair(ep + ".down", fp8_h, fp8_i, 300u + static_cast<uint32_t>(e) * 17u);
                add_fp8_pair(ep + ".gate_up", 2 * fp8_i, fp8_h, 400u + static_cast<uint32_t>(e) * 19u);
            }
            const std::string fp8_shard = "fp8-experts.safetensors";
            {
                std::string fh = "{";
                std::vector<uint8_t> fp;
                uint64_t foff = 0;
                for (size_t idx = 0; idx < fp8_tensors.size(); ++idx) {
                    const auto& t = fp8_tensors[idx];
                    if (idx) fh += ',';
                    fh += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":" + t.shape +
                          ",\"data_offsets\":[" + std::to_string(foff) + "," +
                          std::to_string(foff + t.bytes.size()) + "]}";
                    fp.insert(fp.end(), t.bytes.begin(), t.bytes.end());
                    foff += t.bytes.size();
                }
                fh += "}";
                while (fh.size() % 8) fh += ' ';
                std::ofstream out_shard(dir_path / fp8_shard, std::ios::binary);
                const uint64_t hlen = fh.size();
                out_shard.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
                out_shard.write(fh.data(), static_cast<std::streamsize>(fh.size()));
                out_shard.write(reinterpret_cast<const char*>(fp.data()), static_cast<std::streamsize>(fp.size()));
            }
            SafetensorsCheckpoint fp8_ckpt;
            std::string fp8_err;
            check(fp8_ckpt.load((dir_path / fp8_shard).string(), &fp8_err), "load ChannelFp8 test shard");
            CpuWorkers fp8_workers(2);
            for (bool fused : {false, true}) {
                ExpertStore::EncodedPlanes planes;
                for (int e = 0; e < 3; ++e) {
                    const std::string ep = "fp8e." + std::to_string(e);
                    if (fused) {
                        planes[0].push_back(map_channel_fp8(fp8_ckpt, ep + ".gate_up.weight", 2 * fp8_i, fp8_h));
                    } else {
                        planes[0].push_back(map_channel_fp8(fp8_ckpt, ep + ".gate.weight", fp8_i, fp8_h));
                        planes[1].push_back(map_channel_fp8(fp8_ckpt, ep + ".up.weight", fp8_i, fp8_h));
                    }
                    planes[2].push_back(map_channel_fp8(fp8_ckpt, ep + ".down.weight", fp8_h, fp8_i));
                }
                const ExpertStore bank(std::move(planes));
                check(bank.mapped_layout() == MappedWeightLayout::ChannelFp8, "ChannelFp8 ExpertStore layout");
                const size_t expected_g = channel_fp8_planar_bytes(fused ? 2 * fp8_i : fp8_i, fp8_h);
                const size_t expected_u = fused ? 0u : channel_fp8_planar_bytes(fp8_i, fp8_h);
                const size_t expected_d = channel_fp8_planar_bytes(fp8_h, fp8_i);
                check(bank.expert_bytes(0) == expected_g && bank.expert_bytes(1) == expected_u &&
                      bank.expert_bytes(2) == expected_d &&
                      (expected_g % 128u) == 0 && (expected_u % 128u) == 0 && (expected_d % 128u) == 0,
                      "ChannelFp8 ExpertStore planar sizes are 128B aligned");
                check(!bank.cpu_mapped_fp8(CpuMoeMode::Scalar), "Scalar mode disables mapped FP8");
                const auto fp8_f32 = bank.cpu_mapped_fp8(CpuMoeMode::ParallelF32);
                const auto fp8_q8 = bank.cpu_mapped_fp8(CpuMoeMode::ParallelQ8_1);
                check(static_cast<bool>(fp8_f32) && static_cast<bool>(fp8_q8),
                      "ParallelF32 and ParallelQ8_1 enable mapped FP8");

                // Pack expert 1 into planar ChannelFp8 pinned_l2 format and verify DirectMappedReader parity.
                DirectMappedReader fp8_reader;
                DirectMappedReader::ThreadScratch fp8_scratch;
                const auto pack_matrix = [&](const MappedQuantizedMatrix& m) {
                    const auto src = m.source();
                    std::vector<uint8_t> buf(src.size(), 0xaau);
                    std::vector<uint8_t> direct(src.size(), 0x55u);
                    src.pack(buf.data(), 0, buf.size());
                    (void)fp8_reader.pack_source_or_fallback(src, direct.data(), 0, src.size(), fp8_scratch);
                    check(direct == buf, "ChannelFp8 planar DirectMappedReader matches pack()");
                    const size_t vb = static_cast<size_t>(m.desc.shape[0] * m.desc.shape[1]);
                    const size_t sb = static_cast<size_t>(m.desc.shape[0]) * sizeof(float);
                    check(std::memcmp(buf.data(), m.values.bytes().data(), vb) == 0 &&
                          std::memcmp(buf.data() + vb, m.block_scales.bytes().data(), sb) == 0 &&
                          std::all_of(buf.begin() + static_cast<ptrdiff_t>(vb + sb), buf.end(),
                                      [](uint8_t b) { return b == 0; }),
                          "ChannelFp8 planar slab bytes and zero pad");
                    return buf;
                };
                // Generic 132B/128-elem block-packed reference slabs for Scalar fallback parity check.
                const auto pack_generic_132 = [&](const MappedQuantizedMatrix& m) {
                    const int64_t r = m.desc.shape[0];
                    const int64_t c = m.desc.shape[1];
                    const int64_t nb = c / 128;
                    const size_t row_bytes = static_cast<size_t>(nb) * 132u;
                    std::vector<uint8_t> buf(static_cast<size_t>(r) * row_bytes);
                    const uint8_t* v = m.values.bytes().data();
                    const uint8_t* s = m.block_scales.bytes().data();
                    for (int64_t row = 0; row < r; ++row) {
                        for (int64_t b = 0; b < nb; ++b) {
                            uint8_t* dst = buf.data() + static_cast<size_t>(row) * row_bytes + static_cast<size_t>(b) * 132u;
                            std::memcpy(dst, v + static_cast<size_t>(row * c + b * 128), 128u);
                            std::memcpy(dst + 128u, s + static_cast<size_t>(row) * sizeof(float), sizeof(float));
                        }
                    }
                    return buf;
                };
                const auto e1_g = pack_matrix(bank.mapped_expert(0, 1));
                const auto e1_u = fused ? std::vector<uint8_t>{} : pack_matrix(bank.mapped_expert(1, 1));
                const auto e1_d = pack_matrix(bank.mapped_expert(2, 1));
                const int32_t e2l2[3] = {-1, 0, -1};  // expert 1 pinned_l2 hit, expert 2 mmap miss
                const uint8_t* g_slabs[1] = {e1_g.data()};
                const uint8_t* u_slabs[1] = {fused ? nullptr : e1_u.data()};
                const uint8_t* d_slabs[1] = {e1_d.data()};
                const CpuMoeL2Slabs mixed_l2{
                    1, e1_g.size(), e1_u.size(), e1_d.size(),
                    g_slabs, fused ? std::span<const uint8_t* const>{} : std::span<const uint8_t* const>(u_slabs, 1),
                    d_slabs, e2l2, 3};

                const auto ref_g1 = pack_generic_132(bank.mapped_expert(0, 1));
                const auto ref_g2 = pack_generic_132(bank.mapped_expert(0, 2));
                const auto ref_u1 = fused ? std::vector<uint8_t>{} : pack_generic_132(bank.mapped_expert(1, 1));
                const auto ref_u2 = fused ? std::vector<uint8_t>{} : pack_generic_132(bank.mapped_expert(1, 2));
                const auto ref_d1 = pack_generic_132(bank.mapped_expert(2, 1));
                const auto ref_d2 = pack_generic_132(bank.mapped_expert(2, 2));
                const int32_t ref_e2l2[3] = {-1, 0, 1};
                const uint8_t* ref_g_slabs[2] = {ref_g1.data(), ref_g2.data()};
                const uint8_t* ref_u_slabs[2] = {fused ? nullptr : ref_u1.data(), fused ? nullptr : ref_u2.data()};
                const uint8_t* ref_d_slabs[2] = {ref_d1.data(), ref_d2.data()};
                const CpuMoeL2Slabs ref_l2{
                    1, ref_g1.size(), ref_u1.size(), ref_d1.size(),
                    ref_g_slabs, fused ? std::span<const uint8_t* const>{} : std::span<const uint8_t* const>(ref_u_slabs, 2),
                    ref_d_slabs, ref_e2l2, 3};

                const int32_t residents[3] = {0, -1, -1};
                const float g_proj[3] = {1.0f, 0.75f, 1.25f};
                const float u_proj[3] = {1.0f, 0.5f, 0.875f};
                for (int m_rows : {1, 2, 3, 5, 8, 11}) {
                    constexpr int kTopK = 2;
                    std::vector<int32_t> rids(static_cast<size_t>(m_rows * kTopK));
                    std::vector<float> rwts(static_cast<size_t>(m_rows * kTopK));
                    std::vector<float> xin(static_cast<size_t>(m_rows * fp8_h));
                    for (int r = 0; r < m_rows; ++r) {
                        rids[static_cast<size_t>(r * kTopK)] = (r % 2 == 0) ? 1 : 2;
                        rids[static_cast<size_t>(r * kTopK + 1)] = (r % 3 == 0) ? 0 : (r % 2 == 0 ? 2 : 1);
                        rwts[static_cast<size_t>(r * kTopK)] = 0.6f + 0.05f * static_cast<float>(r % 4);
                        rwts[static_cast<size_t>(r * kTopK + 1)] = 0.35f;
                        for (int c = 0; c < fp8_h; ++c)
                            xin[static_cast<size_t>(r * fp8_h + c)] =
                                static_cast<float>(((r * 37 + c * 19) % 251) - 125) / 128.0f;
                    }
                    CpuMoeWorkspace ws_ref, ws_stage, ws_mmap, ws_mixed;
                    CpuMoeL2Slabs stage_slabs;
                    bank.stage_cold(&fp8_workers, ws_stage, rids, 1, residents, {}, stage_slabs);
                    if (stage_slabs.expert_to_l2_slot && stage_slabs.expert_to_l2_slot[1] >= 0) {
                        const auto s1 = static_cast<size_t>(stage_slabs.expert_to_l2_slot[1]);
                        check(stage_slabs.unit_gate == e1_g.size() &&
                              stage_slabs.unit_down == e1_d.size() &&
                              std::memcmp(stage_slabs.gate_slabs[s1], e1_g.data(), e1_g.size()) == 0 &&
                              std::memcmp(stage_slabs.down_slabs[s1], e1_d.data(), e1_d.size()) == 0,
                              "ExpertStore::stage_cold packs planar ChannelFp8 slabs");
                    }
                    std::vector<float> out_ref(xin.size(), 0.0f), out_staged(xin.size(), 0.0f),
                        out_mmap(xin.size(), 0.0f), out_mixed(xin.size(), 0.0f);
                    const bool use_geglu = (m_rows % 2 == 0);
                    const int c_ref = cpu_moe_accumulate_layer(
                        nullptr, ws_ref, bank.plane(0), bank.plane(1), bank.plane(2),
                        rids.data(), rwts.data(), 1, 0, m_rows, kTopK, xin.data(), out_ref.data(),
                        CpuMoeMode::Scalar, use_geglu, g_proj, u_proj, residents, nullptr, nullptr, {}, &ref_l2);
                    const int c_staged = cpu_moe_accumulate_layer(
                        &fp8_workers, ws_stage, bank.plane(0), bank.plane(1), bank.plane(2),
                        rids.data(), rwts.data(), 1, 0, m_rows, kTopK, xin.data(), out_staged.data(),
                        CpuMoeMode::ParallelF32, use_geglu, g_proj, u_proj, residents, nullptr, nullptr, {}, &stage_slabs, {}, {}, fp8_f32);
                    const int c_mmap = cpu_moe_accumulate_layer(
                        &fp8_workers, ws_mmap, bank.plane(0), bank.plane(1), bank.plane(2),
                        rids.data(), rwts.data(), 1, 0, m_rows, kTopK, xin.data(), out_mmap.data(),
                        CpuMoeMode::ParallelF32, use_geglu, g_proj, u_proj, residents, nullptr, nullptr, {}, nullptr, {}, {}, fp8_f32);
                    const int c_mixed = cpu_moe_accumulate_layer(
                        &fp8_workers, ws_mixed, bank.plane(0), bank.plane(1), bank.plane(2),
                        rids.data(), rwts.data(), 1, 0, m_rows, kTopK, xin.data(), out_mixed.data(),
                        CpuMoeMode::ParallelQ8_1, use_geglu, g_proj, u_proj, residents, nullptr, nullptr, {}, &mixed_l2, {}, {}, fp8_q8);
                    check(c_ref == c_staged && c_ref == c_mmap && c_ref == c_mixed,
                          "ChannelFp8 cold route counts match");
                    check(ws_mmap.expert_staging.data.empty() && ws_mixed.expert_staging.data.empty(),
                          "zero-copy ChannelFp8 never allocates expert staging");
                    auto rel_l2 = [&](const std::vector<float>& a, const std::vector<float>& b) {
                        double num = 0.0, den = 0.0;
                        for (size_t idx = 0; idx < a.size(); ++idx) {
                            const double d = static_cast<double>(a[idx]) - static_cast<double>(b[idx]);
                            num += d * d;
                            den += static_cast<double>(b[idx]) * static_cast<double>(b[idx]);
                        }
                        return std::sqrt(num / std::max(den, 1e-30));
                    };
                    check(rel_l2(out_staged, out_ref) < 1e-5, "ChannelFp8 staged planar rel_l2 < 1e-5");
                    check(rel_l2(out_mmap, out_ref) < 1e-5, "ChannelFp8 mmap rel_l2 < 1e-5");
                    check(rel_l2(out_mixed, out_ref) < 1e-5, "ChannelFp8 mixed pinned_l2 rel_l2 < 1e-5");
                    const CpuMoeMappedFp8 portable{fp8_f32.gate, fp8_f32.up, fp8_f32.down,
                                                   cpu_moe_scalar_mapped_fp8_dot()};
                    std::fill(out_mixed.begin(), out_mixed.end(), 0.0f);
                    const int c_portable = cpu_moe_accumulate_layer(
                        &fp8_workers, ws_mixed, bank.plane(0), bank.plane(1), bank.plane(2),
                        rids.data(), rwts.data(), 1, 0, m_rows, kTopK, xin.data(), out_mixed.data(),
                        CpuMoeMode::ParallelF32, use_geglu, g_proj, u_proj, residents, nullptr, nullptr, {}, &mixed_l2, {}, {}, portable);
                    check(c_portable == c_ref && rel_l2(out_mixed, out_ref) < 1e-5,
                          "Portable ChannelFp8 dot preserves planar L2 and mmap layouts");
                }
            }
        }
    }
    const auto triplets = find_nvfp4_triplets(checkpoint);
    check(triplets.size() == 3, "expected ordinary, packed and sharded NVFP4 triplets");
    const auto& triplet = triplets[0];
    const auto& compressed = triplets[1];
    const auto& shard = triplets[2];
    check(shard.global_scale == "table.weight_scale_2", "NVFP4 shard uses the table scale");
    const auto compact_up = map_nvfp4_triplet(checkpoint, compressed, Nvfp4ScaleStorage::PerProjection);
    check(compressed.weight == packed_prefix + ".weight_packed" && compressed.global_is_inverse &&
              compact_up.global == 1.f / inverse, "packed NVFP4 uses inverse global scale");
    check(triplet.prefix == prefix, "triplet prefix");
    check(triplet.weight == prefix + ".weight", "triplet weight name");
    check(triplet.scale == prefix + ".weight_scale", "triplet block scale name");
    check(triplet.global_scale == prefix + ".weight_scale_2", "triplet global scale name");
    check(!triplet.global_is_inverse, "weight_scale_2 is a direct multiplier");
    check(triplet.input_scale.empty(), "no activation scale was stored");
    check(triplet.rows == rows && triplet.cols == cols, "triplet geometry");

    // Reference dequantization must match E2M1 * E4M3 block scale * F32 global scale.
    const auto decoded = decode_nvfp4_triplet_to_f32(checkpoint, triplet);
    check(decoded.desc.dtype == DType::F32 && decoded.desc.ndim == 2 &&
              decoded.desc.shape[0] == rows && decoded.desc.shape[1] == cols, "decoded tensor geometry");
    const int64_t blocks = cols / 16;
    double max_abs = 0.0;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < blocks; ++b) {
            const float scale = e4m3(scale_bytes[r * blocks + b]) * global;
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = nibbles[r * (cols / 2) + b * 8 + j / 2];
                const float expected = e2m1((byte >> (4 * (j % 2))) & 15u) * scale;
                const float actual = decoded.data<float>()[r * cols + b * 16 + j];
                max_abs = std::max(max_abs, std::fabs(static_cast<double>(actual) - expected));
            }
        }
    }
    check(max_abs < 1e-6, "reference dequantization mismatch (max_abs=" + std::to_string(max_abs) + ")");

    // The runtime adoption keeps packed U8 nibbles, E4M3 block scales and the F32
    // global scale instead of expanding the expert to FP32.
    {
        Qwen4PleConfig cfg;
        cfg.row_count = 2 * rows;
        cfg.head_dim = cols;
        cfg.ngram_size = 2;
        cfg.heads_per_ngram = 2;
        cfg.layer_multipliers = {1, 0};
        cfg.head_offsets = {0, rows};
        cfg.head_vocab_sizes = {rows, rows};
        cfg.scale = global;
        cfg.format = NgramRowFormat::NVFP4;
        for (int i = 0; i < 2; ++i) {
            io::SsdPagerConfig::FileSegment segment{shard_name, 0, static_cast<uint64_t>(i * rows), rows};
            segment.packed_rows = std::make_shared<const MappedQuantizedMatrix>(
                map_nvfp4_triplet(checkpoint, shard, Nvfp4ScaleStorage::PerProjection));
            cfg.segments.push_back(std::move(segment));
        }
        Qwen4PleTable table(cfg);
        const std::array<int32_t, 4> tokens{rows - 1, 0, 7, 0};
        std::vector<float> values(tokens.size() * cfg.output_dim());
        table.prefetch_tokens(tokens, {});
        table.lookup_tokens(tokens, {}, values.data());
        for (size_t i = 0; i < tokens.size(); ++i)
            for (int head = 0; head < 2; ++head)
                for (int col = 0; col < cols; ++col)
                    check(values[(i * 2 + head) * cols + col] == decoded.data<float>()[tokens[i] * cols + col],
                          "NVFP4 PLE must decode the requested row with its shared scale");
    }
    const auto runtime = pack_nvfp4_triplet_host(checkpoint, triplet);
    check(runtime.desc.dtype == DType::NVFP4_SCALED, "a non-unit global scale selects NVFP4_SCALED");
    check(runtime.desc.numel() == rows * cols, "runtime tensor keeps every weight");
    check(runtime.storage.size() == static_cast<size_t>(rows * cols / 64) * 40, "runtime block size");
    const auto mapped = map_nvfp4_triplet(checkpoint, triplet);
    check(mapped.values.is_file_backed() && mapped.block_scales.is_file_backed(),
          "deferred encoding retains both original mappings");
    check(mapped.desc.data == nullptr, "the mapped matrix must not materialize its runtime layout");
    const auto source = mapped.source();
    const size_t split_at = 2 * source.block_bytes;
    std::vector<uint8_t> split(source.size(), 0xff);
    source.pack(split.data() + split_at, split_at, split.size() - split_at);
    source.pack(split.data(), 0, split_at);
    check(split == runtime.storage, "out-of-order block slices must match eager packing");
    for (int64_t i = 0; i < rows * cols; ++i) {
        const float value = WeightCodec<DType::NVFP4_SCALED>::value(
            split.data() + (i / 64) * source.block_bytes, static_cast<int>(i % 64));
        check(value == decoded.data<float>()[i], "runtime blocks must decode to the independent FP32 reference");
    }
    {
        const auto compact = map_nvfp4_triplet(checkpoint, triplet, Nvfp4ScaleStorage::PerProjection);
        const auto compact_source = compact.source();
        std::vector<uint8_t> compact_blocks(compact_source.size());
        compact_source.pack(compact_blocks.data(), 0, compact_blocks.size());
        check(compact.desc.dtype == DType::NVFP4 && compact.global == global, "compact expert has one projection scale");
        for (int64_t i = 0; i < rows * cols; ++i) {
            const float value = WeightCodec<DType::NVFP4>::value(
                compact_blocks.data() + (i / 64) * compact_source.block_bytes, static_cast<int>(i % 64));
            check(value * compact.global == decoded.data<float>()[i], "sidecar scale preserves the reference weights");
        }
    }
    {
        ExpertStore::EncodedPlanes planes;
        planes[0] = {mapped, mapped};
        planes[2] = {mapped, mapped};
        const ExpertStore bank(std::move(planes));
        const int32_t routes[] = {1, 0, 1};
        const int32_t residents[] = {0, -1};
        CpuMoeWorkspace workspace;
        CpuMoeL2Slabs slabs;
        bank.stage_cold(nullptr, workspace, routes, 1, residents, {}, slabs);
        check(slabs.expert_to_l2_slot[0] == -1 && slabs.expert_to_l2_slot[1] == 0,
              "only the distinct cold expert occupies CPU staging");
        check(slabs.gate_slabs.size() == 1 && slabs.down_slabs.size() == 1 &&
              std::memcmp(slabs.gate_slabs[0], split.data(), split.size()) == 0,
              "CPU staging uses the same packed blocks as GPU uploads");
    }
    if (const auto dot = cpu_moe_mapped_nvfp4_dot(CpuMoeMode::ParallelQ8_1)) {
        std::array<float, 3 * cols> input;
        for (size_t i = 0; i < input.size(); ++i)
            input[i] = (i % 32 == 0 ? 127 : static_cast<int>((i * 17) % 255) - 127) / 64.f;
        std::array<CpuQ8Small, cols / 32> q8;
        cpu_moe_quantize_q8_small(input.data(), q8.data(), cols);
        const auto legacy_dot = cpu_moe_basis_q8_dot(runtime.desc.dtype);
        check(legacy_dot != nullptr, "runtime NVFP4 integer dot is available");
        for (int64_t row = 0; row < rows; ++row) {
            const float actual = dot(mapped.values.bytes().data() + row * (cols / 2),
                mapped.block_scales.bytes().data() + row * (cols / 16), mapped.global, q8.data(), cols);
            const float legacy = legacy_dot(runtime.bytes().data() + row * row_nbytes(runtime.desc.dtype, cols),
                                            q8.data(), cols);
            float reference = 0.f;
            for (int64_t i = 0; i < cols; ++i) reference += decoded.data<float>()[row * cols + i] * input[i];
            check(std::fabs(actual - legacy) < 1e-5f, "mapped GEMV matches the packed Q8 dot");
            check(std::fabs(actual - reference) < 1e-5f, "mapped GEMV matches the FP32 reference");
        }
        if (const auto batched = cpu_moe_mapped_nvfp4_rows(CpuMoeMode::ParallelQ8_1)) {
            std::array<std::array<CpuQ8Small, cols / 32>, 4> q8_rows{};
            std::array<const CpuQ8Small*, 4> ptrs{};
            for (int m = 0; m < 4; ++m) {
                std::array<float, cols> row_in{};
                for (int64_t i = 0; i < cols; ++i)
                    row_in[i] = input[(static_cast<size_t>(m) * 19 + static_cast<size_t>(i)) % input.size()] * (1.f + 0.1f * m);
                cpu_moe_quantize_q8_small(row_in.data(), q8_rows[m].data(), cols);
                ptrs[m] = q8_rows[m].data();
            }
            for (int count = 1; count <= 4; ++count) {
                for (int64_t row = 0; row < rows; ++row) {
                    std::array<float, 4> got{};
                    batched(mapped.values.bytes().data() + row * (cols / 2),
                            mapped.block_scales.bytes().data() + row * (cols / 16),
                            mapped.global, ptrs.data(), cols, count, got.data());
                    for (int m = 0; m < count; ++m) {
                        const float want = dot(mapped.values.bytes().data() + row * (cols / 2),
                            mapped.block_scales.bytes().data() + row * (cols / 16),
                            mapped.global, ptrs[m], cols);
                        check(std::fabs(got[m] - want) < 1e-5f, "batched mapped NVFP4 rows match scalar dot");
                    }
                }
            }
        }

        constexpr int64_t hidden = cols, intermediate = cols / 2;
        const auto slice_projection = [](MappedQuantizedMatrix m, int64_t start, int64_t count,
                                         int64_t height, int64_t width) {
            m.values = m.values.slice_dim0(start, count);
            m.block_scales = m.block_scales.slice_dim0(start, count);
            m.desc = Tensor::make_contiguous({height, width}, m.desc.dtype, Backend::CPU);
            return m;
        };
        const int32_t routes[] = {1, 0, 2, 1, 1, 0};
        const int32_t residents[] = {0, -1, -1}, streamed[] = {-1, -1, 0};
        const float proj[] = {global, global, global};
        CpuWorkers workers(2);
        for (bool fused : {false, true}) {
            const auto matrix = fused ? mapped : map_nvfp4_triplet(checkpoint, triplet, Nvfp4ScaleStorage::PerProjection);
            const auto down = slice_projection(matrix, 0, intermediate, hidden, intermediate);
            auto gate = fused ? matrix : slice_projection(matrix, 0, intermediate, intermediate, hidden);
            ExpertStore::EncodedPlanes planes;
            planes[0] = {gate, gate, gate};
            if (!fused) {
                auto up = slice_projection(matrix, intermediate, intermediate, intermediate, hidden);
                planes[1] = {up, up, up};
            }
            planes[2] = {down, down, down};
            const ExpertStore bank(std::move(planes));
            const auto direct = bank.cpu_mapped_nvfp4(CpuMoeMode::ParallelQ8_1);
            check(static_cast<bool>(direct), "complete ModelOpt bank exposes mmap expert views");
            check(!bank.cpu_mapped_nvfp4(CpuMoeMode::ParallelF32), "FP32 mode keeps the staged fallback");
            const float* scale = fused ? nullptr : proj;
            const float weight = fused ? 0.25f : 0.25f * global;
            const float weights[] = {weight, weight, weight, weight, weight, weight};
            CpuMoeWorkspace staging, zero_copy;
            for (int n : {1, 3}) {
                CpuMoeL2Slabs slabs;
                bank.stage_cold(&workers, staging, {routes, static_cast<size_t>(2 * n)}, 1, residents, streamed, slabs);
                std::array<float, input.size()> before{}, after{};
                const auto run = [&](auto& workspace, auto& out, const CpuMoeL2Slabs* packed_slabs,
                                     const CpuMoeMappedNvfp4& views) {
                    return cpu_moe_accumulate_layer(&workers, workspace, bank.plane(0), bank.plane(1), bank.plane(2),
                        routes, weights, 1, 0, n, 2, input.data(), out.data(), CpuMoeMode::ParallelQ8_1, true,
                        scale, scale, residents, nullptr, nullptr, streamed, packed_slabs, views);
                };
                const int expected = n == 1 ? 1 : 3;
                check(run(staging, before, &slabs, {}) == expected && run(zero_copy, after, nullptr, direct) == expected,
                      "mapped MoE skips resident and offloaded routes");
                check(zero_copy.expert_staging.data.empty(), "mapped MoE never materializes a weight slab");
                if (n == 3 && direct.rows && direct.down_chunk) {
                    std::array<float, 6 * hidden> ranks;
                    ranks.fill(-123.f);
                    CpuMoeWorkspace ordered;
                    const auto emit_ranks = [&](std::span<float> dst) {
                        return cpu_moe_accumulate_layer(&workers, ordered, bank.plane(0), bank.plane(1), bank.plane(2),
                            routes, weights, 1, 0, n, 2, input.data(), nullptr, CpuMoeMode::ParallelQ8_1, true,
                            scale, scale, residents, nullptr, nullptr, streamed, nullptr, direct, dst);
                    };
                    bool rejected = false;
                    try { emit_ranks(std::span<float>(ranks).first(ranks.size() - 1)); }
                    catch (const std::invalid_argument&) { rejected = true; }
                    check(rejected, "reject undersized rank output before dispatch");
                    check(emit_ranks(ranks) == expected && ordered.down_dots.empty(), "emit ranks without staging");
                    auto reference = ranks;
                    reference.fill(-123.f);
                    for (size_t j = 0; j < zero_copy.jobs.size(); ++j)
                        std::copy_n(zero_copy.down_dots.data() + j * hidden, hidden,
                                    reference.data() + zero_copy.jobs[j].row * hidden);
                    check(std::memcmp(ranks.data(), reference.data(), ranks.size() * sizeof(float)) == 0,
                          "direct ranks preserve projection bits and leave skipped positions intact");
                }
                for (int i = 0; i < n * hidden; ++i)
                    check(std::fabs(after[i] - before[i]) <= 1e-5f * std::max(1.f, std::fabs(before[i])),
                          "mapped MoE matches packed gate/up/down and route reduction");
            }
            if (direct.gate_up_chunk && direct.down_chunk) {
                constexpr int tail_rows = 40, top_k = 3, cold_routes = tail_rows * 2;
                std::vector<int32_t> tail_routes(tail_rows * top_k);
                std::vector<float> tail_weights(tail_rows * top_k);
                std::vector<float> tail_input(tail_rows * hidden);
                for (int i = 0; i < tail_rows; ++i) {
                    tail_routes[top_k * i] = 1 + i % 2;
                    tail_routes[top_k * i + 1] = 2 - i % 2;
                    tail_routes[top_k * i + 2] = 0;
                    tail_weights[top_k * i] = weight;
                    tail_weights[top_k * i + 1] = weight * (0.5f + 0.125f * static_cast<float>(i % 5));
                    tail_weights[top_k * i + 2] = weight * 0.25f;
                    for (int j = 0; j < hidden; ++j)
                        tail_input[static_cast<size_t>(i) * hidden + j] = input[(static_cast<size_t>(i) * 13 + j) % input.size()];
                }
                std::vector<float> striped(tail_input.size()), pipelined(tail_input.size());
                const auto run_tail = [&](CpuWorkers* pool, CpuMoeWorkspace& work, std::vector<float>& out) {
                    return cpu_moe_accumulate_layer(pool, work, bank.plane(0), bank.plane(1), bank.plane(2),
                        tail_routes.data(), tail_weights.data(), 1, 0, tail_rows, top_k, tail_input.data(),
                        out.data(), CpuMoeMode::ParallelQ8_1, true, scale, scale, residents, nullptr, nullptr,
                        {}, nullptr, direct);
                };
                CpuMoeWorkspace striped_work, pipelined_work;
                check(run_tail(nullptr, striped_work, striped) == cold_routes &&
                      run_tail(&workers, pipelined_work, pipelined) == cold_routes,
                      "40-row mapped prefill keeps all 80 cold routes");
                check(pipelined_work.down_dots.size() == static_cast<size_t>(cold_routes * hidden),
                      "short mapped prefill pipelines whole expert tiles");
                check(std::memcmp(striped.data(), pipelined.data(), striped.size() * sizeof(float)) == 0,
                      "pipelined mapped prefill preserves the striped reference bit for bit");
                if (direct.rows) {
                    constexpr int tile_rows = 8;
                    static_assert(tail_rows % tile_rows == 0);
                    std::vector<float> wide(tail_rows * top_k * hidden, -123.f);
                    auto tiled = wide;
                    CpuMoeWorkspace work;
                    const auto project = [&](int first, int count, std::vector<float>& out) {
                        const auto offset = static_cast<size_t>(first) * top_k;
                        auto ranks = std::span<float>(out).subspan(offset * hidden,
                            static_cast<size_t>(count) * top_k * hidden);
                        return cpu_moe_accumulate_layer(&workers, work, bank.plane(0), bank.plane(1), bank.plane(2),
                            tail_routes.data() + offset, tail_weights.data() + offset, 1, 0, count, top_k,
                            tail_input.data() + static_cast<size_t>(first) * hidden, nullptr, CpuMoeMode::ParallelQ8_1,
                            true, scale, scale, residents, nullptr, nullptr, {}, nullptr, direct, ranks);
                    };
                    check(project(0, tail_rows, wide) == cold_routes, "grouped ranks preserve all cold routes");
                    for (int first = 0; first < tail_rows; first += tile_rows)
                        check(project(first, tile_rows, tiled) == tile_rows * 2, "unexpected per-tile cold count");
                    check(std::memcmp(wide.data(), tiled.data(), wide.size() * sizeof(float)) == 0,
                          "grouped mapped rank projections differ from independent short tiles");
                }
            }
        }
    }
    {
        auto owner = std::make_shared<const HostTensor>(mapped.values);
        const auto bytes = owner->payload();
        io::SsdPagerConfig config;
        config.row_count = rows;
        config.row_bytes = cols / 2;
        config.ram_budget_bytes = config.row_bytes;
        config.segments.push_back({(dir_path / "not-a-file").string(), 0, 0, rows,
                                   {std::move(owner), bytes.data()}, bytes.size()});
        io::SsdPager pager(config);
        const uint64_t ids[] = {2, 0};
        std::vector<uint8_t> fetched(2 * config.row_bytes);
        pager.fetch_rows(ids, fetched.data());
        check(std::memcmp(fetched.data(), bytes.data() + 2 * config.row_bytes, config.row_bytes) == 0 &&
              std::memcmp(fetched.data() + config.row_bytes, bytes.data(), config.row_bytes) == 0,
              "row pager uses the retained mapping without opening a separate file");
    }
    const uint8_t* out = runtime.storage.data();
    for (int group = 0; group < 4; ++group) check(out[group] == scale_bytes[group], "runtime block scale bytes");
    for (int group = 0; group < 4; ++group) {
        for (int i = 0; i < 8; ++i) {
            const unsigned shift = 4 * (i % 2);
            const uint8_t low = (nibbles[group * 8 + i / 2] >> shift) & 15u;
            const uint8_t high = (nibbles[group * 8 + 4 + i / 2] >> shift) & 15u;
            check(out[4 + group * 8 + i] == static_cast<uint8_t>(low | (high << 4)), "runtime nibble order");
        }
    }
    float stored_global = 0.0f;
    std::memcpy(&stored_global, out + 36, sizeof(stored_global));
    check(stored_global == global, "runtime global scale");
    auto plain = triplet;
    plain.global_scale.clear();
    check(pack_nvfp4_triplet_host(checkpoint, plain).desc.dtype == DType::NVFP4,
          "a unit global scale keeps the bare NVFP4 layout");

    // 3. Qwen4 MoE config reading follows the nested text_config.
    model_io::HfTextConfig hf;
    if (!model_io::read_hf_text_config((dir_path / "config.json").string(), hf, &error))
        throw std::runtime_error("Cannot read qwen4_moe config: " + error);
    check(hf.qwen4_moe, "qwen4_moe detection");
    check(hf.model_type == "qwen4_moe", "model_type");
    check(hf.architecture == "Qwen4MoeForConditionalGeneration", "architecture");
    check(hf.hidden_size == 64 && hf.num_hidden_layers == 2 && hf.num_attention_heads == 4 &&
              hf.num_key_value_heads == 1 && hf.head_dim == 16, "text_config attention dims");
    check(hf.hc_count == 4 && hf.hc_lowrank == 16, "text_config Hyper-Connection dims");
    check(hf.indexer_budget == 2048 && hf.indexer_compress_ratio == 4 && hf.indexer_head_dim == 32 &&
              hf.indexer_kv_heads == 1 && hf.indexer_n_heads == 4, "text_config indexer dims");
    check(hf.heads_per_ngram == 8 && hf.full_attention_interval == 4, "text_config hybrid PLE dims");
    check(hf.layer_types == std::vector<std::string>{"linear_attention", "full_attention"}, "layer_types");
    {
        std::ofstream plain_config(dir_path / "plain-config.json");
        plain_config << R"({"model_type":"qwen3_moe","hidden_size":32,"num_hidden_layers":1,)"
                        R"("num_attention_heads":2,"intermediate_size":32,"vocab_size":8})";
    }
    model_io::HfTextConfig plain_hf;
    if (!model_io::read_hf_text_config((dir_path / "plain-config.json").string(), plain_hf, &error))
        throw std::runtime_error("Cannot read plain config: " + error);
    check(!plain_hf.qwen4_moe && plain_hf.hidden_size == 32 && plain_hf.head_dim == 16 &&
              plain_hf.num_key_value_heads == 2, "existing Safetensors configs keep their defaults");

    // 4. Multi-block expert stacking preserves 40-byte NVFP4_SCALED strides for
    //    homogeneous and mixed NVFP4 / NVFP4_SCALED inputs.
    {
        constexpr int64_t e_rows = 2, e_cols = 128;
        constexpr size_t e_blocks = static_cast<size_t>((e_rows * e_cols) / 64);
        auto make_expert_matrix = [&](DType dt, uint8_t seed, float gscale) {
            HostTensor t = HostTensor::create({e_rows, e_cols}, dt);
            const size_t blk_bytes = dtype_type_size(dt);
            for (size_t b = 0; b < e_blocks; ++b) {
                auto* dst = t.storage.data() + b * blk_bytes;
                for (size_t j = 0; j < 4; ++j) dst[j] = static_cast<uint8_t>(0x24 + ((seed + b * 5 + j * 3) & 0x2f));
                for (size_t j = 4; j < 36; ++j) dst[j] = static_cast<uint8_t>((seed * 17 + b * 29 + j) & 0xff);
                if (dt == DType::NVFP4_SCALED) {
                    const float bs = gscale + static_cast<float>(b) * 0.125f;
                    std::memcpy(dst + 36, &bs, sizeof(float));
                }
            }
            return t;
        };

        HostTensor e0_scaled = make_expert_matrix(DType::NVFP4_SCALED, 1, 0.25f);
        HostTensor e1_scaled = make_expert_matrix(DType::NVFP4_SCALED, 2, 1.50f);
        HostTensor homo = model_io::stack_expert_matrices({e0_scaled, e1_scaled}, e_rows, e_cols);
        check(homo.desc.dtype == DType::NVFP4_SCALED, "homogeneous NVFP4_SCALED stack dtype");
        check(homo.bytes().size() == 2 * e_blocks * 40, "homogeneous NVFP4_SCALED byte size");
        check(std::memcmp(homo.bytes().data(), e0_scaled.bytes().data(), e_blocks * 40) == 0,
              "homogeneous NVFP4_SCALED expert 0 multi-block parity");
        check(std::memcmp(homo.bytes().data() + e_blocks * 40, e1_scaled.bytes().data(), e_blocks * 40) == 0,
              "homogeneous NVFP4_SCALED expert 1 multi-block parity");

        HostTensor e0_plain = make_expert_matrix(DType::NVFP4, 3, 1.0f);
        HostTensor mixed = model_io::stack_expert_matrices({e0_plain, e1_scaled}, e_rows, e_cols);
        check(mixed.desc.dtype == DType::NVFP4_SCALED, "mixed stack promotes to NVFP4_SCALED");
        for (size_t b = 0; b < e_blocks; ++b) {
            const auto* dst = mixed.bytes().data() + b * 40;
            check(std::memcmp(dst, e0_plain.bytes().data() + b * 36, 36) == 0,
                  "mixed stack expert 0 multi-block payload");
            float s = 0.0f;
            std::memcpy(&s, dst + 36, sizeof(float));
            check(s == 1.0f, "mixed stack promotes bare NVFP4 global scale to 1.0");
        }
        check(std::memcmp(mixed.bytes().data() + e_blocks * 40, e1_scaled.bytes().data(), e_blocks * 40) == 0,
              "mixed stack expert 1 NVFP4_SCALED multi-block parity");
    }

    dir.cleanup();
    std::error_code cleanup_error;
    check(!std::filesystem::exists(dir_path, cleanup_error), "temporary fixture directory must be removed");
    std::cout << "  [PASS] NVFP4 triplet discovery, reference dequantization, config and classify contracts\n";
}

}  // namespace fusionrt::test
