#pragma once

#include "../src/core/cpu_moe.h"
#include "../src/core/ngram_table.h"
#include "../src/io/ssd_pager.h"
#include "../src/models/expert_store.h"
#include "../src/models/model_loader.h"
#include "../src/models/mapped_expert_batch.h"
#include "fusionrt/safetensors.h"
#include "fusionrt/weight_codec.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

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
        using Codec = WeightCodec<DType::F8_E4M3_SCALED>;
        const size_t row = row_nbytes(matrix.desc.dtype, 256);
        check(src.file_backed && src.block_bytes == row && src.size() == 2 * row, "FP8 mapped row geometry");
        std::vector<uint8_t> full(src.size()), part(row);
        src.pack(full.data(), 0, full.size());
        src.pack(part.data(), row, row);
        check(std::memcmp(part.data(), full.data() + row, row) == 0, "FP8 transfer sliced by row");
        check(Codec::value(full.data(), 0) == multipliers[0] &&
              Codec::value(part.data(), 0) == multipliers[1] &&
              Codec::value(part.data() + row / 2, 127) == -2 * multipliers[1], "FP8 exact FP32 channel scales");
        bool rejected = false;
        try { (void)map_channel_fp8(checkpoint, "channels.weight", 2, 128); }
        catch (const std::runtime_error&) { rejected = true; }
        check(rejected, "FP8 mismatched source shape");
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
        const auto source = compact.source();
        std::vector<uint8_t> blocks(source.size());
        source.pack(blocks.data(), 0, blocks.size());
        check(compact.desc.dtype == DType::NVFP4 && compact.global == global, "compact expert has one projection scale");
        for (int64_t i = 0; i < rows * cols; ++i) {
            const float value = WeightCodec<DType::NVFP4>::value(
                blocks.data() + (i / 64) * source.block_bytes, static_cast<int>(i % 64));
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
