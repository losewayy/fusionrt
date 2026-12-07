#ifdef FUSIONRT_ENABLE_CUDA
#include "../src/server/http_transport.h"
#include "../src/models/cuda_dispatch.h"
#endif
#ifdef FUSIONRT_ENABLE_VULKAN
#include "test_vulkan_p04.h"
#include "test_vulkan_v3_replay.h"
#include "test_vulkan_perf_c.h"
#include "test_vulkan_moe_store.h"
#include "test_vulkan_moe_prefill.h"
#endif
#include "test_support.h"
#include "test_adaptive_tier23.h"
#include "../src/cli/auto_defaults.h"
#include <future>
#include <tuple>

namespace fusionrt::test {
namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct TestFile {
    std::string path;
    ~TestFile() { std::filesystem::remove(path); }
};

void test_auto_mmproj_identity() {
    const auto dir = std::filesystem::path("test-auto-mmproj-identity");
    std::filesystem::create_directory(dir);
    struct Files {
        std::vector<std::string> paths;
        std::filesystem::path directory;
        ~Files() {
            std::error_code ec;
            for (const auto& path : paths) std::filesystem::remove(path, ec);
            std::filesystem::remove(directory, ec);
        }
    } files{{}, dir};
    using Metadata = std::map<std::string, GgufMetaValue>;
    using Weights = std::vector<std::pair<std::string, HostTensor>>;
    auto write = [&](const char* name, const Metadata& metadata, const Weights& weights) {
        const auto path = (dir / name).string();
        files.paths.push_back(path);
        std::string error;
        if (!GgufFile::write_v3(path, metadata, weights, &error)) throw std::runtime_error(error);
        return path;
    };
    const auto model = write("model.gguf", {
        {"general.architecture", std::string("qwen35")}, {"general.name", std::string("Test Model A")},
        {"qwen35.embedding_length", uint32_t{64}}},
        {{"token_embd.weight", HostTensor({2, 64}, DType::F32)}});
    auto projector = [&](const char* filename, std::string name, int width) {
        return write(filename, {{"general.architecture", std::string("clip")}, {"general.name", std::move(name)},
            {"clip.projector_type", std::string("qwen3vl_merger")}, {"clip.vision.patch_size", uint32_t{2}}},
            {{"v.patch_embd.weight", HostTensor({32, 12}, DType::F32)},
             {"mm.0.weight", HostTensor({width, 32}, DType::F32)}});
    };
    projector("mmproj-F16.gguf", "Test Model B", 64);
    projector("mmproj-BF16.gguf", "Test Model A", 32);
    const auto expected = projector("mmproj-F32.gguf", "Test Model A", 64);
    require(cli::discover_auto_mmproj(model) == expected, "mmproj selection must match model identity and output width");
#ifdef FUSIONRT_ENABLE_CUDA
    require(VisionEncoder::planned_weight_bytes(expected) == 256 + (32 * 12 + 64 * 32) * sizeof(float),
            "mmproj placement must charge the vision arena allocation");
#endif
    projector("mmproj-copy-F32.gguf", "Test Model A", 64);
    require(cli::discover_auto_mmproj(model).empty(), "Ambiguous mmproj selection requires an explicit path");
}

#ifdef FUSIONRT_ENABLE_VULKAN
void test_vulkan_dense_kv_reset() {
    VkContext vk(0, 32, 32);
    HybridModelConfig cfg;
    cfg.vocab_size = 32;
    cfg.num_layers = 2;
    cfg.dense.hidden_size = cfg.dense.intermediate_size = 64;
    cfg.dense.num_attention_heads = 2;
    cfg.dense.num_key_value_heads = 1;
    cfg.dense.head_dim = 32;
    cfg.dense.max_seq_len = 16;

    VulkanSessionManager sessions;
    const std::vector<int64_t> shape{cfg.dense.max_seq_len, cfg.dense.num_key_value_heads, cfg.dense.head_dim};
    const Tensor ones = vk.upload(make_ones_f32(shape), false);
    const vk_ops::PushResidual fill{static_cast<int>(ones.numel())};
    const auto groups = static_cast<uint32_t>((fill.n + 255) / 256);
    for (int layer = 0; layer < cfg.num_layers; ++layer) {
        sessions.allocate_dense(vk, cfg.dense);
        const auto& kv = sessions.dense(layer);
        for (const auto* cache : {&kv.key, &kv.value}) {
            vk.dispatch_single({"add_residual.comp", groups, 1, 1, {ones, ones, *cache}, &fill, sizeof(fill)});
        }
    }
    sessions.reset_kv_and_state_vulkan(vk);
    for (int layer = 0; layer < cfg.num_layers; ++layer) {
        const auto& kv = sessions.dense(layer);
        for (const auto* cache : {&kv.key, &kv.value}) {
            const auto cleared = vk.download(*cache);
            require(std::all_of(cleared.data<float>(), cleared.data<float>() + fill.n,
                                [](float value) { return value == 0.0f; }),
                    "Vulkan reset must zero every element of both Dense KV caches");
        }
    }

    FusionModel model(cfg);
    model.init_synthetic_vulkan(vk, 781);
    const auto after_reset = [&](int32_t old_token) {
        for (int pos = 0; pos < 3; ++pos) {
            (void)model.forward_token_vulkan(vk, old_token + pos, pos);
        }
        model.reset_kv_and_state_vulkan(vk);
        // Probe without overwriting the prior slots, so any stale KV can affect the logits.
        const auto probe = model.forward_token_vulkan(vk, 9, 3);
        const auto first = model.generate_vulkan(vk, {1, 5}, 2, nullptr, true);
        const auto second = model.generate_vulkan(vk, {7}, 2, nullptr, true, static_cast<int>(first.size()));
        return std::tuple{probe, first, second};
    };
    const auto first_run = after_reset(2);
    const auto second_run = after_reset(17);
    require(first_run == second_run, "Vulkan Dense KV reset must isolate repeat turns from old histories");
    std::cout << "  [PASS] Vulkan Dense KV reset clears K and V and isolates repeat turns\n";
}
#endif

}  // namespace

#ifdef FUSIONRT_ENABLE_VULKAN
void test_vulkan_q4k_int8() {
    VkContext vk(0, 0, 4);
    if (!test_vk_q4k_int8_prefill(vk))
        throw std::runtime_error("Selected Vulkan device cannot run the Q4_K INT8 fixture");
}
#endif

void test_wave1_inputs() {
    test_auto_mmproj_identity();
    const CostHardware hw{.sm_count = 46, .hbm_bw_gbps = 600, .int8_tc_tflops = 30,
                          .l2_bytes = 32 * 1024 * 1024};
    cost_detail::MmqResidency residency{65536, 48, 16, 1024};
    residency.registers_per_thread.fill(64);
    constexpr auto small_tile = MmqTileConfig::M128N64;
    constexpr auto large_tile = MmqTileConfig::M128N128;
    constexpr unsigned menu = (1u << static_cast<unsigned>(small_tile)) | (1u << static_cast<unsigned>(large_tile));
    // The large tile launches only 32 CTAs across 46 SMs.
    require(select_mmq_tile(hw, 128, 4096, 4096, sizeof(BlockQ4_KA), true, true,
                            menu, nullptr, DType::Q4_KA, &residency) == small_tile,
            "MMQ residency overestimated active warps for an underfilled grid");

    test_adaptive_tier23();
    require(fp32_to_fp16(1.f + std::ldexp(1.f, -11)) == 0x3c00 &&
            fp32_to_fp16(1.f + 3 * std::ldexp(1.f, -11)) == 0x3c02 &&
            fp32_to_fp16(std::ldexp(1.f, -25)) == 0 &&
            fp32_to_fp16(-3 * std::ldexp(1.f, -25)) == 0x8002,
            "FP16 conversion must round normal and subnormal ties to even");

    const auto up = make_ones_f32({1, 2, 2});
    float input[] = {1, 1}, output[] = {0, 0};
    cpu_moe_accumulate(up, up, up, 0, input, 1, output, CpuMoeMode::Scalar);
    const float contribution = output[0];
    require(contribution > 0, "MoE fixture did not contribute");
    for (int id : {-1, 1, INT32_MAX})
        cpu_moe_accumulate(up, up, up, id, input, 1, output, CpuMoeMode::Scalar);
    require(output[0] == contribution && output[1] == contribution, "Invalid CPU MoE route changed the output");

    std::array<float, 256> activation{};
    activation[0] = std::numeric_limits<float>::infinity();
    activation[1] = -activation[0];
    activation[2] = std::numeric_limits<float>::quiet_NaN();
    activation[3] = 1.f;
    CpuQ8K large{};
    CpuQ8Small small[8]{};
    cpu_moe_quantize_q8(activation.data(), &large, 256);
    cpu_moe_quantize_q8_small(activation.data(), small, 256);
    for (const auto* packed : {large.values, small[0].values})
        require(packed[0] == 0 && packed[1] == 0 && packed[2] == 0 && packed[3] == 127,
                "CPU activation quantizer must zero non-finite values before scaling");

    TestFile tokenizer_json{"wave1-tokenizer.json"};
    BpeTokenizer tokenizer;
    tokenizer.init_byte_fallback();
    const auto vocab_count = tokenizer.vocab_size();
    for (const auto* body : {
            R"({"model":{"vocab":{"a":-1}}})",
            R"({"model":{"vocab":{"a":0.5}}})",
            R"({"model":{"vocab":{"a":2147483647}}})",
            R"({"model":{"vocab":{"a":0}},"added_tokens":[{"id":-1,"content":"x"}]})"}) {
        std::ofstream(tokenizer_json.path) << body;
        require(!tokenizer.load_from_json(tokenizer_json.path) && tokenizer.vocab_size() == vocab_count,
                "Malformed tokenizer ID was accepted or published");
    }

    TestFile tensor_file{"wave1.safetensors"};
    SafetensorsFile tensors;
    for (const std::string_view header : {
            R"({"w":{"dtype":"F32","shape":[1.5],"data_offsets":[0,4]}})",
            R"({"w":{"dtype":"F32","shape":[1,1,1,1,1],"data_offsets":[0,4]}})",
            R"({"w":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}})",
            R"({"w":{"dtype":"F32","shape":[2147483648,2147483648,16],"data_offsets":[0,4]}})",
            R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}})",
            R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}})"}) {
        const uint64_t size = header.size();
        {
            std::ofstream file(tensor_file.path, std::ios::binary);
            file.write(reinterpret_cast<const char*>(&size), sizeof(size));
            file << header;
            const uint32_t payload = 0;
            file.write(reinterpret_cast<const char*>(&payload), sizeof(payload));
        }
        require(!tensors.load(tensor_file.path), "Malformed Safetensors header accepted");
    }

    TestFile shard_a{"wave1-a.safetensors"}, shard_b{"wave1-b.safetensors"}, index{"wave1.safetensors.index.json"};
    auto a = HostTensor::create({2}, DType::BF16), b = HostTensor::create({3}, DType::F16);
    std::fill_n(a.data<uint16_t>(), 2, uint16_t{0x3f80});
    std::fill_n(b.data<uint16_t>(), 3, uint16_t{0x4000});
    require(SafetensorsFile::write(shard_a.path, {}, {{"a", a}}) &&
            SafetensorsFile::write(shard_b.path, {}, {{"b", b}}), "Cannot create Safetensors shard fixtures");
    std::ofstream(index.path) << R"({"weight_map":{"a":"wave1-a.safetensors","b":"wave1-b.safetensors"}})";
    SafetensorsCheckpoint archive;
    require(archive.load(index.path) && archive.tensors().size() == 2 &&
            std::ranges::equal(archive.read_tensor("a").bytes(), a.bytes()) &&
            std::ranges::equal(archive.read_tensor("b").bytes(), b.bytes()), "Safetensors index must locate tensor payloads across shards");
    std::ofstream(index.path) << R"({"weight_map":{"a":"wave1-b.safetensors"}})";
    require(!archive.load(index.path) && archive.find_tensor("b"), "Reject broken Safetensors indexes without losing the open archive");
    std::ofstream(index.path) << R"({"weight_map":{"a":"../wave1-a.safetensors"}})";
    require(!archive.load(index.path), "Safetensors shard names cannot escape the index directory");

    bool rejected = false;
    try {
        (void)agent::parse_generation(JsonObject{{"repeat_penalty", 0.99}}, "max_tokens");
    } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "HTTP repeat_penalty below 1 accepted");

    std::vector<std::string> frames;
    agent::AgentResponse messages(agent::Protocol::messages, "test", "model", 0, false,
        [&](std::string_view event, std::string_view value) {
            if (event == "message_delta") frames.emplace_back(value);
            return true;
        });
    messages.finish(agent::Finish::stop_sequence, 3, "END");
    require(frames.size() == 1, "Anthropic stop_sequence terminal event missing");
    const auto delta = JsonValue::parse(frames[0]).as_object().at("delta").as_object();
    const auto body = messages.body().as_object();
    require(delta.at("stop_reason").as_string() == "stop_sequence" && delta.at("stop_sequence").as_string() == "END" &&
            body.at("stop_reason").as_string() == "stop_sequence" && body.at("stop_sequence").as_string() == "END",
            "Anthropic stop_sequence must be present in JSON and streaming");

    std::string finish_event;
    agent::AgentResponse cancelled(agent::Protocol::responses, "test", "model", 0, false,
        [&](std::string_view event, std::string_view) { finish_event = event; return true; });
    cancelled.finish(agent::Finish::cancelled, 1);
    require(finish_event == "response.incomplete" &&
            cancelled.body().as_object().at("status").as_string() == "incomplete",
            "A cancelled response was reported as completed");
    std::cout << "  [PASS] Wave 1 CPU quantization, metadata validation and terminal protocol contracts\n";
#ifdef FUSIONRT_ENABLE_VULKAN
    test_vulkan_dense_kv_reset();
    test_vulkan_v2();
    test_vulkan_v3();
    test_vulkan_v3_replay();
    test_vulkan_p04();
    test_vulkan_perf_c();
#ifndef FUSIONRT_ENABLE_CUDA
    test_vulkan_v1();
#endif
#endif
}

#ifdef FUSIONRT_ENABLE_CUDA
static void test_wave_d_codec_prefill(CudaContext& ctx) {
    constexpr int max_rows = 65, N = 19, K = 768;
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    std::mt19937_64 rng(733);
    const auto hx = rand_f32({max_rows, K}, rng);
    const auto x = ctx.upload(hx, false);
    const auto q = arena.alloc_tensor({max_rows, K}, DType::Q8_1);
    const auto out = arena.alloc_tensor({max_rows, N}, DType::F32);
    cuda_ops::quantize_x_q8_1(x.ptr<float>(), nullptr, nullptr, nullptr, q.ptr(), max_rows, K, 0, ctx.stream());
    const auto hq = ctx.download(q);
    std::vector<float> rounded(max_rows * K);
    for (size_t i = 0; i < rounded.size(); ++i) {
        const auto& b = hq.data<BlockQ8_1>()[i / 32];
        rounded[i] = b.d * reinterpret_cast<const int8_t*>(b.qs)[i % 32];
    }
    double max_mmq = 0, max_fp32 = 0, max_verify = 0;
    for (const auto type : {DType::Q3_K, DType::IQ2_XXS, DType::IQ2_XS, DType::IQ3_XXS, DType::IQ3_S}) {
        HostTensor packed({N, K}, type);
        const auto block_bytes = dtype_type_size(type);
        for (auto& b : packed.storage) b = static_cast<uint8_t>(rng());
        for (size_t off = 0; off < packed.storage.size(); off += block_bytes) {
            const auto scale = fp32_to_fp16(0.001f + 0.0002f * static_cast<float>(off / block_bytes % 7));
            std::memcpy(packed.storage.data() + off + (type == DType::Q3_K ? 108 : 0), &scale, sizeof(scale));
        }
        const auto expanded = model_io::to_f32_host(packed);
        const auto weight = ctx.upload(packed, false);
        auto dispatch = [&](int rows, bool verify) {
            dispatch_linear(ctx, x.ptr<float>(), weight, out.ptr<float>(), rows, N, K, true, verify);
        };
        for (const int rows : {1, 8, 16, 23, max_rows}) {
            const bool verify = rows <= 8;
            CudaGraphExec graph;
            graph.capture(ctx.stream(), [&] { dispatch(rows, verify); });
            graph.launch(ctx.stream());
            const auto actual = ctx.download(out);
            std::vector<float> ref(rows * N), fp32(rows * N);
            for (int m = 0; m < rows; ++m) for (int n = 0; n < N; ++n) {
                const float* wf = expanded.data<float>() + n * K;
                fp32[m * N + n] = static_cast<float>(codec_reference_dot(wf, hx.data<float>() + m * K, K));
                ref[m * N + n] = verify ? fp32[m * N + n] :
                    static_cast<float>(codec_reference_dot(wf, rounded.data() + m * K, K));
            }
            const std::span<const float> got(actual.data<float>(), ref.size());
            require_codec_close(type, "production MMQ or verify vs FP64", got, ref);
            if (verify) max_verify = std::max(max_verify, codec_rel_l2(got, fp32));
            else {
                max_mmq = std::max(max_mmq, codec_rel_l2(got, ref));
                max_fp32 = std::max(max_fp32, codec_rel_l2(got, fp32));
            }
        }
    }
    require(max_fp32 < 0.012, "Codec MMQ activation quantization exceeded the FP32 error budget");
    arena.reset(mark);
    std::cout << "  [PASS] Wave D five codec prefill/verify Graph cases, relative L2 MMQ/Q8_1=" << max_mmq
              << " MMQ/FP32=" << max_fp32 << " verify/FP32=" << max_verify << '\n';
}

void test_wave1_cuda(CudaContext& ctx) {
    test_wave_d_codec_prefill(ctx);
#ifdef FUSIONRT_ENABLE_VULKAN
    test_vulkan_v1(ctx);
#endif
    auto& arena = ctx.scratch_arena();
    const auto mark = arena.mark();
    const auto rejects = [](auto&& op) {
        try {
            op();
        } catch (const std::exception&) {
            return true;
        }
        return false;
    };
    {
        const auto foreign = ctx.weight_arena().mark();
        require(rejects([&] { arena.reset(foreign); }), "CUDA arena accepted a foreign mark");
        require(rejects([&] { arena.alloc(1, 0); }) && rejects([&] { arena.alloc(1, 3); }),
                "CUDA arena accepted invalid alignment");
        arena.alloc(1);
        const auto discarded = arena.mark();
        require(rejects([&] { arena.alloc(std::numeric_limits<size_t>::max()); }),
                "CUDA arena accepted an overflowing allocation");
        arena.reset(mark);
        arena.alloc(1);
        require(rejects([&] { arena.reset(discarded); }), "CUDA arena accepted a discarded mark after address reuse");
        arena.reset(mark);
    }

    const auto ids = [&] {
        HostTensor tokens({3}, DType::I32);
        const int32_t values[] = {-1, 1, 2};
        std::copy(std::begin(values), std::end(values), tokens.data<int32_t>());
        return ctx.upload(tokens, false);
    }();

    constexpr int width = 256;
    HostTensor quant({2, width}, DType::IQ3_S);
    const auto iq3 = fp32_to_fp16(65504.f);
    for (size_t offset = 0; offset < quant.storage.size(); offset += dtype_type_size(quant.desc.dtype)) {
        std::memcpy(quant.storage.data() + offset, &iq3, sizeof(iq3));
        std::fill_n(quant.storage.data() + offset + 106, 4, uint8_t{0x11});
    }
    const auto packed = ctx.upload(quant, false);
    for (const auto& table : {ctx.upload(make_ones_f32({2, width}), false), packed}) {
        auto out = arena.alloc_tensor({3, width}, DType::F32);
        auto invalid = arena.alloc_tensor({1}, DType::I32);
        FUSIONRT_CUDA_CHECK(cudaMemsetAsync(invalid.ptr(), 0, sizeof(int32_t), ctx.stream()));
        CudaGraphExec graph;
        graph.capture(ctx.stream(), [&] {
            cuda_ops::embed_lookup_f32(table.ptr(), table.dtype, ids.ptr<int32_t>(), out.ptr<float>(),
                                       3, width, 2, ctx.stream(), invalid.ptr<int>());
        });
        graph.launch(ctx.stream());
        const auto read = ctx.download(out);
        const auto* values = read.data<float>();
        require(std::all_of(values, values + width, [](float v) { return v == 0; }) &&
                std::all_of(values + width * 2, values + width * 3, [](float v) { return v == 0; }) &&
                values[width] > 0 && ctx.download(invalid).data<int>()[0] == 1,
                "CUDA Graph embedding must flag and zero invalid token rows");
    }
    const auto x = ctx.upload(make_ones_f32({32, width}), false);
    auto y = arena.alloc_tensor({32, 2}, DType::F32);
    model_io::vision_linear_cuda(ctx, x, packed, y, 32);
    const auto actual = ctx.download(y);
    const auto expanded = model_io::to_f32_host(quant);
    const float reference = std::accumulate(expanded.data<float>(), expanded.data<float>() + width, 0.f);
    require(std::abs(actual.data<float>()[0] / reference - 1.f) < 1e-3f,
            "Extreme finite IQ3_S weight was distorted or overflowed in tiled FP16 GEMM");
    cuda_ops::codec_gemv_f32(nullptr, nullptr, DType::IQ3_S, nullptr, 0, 2, width, ctx.stream());
    cuda_ops::codec_dequant_tile_f16(nullptr, DType::IQ3_S, nullptr, 0, 0, width, ctx.stream());

    for (const int cols : {7, 8}) {
        const auto unaligned = ctx.upload(make_ones_f32({1 + 2 * cols}), false);
        auto result = arena.alloc_tensor({2, 2}, DType::F32);
        cuda_ops::linear_f32(unaligned.ptr<float>() + 1, unaligned.ptr<float>() + 1,
                             result.ptr<float>(), 2, 2, cols, ctx.stream());
        const auto read = ctx.download(result);
        require(std::all_of(read.data<float>(), read.data<float>() + 4, [cols](float v) { return v == cols; }),
                "Unaligned F32 matrix rows must use safe loads");
        for (const auto type : {DType::F16, DType::BF16}) {
            HostTensor low({2 * cols}, type);
            std::fill_n(low.data<uint16_t>(), 2 * cols, type == DType::F16 ? 0x3c00 : 0x3f80);
            const auto weight = ctx.upload(low, false);
            auto fused = type == DType::F16 ? cuda_ops::fused_rmsnorm_linear_f16 : cuda_ops::fused_rmsnorm_linear_bf16;
            fused(unaligned.ptr<float>() + 1, unaligned.ptr<float>() + 1, weight.ptr<uint16_t>(),
                  result.ptr<float>(), 2, 2, cols, 1e-6f, ctx.stream());
            const auto normalized = ctx.download(result);
            require(std::all_of(normalized.data<float>(), normalized.data<float>() + 4,
                                [cols](float v) { return std::abs(v - cols) < 1e-5f; }),
                    "Unaligned F16/BF16 normalization must use safe loads");
        }
    }

    constexpr int length = 512;
    CudaKvPool pool;
    CudaKvPool::Table pages;
    const auto cache = make_cuda_kv_view(arena, DType::F16, length, 1, width);
    pool.ensure(ctx, std::span(&cache, 1), pages, 0, length);
    const auto q = ctx.upload(model_io::make_zeros_f32({length, width}), false);
    auto values = make_ones_f32({length, width});
    std::fill_n(values.data<float>(), length * width, 256.f);
    auto v = ctx.upload(values, false);
    auto out = arena.alloc_tensor({length, width}, DType::F32);
    auto queries = ctx.upload(model_io::make_zeros_f32({length, width}), false);
    auto keys = ctx.upload(model_io::make_zeros_f32({length, width}), false);
    cuda_ops::batched_qk_norm_rope_kv_append_f32(queries.ptr<float>(), keys.ptr<float>(), v.ptr<float>(),
        nullptr, nullptr, nullptr, nullptr, length, 1, 1, width, width, 0, length, 10000.f, 1e-6f,
        true, ctx.stream(), width, width, width, nullptr, DType::F16, cache);
    cuda_ops::gqa_prefill_online_f32(q.ptr<float>(), width, cache, out.ptr<float>(), length, 1, 1, width, 0,
                                     1.f, ctx.stream());
    require(ctx.download(out).data<float>()[(length - 1) * width] == 256.f,
            "FP16 V values overflowed the running online numerator");

    constexpr int rows = 4, head = 64;
    auto iq = ctx.upload(model_io::make_zeros_f32({rows, head}), false);
    auto ivals = make_ones_f32({rows, head});
    for (int row = 0; row < rows; ++row) std::fill_n(ivals.data<float>() + row * head, head, 1.f + row * 2.f);
    const auto iv = ctx.upload(ivals, false);
    auto image_out = arena.alloc_tensor({rows, head}, DType::F32);
    HostTensor bounds({rows, 2}, DType::I32);
    const int mask[] = {-1,-1, 1,3, 1,3, -1,-1};
    std::copy(std::begin(mask), std::end(mask), bounds.data<int>());
    const auto masked = ctx.upload(bounds, false);
    cuda_ops::gqa_prefill_causal_f32(iq.ptr<float>(), iq.ptr<float>(), iv.ptr<float>(), image_out.ptr<float>(),
        rows, 1, 1, head, 0, rows, 1.f, ctx.stream(), head, DType::F32, {}, 0, true, masked.ptr<int>());
    const auto image = ctx.download(image_out);
    const float expected[] = {1, 3, 3, 4};
    for (int row = 0; row < rows; ++row)
        require(std::abs(image.data<float>()[row * head] - expected[row]) < 1e-5f,
                "Image attention must extend visibility only within its span");
    arena.reset(mark);

    ctx.weight_arena().reset();
    HybridModelConfig config;
    config.num_layers = 1;
    FusionModel model(config);
    model.init_synthetic(ctx);
    const std::vector<int32_t> prompt{5,6,7};
    const auto reference_ids = model.generate_cuda(ctx, prompt, 8);
    {
        CudaContext foreign(ctx.info().device_id, 0, 0);
        require(rejects([&] { model.forward_token_cuda(foreign, prompt.front(), 0); }),
                "CUDA model accepted a different runtime context on the same device");
        auto result = std::async(std::launch::async, [&] {
            CUcontext before = nullptr, after = nullptr;
            FUSIONRT_CU_CHECK(cuCtxGetCurrent(&before));
            auto tokens = model.generate_cuda(ctx, prompt, 8);
            FUSIONRT_CU_CHECK(cuCtxGetCurrent(&after));
            require(before == after, "CUDA execution did not restore the worker thread context");
            return tokens;
        });
        require(result.get() == reference_ids, "Moving CUDA execution to a worker thread changed token IDs");
    }

    auto& instantiate = CudaReviewTestAccess::instantiate(CudaReviewTestAccess::graph(model));
    const auto original = instantiate;
    instantiate = [](cudaGraphExec_t*, cudaGraph_t) { return cudaErrorMemoryAllocation; };
    GenerationStats stats;
    const auto fallback = model.generate_cuda(ctx, prompt, 8, true, true, &stats);
    instantiate = original;
    require(fallback == reference_ids && !stats.used_cuda_graph && arena.mark() == mark,
            "CUDA capture fallback must preserve IDs and restore the IR scratch watermark");
    std::atomic_bool cancel{true};
    GenerationOptions opts;
    opts.cancel = &cancel;
    const auto aborted = model.generate_cuda(ctx, prompt, 8, true, true, &stats, false, 0, -1, opts);
    require(stats.cancelled && aborted == prompt, "CUDA prefill ignored cancellation");

    auto& allocator = CudaReviewTestAccess::allocator(model);
    const auto normal_allocate = allocator;
    allocator = [](void**, size_t) { return cudaErrorMemoryAllocation; };
    const auto cache_before = model.cuda_cache_memory();
    const auto memory = model.inspect_cuda(ctx);
    allocator = normal_allocate;
    require(memory.static_scratch_bytes > 0 && model.cuda_cache_memory().kv_bytes == cache_before.kv_bytes &&
            model.generate_cuda(ctx, prompt, 8) == reference_ids, "Inspect probe reused live KV allocation state");
    std::cout << "  [PASS] Wave 1 CUDA embedding, attention, finite GEMM, cancellation and probe isolation\n";
}

void test_wave1_http(CudaContext& ctx) {
    using namespace std::chrono_literals;
    using namespace fusionrt::http;
    [[maybe_unused]] SocketRuntime sockets;
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    {
        Socket probe(socket(AF_INET, SOCK_STREAM, IPPROTO_TCP));
        require(bind(probe.get(), reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0, "Bind test port");
        SocketLength len = sizeof(address);
        require(getsockname(probe.get(), reinterpret_cast<sockaddr*>(&address), &len) == 0, "Read test port");
    }
    BpeTokenizer tokenizer;
    tokenizer.init_byte_fallback();
    HybridModelConfig cfg;
    cfg.dense.max_seq_len = 2048;
    cfg.vocab_size = tokenizer.vocab_size();
    ctx.weight_arena().reset();
    FusionModel model(cfg);
    model.init_synthetic(ctx);

    std::promise<void> exit;
    auto outcome = exit.get_future();
    std::jthread server([&](std::stop_token stop) {
        try {
            serve_http(ctx, model, tokenizer, "fixture", "127.0.0.1", ntohs(address.sin_port), true,
                       nullptr, {}, {}, stop);
            exit.set_value();
        } catch (...) { exit.set_exception(std::current_exception()); }
    });
    auto open = [&] {
        const auto deadline = Clock::now() + 3s;
        do {
            Socket client(socket(AF_INET, SOCK_STREAM, IPPROTO_TCP));
            if (connect(client.get(), reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0) {
                require(set_nonblocking(client.get()), "Set client nonblocking");
                return client;
            }
            if (outcome.wait_for(0ms) == std::future_status::ready) outcome.get();
            std::this_thread::sleep_for(10ms);
        } while (Clock::now() < deadline);
        throw std::runtime_error("Loopback HTTP server failed to listen");
    };
    const auto send_request = [&](Socket& s, std::string_view route, std::string body = {}) {
        std::string req = body.empty() ? "GET " : "POST ";
        req += std::string(route) + " HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
               std::to_string(body.size()) + "\r\n\r\n" + body;
        require(send_all(s.get(), req, Clock::now() + 2s, {}), "Send loopback HTTP request");
    };
    const auto read = [&](Socket& socket, std::chrono::milliseconds time, bool header_only = false) {
        std::string result;
        char block[4096];
        const auto deadline = Clock::now() + time;
        while (true) {
            const int count = receive(socket.get(), block, sizeof(block), deadline, {});
            require(count >= 0, "Loopback HTTP response timed out");
            if (count == 0) break;
            result.append(block, count);
            if (header_only && result.find("\r\n\r\n") != std::string::npos) break;
        }
        return result;
    };
    for (const char* stream : {"true", "false"}) {
        {
            auto active = open();
            send_request(active, "/v1/completions",
                std::string(R"({"prompt":"hello world","stream":)") + stream + R"(,"max_tokens":1800})");
            if (std::string_view(stream) == "true")
                require(read(active, 2s, true).starts_with("HTTP/1.1 200"), "Streaming request did not start");
            auto health = open();
            send_request(health, "/health");
            const auto status = read(health, 750ms);
            require(status.starts_with("HTTP/1.1 200") && status.find("\"max_active_tokens\"") != std::string::npos &&
                    status.find("\"speculative_mode\":\"none\"") != std::string::npos,
                    "Health stalled or missed the concurrent snapshot");
        }  // The client disconnects while its generation may still be running.
        auto next = open();
        send_request(next, "/v1/completions", R"({"prompt":"reply","max_tokens":2})");
        const auto reply = read(next, 3s);
        require(reply.starts_with("HTTP/1.1 200") && reply.find("\"fusionrt_diagnostics\"") != std::string::npos,
                "Inference worker did not recover after disconnect");
    }
    auto context = open();
    send_request(context, "/v1/completions", JsonValue(JsonObject{{"prompt", std::string(2048, 'a')}}).dump(0));
    const auto bad = read(context, 2s);
    require(bad.starts_with("HTTP/1.1 400") && bad.find("context_length_exceeded") != std::string::npos,
            "Overflow response lacks its context error code");
    server.request_stop();
    server.join();
    outcome.get();
    std::cout << "  [PASS] Loopback concurrent health, streaming/non-streaming disconnects, and context diagnostics\n";
}
#endif

}  // namespace fusionrt::test
