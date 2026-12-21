#pragma once

#include "test_temp_directory.h"
#include "../src/core/cpu_moe.h"
#include "../src/models/expert_store.h"
#include "../src/models/model_loader.h"
#include "../src/models/vulkan_spec_moe.h"
#include "../src/models/vulkan_weights.h"
#include "fusionrt/gguf.h"
#include "fusionrt/models.h"
#include "fusionrt/safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fusionrt::test {
namespace vulkan_moe_store_detail {

inline uint16_t fp32_to_fp16_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xffu;
    const uint32_t mant = bits & 0x7fffffu;
    if (exp == 0) return static_cast<uint16_t>(sign);
    if (exp == 255) return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 1u : 0u));
    const int unbiased = static_cast<int>(exp) - 127 + 15;
    if (unbiased <= 0) return static_cast<uint16_t>(sign);
    if (unbiased >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(unbiased) << 10) | (mant >> 13));
}

inline HostTensor make_q4k_tensor(std::initializer_list<int64_t> shape, uint64_t seed) {
    HostTensor tensor(shape, DType::Q4_K);
    const size_t block_bytes = dtype_type_size(DType::Q4_K);
    std::mt19937 rng(static_cast<uint32_t>(seed));
    const uint16_t d = fp32_to_fp16_bits(0.015625f);
    const uint16_t dmin = fp32_to_fp16_bits(0.00390625f);
    for (size_t off = 0; off < tensor.storage.size(); off += block_bytes) {
        uint8_t* block = tensor.storage.data() + off;
        std::generate_n(block, block_bytes, [&] { return static_cast<uint8_t>(rng()); });
        block[0] = static_cast<uint8_t>(d);
        block[1] = static_cast<uint8_t>(d >> 8);
        block[2] = static_cast<uint8_t>(dmin);
        block[3] = static_cast<uint8_t>(dmin >> 8);
        for (int i = 0; i < 12; ++i) block[4 + i] = static_cast<uint8_t>((block[4 + i] & 0x1fu) | 0x01u);
    }
    return tensor;
}

inline model_io::LoadedModelRaw make_minimal_moe_raw() {
    std::mt19937_64 rng(4242);
    model_io::LoadedModelRaw raw;
    raw.cfg.arch = "moe";
    raw.cfg.num_layers = 1;
    raw.cfg.vocab_size = 16;
    raw.cfg.dense.hidden_size = 64;
    raw.cfg.dense.max_seq_len = 32;
    raw.cfg.moe.hidden_size = 64;
    raw.cfg.moe.intermediate_size = 64;
    raw.cfg.moe.num_experts = 4;
    raw.cfg.moe.top_k = 2;
    raw.cfg.moe.rms_norm_eps = 1e-6f;
    raw.tok_embeddings = model_io::make_rand_f32({16, 64}, rng, 0.05f);
    raw.final_norm_w = model_io::make_ones_f32({64});
    raw.lm_head_w = model_io::make_rand_f32({16, 64}, rng, 0.05f);

    model_io::LoadedLayerRaw layer;
    layer.kind = 2;
    layer.attn_norm = model_io::make_ones_f32({64});
    layer.mlp_norm = model_io::make_ones_f32({64});
    layer.router_w = model_io::make_rand_f32({4, 64}, rng, 0.05f);
    layer.experts_gate_up = model_io::make_rand_f32({4, 128, 64}, rng, 0.05f);
    layer.experts_down = model_io::make_rand_f32({4, 64, 64}, rng, 0.05f);
    raw.layers.push_back(std::move(layer));
    return raw;
}

template <typename Fn>
inline void assert_zero_alloc_reject(VkContext& vk, Fn&& fn, const char* label) {
    const size_t w_used = vk.weight_arena().used();
    const size_t w_cap = vk.weight_arena().capacity();
    const size_t s_used = vk.scratch_arena().used();
    const size_t s_cap = vk.scratch_arena().capacity();
    bool caught = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    if (!caught) throw std::runtime_error(std::string(label) + ": expected std::invalid_argument");
    if (vk.weight_arena().used() != w_used || vk.weight_arena().capacity() != w_cap ||
        vk.scratch_arena().used() != s_used || vk.scratch_arena().capacity() != s_cap) {
        throw std::runtime_error(std::string(label) + ": allocated Vulkan device memory before rejecting");
    }
}

inline double rel_l2(std::span<const float> actual, std::span<const float> expected) {
    if (actual.size() != expected.size() || actual.empty()) throw std::runtime_error("Mismatched vector size");
    double diff_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double d = static_cast<double>(actual[i]) - static_cast<double>(expected[i]);
        diff_sq += d * d;
        ref_sq += static_cast<double>(expected[i]) * static_cast<double>(expected[i]);
    }
    return std::sqrt(diff_sq / std::max(ref_sq, 1e-12));
}

inline void write_nvfp4_safetensors_moe(const std::filesystem::path& dir, const char* model_type, int experts,
                                        bool corrupt_last = false) {
    constexpr int V = 16, H = 64, I = 64;
    std::mt19937_64 rng(7331);
    std::vector<std::pair<std::string, HostTensor>> tensors;
    tensors.emplace_back("model.embed_tokens.weight", model_io::make_rand_f32({V, H}, rng, 0.05f));
    tensors.emplace_back("model.norm.weight", model_io::make_ones_f32({H}));
    tensors.emplace_back("lm_head.weight", model_io::make_rand_f32({V, H}, rng, 0.05f));

    if (std::string_view(model_type) == "qwen4_moe") {
        // qwen4_moe fast-rejects from config.json before materializing experts or shards.
        std::ofstream cfg(dir / "config.json");
        cfg << R"({"model_type":"qwen4_moe","architectures":["Qwen4MoeForConditionalGeneration"],)"
            << R"("hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,)"
            << R"("head_dim":32,"vocab_size":16,"intermediate_size":64,"moe_intermediate_size":64,)"
            << R"("num_experts":)" << experts << R"(,"num_experts_per_tok":2})";
        cfg.close();
        std::string err;
        if (!SafetensorsFile::write((dir / "model.safetensors").string(), {}, tensors, &err))
            throw std::runtime_error("Failed writing qwen4_moe safetensors fixture: " + err);
        return;
    }

    std::ofstream cfg(dir / "config.json");
    cfg << R"({"model_type":")" << model_type << R"(",)"
        << R"("hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,)"
        << R"("head_dim":32,"vocab_size":16,"intermediate_size":64,"moe_intermediate_size":64,)"
        << R"("num_experts":)" << experts << R"(,"num_experts_per_tok":2})";
    cfg.close();

    tensors.emplace_back("model.layers.0.input_layernorm.weight", model_io::make_ones_f32({H}));
    tensors.emplace_back("model.layers.0.self_attn.q_proj.weight", model_io::make_rand_f32({64, H}, rng, 0.05f));
    tensors.emplace_back("model.layers.0.self_attn.k_proj.weight", model_io::make_rand_f32({64, H}, rng, 0.05f));
    tensors.emplace_back("model.layers.0.self_attn.v_proj.weight", model_io::make_rand_f32({64, H}, rng, 0.05f));
    tensors.emplace_back("model.layers.0.self_attn.o_proj.weight", model_io::make_rand_f32({H, 64}, rng, 0.05f));
    tensors.emplace_back("model.layers.0.post_attention_layernorm.weight", model_io::make_ones_f32({H}));
    tensors.emplace_back("model.layers.0.mlp.gate.weight", model_io::make_rand_f32({experts, H}, rng, 0.05f));

    for (int e = 0; e < experts; ++e) {
        const std::string p = "model.layers.0.mlp.experts." + std::to_string(e) + ".";
        for (const char* proj : {"gate_proj", "up_proj", "down_proj"}) {
            const int rows = std::string_view(proj) == "down_proj" ? H : I;
            const int cols = std::string_view(proj) == "down_proj" ? I : H;
            HostTensor packed({rows, cols / 2}, DType::U8);
            std::fill(packed.storage.begin(), packed.storage.end(), uint8_t{0x21});
            HostTensor scale({rows, cols / 16}, DType::F8_E4M3);
            std::fill(scale.storage.begin(), scale.storage.end(), uint8_t{0x38});
            if (corrupt_last && e == experts - 1 && std::string_view(proj) == "down_proj")
                scale.storage.back() = uint8_t{0x7f};
            HostTensor global({1}, DType::F32);
            global.data<float>()[0] = 0.5f;
            tensors.emplace_back(p + proj + ".weight_packed", std::move(packed));
            tensors.emplace_back(p + proj + ".weight_scale", std::move(scale));
            tensors.emplace_back(p + proj + ".weight_scale_2", std::move(global));
        }
    }
    std::string err;
    if (!SafetensorsFile::write((dir / "model.safetensors").string(), {}, tensors, &err))
        throw std::runtime_error("Failed writing composite safetensors fixture: " + err);
}

inline VulkanLoadHooks noop_vulkan_hooks() {
    VulkanLoadHooks hooks;
    hooks.allocate_dense = [](const DenseGQAConfig&, DType) {};
    hooks.allocate_gdn = [](const GatedDeltaNetConfig&, int) {};
    return hooks;
}

}  // namespace vulkan_moe_store_detail

void test_vulkan_moe_store() {
    using namespace vulkan_moe_store_detail;
    if (VkContext::enumerate_devices().empty()) return;

    VkContext vk(0, 64, 64);

    // 1. Early zero-allocation validation on unsupported graphs & composite ExpertStore.
    {
        VulkanModelWeights weights(HybridModelConfig{});
        const auto hooks = noop_vulkan_hooks();

        auto bad_q4 = make_minimal_moe_raw();
        bad_q4.cfg.qwen4exp.residual_streams = 4;
        assert_zero_alloc_reject(vk, [&] { weights.upload(vk, bad_q4, hooks, DType::F16); }, "qwen4exp graph");

        auto bad_mrope = make_minimal_moe_raw();
        bad_mrope.cfg.dense.mrope_sections = {-1, 6, 6};
        assert_zero_alloc_reject(vk, [&] { weights.upload(vk, bad_mrope, hooks, DType::F16); }, "mrope graph");

        auto bad_ds = make_minimal_moe_raw();
        bad_ds.cfg.deepstack_layers = 1;
        assert_zero_alloc_reject(vk, [&] { weights.upload(vk, bad_ds, hooks, DType::F16); }, "deepstack graph");

        auto bad_gdn = make_minimal_moe_raw();
        bad_gdn.cfg.gdn.sigmoid_output_gate = true;
        bad_gdn.layers[0].kind = 1;
        assert_zero_alloc_reject(vk, [&] { weights.upload(vk, bad_gdn, hooks, DType::F16); }, "gdn sigmoid gate");

        auto bad_kind = make_minimal_moe_raw();
        bad_kind.layers[0].kind = 9;
        assert_zero_alloc_reject(vk, [&] { weights.upload(vk, bad_kind, hooks, DType::F16); }, "invalid layer kind");

        auto bad_composite = make_minimal_moe_raw();
        auto backing = std::make_shared<std::vector<uint8_t>>(64 * 64 / 2, uint8_t{0});
        std::shared_ptr<const void> owner(backing, backing->data());
        ExpertStore::EncodedPlanes planes;
        for (size_t p = 0; p < 3; ++p) {
            MappedQuantizedMatrix mat;
            mat.desc = Tensor::make_contiguous({64, 64}, DType::NVFP4, Backend::CPU);
            mat.values = HostTensor::mapped(Tensor::make_contiguous({64, 32}, DType::U8, Backend::CPU),
                                            {owner, backing->data()}, backing->size());
            mat.encode = +[](const uint8_t*, const uint8_t*, float, uint8_t* dst, size_t, size_t blocks, size_t) noexcept {
                std::fill_n(dst, blocks * dtype_type_size(DType::NVFP4), uint8_t{0});
            };
            planes[p].assign(4, mat);
        }
        bad_composite.layers[0].expert_store = std::make_shared<const ExpertStore>(std::move(planes));
        bad_composite.layers[0].experts_gate_up = {};
        bad_composite.layers[0].experts_down = {};
        assert_zero_alloc_reject(vk, [&] { weights.upload(vk, bad_composite, hooks, DType::F16); }, "composite ExpertStore");
    }

    // 2. Safetensors zero-RAM expert mapping + zero-allocation early rejection.
    {
        TestTempDirectory st_dir("fusionrt_vk_composite_moe");
        write_nvfp4_safetensors_moe(st_dir.dir, "qwen3_moe", 8);

        model_io::LoadedModelRaw raw;
        std::string err;
        if (!model_io::parse_safetensors_model_raw(st_dir.dir.string(), 32, raw, &err, model_io::ExpertMapping::All))
            throw std::runtime_error("Composite safetensors map parse failed: " + err);
        CpuWorkers workers(3);
        TestTempDirectory bad_dir("fusionrt_bad_expert_scale");
        write_nvfp4_safetensors_moe(bad_dir.dir, "qwen3_moe", 8, true);
        std::string serial_error, parallel_error;
        model_io::LoadedModelRaw bad_serial, bad_parallel, parallel;
        if (model_io::parse_safetensors_model_raw(bad_dir.dir.string(), 32, bad_serial, &serial_error, model_io::ExpertMapping::All) ||
            model_io::parse_safetensors_model_raw(bad_dir.dir.string(), 32, bad_parallel, &parallel_error, model_io::ExpertMapping::All, &workers) ||
            serial_error != parallel_error || serial_error.find("Invalid unsigned E4M3") == std::string::npos)
            throw std::runtime_error("Worker validation lost the invalid scale error: " + parallel_error);
        if (!model_io::parse_safetensors_model_raw(st_dir.dir.string(), 32, parallel, &err, model_io::ExpertMapping::All, &workers) ||
            !parallel.layers.at(0).expert_store)
            throw std::runtime_error("Worker pool failed to load valid experts after rejection: " + err);
        const auto& l0 = raw.layers.at(0);
        if (!l0.expert_store || !l0.expert_store->has_encoded_planes() ||
            !l0.experts_gate_up.bytes().empty() || !l0.experts_up.bytes().empty() || !l0.experts_down.bytes().empty()) {
            throw std::runtime_error("map_experts=true must avoid materializing composite experts in host RAM");
        }

        FusionModel model(HybridModelConfig{});
        assert_zero_alloc_reject(vk, [&] { (void)model.load_safetensors_vulkan(vk, st_dir.dir.string(), &err, 32); },
                                 "load_safetensors_vulkan composite");

        TestTempDirectory q4_dir("fusionrt_vk_qwen4_moe");
        write_nvfp4_safetensors_moe(q4_dir.dir, "qwen4_moe", 8);
        FusionModel q4_model(HybridModelConfig{});
        assert_zero_alloc_reject(vk, [&] { (void)q4_model.load_safetensors_vulkan(vk, q4_dir.dir.string(), &err, 32); },
                                 "load_safetensors_vulkan qwen4_moe");

        // Also reject qwen4exp GGUF metadata cleanly before device allocation.
        TestTempDirectory q4_gguf_dir("fusionrt_vk_qwen4_gguf");
        const auto q4_gguf_path = (q4_gguf_dir.dir / "qwen4exp.gguf").string();
        std::mt19937_64 rng(99);
        const std::map<std::string, GgufMetaValue> q4_meta{
            {"general.architecture", std::string("qwen4exp")},
            {"qwen4exp.block_count", uint32_t{1}},
            {"qwen4exp.context_length", uint32_t{32}},
            {"qwen4exp.embedding_length", uint32_t{64}},
            {"qwen4exp.expert_count", uint32_t{4}},
        };
        const std::vector<std::pair<std::string, HostTensor>> q4_tensors{
            {"token_embd.weight", model_io::make_rand_f32({16, 64}, rng, 0.05f)},
        };
        if (!GgufFile::write_v3(q4_gguf_path, q4_meta, q4_tensors, &err))
            throw std::runtime_error("Failed writing qwen4exp gguf: " + err);
        assert_zero_alloc_reject(vk, [&] { (void)q4_model.load_gguf_vulkan(vk, q4_gguf_path, &err, 32); },
                                 "load_gguf_vulkan qwen4exp");
    }

    // 3. Mmap-backed GGUF > 8 MiB chunked ExpertStore streaming upload & byte-for-byte readback + E2E parity.
    {
        TestTempDirectory gguf_dir("fusionrt_vk_moe_store_gguf");
        const auto big_path = (gguf_dir.dir / "moe_chunked.gguf").string();
        constexpr int V = 16, H = 256, I = 768, E = 40;
        std::mt19937_64 rng(555);
        std::map<std::string, GgufMetaValue> meta{
            {"general.architecture", std::string("qwen3moe")},
            {"qwen3moe.block_count", uint32_t{1}},
            {"qwen3moe.context_length", uint32_t{64}},
            {"qwen3moe.embedding_length", uint32_t{H}},
            {"qwen3moe.attention.head_count", uint32_t{4}},
            {"qwen3moe.attention.head_count_kv", uint32_t{2}},
            {"qwen3moe.feed_forward_length", uint32_t{I}},
            {"qwen3moe.expert_feed_forward_length", uint32_t{I}},
            {"qwen3moe.expert_count", uint32_t{E}},
            {"qwen3moe.expert_used_count", uint32_t{2}},
            {"qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f},
            {"qwen3moe.rope.freq_base", 10000.0f},
        };
        const std::vector<std::pair<std::string, HostTensor>> tensors{
            {"token_embd.weight", model_io::make_rand_f32({V, H}, rng, 0.05f)},
            {"output_norm.weight", model_io::make_ones_f32({H})},
            {"output.weight", model_io::make_rand_f32({V, H}, rng, 0.05f)},
            {"blk.0.ffn_norm.weight", model_io::make_ones_f32({H})},
            {"blk.0.ffn_gate_inp.weight", model_io::make_rand_f32({E, H}, rng, 0.05f)},
            {"blk.0.ffn_gate_up_exps.weight", make_q4k_tensor({E, 2 * I, H}, 101)},
            {"blk.0.ffn_down_exps.weight", make_q4k_tensor({E, H, I}, 202)},
        };
        std::string err;
        if (!GgufFile::write_v3(big_path, meta, tensors, &err))
            throw std::runtime_error("Failed writing >8MiB MoE GGUF: " + err);

        model_io::LoadedModelRaw raw;
        if (!model_io::parse_gguf_model_raw(big_path, 64, raw, &err))
            throw std::runtime_error("Failed loading >8MiB MoE GGUF: " + err);
        if (!raw.layers[0].experts_gate_up.is_file_backed() || !raw.layers[0].experts_down.is_file_backed())
            throw std::runtime_error("Expected mmap-backed GGUF expert planes");

        const auto profile_path = gguf_dir.dir / "routes.jsonl";
        {
            std::ofstream out(profile_path);
            out << "{\"layer\":0,\"phase\":\"decode\",\"experts\":[";
            bool first = true;
            for (int e = E - 1; e >= 1; --e) {
                for (int rep = 0; rep < e; ++rep) {
                    if (!first) out << ',';
                    first = false;
                    out << e;
                }
            }
            out << "]}\n";
        }
        raw.cfg.moe.route_profile = profile_path.string();

        constexpr int resident = 38;  // 38 * (1536 * 144) = ~8.40 MiB > 8 MiB staging_arena_
        VulkanModelWeights weights(raw.cfg, resident);
        weights.upload(vk, raw, noop_vulkan_hooks(), DType::F16);
        const auto& moe = weights.moe_layers().at(0);
        if (!moe.expert_store || moe.expert_store->has_encoded_planes())
            throw std::runtime_error("Expected non-encoded read-only ExpertStore on uploaded Vulkan MoE layer");
        if (moe.gpu_gate_up_w.nbytes() <= 8ULL * 1024ULL * 1024ULL)
            throw std::runtime_error("Test fixture must span multiple 8 MiB staging chunks");
        if (moe.expert_to_slot.at(E - 1) != 0 || moe.expert_to_slot.at(0) != -1)
            throw std::runtime_error("Expected descending route_profile heat ranking to place expert E-1 at slot 0");

        const auto gpu_gate_up = vk.download(moe.gpu_gate_up_w);
        const auto gpu_down = vk.download(moe.gpu_down_w);
        const size_t gu_unit = moe.expert_store->expert_bytes(0);
        const size_t dn_unit = moe.expert_store->expert_bytes(2);
        for (int slot = 0; slot < resident; ++slot) {
            const auto it = std::find(moe.expert_to_slot.begin(), moe.expert_to_slot.end(), slot);
            if (it == moe.expert_to_slot.end())
                throw std::runtime_error("Missing expert mapping for slot " + std::to_string(slot));
            const int32_t eid = static_cast<int32_t>(it - moe.expert_to_slot.begin());
            const auto ref_gu = moe.expert_store->expert(0, eid);
            const auto ref_dn = moe.expert_store->expert(2, eid);
            if (ref_gu.bytes != gu_unit || ref_dn.bytes != dn_unit ||
                std::memcmp(gpu_gate_up.bytes().data() + slot * gu_unit, ref_gu.values, gu_unit) != 0 ||
                std::memcmp(gpu_down.bytes().data() + slot * dn_unit, ref_dn.values, dn_unit) != 0) {
                throw std::runtime_error("Chunked ExpertStore upload mismatch at slot " + std::to_string(slot));
            }
        }
    }

    // 4. Split-plane Q4_K GGUF parity across full residency, ranked partial residency, hybrid cold fallback, and dynamic cache.
    {
        TestTempDirectory parity_dir("fusionrt_vk_moe_store_parity");
        const auto gguf_path = (parity_dir.dir / "moe_split.gguf").string();
        constexpr int V = 24, H = 256, I = 256, E = 6, top_k = 2;
        std::mt19937_64 rng(8888);
        std::map<std::string, GgufMetaValue> meta{
            {"general.architecture", std::string("qwen3moe")},
            {"qwen3moe.block_count", uint32_t{1}},
            {"qwen3moe.context_length", uint32_t{64}},
            {"qwen3moe.embedding_length", uint32_t{H}},
            {"qwen3moe.attention.head_count", uint32_t{4}},
            {"qwen3moe.attention.head_count_kv", uint32_t{2}},
            {"qwen3moe.feed_forward_length", uint32_t{I}},
            {"qwen3moe.expert_feed_forward_length", uint32_t{I}},
            {"qwen3moe.expert_count", uint32_t{E}},
            {"qwen3moe.expert_used_count", uint32_t{top_k}},
            {"qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f},
            {"qwen3moe.rope.freq_base", 10000.0f},
        };
        HostTensor emb({V, H}, DType::F32);
        {
            std::mt19937_64 emb_rng(8888);
            std::uniform_real_distribution<float> pos_dist(0.2f, 1.0f);
            for (int64_t i = 0; i < emb.desc.numel(); ++i) emb.data<float>()[i] = pos_dist(emb_rng);
        }
        HostTensor router_w = model_io::make_zeros_f32({E, H});
        for (int e = 0; e < E; ++e) {
            float* row = router_w.data<float>() + e * H;
            const float w = (e >= 3) ? (0.3f + 0.1f * (e - 3)) : -0.5f;
            std::fill_n(row, H, w);
        }
        const std::vector<std::pair<std::string, HostTensor>> tensors{
            {"token_embd.weight", std::move(emb)},
            {"output_norm.weight", model_io::make_ones_f32({H})},
            {"output.weight", model_io::make_rand_f32({V, H}, rng, 0.08f)},
            {"blk.0.ffn_norm.weight", model_io::make_ones_f32({H})},
            {"blk.0.ffn_gate_inp.weight", std::move(router_w)},
            {"blk.0.ffn_gate_exps.weight", make_q4k_tensor({E, I, H}, 303)},
            {"blk.0.ffn_up_exps.weight", make_q4k_tensor({E, I, H}, 404)},
            {"blk.0.ffn_down_exps.weight", make_q4k_tensor({E, H, I}, 505)},
        };
        std::string err;
        if (!GgufFile::write_v3(gguf_path, meta, tensors, &err))
            throw std::runtime_error("Failed writing split Q4_K GGUF: " + err);

        const auto route_path = parity_dir.dir / "hot.jsonl";
        {
            std::ofstream out(route_path);
            out << "{\"layer\":0,\"phase\":\"decode\",\"experts\":[5,5,5,4,4,3]}\n";
        }
        const std::vector<int32_t> prompt{1, 5, 9, 13, 17};

        auto run_case = [&](int res, bool dynamic_cache, const std::string& profile) {
            HybridModelConfig cfg;
            cfg.moe.route_profile = profile;
            cfg.moe.dynamic_cache = dynamic_cache;
            FusionModel model(cfg);
            model.set_moe_gpu_experts(vk, res);
            std::string load_err;
            if (!model.load_gguf_vulkan(vk, gguf_path, &load_err, 64))
                throw std::runtime_error("load_gguf_vulkan failed: " + load_err);
            const auto logits = model.forward_prefill_vulkan(vk, prompt, 0);
            model.reset_kv_and_state_vulkan(vk);
            const auto tokens = model.generate_vulkan(vk, prompt, 4);
            return std::pair{logits, tokens};
        };

        const auto [ref_logits, ref_tokens] = run_case(E, false, "");
        // All-hot partial residency (resident=3 with ranked [5,4,3] slots): zero CPU cold fallback -> near-exact match.
        {
            const auto [logits, tokens] = run_case(3, false, route_path.string());
            if (tokens != ref_tokens)
                throw std::runtime_error("All-hot partial ExpertStore Vulkan MoE greedy token mismatch");
            const double err_l2 = rel_l2(logits, ref_logits);
            if (!(err_l2 < 1e-5))
                throw std::runtime_error("All-hot partial ExpertStore Vulkan MoE logits rel_l2=" + std::to_string(err_l2));
        }
        // Mixed cold CPU fallback (ParallelQ8 activations vs GPU FP32) & dynamic cache admission.
        for (const auto& [res, dyn] : std::vector<std::pair<int, bool>>{{2, false}, {2, true}}) {
            const auto [logits, tokens] = run_case(res, dyn, "");
            if (tokens != ref_tokens)
                throw std::runtime_error("Cold-fallback ExpertStore Vulkan MoE greedy token mismatch");
            const double err_l2 = rel_l2(logits, ref_logits);
            if (!(err_l2 < 1e-2))
                throw std::runtime_error("Cold-fallback ExpertStore Vulkan MoE logits rel_l2=" + std::to_string(err_l2));
        }

        // Also validate non-mapped host-backed HostTensor partial upload path without pack_experts().
        model_io::LoadedModelRaw host_raw;
        if (!model_io::parse_gguf_model_raw(gguf_path, 64, host_raw, &err))
            throw std::runtime_error(err);
        auto clone_host = [](const HostTensor& src) {
            const auto dims = src.desc.dimensions();
            HostTensor copy = HostTensor::create({dims.begin(), dims.end()}, src.desc.dtype);
            std::memcpy(copy.storage.data(), src.bytes().data(), src.bytes().size());
            return copy;
        };
        host_raw.layers[0].experts_gate_up = clone_host(host_raw.layers[0].experts_gate_up);
        host_raw.layers[0].experts_up = clone_host(host_raw.layers[0].experts_up);
        host_raw.layers[0].experts_down = clone_host(host_raw.layers[0].experts_down);
        host_raw.layers[0].expert_store.reset();

        VulkanModelWeights w_host(host_raw.cfg, 4);
        w_host.upload(vk, host_raw, noop_vulkan_hooks(), DType::F16);
        const auto& host_moe = w_host.moe_layers().at(0);
        if (!host_moe.gpu_gate_up_w.vk_buffer || !host_moe.gpu_up_w.vk_buffer || !host_moe.gpu_down_w.vk_buffer)
            throw std::runtime_error("Expected resident split MoE GPU buffers for host-backed upload");
        const auto dl = vk.download(host_moe.gpu_up_w);
        const size_t unit = host_raw.layers[0].experts_up.bytes().size() / E;
        if (dl.bytes().size() != 4 * unit ||
            std::memcmp(dl.bytes().data(), host_raw.layers[0].experts_up.bytes().data(), 4 * unit) != 0) {
            throw std::runtime_error("Host-backed partial slice upload mismatch");
        }
    }

    std::cout << "  [PASS] Vulkan load contract boundaries, zero-RAM rejection, and chunked ExpertStore upload\n";
}

}  // namespace fusionrt::test
