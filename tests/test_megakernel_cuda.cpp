#include "cuda/jit/megakernel_jit.h"
#include "cuda/jit/nvrtc_jit_cache.h"
#include "fusionrt/gguf.h"
#include "fusionrt/models.h"
#include "models/cuda_executor.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace fusionrt {

struct CudaReviewTestAccess {
    static bool warmed(const FusionModel& model) { return model.executor_->megakernel_ != nullptr; }
    static const auto& kv(const FusionModel& model) { return model.sessions_->kv(); }
    static cudaGraph_t graph(const FusionModel& model) { return model.executor_->megakernel_->graph_.graph_; }
    static CudaMegakernel& bind(FusionModel& model, CudaContext& ctx) {
        auto& mega = *model.executor_->megakernel_;
        if (!mega.bind(ctx, *model.sessions_)) throw std::runtime_error("could not bind test megakernel");
        return mega;
    }
    static size_t workspace(const FusionModel& model) { return model.executor_->megakernel_->arena_.capacity(); }
    static void reject_next_launch(FusionModel& model) {
        auto& mega = *model.executor_->megakernel_;
        mega.invalidate();
        mega.kernel_.grid = 0;
    }
};

} // namespace fusionrt

namespace {

using namespace fusionrt;
constexpr int hidden = 256, intermediate = 512, heads = 2, vocab = 512, layers = 2;
constexpr int hd = cuda_jit::mega_head_dim;

void require(bool condition, const char* text) {
    if (!condition) throw std::runtime_error(text);
}

void environment(const char* name, const std::string& value) {
#ifdef _WIN32
    if (_putenv_s(name, value.c_str())) throw std::runtime_error("set test environment");
#else
    if (setenv(name, value.c_str(), 1)) throw std::runtime_error("set test environment");
#endif
}

void fixture(const std::filesystem::path& path) {
    std::map<std::string, GgufMetaValue> meta{
        {"general.architecture", std::string("qwen3")},
        {"qwen3.embedding_length", uint32_t(hidden)}, {"qwen3.feed_forward_length", uint32_t(intermediate)},
        {"qwen3.block_count", uint32_t(layers)}, {"qwen3.context_length", uint32_t(640)},
        {"qwen3.attention.head_count", uint32_t(heads)}, {"qwen3.attention.head_count_kv", uint32_t(heads)},
        {"qwen3.attention.key_length", uint32_t(hd)}, {"qwen3.attention.value_length", uint32_t(hd)},
        {"qwen3.attention.layer_norm_rms_epsilon", 1e-6f}, {"qwen3.rope.freq_base", 1000000.f}};
    std::mt19937_64 rng(33);
    std::vector<std::pair<std::string, HostTensor>> tensors;
    const auto weight = [&](const std::string& name, int rows, int cols, DType type) {
        auto t = HostTensor::create({rows, cols}, type);
        for (auto& byte : t.storage) byte = static_cast<uint8_t>(rng());
        const int blocks = rows * cols / 256;
        for (int i = 0; i < blocks; ++i) {
            if (type == DType::Q6_K) {
                auto& block = t.data<BlockQ6_K>()[i];
                block.d = fp32_to_fp16(0.0003f);
                for (auto& factor : block.scales) factor = int8_t(1 + rng() % 4);
            } else {
                auto& block = t.data<BlockQ4_K>()[i];
                block.d = fp32_to_fp16(0.00007f);
                block.dmin = fp32_to_fp16(0.0005f);
            }
        }
        tensors.emplace_back(name, std::move(t));
    };
    const auto norm = [&](const std::string& name, int size) {
        auto tensor = HostTensor::create({size}, DType::F32);
        std::fill_n(tensor.data<float>(), size, 1.f);
        tensors.emplace_back(name, std::move(tensor));
    };
    weight("token_embd.weight", vocab, hidden, DType::Q6_K);
    norm("output_norm.weight", hidden);
    for (int i = 0; i < layers; ++i) {
        const auto p = "blk." + std::to_string(i) + ".";
        weight(p + "attn_q.weight", heads * hd, hidden, DType::Q4_K);
        weight(p + "attn_k.weight", heads * hd, hidden, DType::Q4_K);
        weight(p + "attn_v.weight", heads * hd, hidden, DType::Q6_K);
        weight(p + "attn_output.weight", hidden, heads * hd, DType::Q4_K);
        weight(p + "ffn_gate.weight", intermediate, hidden, DType::Q4_K);
        weight(p + "ffn_up.weight", intermediate, hidden, DType::Q6_K);
        weight(p + "ffn_down.weight", hidden, intermediate, DType::Q6_K);
        norm(p + "attn_norm.weight", hidden);
        norm(p + "attn_q_norm.weight", hd);
        norm(p + "attn_k_norm.weight", hd);
        norm(p + "ffn_norm.weight", hidden);
    }
    std::string err;
    if (!GgufFile::write_v3(path.string(), meta, tensors, &err)) throw std::runtime_error(err);
}

void load(FusionModel& model, CudaContext& ctx, const std::filesystem::path& path, bool mega) {
    environment("FUSIONRT_MEGAKERNEL", mega ? "1" : "0");
    std::string err;
    if (!model.load_gguf(ctx, path.string(), &err, 640, true)) throw std::runtime_error(err);
    require(CudaReviewTestAccess::warmed(model) == mega, "megakernel did not follow the runtime gate");
}

std::vector<int32_t> prefix(int length) {
    std::vector<int32_t> ids(length);
    for (int i = 0; i < length; ++i) ids[i] = (i * 97 + 19) % vocab;
    return ids;
}

struct Difference {
    double max_abs = 0, ab = 0, aa = 0, bb = 0;
    void add(const std::vector<float>& a, const std::vector<float>& b) {
        require(a.size() == b.size(), "mismatched reference shape");
        for (size_t i = 0; i < a.size(); ++i) {
            const double x = a[i], y = b[i];
            require(std::isfinite(x) && std::isfinite(y), "non-finite result");
            max_abs = std::max(max_abs, std::abs(x - y));
            ab += x * y;
            aa += x * x;
            bb += y * y;
        }
    }
    double cosine() const { return ab / std::sqrt(aa * bb); }
};

std::vector<float> read_kv(CudaContext& ctx, const FusionModel& model, int pos) {
    std::vector<float> out;
    const int offset = pos % kKvPageTokens;
    for (const auto& view : CudaReviewTestAccess::kv(model)) {
        uint8_t* addr = nullptr;
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(&addr, view.pages + pos / kKvPageTokens, sizeof(addr),
                                           cudaMemcpyDeviceToHost, ctx.stream()));
        ctx.synchronize();
        require(addr, "missing KV page");
        std::vector<uint8_t> bytes(view.page_bytes());
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(bytes.data(), addr, bytes.size(), cudaMemcpyDeviceToHost, ctx.stream()));
        ctx.synchronize();
        const auto half_at = [&](size_t i) {
            uint16_t bits;
            std::memcpy(&bits, bytes.data() + i, sizeof(bits));
            return fp16_to_fp32(bits);
        };
        for (size_t plane : {size_t(0), view.plane_bytes}) {
            for (int h = 0; h < heads; ++h) {
                for (int col = 0; col < hd; ++col) {
                    if (view.dtype == DType::F16) {
                        out.push_back(half_at(plane + 2 * ((offset * heads + h) * hd + col)));
                    } else {
                        const int row = h * kKvPageTokens + offset;
                        const float scale = half_at(plane + view.elements + 2 * (row * (hd / 32) + col / 32));
                        out.push_back(scale * static_cast<int8_t>(bytes[plane + row * hd + col]));
                    }
                }
            }
        }
    }
    return out;
}

void verify_graph_replay(CudaContext& ctx, FusionModel& reference, FusionModel& model, int pos) {
    auto& mega = CudaReviewTestAccess::bind(model, ctx);
    CudaArena arena;
    arena.init(2 * vocab * sizeof(float) + hidden * sizeof(float) + 4 * 256);
    auto logits = arena.alloc_tensor({2, vocab}, DType::F32);
    auto hidden_state = arena.alloc_tensor({hidden}, DType::F32);
    auto inputs = arena.alloc_tensor({2, 3}, DType::I32);
    CudaGraphExec graph;
    for (int i = 0; i < 2; ++i) {
        auto out = logits.slice_dim0(i, 1);
        auto other_out = logits.slice_dim0(1 - i, 1);
        auto* input = inputs.slice_dim0(i, 1).ptr<int>();
        const auto args = mega.step(hidden_state.ptr<float>(), out.ptr<float>(), input, input + 1, input + 2);
        graph.capture(ctx.stream(), [&] { require(mega.launch(ctx, args), "test cooperative launch rejected"); });
        for (int replay = 0; replay < 2; ++replay) {
            const int token = 1 + 2 * i + replay;
            const auto expected = reference.forward_token_cuda(ctx, token, pos, true, false);
            const int step[]{token, pos, pos + 1};
            FUSIONRT_CUDA_CHECK(cudaMemsetAsync(logits.ptr(), 0xFF, logits.nbytes(), ctx.stream()));
            FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(input, step, sizeof(step), cudaMemcpyHostToDevice, ctx.stream()));
            graph.launch(ctx.stream());
            const auto actual = ctx.download(out);
            const auto untouched = ctx.download(other_out);
            Difference diff;
            diff.add(expected, {actual.data<float>(), actual.data<float>() + vocab});
            require(diff.max_abs <= 0.003 && diff.cosine() >= 0.99999, "Graph replay read stale input or logits");
            require(std::all_of(untouched.data<float>(), untouched.data<float>() + vocab,
                                [](float x) { return std::isnan(x); }), "Graph replay wrote the old output address");
        }
    }
}

void verify_shape_limits() {
    using namespace cuda_jit;
    MegakernelSpec spec{hidden, intermediate, heads, heads, layers, vocab, DType::Q6_K, DType::Q6_K, DType::F16, 640};
    require(megakernel_workspace(spec).has_value(), "valid megakernel shape rejected");
    auto large = spec;
    large.context = std::numeric_limits<int>::max();
    require(megakernel_source(large).empty(), "oversized RoPE table reached source generation");
    large = spec;
    large.intermediate = 1 << 30;
    require(!megakernel_workspace(large), "projection dimensions exceed the index contract");
    large = spec;
    large.hidden = 4096;
    large.vocab = 100000;
    require(!megakernel_workspace(large), "large Q6_K output head reached Stage 4");
}

void parity(CudaContext& ctx, const std::filesystem::path& path, DType dtype) {
    ctx.set_kv_dtype(dtype);
    FusionModel reference({}), mega({});
    load(reference, ctx, path, false);
    load(mega, ctx, path, true);
    Difference logits, kv;
    for (int length : {126, 510}) {
        const auto ids = prefix(length);
        reference.reset_kv_and_state(ctx);
        mega.reset_kv_and_state(ctx);
        reference.forward_prefill_cuda(ctx, ids, 0);
        mega.forward_prefill_cuda(ctx, ids, 0);
        const auto previous = read_kv(ctx, mega, length - 1);
        for (int pos = length; pos < length + 5; ++pos) {
            const int token = (pos * 97 + 19) % vocab;
            const auto a = reference.forward_token_cuda(ctx, token, pos, true, true);
            const auto b = mega.forward_token_cuda(ctx, token, pos, true, true);
            logits.add(a, b);
            kv.add(read_kv(ctx, reference, pos), read_kv(ctx, mega, pos));
        }
        require(previous == read_kv(ctx, mega, length - 1), "megakernel overwrote earlier KV");
    }
    verify_graph_replay(ctx, reference, mega, 510);
    GenerationOptions options;
    options.sampling.temperature = 0.f;
    options.sampling.top_k = 1;
    options.sampling.repeat_penalty = 1.f;
    auto ids = prefix(126);
    GenerationStats stats;
    const auto a = reference.generate_cuda(ctx, ids, 24, true, true, nullptr, false, 0, -1, options);
    const auto b = mega.generate_cuda(ctx, ids, 24, true, true, &stats, false, 0, -1, options);
    require(stats.used_cuda_graph, "greedy megakernel did not replay a graph");
    auto graph = CudaReviewTestAccess::graph(mega);
    require(graph, "missing persistent decode graph");
    size_t nodes = 0;
    FUSIONRT_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &nodes));
    require(nodes == 1, "generated graph should contain exactly one kernel");
    cudaGraphNode_t node{};
    FUSIONRT_CUDA_CHECK(cudaGraphGetNodes(graph, &node, &nodes));
    cudaGraphNodeType type{};
    FUSIONRT_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
    require(type == cudaGraphNodeTypeKernel, "generated graph did not contain a kernel");
    std::cout << dtype_name(dtype) << " logits max_abs=" << logits.max_abs << " cos=" << logits.cosine()
              << " KV max_abs=" << kv.max_abs << " cos=" << kv.cosine() << " greedy_ids=" << (a == b) << '\n';
    require(logits.max_abs <= 0.003 && logits.cosine() >= 0.99999, "single-step logits parity");
    require(kv.max_abs <= 0.015 && kv.cosine() >= 0.99999, "paged KV state parity");
    require(a.size() == ids.size() + 24 && a == b, "greedy generation IDs");

    mega.sleep_cuda(ctx);
    require(CudaReviewTestAccess::workspace(mega) == 0, "sleep retained optional megakernel VRAM");
    require(mega.wake_cuda(ctx), "could not wake megakernel model");
    require(mega.generate_cuda(ctx, ids, 24, true, true, nullptr, false, 0, -1, options) == a &&
            CudaReviewTestAccess::workspace(mega) != 0, "wake did not restore megakernel decode");
    CudaReviewTestAccess::reject_next_launch(mega);
    mega.reset_kv_and_state(ctx);
    require(mega.generate_cuda(ctx, ids, 24, true, true, nullptr, false, 0, -1, options) == a &&
            CudaReviewTestAccess::workspace(mega) == 0, "rejected cooperative launch did not fall back cleanly");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("expected test output directory and run mode");
        const auto root = std::filesystem::absolute(argv[1]);
        std::filesystem::create_directories(root);
        environment("FUSIONRT_JIT_CACHE_DIR", (root / "test-cubin").string());
        environment("FUSIONRT_NVRTC_JIT_EXPERIMENTAL", "0");
        const auto devices = CudaContext::enumerate_devices();
        int cooperative = 0;
        if (devices.empty() || devices[0].sm_major < 8 ||
            cuDeviceGetAttribute(&cooperative, CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, 0) != CUDA_SUCCESS || !cooperative)
            return 77;
        CudaContext ctx(0, 0, 32);
        auto* cache = ctx.nvrtc_jit_cache();
        if (!cache) return 77;
        DeviceProfile profile;
        profile.calibrated = true;
        profile.sm_count = ctx.info().multi_processor_count;
        ctx.set_device_profile(profile);
        const auto path = root / "test-megakernel.gguf";
        if (std::string_view(argv[2]) == "warm") {
            const auto before = cache->stats();
            FusionModel model({});
            ctx.set_kv_dtype(DType::F16);
            load(model, ctx, path, true);
            const auto stats = cache->stats();
            const auto ms = stats.disk_cubin_ms - before.disk_cubin_ms;
            std::cout << "new process: disk CUBIN load_ms=" << ms << '\n';
            require(stats.disk_cubin - before.disk_cubin == 1 && stats.compiled == before.compiled,
                    "expected a native disk CUBIN hit without recompilation");
        } else {
            verify_shape_limits();
            fixture(path);
            {
                const auto before = cache->stats();
                FusionModel multi_slot({});
                multi_slot.set_num_slots(2);
                ctx.set_kv_dtype(DType::F16);
                environment("FUSIONRT_MEGAKERNEL", "1");
                std::string err;
                if (!multi_slot.load_gguf(ctx, path.string(), &err, 640, true)) throw std::runtime_error(err);
                require(!CudaReviewTestAccess::warmed(multi_slot) && cache->stats().compiled == before.compiled,
                        "multi-slot setup attempted megakernel prewarm");
            }
            parity(ctx, path, DType::F16);
            parity(ctx, path, DType::Q8_0);
        }
        std::cout << "ALL TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "megakernel CUDA test: " << e.what() << '\n';
        return 1;
    }
}
