#pragma once

#include "test_support.h"

#ifdef FUSIONRT_ENABLE_CUDA
#include "../src/models/vision_cache.h"
#include "../src/models/vision_workspace.h"
#include "../src/cuda/sequence/dense_attention.h"
namespace fusionrt::test {

inline void test_vision_attention_fp32(CudaContext& ctx) {
    {
        constexpr size_t frame = 4096, scratch = 4 * frame;
        vision_workspace::Requirements need{frame};
        need.stage(vision_workspace::attention_frames, frame / 2);
        const auto minimum = need.plan(scratch);
        const auto tight = need.for_attention(scratch, 2 * frame - 1, minimum);
        const auto tiled = need.for_attention(scratch, 2 * frame, minimum);
        if (tight.extra_bytes != frame + frame / 2 || tiled.extra_bytes != 2 * frame ||
            need.for_attention(6 * frame, 0, need.plan(6 * frame)).extra_bytes)
            throw std::runtime_error("Optional score tile ignored the live vision budget");
    }
    constexpr int dim = 72;
    const float scale = 1.f / std::sqrt(float(dim));
    std::mt19937_64 rng(1305);
    for (const int rows : {19, 513, 3944, 4097, 8160}) {
        auto restore = ctx.scratch_arena().scoped_rewind();
        const int heads = rows >= 3944 ? 1 : 3;
        const int cols = heads * dim, stride = cols + (rows == 19 ? 5 : 0);
        const auto q = rand_f32({rows, stride}, rng, 0.8f);
        const auto k = rand_f32({rows, cols}, rng, 0.8f), v = rand_f32({rows, cols}, rng);
        const auto dq = ctx.upload(q, false), dk = ctx.upload(k, false), dv = ctx.upload(v, false);
        // A full image mask asks the scalar FP32 implementation for the same
        // bidirectional operation, independently of the regular tiled dispatch.
        HostTensor ranges({rows, 2}, DType::I32);
        for (int i = 0; i < rows; ++i) ranges.data<int>()[2 * i + 1] = rows;
        const auto bounds = ctx.upload(ranges, false);
        const auto run = [&](bool masked, double& ms) {
            const auto out = ctx.scratch_arena().alloc_tensor({rows, cols}, DType::F32);
            CudaTimingEvent begin, end;
            begin.record(ctx.stream());
            cuda_ops::gqa_prefill_causal_f32(dq.ptr<float>(), dk.ptr<float>(), dv.ptr<float>(), out.ptr<float>(),
                rows, heads, heads, dim, 0, rows, scale, ctx.stream(), stride, DType::F32, {}, 0, masked,
                masked ? bounds.ptr<int>() : nullptr);
            end.record(ctx.stream());
            end.synchronize();
            ms = end.elapsed_since(begin);
            const auto host = ctx.download(out);
            return std::vector<float>(host.data<float>(), host.data<float>() + rows * cols);
        };
        double scalar_ms = 0, tiled_ms = 0;
        const auto scalar = run(true, scalar_ms);
        const auto tiled = run(false, tiled_ms);
        require_codec_close(DType::F32, "72-wide vision attention vs masked FP32", tiled, scalar);
        std::vector<float> dense;
        if (stride == cols) {
            auto& arena = ctx.scratch_arena();
            const auto out = arena.alloc_tensor({rows, cols}, DType::F32);
            const auto run_dense = [&] {
                return cuda_ops::try_dense_attention_f32(ctx, dq.ptr<float>(), dk.ptr<float>(), dv.ptr<float>(),
                                                          out.ptr<float>(), rows, heads, dim, scale);
            };
            {
                auto small = arena.scoped_rewind();
                arena.alloc(arena.capacity() - arena.used() - 1024, 1);
                if (run_dense()) throw std::runtime_error("Dense attention must respect live scratch");
            }
            const auto before = arena.used();
            CudaTimingEvent begin, end;
            begin.record(ctx.stream());
            if (!run_dense() || arena.used() != before)
                throw std::runtime_error("Dense attention did not return its scratch");
            end.record(ctx.stream());
            end.synchronize();
            const auto host = ctx.download(out);
            dense.assign(host.data<float>(), host.data<float>() + rows * cols);
            require_codec_close(DType::F32, "Dense noncausal attention vs masked FP32", dense, scalar);
            std::cout << "  [PASS] Dense FP32 attention rows=" << rows << " heads=" << heads
                      << " ms=" << end.elapsed_since(begin) << " rel_l2=" << codec_rel_l2(dense, scalar) << '\n';
        }
        if (rows < 3944) {
            std::vector<double> ref(rows * cols);
            for (int i = 0; i < rows; ++i) for (int h = 0; h < heads; ++h) {
                const auto* query = q.data<float>() + i * stride + h * dim;
                auto* out = ref.data() + i * cols + h * dim;
                double sum = 0;
                for (int j = 0; j < rows; ++j) {
                    const int offset = j * cols + h * dim;
                    const double p = std::exp(codec_reference_dot(query, k.data<float>() + offset, dim) * scale);
                    sum += p;
                    for (int d = 0; d < dim; ++d) out[d] += p * v.data<float>()[offset + d];
                }
                for (int d = 0; d < dim; ++d) out[d] /= sum;
            }
            expect_close(tiled, ref, 1e-5, 1e-5, "72-wide FP32 vision attention vs FP64");
            if (!dense.empty()) expect_close(dense, ref, 1e-5, 1e-5, "Dense FP32 vision attention vs FP64");
        } else {
            std::cout << "  [PASS] " << rows << "-patch FP32 attention, one 72-wide head: masked_ms=" << scalar_ms
                      << " tiled_ms=" << tiled_ms << " rel_l2=" << codec_rel_l2(tiled, scalar) << '\n';
        }
    }
}

inline void test_vision_workspace(CudaContext& ctx) {
    test_vision_attention_fp32(ctx);
    // Reproduce a 3944-patch request with a small hidden dimension. Six full
    // matrices fit, but keeping packed QKV as well used to exhaust scratch.
    constexpr int gx = 58, gy = 68, p = 2, h = 72, intermediate = 6 * h, mid = 16 * h;
    constexpr int patches = gx * gy, count = patches / 4;
    constexpr size_t matrix = size_t(patches) * h * sizeof(float);
    std::mt19937_64 rng(761);
    struct Fixture {
        std::string path = "vision-workspace-" + std::to_string(std::random_device{}()) + ".gguf";
        ~Fixture() { std::error_code ignored; std::filesystem::remove(path, ignored); }
    } fixture;
    const std::map<std::string, GgufMetaValue> meta{
        {"general.architecture", std::string("clip")}, {"clip.vision.projector_type", std::string("qwen3vl_merger")},
        {"clip.vision.patch_size", uint32_t{p}}, {"clip.vision.spatial_merge_size", uint32_t{2}},
        {"clip.vision.image_max_pixels", uint32_t{128 * 128 * p * p}},
        {"clip.vision.embedding_length", uint32_t{h}}, {"clip.vision.attention.head_count", uint32_t{1}},
        {"clip.vision.block_count", uint32_t{1}}
    };
    const auto ones = make_ones_f32({h});
    const std::vector<std::pair<std::string, HostTensor>> tensors{
        {"v.patch_embd.weight", rand_f32({h,3,p,p}, rng)}, {"v.patch_embd.weight.1", rand_f32({h,3,p,p}, rng)},
        {"v.position_embd.weight", rand_f32({4,h}, rng)}, {"v.pre_ln.weight", ones}, {"v.post_ln.weight", ones},
        {"v.blk.0.ln1.weight", ones}, {"v.blk.0.ln2.weight", ones},
        {"v.blk.0.attn_qkv.weight", rand_f32({3*h,h}, rng, 0.04f)}, {"v.blk.0.attn_qkv.bias", rand_f32({3*h}, rng)},
        {"v.blk.0.attn_out.weight", rand_f32({h,h}, rng, 0.07f)},
        {"v.blk.0.ffn_up.weight", rand_f32({intermediate,h}, rng, 0.08f)},
        {"v.blk.0.ffn_gate.weight", rand_f32({intermediate,h}, rng, 0.08f)},
        {"v.blk.0.ffn_down.weight", rand_f32({h,intermediate}, rng, 0.03f)},
        {"v.blk.0.ffn_post_norm.weight", ones}, {"v.deepstack.0.norm.weight", make_ones_f32({4*h})},
        {"v.deepstack.0.fc1.weight", rand_f32({mid,4*h}, rng, 0.04f)},
        {"v.deepstack.0.fc2.weight", rand_f32({h,mid}, rng, 0.04f)},
        {"mm.0.weight", rand_f32({mid,4*h}, rng, 0.04f)}, {"mm.2.weight", rand_f32({h,mid}, rng, 0.04f)}
    };
    std::string error;
    if (!GgufFile::write_v3(fixture.path, meta, tensors, &error)) throw std::runtime_error(error);
    const auto plan = VisionEncoder::plan_weights(fixture.path);
    VisionEncoder resident(ctx, plan, h);
    const auto streamed = VisionEncoder::create_streamed(ctx, plan, h);
    Image image{gx * p, gy * p, std::vector<uint8_t>(patches * p * p * 3)};
    for (auto& value : image.rgb) value = static_cast<uint8_t>(rng());

    auto& scratch = ctx.scratch_arena();
    const auto capacity = scratch.capacity();
    const auto base = scratch.base();
    const auto reference = resident.encode(ctx, image, count + 1);
    if (reference.rows.shape[0] != count || reference.deepstack.size() != 1)
        throw std::runtime_error("Missing reference vision features");
    const auto compare = [&](const Tensor& actual, const Tensor& expected) {
        const auto result = ctx.download(actual), want = ctx.download(expected);
        if (actual.shape != expected.shape || actual.dtype != DType::F32)
            throw std::runtime_error("Image feature shape changed under limited scratch");
        require_codec_close(DType::F32, "tiled image features", {result.data<float>(), count * h}, {want.data<float>(), count * h});
    };
    const auto check = [&](const VisionEncoder& encoder, size_t available) {
        auto restore = scratch.scoped_rewind();
        scratch.alloc(capacity - available - 256);
        const auto sentinel = rand_f32({13}, rng);
        const auto prefix = ctx.upload(sentinel, false);
        const auto used = scratch.used();
        const auto output = encoder.encode(ctx, image, count + 1);
        if (scratch.base() != base || scratch.capacity() != capacity || scratch.used() != used ||
            ctx.download(prefix).storage != sentinel.storage)
            throw std::runtime_error("Vision encoding changed the caller's scratch arena");
        if (output.grid_width != gx / 2 || output.grid_height != gy / 2 || output.deepstack.size() != 1)
            throw std::runtime_error("Image grid or DeepStack features changed under limited scratch");
        compare(output.rows, reference.rows);
        compare(output.deepstack.front(), reference.deepstack.front());
    };
    CachedVisionImage cache;
    cache.remember(ctx, resident, image, reference);
    if (cache.matches(resident, image)) {
        const auto again = resident.encode(ctx, image, count + 1, 0, &cache);
        if (!again.reused || again.deepstack.size() != reference.deepstack.size() ||
            ctx.download(again.rows).storage != ctx.download(reference.rows).storage ||
            ctx.download(again.deepstack.front()).storage != ctx.download(reference.deepstack.front()).storage)
            throw std::runtime_error("Vision replay changed image features");
        Image changed = image;
        changed.rgb.front() ^= 1;
        if (cache.matches(resident, changed) || cache.matches(*streamed, image))
            throw std::runtime_error("Vision replay crossed pixel or encoder identity");
        bool rejected = false;
        try { (void)resident.encode(ctx, image, count, 0, &cache); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("Vision replay bypassed context admission");
        std::vector<CachedVisionImage> slots(1);
        slots.front() = std::move(cache);
        const Image* inserted[]{&changed, &image};
        align_vision_cache(slots, resident, inserted);
        if (slots[0].matches(resident, changed) || !slots[1].matches(resident, image))
            throw std::runtime_error("Inserting an attachment lost the original image");
        const Image* remaining[]{&image};
        align_vision_cache(slots, resident, remaining);
        const auto moved = resident.encode(ctx, image, count + 1, 0, &slots.front());
        if (slots.size() != 1 || !moved.reused ||
            ctx.download(moved.deepstack.front()).storage != ctx.download(reference.deepstack.front()).storage)
            throw std::runtime_error("Removing the first attachment lost cached DeepStack features");
    }
    check(resident, 6 * matrix);
    check(*streamed, 6 * matrix);
    // Too small even for Q/K/V and residual. The temporary allocation must
    // survive through synchronization and leave the text graph's arena intact.
    check(*streamed, 3 * matrix);
    // Cross the register-softmax fast path's row limit. Full-context tiled
    // attention must still see every patch, including under tight scratch.
    {
        constexpr int side = 68, cells = side * side / 4;
        Image larger{side * p, side * p, std::vector<uint8_t>(side * side * p * p * 3)};
        for (auto& value : larger.rgb) value = static_cast<uint8_t>(rng());
        if (plan.info().patch_grid(larger) != std::pair{side, side})
            throw std::runtime_error("GGUF area metadata did not preserve a >4096 patch grid");
        const auto full = resident.encode(ctx, larger, cells + 1);
        auto restore = scratch.scoped_rewind();
        scratch.alloc(capacity - 3 * matrix);
        const auto tiled = streamed->encode(ctx, larger, cells + 1);
        if (full.rows.shape[0] != cells || tiled.rows.shape[0] != cells ||
            tiled.grid_width != side / 2 || tiled.grid_height != side / 2)
            throw std::runtime_error("Large-image workspace changed the planned grid");
        const auto actual = ctx.download(tiled.rows), expected = ctx.download(full.rows);
        require_codec_close(DType::F32, "large image rows", {actual.data<float>(), cells * h},
                            {expected.data<float>(), cells * h});
    }
    std::cout << "  [PASS] Full image grid, resident and streamed QKV/FFN/DeepStack under limited CUDA scratch\n";
}

}  // namespace fusionrt::test
#endif
