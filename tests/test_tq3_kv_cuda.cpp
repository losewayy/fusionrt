#include "fusionrt/cuda_backend.h"
#include "fusionrt/cuda_kernels.h"
#include "fusionrt/sampler.h"
#include "fusionrt/types.h"
#include "core/spec_cost.h"
#include "cuda/sequence/qsa_attention.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace fusionrt;

namespace {

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return -1.0;
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
}

void test_tq3_byte_layout() {
    require(dtype_block_size(DType::TQ3) == 32, "TQ3 block size must be 32");
    require(dtype_type_size(DType::TQ3) == 14, "TQ3 block bytes must be 14 (12B payload + 2B scale)");
    require(kv_is_block_quantized(DType::TQ3), "TQ3 must be block quantized");
    require(is_kv_dtype(DType::TQ3), "TQ3 must be a valid KV dtype");
    require(kv_is_block_quantized(DType::NVFP4), "NVFP4 must be block quantized");
    require(is_kv_dtype(DType::NVFP4), "NVFP4 must be a valid KV dtype");
    const size_t q8 = kv_row_nbytes(DType::Q8_0, 512);
    const size_t k8v4 = kv_row_nbytes(DType::K8V4, 512);
    const size_t k4v4 = kv_row_nbytes(DType::K4V4, 512);
    const size_t nvfp4 = kv_row_nbytes(DType::NVFP4, 512);
    const size_t tq3 = kv_row_nbytes(DType::TQ3, 512);
    require(q8 == 1088 && k8v4 == 832 && k4v4 == 576 && nvfp4 == 576 && tq3 == 448,
            "Unexpected KV bytes per token for Qwen4-like 2x256 KV");
    std::cout << "[PASS] TQ3/NVFP4 byte layout: TQ3=" << tq3 << " NVFP4=" << nvfp4
              << " K4V4=" << k4v4 << " K8V4=" << k8v4 << " Q8_0=" << q8 << " B/tok\n";
}

void test_mtp_depth_warm_recovery() {
    MtpDepthController ctrl;
    // Cold start: M=1..4 all slow with cold page faults, M=4 severely poisoned at 99.6 ms.
    ctrl.observe_draft(3.2);
    ctrl.observe_verify(1, 25.5);
    ctrl.observe_verify(2, 56.9);
    ctrl.observe_verify(3, 78.5);
    ctrl.observe_verify(4, 99.6);
    ctrl.observe_acceptance(1, 0.85);
    ctrl.observe_acceptance(2, 0.82);
    ctrl.observe_acceptance(3, 0.80);

    // Warm phase arrives: M=1..4 drop sharply; verify fast recovery snaps out of cold poison.
    ctrl.observe_verify(1, 14.0);
    ctrl.observe_verify(2, 21.0);
    ctrl.observe_verify(3, 28.0);
    ctrl.observe_verify(4, 30.0);
    const int best = ctrl.best_depth(3);
    require(best == 3, "MtpDepthController must recover from cold poison and select M=4 (k=3)");

    // Ensure exploration visits k=3 even when best starts at 1.
    MtpDepthController probe;
    probe.observe_draft(3.0);
    probe.observe_verify(1, 20.0);
    probe.observe_verify(2, 25.0);
    probe.observe_verify(3, 80.0);
    probe.observe_verify(4, 99.0);
    probe.observe_acceptance(1, 0.90);
    probe.observe_acceptance(2, 0.85);
    probe.observe_acceptance(3, 0.85);
    bool visited_k3 = false;
    for (int r = 0; r < 64; ++r) {
        if (probe.choose_depth(3) == 3) {
            visited_k3 = true;
            break;
        }
    }
    require(visited_k3, "MtpDepthController exploration must revisit k=3 to recover from cold spikes");

    // Simulate CUDA Graph capture skipping observe_verify on the first call of every width k=1..5.
    MtpDepthController sweep;
    sweep.observe_draft(1.0);
    std::array<bool, 6> warm{};
    const double lat[6] = {24.0, 26.0, 30.0, 31.0, 33.0, 35.0};
    for (int r = 0; r < 16; ++r) {
        const int k = sweep.choose_depth(5);
        if (k == 0 || warm[k]) {
            sweep.observe_verify(k + 1, lat[k]);
            for (int d = 1; d <= k; ++d) sweep.observe_acceptance(d, 0.78);
        } else {
            warm[k] = true;
        }
    }
    require(sweep.best_depth(5) >= 4, "MtpDepthController fast sweep must converge past k=1 within 16 rounds despite graph captures");
    std::cout << "[PASS] MtpDepthController warm recovery, fast capture sweep & deep-width re-probing\n";
}

void test_gpu_topk_repeat_and_presence_parity(CudaContext& ctx) {
    constexpr int rows = 4;
    constexpr int vocab = 8192;
    constexpr int k = 20;
    constexpr int repeat_win = 8;
    std::mt19937 rng(20261218u);
    std::normal_distribution<float> dist(0.0f, 3.0f);
    std::vector<float> h_logits(static_cast<size_t>(rows) * vocab);
    for (float& v : h_logits) v = dist(rng);

    std::vector<int32_t> base_tokens = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
    const size_t prompt_tokens = 2;  // Tokens [2..9] belong to completion presence_mask.
    std::vector<int32_t> extra_seen = {111, 222, 333};
    std::vector<uint8_t> h_presence(vocab, 0);
    for (size_t i = prompt_tokens; i < base_tokens.size(); ++i) h_presence[base_tokens[i]] = 1;

    // Make penalized tokens compete at the very top of every row.
    for (int r = 0; r < rows; ++r) {
        float* row = h_logits.data() + static_cast<size_t>(r) * vocab;
        row[30] = 12.0f;   // Slides out of repeat window on row >= 1!
        row[40] = 11.8f;   // Slides out of repeat window on row >= 2!
        row[100] = 12.2f;  // Both presence & repeat penalized on all rows.
        row[111] = 12.1f;  // Extra seen starting at row >= 1.
        row[222] = -2.0f;  // Negative logit repeat_penalty path.
    }

    std::vector<int32_t> repeat_tail(base_tokens.end() - repeat_win, base_tokens.end());

    auto& arena = ctx.scratch_arena();
    auto rewind = arena.scoped_rewind();
    auto* d_logits = static_cast<float*>(arena.alloc(h_logits.size() * sizeof(float)));
    auto* d_presence = static_cast<uint8_t*>(arena.alloc(h_presence.size()));
    auto* d_extra = static_cast<int32_t*>(arena.alloc(extra_seen.size() * sizeof(int32_t)));
    auto* d_repeat = static_cast<int32_t*>(arena.alloc(repeat_tail.size() * sizeof(int32_t)));
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(d_logits, h_logits.data(), h_logits.size() * sizeof(float),
                                        cudaMemcpyHostToDevice, ctx.stream()));
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(d_presence, h_presence.data(), h_presence.size(),
                                        cudaMemcpyHostToDevice, ctx.stream()));
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(d_extra, extra_seen.data(), extra_seen.size() * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, ctx.stream()));
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(d_repeat, repeat_tail.data(), repeat_tail.size() * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, ctx.stream()));

    auto* d_vals = static_cast<float*>(arena.alloc(static_cast<size_t>(rows) * k * sizeof(float)));
    auto* d_ids = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(rows) * k * sizeof(int32_t)));
    void* scratch = arena.alloc(cuda_ops::topk_batch_scratch_bytes(rows, k));

    SamplingParams sp;
    sp.temperature = 1.0f;
    sp.top_k = k;
    sp.top_p = 1.0f;
    sp.min_p = 0.0f;
    sp.presence_penalty = 1.5f;
    sp.repeat_penalty = 1.25f;
    sp.repeat_last_n = repeat_win;
    sp.prompt_tokens = prompt_tokens;

    cuda_ops::topk_batch_f32(d_logits, rows, vocab, k, d_vals, d_ids, ctx.stream(), scratch,
                             d_presence, sp.presence_penalty, d_extra, -1, nullptr,
                             d_repeat, repeat_win, repeat_win, sp.repeat_penalty);
    std::vector<float> gpu_vals(static_cast<size_t>(rows) * k);
    std::vector<int32_t> gpu_ids(static_cast<size_t>(rows) * k);
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(gpu_vals.data(), d_vals, gpu_vals.size() * sizeof(float),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(gpu_ids.data(), d_ids, gpu_ids.size() * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();

    std::vector<int32_t> hist = base_tokens;
    for (int r = 0; r < rows; ++r) {
        const auto cpu_dist = Sampler::distribution(h_logits.data() + static_cast<size_t>(r) * vocab, vocab, hist, sp);
        const auto gpu_dist = Sampler::distribution_topk(
            {gpu_vals.data() + static_cast<size_t>(r) * k, static_cast<size_t>(k)},
            {gpu_ids.data() + static_cast<size_t>(r) * k, static_cast<size_t>(k)}, sp);
        require(cpu_dist.size() == gpu_dist.size(), "GPU repeat/presence top-k size mismatch");
        for (size_t i = 0; i < cpu_dist.size(); ++i) {
            require(cpu_dist[i].second == gpu_dist[i].second, "GPU repeat/presence top-k token ID mismatch");
            require(std::fabs(cpu_dist[i].first - gpu_dist[i].first) < 1e-5,
                    "GPU repeat/presence top-k probability mismatch");
        }
        if (r < static_cast<int>(extra_seen.size())) hist.push_back(extra_seen[r]);
    }
    std::cout << "[PASS] GPU batched topk repeat_penalty + presence_penalty sliding-window parity (rows=4)\n";
}

void test_tq3_attention_accuracy(CudaContext& ctx, int hd) {
    constexpr int seq_len = 256;
    constexpr int nq = 8;
    constexpr int nkv = 2;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    std::mt19937 rng(42 + hd);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<float> h_q(seq_len * nq * hd);
    std::vector<float> h_k(seq_len * nkv * hd);
    std::vector<float> h_v(seq_len * nkv * hd);
    for (auto& x : h_q) x = dist(rng);
    for (int t = 0; t < seq_len; ++t) {
        for (int h = 0; h < nkv; ++h) {
            for (int d = 0; d < hd; ++d) {
                float kv = dist(rng);
                float vv = dist(rng);
                // Inject realistic LLM channel outliers (10x spikes on a few dimensions).
                if (d == 3 || d == 35 || d == 71 || d == 113) kv *= 10.0f;
                if (d == 7 || d == 61) vv *= 8.0f;
                h_k[(t * nkv + h) * hd + d] = kv;
                h_v[(t * nkv + h) * hd + d] = vv;
            }
        }
    }
    std::vector<float> h_q_dec(nq * hd);
    for (auto& x : h_q_dec) x = dist(rng);

    auto run_dtype = [&](DType dt, std::vector<float>& prefill_out, std::vector<float>& decode_out,
                         std::vector<float>& qsa_out) {
        auto rewind = ctx.scratch_arena().scoped_rewind();
        CudaArena kv_arena;
        const size_t page_bytes = kv_row_nbytes(dt, kKvPageTokens * nkv * hd);
        const int pages = (seq_len + kKvPageTokens - 1) / kKvPageTokens;
        kv_arena.init(static_cast<size_t>(pages) * page_bytes + (size_t{1} << 20));
        auto view = make_cuda_kv_view(kv_arena, dt, seq_len, nkv, hd, false);
        std::vector<uint8_t*> host_ptrs(pages);
        for (int p = 0; p < pages; ++p) host_ptrs[p] = static_cast<uint8_t*>(kv_arena.alloc(page_bytes, 256));
        FUSIONRT_CUDA_CHECK(cudaMemcpyAsync(view.pages, host_ptrs.data(), pages * sizeof(uint8_t*),
                                            cudaMemcpyHostToDevice, ctx.stream()));

        auto upload_vec = [&](const std::vector<float>& vec, std::vector<int64_t> shape) {
            auto ht = HostTensor::create(std::move(shape), DType::F32);
            std::memcpy(ht.data<float>(), vec.data(), vec.size() * sizeof(float));
            return ctx.upload(ht);
        };

        auto d_q = upload_vec(h_q, {seq_len, nq * hd});
        auto d_k = upload_vec(h_k, {seq_len, nkv * hd});
        auto d_v = upload_vec(h_v, {seq_len, nkv * hd});
        auto d_out = Tensor::make_contiguous({seq_len, nq * hd}, DType::F32, Backend::CUDA,
            ctx.scratch_arena().alloc(static_cast<size_t>(seq_len) * nq * hd * sizeof(float)));

        cuda_ops::batched_qk_norm_rope_kv_append_f32(
            d_q.ptr<float>(), d_k.ptr<float>(), d_v.ptr<float>(),
            nullptr, nullptr, nullptr, nullptr,
            seq_len, nq, nkv, hd, hd, 0, seq_len, 10000.0f, 1e-6f, true, ctx.stream(),
            nq * hd, nkv * hd, nkv * hd, nullptr, dt, view, false);

        cuda_ops::gqa_prefill_online_f32(
            d_q.ptr<float>(), nq * hd, view, d_out.ptr<float>(),
            seq_len, nq, nkv, hd, 0, scale, ctx.stream());

        auto d_q_dec = upload_vec(h_q_dec, {nq, hd});
        auto d_dec_out = Tensor::make_contiguous({nq, hd}, DType::F32, Backend::CUDA,
            ctx.scratch_arena().alloc(static_cast<size_t>(nq) * hd * sizeof(float)));
        constexpr int max_splits = 4;
        auto* part_out = static_cast<float*>(ctx.scratch_arena().alloc(
            static_cast<size_t>(nq) * max_splits * hd * sizeof(float)));
        auto* part_ml = static_cast<float*>(ctx.scratch_arena().alloc(
            static_cast<size_t>(nq) * max_splits * 2 * sizeof(float)));

        cuda_ops::gqa_splitk_decode_f32(
            d_q_dec.ptr<float>(), nullptr, nullptr, d_dec_out.ptr<float>(), part_out, part_ml,
            nq, nkv, hd, nullptr, seq_len, seq_len, scale, max_splits, ctx.stream(), false, dt,
            nullptr, nullptr, view);

        // QSA sparse attention over 32 selected 4-token blocks + current tail block (splits > 1).
        constexpr int top_k = 32;
        std::vector<int32_t> h_topk(top_k);
        for (int i = 0; i < top_k; ++i) h_topk[i] = i * 2;  // blocks 0, 2, ..., 62
        auto ht_topk = HostTensor::create({1, top_k}, DType::I32);
        std::memcpy(ht_topk.data<int32_t>(), h_topk.data(), top_k * sizeof(int32_t));
        auto d_topk = ctx.upload(ht_topk);
        auto d_qsa_out = Tensor::make_contiguous({nq, hd}, DType::F32, Backend::CUDA,
            ctx.scratch_arena().alloc(static_cast<size_t>(nq) * hd * sizeof(float)));
        const size_t split_floats = cuda_ops::qsa_sparse_gqa_split_floats(1, nq, nkv, hd, top_k);
        float* split_scratch = split_floats > 0
            ? static_cast<float*>(ctx.scratch_arena().alloc(split_floats * sizeof(float)))
            : nullptr;
        cuda_ops::qsa_sparse_gqa_f32(
            d_q_dec.ptr<float>(), nullptr, nullptr, view, d_topk.ptr<int32_t>(),
            d_qsa_out.ptr<float>(), 1, nq, nkv, hd, top_k, seq_len - 1, scale, ctx.stream(),
            split_scratch, split_floats);

        FUSIONRT_CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        auto hp = ctx.download(d_out);
        auto hd_out = ctx.download(d_dec_out);
        auto hqsa_out = ctx.download(d_qsa_out);
        prefill_out.assign(hp.data<float>(), hp.data<float>() + seq_len * nq * hd);
        decode_out.assign(hd_out.data<float>(), hd_out.data<float>() + nq * hd);
        qsa_out.assign(hqsa_out.data<float>(), hqsa_out.data<float>() + nq * hd);
    };

    std::vector<float> ref_p, ref_d, ref_qsa;
    std::vector<float> k8v4_p, k8v4_d, k8v4_qsa;
    std::vector<float> k4_p, k4_d, k4_qsa;
    std::vector<float> nvfp4_p, nvfp4_d, nvfp4_qsa;
    std::vector<float> tq3_p, tq3_d, tq3_qsa;
    run_dtype(DType::F32, ref_p, ref_d, ref_qsa);
    run_dtype(DType::K8V4, k8v4_p, k8v4_d, k8v4_qsa);
    run_dtype(DType::K4V4, k4_p, k4_d, k4_qsa);
    run_dtype(DType::NVFP4, nvfp4_p, nvfp4_d, nvfp4_qsa);
    run_dtype(DType::TQ3, tq3_p, tq3_d, tq3_qsa);

    const double cos_k8v4_qsa = cosine_sim(ref_qsa, k8v4_qsa);
    const double cos_k4_p = cosine_sim(ref_p, k4_p);
    const double cos_k4_d = cosine_sim(ref_d, k4_d);
    const double cos_k4_qsa = cosine_sim(ref_qsa, k4_qsa);
    const double cos_nvfp4_p = cosine_sim(ref_p, nvfp4_p);
    const double cos_nvfp4_d = cosine_sim(ref_d, nvfp4_d);
    const double cos_nvfp4_qsa = cosine_sim(ref_qsa, nvfp4_qsa);
    const double cos_tq3_p = cosine_sim(ref_p, tq3_p);
    const double cos_tq3_d = cosine_sim(ref_d, tq3_d);
    const double cos_tq3_qsa = cosine_sim(ref_qsa, tq3_qsa);

    std::cout << "[INFO] HD=" << hd << " outlier KV attention cosine vs F32:"
              << " NVFP4(4.5b) prefill=" << cos_nvfp4_p << " decode=" << cos_nvfp4_d << " qsa_mma=" << cos_nvfp4_qsa
              << " | TQ3(3.5b) prefill=" << cos_tq3_p << " decode=" << cos_tq3_d << " qsa_mma=" << cos_tq3_qsa
              << " | K4V4(4.5b) prefill=" << cos_k4_p << " decode=" << cos_k4_d << " qsa_mma=" << cos_k4_qsa
              << " | K8V4 qsa_mma=" << cos_k8v4_qsa << "\n";
    // NVFP4 (16-elem FP8 E4M3 micro-scales + E2M1) must beat uniform 32-elem K4V4 on outlier channels.
    require(cos_nvfp4_p >= 0.985, "NVFP4 prefill cosine similarity too low");
    require(cos_nvfp4_d >= 0.970, "NVFP4 decode cosine similarity too low");
    require(cos_nvfp4_qsa >= 0.970, "NVFP4 QSA MMA cosine similarity too low");
    require(cos_nvfp4_p > cos_k4_p, "NVFP4 prefill must exceed K4V4 accuracy on outlier channels");
    // Theoretical 3-bit Gaussian Lloyd-Max optimum is sqrt(1 - 0.03454) ~= 0.9826.
    require(cos_tq3_p >= 0.975, "TQ3 prefill cosine similarity too low");
    require(cos_tq3_d >= 0.955, "TQ3 decode cosine similarity too low");
    require(cos_tq3_qsa >= 0.955, "TQ3 QSA MMA cosine similarity too low");
    require(cos_k4_qsa >= 0.955, "K4V4 QSA MMA cosine similarity too low");
    require(cos_k8v4_qsa >= 0.985, "K8V4 QSA MMA cosine similarity too low");
}

}  // namespace

int main() {
    try {
        test_tq3_byte_layout();
        test_mtp_depth_warm_recovery();
        CudaContext ctx(0, 64, 64);
        test_gpu_topk_repeat_and_presence_parity(ctx);
        test_tq3_attention_accuracy(ctx, 128);
        test_tq3_attention_accuracy(ctx, 256);
        std::cout << "ALL TQ3 KV & MTP TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
