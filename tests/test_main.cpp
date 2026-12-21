#include "test_suites.h"
#include "test_tier3_ngram.h"
#include "test_global_expert_arena.h"
#include "test_elastic_vmm_and_borrower.h"
#include "test_nvfp4_safetensors_loader.h"
#ifdef FUSIONRT_ENABLE_CUDA
#include "test_qwen4exp_ops.h"
#include "test_moe_device_dispatch.h"
#endif

#include <iostream>
#include <stdexcept>
#include <string_view>

#ifdef FUSIONRT_ENABLE_CUDA
void run_dit_ops_tests();
void run_nvfp4_ops_tests();
#endif

using namespace fusionrt;
using namespace fusionrt::test;

int main(int argc, char** argv) {
    std::cout << std::unitbuf;
    try {
        if (argc > 1) {
            if (argc == 2 && std::string_view(argv[1]) == "--sam-micro") {
                micro_sam_draft();
                return 0;
            }
            if (argc == 2 && std::string_view(argv[1]) == "--tier3-ngram") {
                test_tier3_ngram();
                std::cout << "\nTIER 3 N-GRAM TESTS PASSED!\n";
                return 0;
            }
#ifdef FUSIONRT_ENABLE_VULKAN
            if (argc == 2 && std::string_view(argv[1]) == "--vulkan-q4k-int8") {
                test_vulkan_q4k_int8();
                return 0;
            }
            if (argc == 2 && std::string_view(argv[1]) == "--vulkan-moe-store") {
                test_vulkan_moe_store();
                return 0;
            }
            if (argc == 2 && std::string_view(argv[1]) == "--vulkan-moe-prefill") {
                test_vulkan_moe_prefill();
                return 0;
            }
#endif
#ifdef FUSIONRT_ENABLE_CUDA
            if (argc == 2 && std::string_view(argv[1]) == "--cuda-session-slots") {
                test_cuda_session_slots();
                std::cout << "CUDA SESSION SLOT TESTS PASSED!\n";
                return 0;
            }
            if (argc == 2 && std::string_view(argv[1]) == "--gdn-replay") {
                CudaContext cuda_ctx(0, 256, 512);
                test_gdn_replay(cuda_ctx);
                std::cout << "\nGDN REPLAY TESTS PASSED!\n";
                return 0;
            }
            if (argc == 2 && std::string_view(argv[1]) == "--cuda-gated-mmq") {
                CudaContext cuda_ctx(0, 256, 512);
                test_wave_d_gated_mmq(cuda_ctx);
                return 0;
            }
            if (argc == 2 && std::string_view(argv[1]) == "--cuda-streamed-codec-experts") {
                CudaContext cuda_ctx(0, 256, 512);
                test_cuda_streamed_codec_experts(cuda_ctx);
                return 0;
            }
            if (argc == 2 && std::string_view(argv[1]) == "--cuda-moe-window") {
                CudaContext cuda_ctx(0, 256, 512);
                test_cuda_moe_window(cuda_ctx);
                return 0;
            }
            if (argc == 2 && std::string_view(argv[1]) == "--gdn-state-bf16") {
                CudaContext cuda_ctx(0, 256, 512);
                test_gdn_bf16_state_cuda(cuda_ctx);
                return 0;
            }
            if (argc == 2 && std::string_view(argv[1]) == "--qwen4exp-ops") {
                test_qwen4exp_ops();
                std::cout << "\nQWEN4EXP OPS TESTS PASSED!\n";
                return 0;
            }
            if (argc == 2 && std::string_view(argv[1]) == "--cuda-multimodal-cache") {
                CudaContext cuda_ctx(0, 256, 512);
                test_cuda_multimodal_mtp(cuda_ctx);
                test_cuda_graph_kv_headroom(cuda_ctx);
                test_stage7b_cuda_vision();
                std::cout << "\nCUDA MULTIMODAL CACHE TESTS PASSED!\n";
                return 0;
            }
#elif !defined(FUSIONRT_ENABLE_VULKAN)
            (void)argv;
#endif
            throw std::invalid_argument("Unknown test option");
        }
        test_quant_and_io();
        test_sam_draft();
        test_wave1_inputs();
        test_gdn_loader_shapes();
        test_safetensors_moe_attention();
        test_nvfp4_safetensors_loader();
        test_block_diffusion_cpu();
        test_loop_transformer();
        test_frontier_gguf();
        test_q2_k_format();
        test_universal_weight_codecs();
        test_hadamard_cpu();
        test_moe_autofit();
        test_sampling_and_benchmark_gates();
        test_agent_protocols();
        test_agent_reasoning();
        test_device_profile_and_cost_model();
        test_host_cache_budget();
        test_moe_route_heat();
        test_real_bench_fixtures();
        test_global_expert_arena();
        test_elastic_slot_borrower();
        test_tier3_ngram();
#ifdef FUSIONRT_ENABLE_CUDA
        {
            CudaContext cache_ctx(0, 256, 512);
            test_cuda_multimodal_mtp(cache_ctx);
            test_cuda_graph_kv_headroom(cache_ctx);
        }
        CudaContext cuda_ctx(0, 256, 512);
        if (cuda_ctx.device_profile().sm_count != cuda_ctx.info().multi_processor_count ||
            cuda_ctx.device_profile().vram_total_mb !=
                static_cast<double>(cuda_ctx.info().total_vram_bytes) / (1024.0 * 1024.0) ||
            cuda_ctx.cost_hardware().hbm_bw_gbps != cuda_ctx.info().peak_bandwidth_gbps) {
            throw std::runtime_error("CUDA device profile runtime defaults");
        }
        test_cuda_fused_rmsnorm_linear(cuda_ctx);
        test_cuda_failed_graph_recapture(cuda_ctx);
        test_cuda_q2_k(cuda_ctx);
        test_cuda_weight_codecs(cuda_ctx);
        test_cuda_codec_int8(cuda_ctx);
        test_cuda_frontier(cuda_ctx);
        test_cuda_hadamard(cuda_ctx);
        test_cuda_codec_model(cuda_ctx);
        test_cuda_step1_fast_paths(cuda_ctx);
        test_cuda_gated_deltanet_fused_vs_unfused_and_fp64(cuda_ctx);
        test_gdn_replay(cuda_ctx);
        test_gdn_bf16_state_cuda(cuda_ctx);
        test_block_diffusion_cuda(cuda_ctx);
        test_cuda_qk_rope_and_gqa_64k(cuda_ctx);
        test_cuda_graph_and_moe_offload(cuda_ctx);
        test_cuda_wave1_decode(cuda_ctx);
        test_repacked_quants(cuda_ctx);
        run_dit_ops_tests();
        run_nvfp4_ops_tests();
        test_moe_device_dispatch(cuda_ctx);
        test_vmm_elastic_kv(cuda_ctx);
        test_hc8_gated_residual(cuda_ctx);
        test_cuda_wave2_prefill(cuda_ctx);
        test_cuda_sliding_window(cuda_ctx);
        test_cuda_gemma_epilogues(cuda_ctx);
        test_cuda_gemma4_gguf();
#endif
#ifdef FUSIONRT_ENABLE_VULKAN
        test_vulkan_all_devices();
        test_vulkan_batched_vs_unbatched();
        test_vulkan_continued_turn();
#endif
#if defined(FUSIONRT_ENABLE_CUDA) && defined(FUSIONRT_ENABLE_VULKAN)
        test_phase2_loaders_prefill_and_vulkan_e2e(cuda_ctx);
#endif
        test_wave3();
        test_stage7a_json();
        test_stage7b_images_and_protocols();
        test_review_input_validation();
        test_review_gguf_validation();
        test_stage7c_mla();
#ifdef FUSIONRT_ENABLE_CUDA
        test_review_cuda_kernels(cuda_ctx);
        test_wave1_cuda(cuda_ctx);
        test_wave1_http(cuda_ctx);
        test_stage7a_speculative();
        test_review_speculation();
        test_stage7b_cuda_vision();
        test_gemma4v_vision();
        test_chunked_prefill_and_k_quant_gdn();
        test_cuda_session_slots();
        test_tiered_cuda_kv();
        test_cuda_sleep_and_unload();
        test_cuda_native_quantized_moe();
        test_cpu_moe_q8_dots();
        test_cpu_moe_multirow();
        test_long_context_kv_admission();
        test_dense_auto_kv_fallback();
        test_cpu_quantized_moe_parallel();
#endif
        std::cout << "\nALL TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "TEST FAILED: " << e.what() << "\n";
        return 1;
    }
}
