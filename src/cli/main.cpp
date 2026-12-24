#include "fusionrt/cost_model.h"
#include "fusionrt/bench.h"
#include "fusionrt/gguf.h"
#include "fusionrt/json.h"
#include "fusionrt/models.h"
#include "fusionrt/safetensors.h"
#include "fusionrt/server.h"
#include "fusionrt/tokenizer.h"
#include "fusionrt/vision.h"
#include "cli_args.h"
#include "auto_defaults.h"
#include "presets.h"
#include "../bench/real_bench.h"
#include "../io/spec_corpus.h"
#include "../server/agent.h"
#include "../models/loop_plan.h"
#ifdef FUSIONRT_ENABLE_CUDA
#include "fusionrt/cuda_backend.h"
#include "../core/moe_route_trace.h"
#include "../core/moe_residency.h"
#include "../models/cuda_placement.h"
#include "../models/cuda_dflash2.h"
#include "../models/cuda_moe_window.h"
#include "../models/model_loader.h"
#endif
#ifdef FUSIONRT_ENABLE_VULKAN
#include "fusionrt/vulkan_backend.h"
#endif
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <system_error>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#endif

using namespace fusionrt;
using fusionrt::cli::parse_integer;

namespace {

constexpr int kExplicitCudaUbatchMax = 2 * kMoePrefillUbatchMax;

double parse_nonnegative_seconds(std::string_view option, std::string_view value) {
    if (value.empty()) throw std::invalid_argument("Invalid number for " + std::string(option) + ": empty");
    std::string raw(value);
    size_t idx = 0;
    const double seconds = std::stod(raw, &idx);
    if (idx != raw.size() || !std::isfinite(seconds) || seconds < 0.0) {
        throw std::invalid_argument("Expected non-negative number for " + std::string(option) + ": " + raw);
    }
    return seconds;
}

Backend parse_cli_backend(std::string_view name) {
    if (name == "cuda") return Backend::CUDA;
    if (name == "vulkan") return Backend::Vulkan;
    return Backend::CPU;
}

void validate_experimental_loop_cli(const std::string& spec, Backend backend,
                                    bool dflash2, bool spec_mtp, bool fit) {
    const auto parsed = LoopSpec::parse(spec);
    if (!parsed.active()) return;
    if (backend != Backend::CUDA) {
        throw std::invalid_argument("--experimental-loop-layers requires the CUDA backend");
    }
    if (dflash2) {
        throw std::invalid_argument("--experimental-loop-layers cannot be combined with --dflash2");
    }
    if (spec_mtp) {
        throw std::invalid_argument("--experimental-loop-layers cannot be combined with --spec-mtp or --mtp-model");
    }
    if (fit) {
        throw std::invalid_argument("--experimental-loop-layers cannot be combined with --fit (use --no-fit)");
    }
    std::cerr << "[EXPERIMENTAL] Loop Transformer enabled: " << parsed.to_string() << '\n';
}

void print_usage(std::string_view command = {}) {
    const auto show = [&](std::string_view name) { return command.empty() || command == name; };
    const auto sampling = "  [--temp N] [--top-k N] [--top-p N] [--min-p N] [--repeat-penalty N] [--presence-penalty N]";
    const auto seed_option = " [--seed N]\n";
    const auto chat_options = "  [--reasoning-effort off|low|medium|high|xhigh] [--enable-thinking|--no-thinking]\n"
                              "  [--chat-template auto|chatml|qwen35|qwen4|llama3|gemma|gemma4|deepseek|mistral|phi|glm|harmony|jinja|plain] [--chat-template-file PATH]\n";
    const auto placement = "  CUDA: [--kv-dtype auto|f32|f16|bf16|fp8|q8_0|k8v4|k4v4|nvfp4|tq3] [--profile FILE|--no-profile] [--threads N] [--cpu-affinity auto|spread|none]\n"
                           "  CUDA: [--fit|--no-fit] [--kv-vram-mb MiB] [--host-kv-mb MiB] [--nvme-kv-gb GiB] [--nvme-kv-dir PATH] [--kv-cache-dir PATH] [--kv-cache-gb GiB]\n"
                           "        [--kv-cache-min-tokens N] [--gdn-state-dtype fp32|bf16]\n"
                           "  [--moe-gpu-experts N] [--moe-pcie-frac auto|0..1] [--moe-route-profile FILE] [--moe-dynamic-cache]\n"
                           "  [--moe-global-arena|--no-moe-global-arena] [--moe-fprof FILE|--no-moe-fprof] [--save-moe-fprof FILE]\n"
                           "  [--ngram-table FILE] [--vram-reserve-mib N] [--ram-reserve-mib N] (extra placement reserves; default 0)\n"
                           "  [--pin-l2 auto|0|GiB|--no-pin-l2] [--hc8|--no-hc8] [--mtp-draft-q2]\n";
    const auto vulkan = "  Vulkan: [--kv-dtype auto|f32|f16|bf16|fp8|q8_0|k8v4|k4v4] [--profile FILE|--no-profile]\n";
    const auto elastic = "  [--elastic-vram|--no-elastic-vram] (enabled by default)\n";
    const auto cuda_draft = "  CUDA: [--dflash2 HF_DIR] [--draft-tokens N] [--adaptive-draft|--no-adaptive-draft] [--dflash2-pin-graph|--no-dflash2-pin-graph]\n"
                            "        DFlash 2 defaults to 7 proposals. Adaptive width is automatic for eligible partial MoE offload.\n"
                            "        [--mtp-draft-head auto|native|q4] (MTP only)\n";
    const auto vision_source = "  --mmproj accepts a GGUF projector or, on CUDA, a matching Safetensors vision directory.\n";
    const auto speculative = "  [--spec-ngram K | --no-spec-ngram | --draft-model GGUF | --spec-mtp | --mtp-model GGUF | --no-spec-mtp] [--draft-tokens N|auto] [--spec-p-min N]\n"
                             "  [--spec-corpus FILE-OR-DIR ...] (run, serve, bench-real; defaults to --spec-ngram 7)\n"
                             "  Native MTP is opt-in. CUDA --fit, CUDA Graph, CPU affinity and companion --mmproj can be selected automatically.\n";
    const auto experimental_loop = "  [--experimental-loop-layers START:END[:REPEATS[:LAMBDA[:pin]]]] [experimental] (CUDA)\n";
    if (command.empty()) std::cout << "fusionrt " << FUSIONRT_VERSION
        << "\nUsage: fusionrt <info|presets|run|chat|serve|inspect|bench-model|bench|bench-real|eval-ppl|eval-logits> [options]\n"
        << "Use fusionrt <command> --help for details. generate is an alias for run.\n"
        << "Any command accepts [--preset NAME [--preset-file PATH]] to prepend saved CLI options.\n";
    if (show("run")) std::cout << "fusionrt run [--model PATH] [--arch dense|hybrid|moe] [--dtype f32|f16|bf16|q4|q8]\n"
        << "  [--ubatch N (CUDA prefill chunk limit)]\n"
        << "  [--backend cuda|vulkan] [--vk-device N] [--prompt TEXT] [--steps N] [--max-seq N] [--chat]\n"
        << "  [--stream] [--ignore-eos] [--chatml] [--graph|--no-graph] [--unfused]\n"
        << "  [--block-diffusion] (Clover preview weights, CUDA)\n"
        << experimental_loop
        << "  [--json|--json-grammar] [--mmproj PATH|--no-mmproj] [--image PATH]...\n" << vision_source
        << "  CUDA: [--slots N] [--warmup N]\n"
        << cuda_draft << "        DFlash 2 requires a fresh prompt and supports image input on compatible targets.\n"
        << "  CUDA: [--profile-ops FILE] [--trace-layers FILE] [--trace-moe] [--trace-moe-routes FILE] [--cpu-moe-f32]\n"
        << sampling << seed_option << chat_options << placement << vulkan << elastic << speculative << "  --steps defaults to 512 for real models and 16 for synthetic models.\n";
    if (show("chat")) std::cout << "fusionrt chat --model PATH [--system TEXT] [--max-tokens N] [--max-seq N] [--graph|--no-graph]\n"
        << sampling << seed_option << chat_options << placement;
    if (show("serve")) std::cout << "fusionrt serve --model PATH [--host HOST] [--port N] [--max-seq N (default 4096)] [--slots N]\n"
        << "  [--dashboard-port N] (extra read-only loopback port for the bundled dashboard)\n"
        << "  [--max-identical-token-run N] (abort identical-token loop after N tokens; 0 disables, default 256)\n"
        << "  [--backend cuda|vulkan] [--vk-device N] [--mmproj PATH|--no-mmproj] [--image PATH]...\n" << vision_source
        << "  CUDA: [--graph|--no-graph] [--block-diffusion] [--trace-moe-routes FILE]\n"
        << experimental_loop
        << "        [--lazy] [--idle-sleep SEC] [--idle-unload SEC]\n"
        << cuda_draft
        << "  CUDA GGUF: [--preflight] (report planned placement as JSON)\n"
        << sampling << "\n  Set seed in each HTTP request body. Omit it for a fresh seed.\n"
        << chat_options << placement << vulkan << elastic << speculative;
    if (show("inspect")) std::cout << "fusionrt inspect --model PATH [--max-seq N] [--device-memory [--mmproj PATH|--no-mmproj]]\n"
        << vision_source << "  CUDA placement flags require --device-memory.\n" << placement;
    if (show("bench-model")) std::cout << "fusionrt bench-model --model PATH [--pp N] [--tg N] [--decode-prefix N]\n"
        << "  [--backend cuda|vulkan] [--vk-device N] [--ubatch N] [--reps N] [--graph|--no-graph] [--profile-ops FILE]\n"
        << placement << vulkan << "  Vulkan benchmark speculation:\n" << speculative;
    if (show("bench")) std::cout << "fusionrt bench [--suite all|fusions|blocks|vulkan|mmq] [--output FILE] [--vk-device N]\n";
    if (show("bench-real")) std::cout << "fusionrt bench-real --model PATH [-t conv,struct,prose,code|all] [-p 0,4096,16384] [-r N]\n"
        << "  [--decode-tokens N] [--output FILE] [--json] [--token-ids] [--graph|--no-graph] [--max-seq N]\n"
        << cuda_draft
        << sampling << seed_option
        << "  Sampling defaults to greedy (--temp 0 --top-k 1).\n"
        << "  Default/all: conv,struct,prose. Select code explicitly.\n" << speculative
        << placement << "  Real-prompt cold/warm decode, prefill, expert hit and MTP acceptance report (CUDA).\n";
    if (show("eval-ppl")) std::cout << "fusionrt eval-ppl --model PATH [--prompt TEXT|--prompt-file PATH] [--tokens N] [--max-seq N]\n"
        << "  [--graph|--no-graph] [--unfused]\n"
        << "  [--spec-mtp [--draft-tokens N|auto] [--spec-p-min N]]\n"
        << experimental_loop
        << placement << "  Evaluate teacher-forced token perplexity over up to N tokens (CUDA).\n";
    if (show("eval-logits")) std::cout << "fusionrt eval-logits --model PATH (--token-ids CSV | --prompt TEXT) [--output FILE]\n"
        << "  [--backend cuda|vulkan] [--vk-device N] [--mode both|step|prefill] [--max-seq N]\n"
        << "  [--graph|--no-graph] [--unfused] [--trace-layers FILE]\n"
        << experimental_loop
        << placement << vulkan << "  Dump raw FP32 logits and prefill/step/KV-reuse parity JSON for verification.\n";
    if (command == "info") std::cout << "fusionrt info\n";
    if (show("presets")) std::cout << "fusionrt presets [--preset-file PATH]\n"
        << "  List saved CLI presets from --preset-file, FUSIONRT_PRESETS_FILE, ./presets.json, <exe>/presets.json, or ~/.fusionrt/presets.json.\n";
}

int cmd_presets(int argc, char** argv) {
    std::string preset_file;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--preset-file" && i + 1 < argc) {
            if (!preset_file.empty()) throw std::invalid_argument("Duplicate --preset-file option");
            preset_file = argv[++i];
        } else {
            throw std::invalid_argument("Unknown or incomplete presets option: " + arg);
        }
    }
    if (preset_file.empty()) preset_file = cli::discover_default_presets_file(argv[0]);
    if (preset_file.empty()) {
        const auto hint = cli::default_user_presets_path();
        std::cout << "No presets.json found (create "
                  << (hint.empty() ? std::string("~/.fusionrt/presets.json") : hint)
                  << " or pass --preset-file PATH).\n";
        return 0;
    }
    const auto catalog = cli::load_presets_file(preset_file);
    std::cout << "Presets from " << catalog.source_path << " (" << catalog.entries.size() << "):\n";
    for (const auto& entry : catalog.entries) {
        std::cout << "  " << entry.name;
        if (!entry.command.empty()) std::cout << " [" << entry.command << "]";
        if (!entry.description.empty()) std::cout << " - " << entry.description;
        std::cout << "\n    args:";
        for (const auto& token : entry.args) {
            if (token.find(' ') != std::string::npos) std::cout << " \"" << token << '"';
            else std::cout << ' ' << token;
        }
        std::cout << '\n';
    }
    return 0;
}

int cmd_info() {
#ifdef FUSIONRT_ENABLE_CUDA
    auto cuda_devs = CudaContext::enumerate_devices();
    std::cout << "CUDA Devices (" << cuda_devs.size() << "):\n";
    for (const auto& d : cuda_devs) {
        std::cout << "  [" << d.device_id << "] " << d.name
                  << " (sm_" << d.sm_major << d.sm_minor
                  << ", SMs=" << d.multi_processor_count
                  << ", VRAM=" << (d.total_vram_bytes / (1024 * 1024)) << " MiB"
                  << ", L2=" << (d.l2_cache_bytes / 1024) << " KiB"
                  << ", BW=" << d.peak_bandwidth_gbps << " GB/s"
                  << ", drv=" << d.driver_version << ")\n";
    }
#else
    std::cout << "CUDA Devices: disabled at build time\n";
#endif
#ifdef FUSIONRT_ENABLE_VULKAN
    auto vk_devs = VkContext::enumerate_devices();
    std::cout << "Vulkan Devices (" << vk_devs.size() << "):\n";
    for (const auto& d : vk_devs) {
        std::cout << "  [" << d.device_index << "] " << d.name
                  << " (" << d.device_type
                  << ", subgroup=" << d.subgroup_size
                  << ", shmem=" << d.shared_mem_bytes << " B"
                  << ", fp16=" << (d.has_fp16_int8 ? "yes" : "no")
                  << ", coopmat=" << ((d.coop_mat.supported && d.coop_mat.fp16_in_fp32_acc) ? "16x16x16" : "no")
                  << ", coopmat_int8=" << (d.coop_mat.int8_in_int32_acc ? "16x16x32" : "no") << ")\n";
    }
#else
    std::cout << "Vulkan Devices: disabled at build time\n";
#endif
    return 0;
}

std::filesystem::path utf8_path(const std::string& path) {
    return std::filesystem::path(std::u8string(path.begin(), path.end()));
}

struct ProfileSelection {
    std::string path;
    bool disabled = false;
    bool automatic = false;
    const char* executable = nullptr;

    void discover(const char* argv0) {
        if (!path.empty() && disabled)
            throw std::invalid_argument("--profile and --no-profile cannot be combined");
        if (disabled || !path.empty()) return;
        automatic = true;
        if (const char* env = std::getenv("FUSIONRT_DEVICE_PROFILE"); env && *env) path = env;
        else executable = argv0;
    }

    DeviceProfile load(bool elastic_vram, const DeviceIdentity& device) const {
        DeviceProfile profile;
        const auto selected = executable && device.backend
            ? cli::discover_default_profile(executable, *device.backend) : path;
        if (!selected.empty()) {
            try {
                profile = DeviceProfile::load(selected, device);
                if (!profile.device.matches(device))
                    throw std::runtime_error("device profile does not match the selected device: " + selected);
                if (automatic)
                    std::clog << "auto-config: using --profile " << selected << " (pass --no-profile to disable)\n";
                std::clog << "Device profile hbm_gbps=" << profile.measured_hbm_bw_gbps
                          << " h2d_gbps=" << profile.pcie_h2d_gbps
                          << " cpu_q4_gemv_gbps=" << profile.cpu_q4_gemv_gbps
                          << " mmq_measurements=" << profile.mmq_measurements.size() << '\n';
            } catch (const std::exception& error) {
                if (!automatic) throw;
                std::clog << "auto-config: ignoring device profile: " << error.what() << '\n';
                profile = {};
            }
        }
        profile.elastic_vram = elastic_vram;
        return profile;
    }
};

std::optional<DType> parse_kv_type(const std::string& value) {
    if (value == "auto") return std::nullopt;
    if (value == "f16") return DType::F16;
    if (value == "f32") return DType::F32;
    if (value == "q8_0") return DType::Q8_0;
    if (value == "k8v4") return DType::K8V4;
    if (value == "k4v4") return DType::K4V4;
    if (value == "nvfp4") return DType::NVFP4;
    if (value == "tq3") return DType::TQ3;
    if (value == "bf16") return DType::BF16;
    if (value == "fp8" || value == "f8_e4m3") return DType::F8_E4M3;
    throw std::invalid_argument("Expected auto, f32, f16, bf16, fp8, q8_0, k8v4, k4v4, nvfp4 or tq3 for --kv-dtype");
}

struct SpeculativeArgs : cli::SpeculativeArgs {
    bool no_mtp = false;
    bool no_ngram = false;
    int mtp_draft_head = 1;  // 0=native, 1=auto, 2=q4
    std::string dflash2_checkpoint;
    std::optional<bool> adaptive_draft;
    std::optional<bool> dflash2_pin_graph;

    bool parse_adaptive(std::string_view option) {
        if (option != "--adaptive-draft" && option != "--no-adaptive-draft") return false;
        const bool enabled = option == "--adaptive-draft";
        if (adaptive_draft && *adaptive_draft != enabled)
            throw std::invalid_argument("Conflicting adaptive draft flags");
        adaptive_draft = enabled;
        return true;
    }

    bool parse_dflash2_pin_graph(std::string_view option) {
        if (option != "--dflash2-pin-graph" && option != "--no-dflash2-pin-graph") return false;
        dflash2_pin_graph = (option == "--dflash2-pin-graph");
        return true;
    }

    bool parse(std::string_view option, std::string_view value) {
        if (option == "--dflash2") {
            if (value.empty()) throw std::invalid_argument("--dflash2 requires a checkpoint directory");
            dflash2_checkpoint = value;
            return true;
        }
        if (option == "--mtp-draft-head") {
            if (value == "native") mtp_draft_head = 0;
            else if (value == "auto") mtp_draft_head = 1;
            else if (value == "q4") mtp_draft_head = 2;
            else throw std::invalid_argument("--mtp-draft-head must be auto|native|q4");
            return true;
        }
        return cli::SpeculativeArgs::parse(option, value);
    }

    bool auto_draft_tokens() const { return draft_tokens == 0; }
    bool enabled() const { return cli::SpeculativeArgs::enabled() || !dflash2_checkpoint.empty(); }
    int proposal_limit() const { return !dflash2_checkpoint.empty() && !draft_tokens_set ? 7 : draft_tokens; }

    void apply_corpus_default() {
        if (!ngram_set && !no_ngram && !mtp && dflash2_checkpoint.empty() && draft_path.empty() && !corpus_paths.empty())
            ngram = 7;
    }

    std::shared_ptr<const SamDraftIndex> load_corpus(const BpeTokenizer& tokenizer, int vocab_size) const {
        return (!corpus_paths.empty() && (ngram > 0 || mtp || !dflash2_checkpoint.empty()))
            ? load_spec_corpus(corpus_paths, tokenizer, vocab_size) : nullptr;
    }

#ifdef FUSIONRT_ENABLE_VULKAN
    void apply(FusionModel& target, FusionModel* draft, std::shared_ptr<const SamDraftIndex> corpus = {}) const {
        if (enabled()) target.set_vulkan_speculation(ngram, draft, draft_tokens, mtp, p_min, std::move(corpus));
    }
#endif

    void validate(bool has_target, bool allow_dflash2 = false) const {
        if (mtp && no_mtp) throw std::invalid_argument("Cannot combine --spec-mtp and --no-spec-mtp");
        if (ngram > 0 && no_ngram) throw std::invalid_argument("Cannot combine --spec-ngram and --no-spec-ngram");
        if (adaptive_draft.has_value() && dflash2_checkpoint.empty())
            throw std::invalid_argument("Adaptive draft flags require --dflash2");
        if (dflash2_pin_graph.has_value() && dflash2_checkpoint.empty())
            throw std::invalid_argument("--dflash2-pin-graph and --no-dflash2-pin-graph require --dflash2");
        if (!dflash2_checkpoint.empty()) {
            if (!has_target || !allow_dflash2 || cli::SpeculativeArgs::enabled() || ngram < 0 || p_min_set ||
                draft_tokens <= 0)
                throw std::invalid_argument("--dflash2 requires CUDA run, serve or bench-real and excludes other draft modes");
            return;
        }
        cli::SpeculativeArgs::validate(has_target);
    }
};

struct CudaPlacementOptions {
    static constexpr size_t mib = 1024 * 1024;
    size_t vram = 0, host = 0;
    std::optional<size_t> nvme_bytes;
    std::filesystem::path nvme_dir, cache_dir;
    uint64_t cache_budget = uint64_t{16} << 30;
    unsigned cache_min_tokens = 4096;
    int experts = -1, threads = 0;
    bool specified = false, cuda_only = false, spread_affinity = true, dynamic_cache = false;
    bool fit = true, fit_explicit = false, host_explicit = false, host_adaptive = false;
    DType gdn_state = DType::F32;
    std::string route_profile;
    std::string ngram_table;
    double moe_pcie_frac = -1.0;
    bool global_arena = true;
    std::string heat_profile;
    std::string save_heat_profile;
    bool no_heat_profile = false;
    std::optional<int> vram_reserve_mib, ram_reserve_mib;
    int pin_l2_gib = -1;  // Default: auto elastic pinned L2 for partial-offload MoE (--pin-l2 0 / --no-pin-l2 to disable).
    bool hc8 = false, mtp_draft_q2 = false;

    void resolve_auto_fprof(const std::string& model_path) {
        if (no_heat_profile || !heat_profile.empty() || model_path.empty()) return;
        const auto discovered = cli::discover_default_fprof(model_path);
        if (!discovered.empty()) {
            heat_profile = discovered;
            std::clog << "auto-config: using --moe-fprof " << heat_profile << " (pass --no-moe-fprof to disable)\n";
        }
    }

    bool parse_flag(std::string_view option) {
        if (option == "--fit") {
            fit = fit_explicit = specified = cuda_only = true;
            return true;
        }
        if (option == "--no-fit") {
            fit = false;
            fit_explicit = specified = cuda_only = true;
            return true;
        }
        if (option == "--moe-dynamic-cache") return specified = cuda_only = dynamic_cache = true;
        if (option == "--moe-global-arena") return specified = cuda_only = global_arena = true;
        if (option == "--no-moe-global-arena") {
            global_arena = false;
            return specified = cuda_only = true;
        }
        if (option == "--no-moe-fprof") {
            no_heat_profile = true;
            heat_profile.clear();
            return specified = cuda_only = true;
        }
        if (option == "--no-pin-l2") {
            pin_l2_gib = 0;
            return specified = cuda_only = true;
        }
        if (option == "--hc8") return specified = cuda_only = hc8 = true;
        if (option == "--no-hc8") {
            hc8 = false;
            return specified = cuda_only = true;
        }
        if (option == "--mtp-draft-q2") return specified = cuda_only = mtp_draft_q2 = true;
        return false;
    }

    HybridModelConfig configure(HybridModelConfig config = {}) const {
        config.moe.route_profile = route_profile;
        config.moe.dynamic_cache = dynamic_cache;
        config.moe.global_arena = global_arena;
        config.moe.heat_profile = heat_profile;
        if (vram_reserve_mib) config.moe.vram_reserve_mib = *vram_reserve_mib;
        if (ram_reserve_mib) config.moe.ram_reserve_mib = *ram_reserve_mib;
        config.moe.pin_l2_gib = pin_l2_gib;
        config.moe.mtp_draft_q2 = mtp_draft_q2;
        config.qwen4exp.ngram_table_path = ngram_table;
        config.qwen4exp.hc8 = hc8;
        return config;
    }

    bool parse(std::string_view option, std::string_view value) {
        if (option == "--moe-fprof") {
            if (value.empty() || value.starts_with("--")) throw std::invalid_argument("Expected a file for --moe-fprof");
            heat_profile = value;
            specified = cuda_only = true;
            return true;
        }
        if (option == "--save-moe-fprof") {
            if (value.empty() || value.starts_with("--")) throw std::invalid_argument("Expected a file for --save-moe-fprof");
            save_heat_profile = value;
            specified = cuda_only = true;
            return true;
        }
        if (option == "--vram-reserve-mib" || option == "--ram-reserve-mib") {
            const int mb = cli::parse_memory_units<mib>(option, value);
            if (option == "--vram-reserve-mib") vram_reserve_mib = mb;
            else ram_reserve_mib = mb;
            specified = cuda_only = true;
            return true;
        }
        if (option == "--pin-l2") {
            if (value == "auto") {
                pin_l2_gib = -1;
            } else {
                pin_l2_gib = cli::parse_memory_units<1024 * mib>(option, value);
            }
            specified = cuda_only = true;
            return true;
        }
        if (option == "--ngram-table") {
            if (value.empty() || value.starts_with("--")) throw std::invalid_argument("Expected a file for --ngram-table");
            ngram_table = value;
            specified = true;
            return true;
        }
        if (option == "--moe-route-profile") {
            if (value.empty() || value.starts_with("--")) throw std::invalid_argument("Expected a file for --moe-route-profile");
            route_profile = value;
            specified = true;
            return true;
        }
        if (option == "--cpu-affinity") {
            if (value != "auto" && value != "spread" && value != "none")
                throw std::invalid_argument("Expected auto, spread or none for --cpu-affinity");
            spread_affinity = value != "none";
            specified = cuda_only = true;
            return true;
        }
        if (option == "--moe-pcie-frac") {
            if (value == "auto") moe_pcie_frac = -1.0;
            else {
                size_t end = 0;
                const double frac = std::stod(std::string(value), &end);
                if (end != value.size() || !(frac >= 0.0 && frac <= 1.0))
                    throw std::invalid_argument("Expected auto or 0..1 for --moe-pcie-frac");
                moe_pcie_frac = frac;
            }
            specified = cuda_only = true;
            return true;
        }
        if (option == "--gdn-state-dtype") {
            if (value != "fp32" && value != "bf16")
                throw std::invalid_argument("Expected fp32 or bf16 for --gdn-state-dtype");
            gdn_state = value == "bf16" ? DType::BF16 : DType::F32;
            specified = cuda_only = true;
            return true;
        }
        if (option == "--kv-cache-dir") {
            if (value.empty() || value.starts_with("--")) throw std::invalid_argument("Expected a directory for --kv-cache-dir");
            cache_dir = utf8_path(std::string(value));
            specified = cuda_only = true;
            return true;
        }
        if (option == "--kv-cache-gb") {
            constexpr uint64_t gib = uint64_t{1} << 30;
            const auto n = parse_integer<uint64_t>(option, value);
            if (n > std::numeric_limits<uint64_t>::max() / gib) throw std::invalid_argument("Disk KV cache budget is too large");
            cache_budget = n * gib;
            specified = cuda_only = true;
            return true;
        }
        if (option == "--kv-cache-min-tokens") {
            cache_min_tokens = parse_integer<unsigned>(option, value);
            if (cache_min_tokens == 0) throw std::invalid_argument("Expected positive --kv-cache-min-tokens");
            specified = cuda_only = true;
            return true;
        }
        if (option == "--nvme-kv-dir") {
            if (value.empty() || value.starts_with("--")) throw std::invalid_argument("Expected a directory for --nvme-kv-dir");
            nvme_dir = utf8_path(std::string(value));
            specified = cuda_only = true;
            return true;
        }
        if (option == "--nvme-kv-gb") {
            constexpr size_t gib = size_t{1} << 30;
            const auto n = parse_integer<size_t>(option, value);
            if (n > std::numeric_limits<size_t>::max() / gib) throw std::invalid_argument("NVMe KV budget is too large");
            nvme_bytes = n * gib;
            specified = cuda_only = true;
            return true;
        }
        if (option != "--kv-vram-mb" && option != "--host-kv-mb" && option != "--moe-gpu-experts" && option != "--threads")
            return false;
        if (option == "--threads") {
            threads = parse_integer(option, value);
            if (threads < 0) throw std::invalid_argument("Expected --threads >= 0");
            specified = cuda_only = true;
            return true;
        }
        if (option == "--moe-gpu-experts") {
            experts = parse_integer(option, value);
            if (experts < -1) throw std::invalid_argument("Expected --moe-gpu-experts >= -1");
        } else {
            const size_t mb = parse_integer<size_t>(option, value);
            if (mb > std::numeric_limits<size_t>::max() / mib) throw std::invalid_argument("KV budget is too large");
            if (option == "--kv-vram-mb") vram = mb * mib;
            else {
                host = mb * mib;
                host_explicit = true;
            }
            cuda_only = true;
        }
        specified = true;
        return true;
    }

#ifdef FUSIONRT_ENABLE_CUDA
    void apply(CudaContext& ctx, FusionModel& model) const {
        ctx.set_cpu_threads(threads, spread_affinity);
        ctx.set_moe_pcie_frac(moe_pcie_frac);
        model.set_kv_vram_budget_bytes(vram);
        model.set_kv_host_budget_bytes(host);
        model.configure_nvme_kv(nvme_bytes, nvme_dir);
        model.configure_kv_disk_cache(cache_dir, cache_budget, cache_min_tokens);
        model.enable_adaptive_host_cache(host_adaptive);
        model.set_gdn_state_dtype(gdn_state);
        model.set_moe_gpu_experts(experts);
        model.enable_auto_fit(fit);
    }
#endif
};

#ifdef FUSIONRT_ENABLE_CUDA
struct FlushDiskKvOnExit {
    CudaContext& ctx;
    FusionModel& model;
    bool enabled;
    ~FlushDiskKvOnExit() noexcept {
        if (!enabled) return;
        try {
            model.flush_kv_disk_cache(ctx);
        } catch (const std::exception& e) {
            std::clog << "KV disk cache shutdown: " << e.what() << '\n';
        }
    }
};
#endif

bool is_gguf(const std::string& path) {
    return cli::to_lower_ascii(cli::fs_path_to_utf8(utf8_path(path).extension())) == ".gguf";
}

std::string model_filename(const std::string& path) {
    if (path.empty()) return "synthetic";
    auto name = utf8_path(path).filename().u8string();
    return std::string(name.begin(), name.end());
}

std::string discover_vision_source(const std::string& model, std::string_view backend) {
    auto mmproj = cli::discover_auto_mmproj(model);
    if (!mmproj.empty()) {
        std::clog << "auto-config: attached --mmproj " << model_filename(mmproj) << " (pass --no-mmproj to disable)\n";
    } else if (backend == "cuda" && has_embedded_safetensors_vision(model)) {
        std::clog << "auto-config: attached embedded Safetensors vision encoder (pass --no-mmproj to disable)\n";
        return model;
    }
    return mmproj;
}

std::vector<int64_t> per_layer_integers(const GgufFile& file, const std::string& key) {
    const auto it = file.metadata().find(key);
    if (it == file.metadata().end()) return {};
    if (const auto* values = std::get_if<std::vector<int32_t>>(&it->second)) return {values->begin(), values->end()};
    if (const auto* values = std::get_if<std::vector<uint32_t>>(&it->second)) return {values->begin(), values->end()};
    if (const auto* values = std::get_if<std::vector<bool>>(&it->second)) return {values->begin(), values->end()};
    return {};
}

bool parse_sampling(std::string_view option, const std::string& value, SamplingParams& params,
                    ServeBehaviorDefaults* explicit_flags = nullptr) {
    if (option == "--top-k") {
        params.top_k = parse_integer(option, value);
        if (explicit_flags) explicit_flags->top_k = params.top_k;
        return true;
    }
    if (option == "--seed") {
        params.seed = parse_integer<uint64_t>(option, value);
        return true;
    }
    size_t end = 0;
    if (option == "--temp") {
        params.temperature = std::stof(value, &end);
        if (explicit_flags) explicit_flags->temperature = params.temperature;
    } else if (option == "--top-p") {
        params.top_p = std::stof(value, &end);
        if (explicit_flags) explicit_flags->top_p = params.top_p;
    } else if (option == "--min-p") {
        params.min_p = std::stof(value, &end);
        if (explicit_flags) explicit_flags->min_p = params.min_p;
    } else if (option == "--repeat-penalty") {
        params.repeat_penalty = std::stof(value, &end);
        if (explicit_flags) explicit_flags->repeat_penalty = params.repeat_penalty;
    } else if (option == "--presence-penalty") {
        params.presence_penalty = std::stof(value, &end);
        if (explicit_flags) explicit_flags->presence_penalty = params.presence_penalty;
    } else return false;
    if (end != value.size()) throw std::invalid_argument("Invalid value for " + std::string(option));
    return true;
}

std::string parse_reasoning_effort_cli(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (value == "disabled" || value == "no_think") value = "off";
    if (value != "none" && value != "off" && value != "on" && value != "minimal" &&
        value != "low" && value != "medium" && value != "high" && value != "xhigh" && value != "max") {
        throw std::invalid_argument("Unsupported --reasoning-effort value: " + value);
    }
    return value;
}

#if defined(FUSIONRT_ENABLE_CUDA) || defined(FUSIONRT_ENABLE_VULKAN)
void apply_chat_template_cli(BpeTokenizer& tok, const std::string& tmpl_name, const std::string& tmpl_file) {
    if (!tmpl_name.empty() && !tmpl_file.empty())
        throw std::invalid_argument("--chat-template and --chat-template-file cannot be combined");
    std::string err;
    if (!tmpl_file.empty()) {
        if (!tok.set_chat_template_override(tmpl_file, true, &err)) throw std::invalid_argument(err);
    } else if (!tmpl_name.empty()) {
        if (!tok.set_chat_template_override(tmpl_name, false, &err)) throw std::invalid_argument(err);
    }
}

void apply_cli_model_sampling(const BpeTokenizer& tok, SamplingParams& sampling,
                              const ServeBehaviorDefaults& cli_explicit, bool has_images) {
    agent::AgentRequest probe_req;
    probe_req.messages.push_back({agent::Role::user, {std::string("Q")}});
    auto probe = agent::render_prompt(probe_req, tok, {}, &cli_explicit);
    if (has_images) probe.images.push_back(nullptr);
    agent::apply_sampling_defaults(sampling, {}, probe, tok.sampling_defaults(), &cli_explicit);
}
#endif

#if defined(FUSIONRT_ENABLE_CUDA) || defined(FUSIONRT_ENABLE_VULKAN)
void load_tokenizer(BpeTokenizer& tok, const std::string& model_path, int* context_length = nullptr) {
    std::string error;
    if (is_gguf(model_path)) {
        GgufFile gf;
        if (gf.load(model_path, &error)) {
            if (tok.load_from_gguf(gf)) {
                if (context_length) {
                    const auto context = gf.get_int(gf.get_string("general.architecture") + ".context_length", 4096);
                    if (context > 0 && std::in_range<int>(context)) *context_length = static_cast<int>(context);
                }
                return;
            }
            error = "missing or empty tokenizer.ggml.tokens metadata";
        }
        throw std::runtime_error("Cannot load tokenizer from GGUF " + model_path + ": " + error);
    }
    const auto model = utf8_path(model_path);
    std::error_code ec;
    const auto dir = std::filesystem::is_directory(model, ec) ? model : model.parent_path();
    const std::array<std::filesystem::path, 2> candidates = {
        dir / "tokenizer.json",
        dir / "tokenizer-compat" / "tokenizer.json",
    };
    std::string first_expected;
    for (const auto& candidate : candidates) {
        if (first_expected.empty()) {
            const auto u8 = candidate.u8string();
            first_expected.assign(u8.begin(), u8.end());
        }
        ec.clear();
        if (!std::filesystem::is_regular_file(candidate, ec)) continue;
        const auto u8 = candidate.u8string();
        const std::string path(u8.begin(), u8.end());
        if (tok.load_from_json(path, &error)) return;
    }
    if (error.empty()) error = "expected a supported model.vocab object";
    throw std::runtime_error("Cannot load tokenizer at " + first_expected + ": " + error);
}

std::vector<Image> load_images(const std::vector<std::string>& paths) {
    std::vector<Image> images;
    images.reserve(paths.size());
    for (const auto& path : paths) images.push_back(load_image(path));
    return images;
}

std::string format_run_prompt(std::string prompt, const BpeTokenizer& tok, bool chatml,
                              size_t images, std::string_view architecture,
                              const ServeBehaviorDefaults& behavior = {}) {
    if (images && prompt.find(image_placeholder) == std::string::npos) {
        std::string prefix;
        for (size_t i = 0; i < images; ++i) prefix += image_placeholder;
        prompt.insert(0, prefix);
    }
    const bool explicit_chat_override =
        tok.chat_template_source() == ChatTemplateSource::cli_file ||
        tok.chat_template_source() == ChatTemplateSource::cli_override;
    const bool explicit_reasoning =
        !behavior.reasoning_effort.empty() || behavior.enable_thinking.has_value();
    if (explicit_chat_override || explicit_reasoning ||
        (chatml && tok.chat_format() == ChatFormat::jinja)) {
        agent::AgentRequest req;
        req.messages.push_back({agent::Role::user, {prompt}});
        return agent::render_prompt(req, tok, {}, &behavior).text;
    }
    if (images && architecture == "gemma4" && !prompt.starts_with("<|turn>"))
        return tok.format_chat_messages({{"user", prompt}});
    if (chatml && tok.has_chatml()) return "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
    return prompt;
}

std::vector<const Image*> image_refs(std::span<const Image> images) {
    std::vector<const Image*> refs;
    refs.reserve(images.size());
    for (const auto& image : images) refs.push_back(&image);
    return refs;
}

int validated_draft_context(const BpeTokenizer& target, const std::string& path, int requested) {
    BpeTokenizer tokenizer;
    int native = 0;
    load_tokenizer(tokenizer, path, &native);
    if (!target.has_compatible_vocab(tokenizer))
        throw std::invalid_argument("Draft tokenizer must have the same vocabulary and EOS as the target");
    // A positive override replaces GGUF context_length. Keep a shorter draft's
    // actual boundary so generation can fall back to the target at that point.
    return requested > 0 && native > 0 ? std::min(requested, native) : requested;
}

const char* stop_reason(int generated, int steps, bool eos, bool context_full) {
    if (eos) return "eos";
    if (generated == steps) return "max_steps";
    return context_full ? "context_limit" : "json_complete";
}
#endif

#ifdef FUSIONRT_ENABLE_CUDA
std::unique_ptr<FusionModel> load_draft_model(CudaContext& ctx, const BpeTokenizer& target,
                                              const cli::SpeculativeArgs& args, int max_seq) {
    if (args.draft_path.empty()) return {};
    max_seq = validated_draft_context(target, args.draft_path, max_seq);
    auto draft = std::make_unique<FusionModel>(HybridModelConfig{});
    std::string error;
    if (!draft->load_gguf(ctx, args.draft_path, &error, max_seq, true))
        throw std::runtime_error("Error loading draft model: " + error);
    return draft;
}

void configure_cuda_model_profile(CudaContext& ctx, FusionModel& model, const ProfileSelection& profile,
                                  bool elastic_vram, std::optional<bool> graph) {
    auto device_profile = profile.load(elastic_vram, ctx.device_identity());
    if (graph) device_profile.recommend_cuda_graph = *graph;
    model.set_device_profile(ctx, device_profile);
}

// Streamed vision weights share scratch with generation. Plan the model and
// draft first so an optional resident encoder cannot displace MoE experts.
std::unique_ptr<VisionEncoder> load_cuda_vision(CudaContext& ctx, FusionModel& model, FusionModel* draft,
                                                const VisionEncoder::WeightPlan& plan) {
    const auto placed = model.cuda_placement();
    const int hidden = model.config().dense.hidden_size;
    const auto stream = [&](const char* reason) {
        auto vision = VisionEncoder::create_streamed(ctx, plan, hidden);
        std::clog << "auto-config: streaming vision encoder (" << (plan.bytes() >> 20)
                  << " MiB) layer-by-layer via scratch arena (" << reason << ")\n";
        return vision;
    };
    if (placed && placed->moe_global_arena && placed->gpu_resident_experts < placed->total_experts)
        return stream("0 MiB permanent VRAM; preserves MoE L1 slots and prefix cache");
    const size_t reserve = model.cuda_generation_reserve_bytes() + (draft ? draft->cuda_generation_reserve_bytes() : 0);
    try {
        return std::make_unique<VisionEncoder>(ctx, plan, hidden, reserve);
    } catch (const std::exception& e) {
        return stream(e.what());
    }
}

void load_cuda_model(CudaContext& ctx, FusionModel& model, const std::string& path, int max_seq,
                     size_t attached_device_bytes = 0, const FusionModel* draft = nullptr,
                     bool speculative_graph = false) {
    // The live headroom sample already includes the draft's allocations.
    const auto draft_reserve = draft ? draft->cuda_generation_reserve_bytes() : 0;
    if (draft_reserve > std::numeric_limits<size_t>::max() - attached_device_bytes)
        throw std::overflow_error("CUDA attachment budget overflow");
    attached_device_bytes += draft_reserve;
    const auto attached_resident_device_bytes = draft ? draft->cuda_private_allocation_bytes() : 0;
    std::string err;
    const bool ok = is_gguf(path)
        ? model.load_gguf(ctx, path, &err, max_seq, false, attached_device_bytes, attached_resident_device_bytes, speculative_graph)
        : model.load_safetensors(ctx, path, &err, max_seq, attached_device_bytes, attached_resident_device_bytes, speculative_graph);
    if (!ok) throw std::runtime_error("Error loading model: " + err);
}

bool cuda_moe_has_cold(const FusionModel& model) {
    for (const auto& layer : model.moe_layers())
        if (layer.cfg.gpu_resident_experts < layer.cfg.num_experts) return true;
    return false;
}

size_t cuda_prefill_scratch_mib(int rows) {
    constexpr size_t mib = size_t{1} << 20;
    // The opt-in 16K chunk also carries embeddings and multiple residual
    // streams. Keep auto selection at 8K and charge the extra scratch up front.
    const size_t extra = static_cast<size_t>(std::max(0, rows - kMoePrefillUbatchMax)) *
                         (kMoePrefillResidentScratchPerToken / 2);
    return (cuda_prefill_scratch_budget(rows) + extra + mib - 1) / mib;
}

int cuda_moe_auto_ubatch(CudaContext& ctx, const FusionModel& model, int max_seq) {
    if (!cuda_moe_has_cold(model)) return 0;
    bool has_pool = false;
    for (const auto& layer : model.moe_layers())
        if (layer.global_pool) { has_pool = true; break; }
    auto* window = ctx.moe_window();
    if (!has_pool && (!window || !window->enabled())) return 0;
    size_t max_missing = 0;
    for (const auto& layer : model.moe_layers()) {
        const int cold = layer.cfg.num_experts - layer.cfg.gpu_resident_experts;
        if (cold <= 0) continue;
        size_t unit = 0;
        for (const auto* ht : {&layer.cpu_gate_up_w, &layer.cpu_up_w, &layer.cpu_down_w})
            if (ht->desc.ndim && ht->desc.shape[0]) unit += ht->desc.nbytes() / static_cast<size_t>(ht->desc.shape[0]);
        if (unit == 0) {
            for (const auto* gt : {&layer.gpu_gate_up_w, &layer.gpu_up_w, &layer.gpu_down_w})
                if (gt->data && gt->ndim >= 1 && gt->shape[0] > 0)
                    unit += gt->nbytes() / static_cast<size_t>(gt->shape[0]);
        }
        max_missing = std::max(max_missing, unit * static_cast<size_t>(cold));
    }
    return select_moe_prefill_ubatch(ctx.cost_hardware(), max_missing, ctx.scratch_arena().capacity(), max_seq);
}

int interactive_chat(CudaContext& ctx, FusionModel& model, const BpeTokenizer& tok,
                     const std::string& system, const SamplingParams& sampling,
                     int steps, bool use_fused, std::optional<bool> graph, bool stop_on_eos,
                     const ServeBehaviorDefaults& behavior = {}) {
    agent::AgentRequest req;
    if (!system.empty()) req.messages.push_back({agent::Role::system, {system}});
    std::cout << "fusionrt interactive chat (type 'exit' to quit)\n> " << std::flush;
    for (std::string line; std::getline(std::cin, line);) {
        if (line == "exit" || line == "quit") break;
        req.messages.push_back({agent::Role::user, {line}});
        const auto rendered = agent::render_prompt(req, tok, {}, &behavior);
        auto prompt = tok.encode(rendered.text, true);
        const int context = model.config().dense.max_seq_len;
        if (prompt.size() >= static_cast<size_t>(context)) {
            req.messages.pop_back();
            std::cerr << prompt_context_error(prompt.size(), context).what() << ". Start a new chat or use --max-seq.\n";
            std::cout << "> " << std::flush;
            continue;
        }
        Utf8StreamDecoder utf8;
        agent::RecipientFilter recipients(tok.recipient_template());
        std::string answer;
        auto emit = [&](const std::string& text) {
            answer += text;
            std::cout << text << std::flush;
        };
        GenerationOptions options;
        options.sampling = sampling;
        options.sampling.prompt_tokens = prompt.size();
        options.reuse_prefix = true;
        options.warn_on_graph_fallback = graph.value_or(false);
        options.on_token = [&](int32_t id) {
            if (stop_on_eos && tok.is_end_of_generation(id)) return false;
            const auto piece = tok.decode_token(id);
            if (recipients.visible(piece)) emit(utf8.push(piece));
            return true;
        };
        model.generate_cuda(ctx, prompt, steps, use_fused, graph.value_or(model.recommended_cuda_graph()),
                            nullptr, false, 0, -1, options);
        emit(utf8.finish());
        req.messages.push_back({agent::Role::assistant, {std::move(answer)}});
        std::cout << "\n> " << std::flush;
    }
    std::cout << '\n';
    return 0;
}
#endif

struct WeightSummary {
    std::map<DType, std::pair<uint64_t, uint64_t>> by_type;
    uint64_t parameters = 0, bytes = 0;

    void add(DType type, const std::vector<int64_t>& shape, uint64_t size) {
        const auto count = std::accumulate(shape.begin(), shape.end(), uint64_t{1}, std::multiplies<>{});
        parameters += count;
        bytes += size;
        auto& entry = by_type[type];
        entry.first += count;
        entry.second += size;
    }

    void print() const {
        std::cout << "parameters=" << parameters << " weight_bytes=" << bytes << '\n';
        for (const auto& [type, amounts] : by_type) {
            std::cout << "  " << dtype_name(type) << " parameters=" << amounts.first << " bytes=" << amounts.second << '\n';
        }
    }
};

int benchmark_context(int pp, int prefix, int tg) {
    const int64_t total = int64_t{prefix} + tg;
    if (pp < 0 || prefix < 0 || tg < 0 || total > std::numeric_limits<int>::max())
        throw std::invalid_argument("Benchmark context is too large or invalid");
    return std::max(pp, static_cast<int>(total));
}

#ifdef FUSIONRT_ENABLE_VULKAN
void load_vulkan_model(VkContext& ctx, FusionModel& model, const std::string& path, int max_seq);

struct VulkanDraft {
    std::unique_ptr<VkContext> context;
    std::unique_ptr<FusionModel> model;
};

VulkanDraft load_vulkan_draft(VkContext& ctx, const BpeTokenizer& target, const SpeculativeArgs& args, int max_seq) {
    VulkanDraft draft;
    if (!args.draft_path.empty()) {
        max_seq = validated_draft_context(target, args.draft_path, max_seq);
        draft.context = std::make_unique<VkContext>(ctx.info().device_index, 0, 0);
        draft.context->set_prefill_batch(ctx.prefill_batch());
        draft.context->set_device_profile(ctx.device_profile());
        draft.context->set_kv_dtype(ctx.kv_dtype());
        draft.model = std::make_unique<FusionModel>(HybridModelConfig{});
        load_vulkan_model(*draft.context, *draft.model, args.draft_path, max_seq);
    }
    return draft;
}
#endif

int cmd_daily(const std::string& cmd, int argc, char** argv) {
    std::string path, system, host = "127.0.0.1", chat_template_name, chat_template_file;
    ProfileSelection profile;
#if defined(FUSIONRT_ENABLE_VULKAN) && !defined(FUSIONRT_ENABLE_CUDA)
    std::string backend = "vulkan";
#else
    std::string backend = "cuda";
#endif
    std::string mmproj, route_trace_path, loop_spec;
    std::vector<std::string> image_paths;
    int max_seq = 4096, steps = 512, port = 21493, slots = 1;
    int dashboard_port = 0;
    std::optional<int> vk_device;
    std::optional<bool> graph;
    bool inspect_device = false, kv_dtype_specified = false, block_diffusion = false;
    bool no_mmproj = false, preflight = false, lazy = false;
    double idle_sleep = 0.0, idle_unload = 0.0;
    [[maybe_unused]] bool elastic_vram = true;
    SamplingParams sampling;
    ServeBehaviorDefaults behavior_defaults;
    std::optional<DType> kv_dtype;
    CudaPlacementOptions placement;
    SpeculativeArgs speculative;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (placement.parse_flag(arg)) continue;
        if (arg == "--no-profile") {
            profile.disabled = true;
            continue;
        }
        if ((cmd == "serve" || cmd == "inspect") && arg == "--no-mmproj") {
            no_mmproj = true;
            continue;
        }
        if (cmd == "serve" && (arg == "--elastic-vram" || arg == "--no-elastic-vram")) {
            elastic_vram = arg == "--elastic-vram";
            continue;
        }
        if (arg == "--graph" || arg == "--no-graph") {
            if (cmd == "inspect") throw std::invalid_argument("inspect does not accept " + arg);
            graph = arg == "--graph";
            continue;
        }
        if (cmd == "serve" && arg == "--block-diffusion") {
            block_diffusion = true;
            continue;
        }
        if (cmd == "serve" && arg == "--preflight") {
            preflight = true;
            continue;
        }
        if (cmd == "serve" && arg == "--lazy") {
            lazy = true;
            continue;
        }
        if (cmd == "serve" && speculative.parse_adaptive(arg)) continue;
        if (cmd == "serve" && speculative.parse_dflash2_pin_graph(arg)) continue;
        if (cmd == "serve" && arg == "--spec-mtp") {
            speculative.mtp = true;
            continue;
        }
        if (cmd == "serve" && arg == "--no-spec-mtp") {
            speculative.no_mtp = true;
            continue;
        }
        if (cmd == "serve" && arg == "--no-spec-ngram") {
            speculative.no_ngram = true;
            continue;
        }
        if ((cmd == "chat" || cmd == "serve") && (arg == "--enable-thinking" || arg == "--no-thinking")) {
            behavior_defaults.enable_thinking = (arg == "--enable-thinking");
            continue;
        }
        if (cmd == "inspect" && arg == "--device-memory") {
            inspect_device = true;
            continue;
        }
        if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + arg);
        const std::string value = argv[++i];
        if (arg == "--model") path = value;
        else if (arg == "--max-seq") max_seq = parse_integer(arg, value);
        else if (arg == "--kv-type" || arg == "--kv-dtype") {
            kv_dtype = parse_kv_type(value);
            kv_dtype_specified = true;
        }
        else if (arg == "--profile") profile.path = value;
        else if (placement.parse(arg, value)) continue;
        else if (cmd == "serve" && arg == "--backend") backend = value;
        else if (cmd == "serve" && arg == "--vk-device") vk_device = parse_integer(arg, value);
        else if (cmd == "serve" && arg == "--host") host = value;
        else if (cmd == "serve" && arg == "--port") port = parse_integer(arg, value);
        else if (cmd == "serve" && arg == "--dashboard-port") {
            dashboard_port = parse_integer(arg, value);
            if (dashboard_port < 1 || dashboard_port > 65535)
                throw std::invalid_argument("Expected --dashboard-port in [1, 65535]");
        }
        else if ((cmd == "serve" || cmd == "inspect") && arg == "--mmproj") mmproj = value;
        else if (cmd == "serve" && arg == "--trace-moe-routes") route_trace_path = value;
        else if (cmd == "serve" && arg == "--experimental-loop-layers") loop_spec = value;
        else if (cmd == "serve" && arg == "--image") image_paths.push_back(value);
        else if (cmd == "serve" && arg == "--spec-corpus") speculative.add_corpus(value);
        else if (cmd == "serve" && speculative.parse(arg, value)) continue;
        else if (cmd == "serve" && arg == "--slots") {
            slots = parse_integer(arg, value);
            if (slots < 1) throw std::invalid_argument("Expected --slots >= 1");
        }
        else if (cmd == "serve" && arg == "--idle-sleep") idle_sleep = parse_nonnegative_seconds(arg, value);
        else if (cmd == "serve" && arg == "--idle-unload") idle_unload = parse_nonnegative_seconds(arg, value);
        else if (cmd == "serve" && arg == "--max-identical-token-run") {
            behavior_defaults.max_identical_token_run = parse_integer(arg, value);
            if (behavior_defaults.max_identical_token_run < 0)
                throw std::invalid_argument("Expected --max-identical-token-run >= 0");
        }
        else if (cmd == "chat" && arg == "--system") system = value;
        else if (cmd == "chat" && arg == "--max-tokens") steps = parse_integer(arg, value);
        else if ((cmd == "chat" || cmd == "serve") && arg == "--chat-template") chat_template_name = value;
        else if ((cmd == "chat" || cmd == "serve") && arg == "--chat-template-file") chat_template_file = value;
        else if ((cmd == "chat" || cmd == "serve") && arg == "--reasoning-effort")
            behavior_defaults.reasoning_effort = parse_reasoning_effort_cli(value);
        else if ((cmd == "chat" || cmd == "serve") && parse_sampling(arg, value, sampling, &behavior_defaults)) {
            if (cmd == "serve" && arg == "--seed")
                throw std::invalid_argument("serve does not accept --seed. Set seed in the HTTP request body.");
            continue;
        } else {
            throw std::invalid_argument("Unknown " + cmd + " option: " + arg);
        }
    }
    if (path.empty() || max_seq <= 0 || steps <= 0 || port < 0 || port > 65535 || (cmd != "serve" && port < 1)) {
        throw std::invalid_argument("Expected --model and positive context, generation length and valid port");
    }
    if (cmd == "inspect" && !inspect_device && (kv_dtype_specified || !profile.path.empty() || placement.specified ||
                                                !mmproj.empty() || no_mmproj))
        throw std::invalid_argument("inspect device options require --device-memory");
    if (!mmproj.empty() && no_mmproj) throw std::invalid_argument("--mmproj and --no-mmproj cannot be combined");
    sampling.validate();
    speculative.apply_corpus_default();
    speculative.validate(!path.empty(), cmd == "serve" && backend == "cuda");
    if (cmd == "serve") {
        validate_experimental_loop_cli(
            loop_spec, parse_cli_backend(backend),
            !speculative.dflash2_checkpoint.empty(),
            speculative.mtp || !speculative.mtp_model.empty(),
            placement.fit_explicit && placement.fit);
    }
    GgufFile header;
    const bool inspect_gguf = cmd == "inspect" && is_gguf(path);
    if (inspect_gguf && !inspect_device) {
        const auto start = std::chrono::steady_clock::now();
        std::string error;
        if (!header.load_checkpoint(path, &error)) throw std::runtime_error(error);
        if (header.find_tensor("v.patch_embd.weight")) {
            const auto vision = VisionInfo::from_gguf(header);
            std::cout << "model=" << model_filename(path) << " architecture=" << vision.architecture
                      << " projector=" << vision.projector << " layout=vision"
                      << " patch_size=" << vision.patch_size << " image_size=" << vision.image_size
                      << " hidden_size=" << vision.hidden_size << " heads=" << vision.heads
                      << " layers=" << vision.layers << " output_size=" << vision.output_size
                      << " spatial_merge=" << vision.spatial_merge << '\n';
            return 0;
        }
        const auto arch = header.get_string("general.architecture", "llama");
        const auto prefix = arch + ".";
        const auto hidden = header.get_int(prefix + "embedding_length");
        const auto heads = header.get_int(prefix + "attention.head_count");
        const auto layers = header.get_int(prefix + "block_count");
        const auto experts = header.get_int(prefix + "expert_count");
        const bool mla = arch == "deepseek2";
        const bool gemma4 = arch == "gemma4";
        auto layer_kv = gemma4 ? per_layer_integers(header, prefix + "attention.head_count_kv") : std::vector<int64_t>{};
        const auto swa = gemma4 ? per_layer_integers(header, prefix + "attention.sliding_window_pattern") : std::vector<int64_t>{};
        const auto shared = gemma4 ? header.get_int(prefix + "attention.shared_kv_layers") : 0;
        if (!layer_kv.empty()) {
            if (static_cast<int64_t>(layer_kv.size()) != layers || (!swa.empty() && swa.size() != layer_kv.size()))
                throw std::invalid_argument("Invalid Gemma 4 per-layer attention metadata");
            int64_t last_source[2]{};
            for (size_t i = 0; i < layer_kv.size(); ++i) {
                const bool sliding = swa.empty() ? header.get_bool(prefix + "attention.sliding_window_pattern", false) : swa[i] != 0;
                if (static_cast<int64_t>(i) < layers - shared) last_source[sliding] = layer_kv[i];
                else if (layer_kv[i] == 0) layer_kv[i] = last_source[sliding];
            }
        }
        const auto kv_heads = mla ? 1 : layer_kv.empty() ? header.get_int(prefix + "attention.head_count_kv", heads)
                                                       : layer_kv.front();
        auto head_dim = header.get_int(prefix + "attention.key_length", hidden / std::max<int64_t>(1, heads));
        if (mla) head_dim = header.get_int(prefix + "attention.key_length_mla", head_dim);
        const auto qk_norm = header.find_tensor("blk.0.attn_q_norm.weight") && header.find_tensor("blk.0.attn_k_norm.weight");
        std::cout << "model=" << model_filename(path) << " architecture=" << arch
                  << " layout=" << (mla ? "mla" : experts ? "moe" : header.find_tensor("blk.0.ssm_conv1d.weight") ? "hybrid" : "dense")
                  << " layers=" << layers << " max_seq=" << max_seq
                  << " trained_context=" << header.get_int(prefix + "context_length") << '\n'
                  << "gguf_version=" << header.version() << " file_bytes=" << header.file_bytes()
                  << " tensors=" << header.tensors().size() << " hidden_size=" << hidden
                  << " attention_heads=" << heads << " kv_heads=" << kv_heads
                  << " head_dim=" << head_dim
                  << " qk_norm=" << (qk_norm ? "true" : "false")
                  << " rope_theta=" << header.get_float(prefix + "rope.freq_base", 10000.0) << '\n';
        if (experts) {
            std::cout << "experts=" << experts << " top_k=" << header.get_int(prefix + "expert_used_count")
                      << " expert_width=" << header.get_int(prefix + "expert_feed_forward_length")
                      << " norm_topk_prob=" << (header.get_bool(prefix + "expert_weights_norm",
                             header.get_bool(prefix + "norm_topk_prob", !mla)) ? "true" : "false") << '\n';
        }
        if (mla) {
            const auto rank = header.get_int(prefix + "attention.kv_lora_rank");
            const auto rope = header.get_int(prefix + "rope.dimension_count");
            const auto gate = header.get_int(prefix + "expert_gating_func", 1);
            std::cout << "q_lora_rank=" << header.get_int(prefix + "attention.q_lora_rank", 0)
                      << " kv_lora_rank=" << rank << " d_rope=" << rope << " d_nope=" << head_dim - rope
                      << " d_v=" << header.get_int(prefix + "attention.value_length_mla",
                                                   header.get_int(prefix + "attention.value_length"))
                      << " latent_width=" << rank + rope
                      << " leading_dense=" << header.get_int(prefix + "leading_dense_block_count",
                          experts ? 0 : header.get_int(prefix + "block_count"))
                      << " shared_experts=" << header.get_int(prefix + "expert_shared_count")
                      << " expert_gating=" << (gate == 2 ? "sigmoid" : "softmax")
                      << " expert_groups=" << header.get_int(prefix + "expert_group_count", 1)
                      << " expert_groups_used=" << header.get_int(prefix + "expert_group_used_count",
                          header.get_int(prefix + "expert_group_count", 1))
                      << " expert_weights_scale=" << header.get_float(prefix + "expert_weights_scale", 1.0)
                      << " rope_scaling=" << header.get_string(prefix + "rope.scaling.type", "none")
                      << " kv_cache_dtype=" << dtype_name(DType::F32) << '\n';
        }
        if (gemma4) {
            const auto sliding_layers = swa.empty() ? (header.get_bool(prefix + "attention.sliding_window_pattern", false) ? layers : 0)
                                                    : std::count(swa.begin(), swa.end(), 1);
            std::cout << "global_layers=" << layers - sliding_layers
                      << " sliding_layers=" << sliding_layers
                      << " sliding_head_dim=" << header.get_int(prefix + "attention.key_length_swa")
                      << " sliding_window=" << header.get_int(prefix + "attention.sliding_window")
                      << " shared_kv_layers=" << shared
                      << " ple_width=" << header.get_int(prefix + "embedding_length_per_layer_input") << '\n';
            if (!layer_kv.empty()) {
                std::cout << "kv_heads_per_layer=";
                for (size_t i = 0; i < layer_kv.size(); ++i) {
                    if (i != 0) std::cout << ',';
                    std::cout << layer_kv[i];
                }
                std::cout << '\n';
            }
        }
        WeightSummary sizes;
        for (const auto& tensor : header.tensors()) sizes.add(tensor.dtype, tensor.shape, tensor.nbytes);
        sizes.print();
        std::cout << "inspect_ms=" << std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count() << '\n';
        return 0;
    }
    if (cmd == "serve") {
        if (preflight && (backend != "cuda" || !is_gguf(path) || !speculative.draft_path.empty() || block_diffusion))
            throw std::invalid_argument("--preflight requires CUDA GGUF without an external draft model or block diffusion");
        if (placement.fit_explicit && backend != "cuda") throw std::invalid_argument("--fit requires CUDA");
        if (backend != "cuda" && backend != "vulkan") throw std::invalid_argument("Unknown --backend: " + backend);
        if (vk_device && backend != "vulkan") throw std::invalid_argument("--vk-device requires the Vulkan backend");
        if ((lazy || idle_sleep > 0.0 || idle_unload > 0.0) && backend != "cuda")
            throw std::invalid_argument("--lazy, --idle-sleep and --idle-unload require CUDA serve");
        if (block_diffusion && (backend != "cuda" || !is_gguf(path) || !mmproj.empty() ||
                                speculative.enabled() || !route_trace_path.empty()))
            throw std::invalid_argument("Block diffusion serves Clover preview GGUF on CUDA without images, speculation or tracing");
        if (block_diffusion && placement.gdn_state != DType::F32)
            throw std::invalid_argument("--gdn-state-dtype bf16 is not supported with --block-diffusion");
        profile.discover(argv[0]);
        if (backend != "vulkan" && mmproj.empty() && !no_mmproj && !block_diffusion)
            mmproj = discover_vision_source(path, backend);
        if (backend != "vulkan" && !image_paths.empty() && mmproj.empty())
            throw std::invalid_argument("--image requires --mmproj or supported embedded vision weights");
        if (speculative.mtp && !speculative.draft_tokens_set) {
            speculative.draft_tokens = 0;
        }
        if (backend == "vulkan") {
#ifndef FUSIONRT_ENABLE_VULKAN
            throw std::invalid_argument("Vulkan backend was not enabled in this build");
#else
            const int vk_dev = vk_device.value_or(0);
            if (vk_dev < 0) throw std::invalid_argument("Expected --vk-device >= 0");
            if (placement.cuda_only || !route_trace_path.empty())
                throw std::invalid_argument("KV budgets, CPU thread settings and MoE route tracing require CUDA");
            if (graph.value_or(false)) std::clog << "--graph requested, using eager decoding on Vulkan\n";
            VkContext ctx(static_cast<uint32_t>(vk_dev), 0, 0);
            ctx.set_kv_dtype(kv_dtype);
            ctx.set_device_profile(profile.load(elastic_vram, ctx.device_identity()));
            FusionModel model(placement.configure());
            model.set_num_slots(ctx, slots);
            model.set_moe_gpu_experts(ctx, placement.experts);
            model.enable_native_mtp(ctx, speculative.mtp);
            BpeTokenizer tokenizer;
            int trained_context = 0;
            load_tokenizer(tokenizer, path, &trained_context);
            if (trained_context > 0 && max_seq < trained_context) {
                std::clog << "note: --max-seq " << max_seq
                          << " is below model context_length " << trained_context
                          << "; pass --max-seq N to expand\n";
            }
            apply_chat_template_cli(tokenizer, chat_template_name, chat_template_file);
            const auto draft = load_vulkan_draft(ctx, tokenizer, speculative, max_seq);
            load_vulkan_model(ctx, model, path, max_seq);
            if (model.config().dense.mrope_sections != std::array<int, 3>{}) {
                if (!mmproj.empty() || !image_paths.empty())
                    throw std::invalid_argument("Vulkan supports text only for MRoPE models. Image positions require CUDA");
            } else if (mmproj.empty() && !no_mmproj) {
                mmproj = discover_vision_source(path, backend);
            }
            if (!image_paths.empty() && mmproj.empty()) throw std::invalid_argument("--image requires --mmproj");
            const auto corpus = speculative.load_corpus(tokenizer, model.config().vocab_size);
            speculative.apply(model, draft.model.get(), corpus);
            std::unique_ptr<VulkanVisionEncoder> vision;
            if (!mmproj.empty())
                vision = std::make_unique<VulkanVisionEncoder>(ctx, mmproj, model.config().dense.hidden_size);
            const auto preset_images = load_images(image_paths);
            ServeSpeculation vk_spec;
            vk_spec.mtp = speculative.mtp;
            vk_spec.ngram = speculative.ngram;
            vk_spec.draft = draft.model.get();
            vk_spec.spec_corpus = corpus;
            vk_spec.draft_tokens = speculative.proposal_limit();
            vk_spec.auto_draft_tokens = speculative.auto_draft_tokens();
            vk_spec.adaptive_draft = speculative.adaptive_draft;
            vk_spec.dflash2_pin_graph = speculative.dflash2_pin_graph;
            vk_spec.p_min = speculative.p_min;
            serve_http(ctx, model, tokenizer, model_filename(path), host, port, vision.get(), preset_images,
                       vk_spec, {}, dashboard_port, behavior_defaults);
            return 0;
#endif
        }
    }
#ifndef FUSIONRT_ENABLE_CUDA
    std::cerr << "CUDA backend was not enabled in this build.\n";
    return 1;
#else
    if (cmd != "serve" && (cmd != "inspect" || inspect_device)) profile.discover(argv[0]);
    if (cmd == "inspect" && inspect_device && mmproj.empty() && !no_mmproj)
        mmproj = discover_vision_source(path, "cuda");
    constexpr size_t scratch_mib = 144;
    // The eager server can parse the independent tokenizer JSON in parallel
    // with CUDA initialization. An external draft needs the vocabulary first.
    BpeTokenizer tokenizer;
    int trained_context = 0;
    std::future<void> vocabulary;
    if (cmd == "serve" && !lazy && !preflight && speculative.draft_path.empty() && !is_gguf(path)) {
        try {
            vocabulary = std::async(std::launch::async, [&tokenizer, &path, &trained_context] {
                load_tokenizer(tokenizer, path, &trained_context);
            });
        } catch (const std::system_error&) {
            // Fall back to the normal synchronous load if no thread is available.
        } catch (const std::bad_alloc&) {
        }
    }
    CudaContext ctx(0, 0, preflight ? 0 : scratch_mib);
    ctx.set_kv_dtype(kv_dtype);
    placement.resolve_auto_fprof(path);
    HybridModelConfig initial_cfg = placement.configure();
    if (cmd == "serve" && lazy && !preflight) {
        std::string cfg_err;
        if (!model_io::inspect_model_config(path, max_seq, initial_cfg, &cfg_err))
            throw std::runtime_error("Error reading model metadata for --lazy: " + cfg_err);
    }
    FusionModel model(std::move(initial_cfg));
    if (cmd == "serve" && !loop_spec.empty()) model.set_experimental_loop_layers(loop_spec);
    const FlushDiskKvOnExit flush_disk_kv{ctx, model, !placement.cache_dir.empty() && placement.cache_budget != 0};
    struct SaveFprofOnExit {
        const FusionModel& model;
        std::string explicit_path;
        std::string auto_path;
        ~SaveFprofOnExit() {
            try {
                if (!explicit_path.empty()) {
                    if (model.save_moe_fprof_cuda(explicit_path))
                        std::clog << "MoE global arena saved fprof " << explicit_path << '\n';
                    else
                        std::clog << "MoE global arena could not write fprof " << explicit_path << '\n';
                } else if (!auto_path.empty()) {
                    if (model.save_moe_fprof_cuda(auto_path, /*min_observations=*/128))
                        std::clog << "auto-config: saved learned MoE fprof " << auto_path << '\n';
                }
            } catch (...) {
            }
        }
    };
    const SaveFprofOnExit save_fprof_on_exit{
        model,
        preflight ? std::string{} : placement.save_heat_profile,
        (cmd == "serve" || cmd == "chat") && !placement.no_heat_profile && !preflight
            ? cli::default_fprof_cache_path(path) : std::string{}};
    model.set_num_slots(slots);
    auto serve_placement = placement;
    if (cmd == "serve" && !serve_placement.host_explicit) {
        // Derive host KV spill and checkpoint budgets from free RAM once the
        // CPU-resident weight volume is known, instead of a fixed 2 GiB cap.
        serve_placement.host_adaptive = true;
    }
    serve_placement.apply(ctx, model);
    model.enable_native_mtp(speculative.mtp);
    if (!speculative.mtp_model.empty()) model.set_mtp_sidecar(speculative.mtp_model);
    model.set_mtp_draft_head(speculative.mtp_draft_head);
    configure_cuda_model_profile(ctx, model, profile, elastic_vram, graph);
    const size_t dflash2_bytes = cmd == "serve" ? dflash2_attachment_bytes(speculative.dflash2_checkpoint) : 0;
    const auto vision_plan = VisionEncoder::plan_weights(mmproj);
    const size_t mmproj_bytes = vision_plan.bytes();
    // Serve can stream the encoder after placement. Inspect counts resident weights.
    const size_t attached_bytes = cmd == "serve" ? dflash2_bytes : mmproj_bytes;
    if (preflight) {
        const auto report = model.preflight_cuda_gguf(ctx, path, max_seq, attached_bytes, scratch_mib << 20, dflash2_bytes != 0);
        std::cout << JsonValue(cuda_placement_json(report)).dump(0) << '\n';
        return 0;
    }
    if (cmd != "inspect" && !vocabulary.valid()) load_tokenizer(tokenizer, path, &trained_context);
    std::unique_ptr<FusionModel> draft;
    std::unique_ptr<VisionEncoder> vision;
    auto load_cuda_assets = [&] {
        vision.reset();
        draft.reset();
        if (ctx.scratch_arena().capacity() == 0) ctx.scratch_arena().init(scratch_mib << 20);
        serve_placement.apply(ctx, model);
        if (!speculative.draft_path.empty()) draft = load_draft_model(ctx, tokenizer, speculative, max_seq);
        load_cuda_model(ctx, model, path, max_seq, attached_bytes, draft.get(), dflash2_bytes != 0);
        if (cmd == "serve" && !speculative.dflash2_checkpoint.empty())
            model.load_dflash2_cuda(ctx, speculative.dflash2_checkpoint);
        // Serve/chat benefit from the same cold-MoE large-T ubatch as bench/run.
        if (cmd != "inspect") {
            if (const int auto_ubatch = cuda_moe_auto_ubatch(ctx, model, max_seq); auto_ubatch > 0)
                ctx.set_prefill_batch(auto_ubatch);
        }
        if (cmd == "serve" && !mmproj.empty())
            vision = load_cuda_vision(ctx, model, draft.get(), vision_plan);
    };
    if (cmd != "serve" || !lazy) load_cuda_assets();
    if (vocabulary.valid()) vocabulary.get();
    if (cmd == "serve" || cmd == "chat") apply_chat_template_cli(tokenizer, chat_template_name, chat_template_file);
    if (cmd == "serve" && trained_context > 0 && max_seq < trained_context) {
        std::clog << "note: --max-seq " << max_seq
                  << " is below model context_length " << trained_context
                  << "; pass --max-seq N to expand\n";
    }
    if (cmd == "inspect") {
        WeightSummary sizes;
        std::string err;
        if (inspect_gguf) {
            if (!header.load_checkpoint(path, &err)) throw std::runtime_error(err);
            for (const auto& t : header.tensors()) sizes.add(t.dtype, t.shape, t.nbytes);
        } else {
            SafetensorsCheckpoint sf;
            if (!sf.load(path, &err)) throw std::runtime_error(err);
            for (const auto* t : sf.tensors()) sizes.add(t->dtype, t->shape, t->end - t->begin);
        }
        const auto& cfg = model.config();
        const auto mem = model.inspect_cuda(ctx);
        std::cout << "model=" << model_filename(path)
                  << " architecture=" << (cfg.model_architecture.empty() ? cfg.arch : cfg.model_architecture)
                  << " layout=" << cfg.arch << " layers=" << cfg.num_layers << " max_seq=" << cfg.dense.max_seq_len << '\n';
        sizes.print();
        size_t device_weight_bytes = 0;
        for (const auto& [dtype, bytes] : mem.weight_bytes) {
            device_weight_bytes += bytes;
            std::cout << "  device_weights " << dtype_name(dtype) << " bytes=" << bytes << '\n';
        }
        std::cout << "device_weight_bytes=" << device_weight_bytes << '\n';
        if (placement.fit_explicit || mem.host_weight_bytes > 0)
            std::cout << "host_weight_bytes=" << mem.host_weight_bytes
                      << " weight_stream_window_bytes=" << mem.weight_stream_window_bytes << '\n';
        std::cout << model.fused_ir_graph().summary()
                  << "\nstatic_scratch_peak_bytes=" << mem.static_scratch_bytes
                  << " kv_cache_dtype=" << dtype_name(model.cuda_kv_dtype()) << " kv_cache_bytes=" << mem.kv_bytes
                  << " kv_cache_pages=" << mem.kv_pages
                  << " kv_cache_reserved_bytes=" << mem.kv_reserved_bytes
                  << " host_kv_bytes=" << mem.host_kv_bytes << " host_kv_pages=" << mem.host_kv_pages
                  << " weight_arena_reserved_bytes=" << ctx.weight_arena().capacity()
                  << " ssm_cache_bytes=" << mem.ssm_bytes
                  << " persistent_bytes=" << mem.persistent_bytes
                  << " mmproj_weight_bytes=" << mmproj_bytes
                  << " total_vram_estimate_bytes="
                  << mem.persistent_bytes + mem.kv_reserved_bytes + mem.static_scratch_bytes + mmproj_bytes << '\n';
        return 0;
    }
    if (cmd == "chat") {
        apply_cli_model_sampling(tokenizer, sampling, behavior_defaults, false);
        if (!behavior_defaults.temperature && !tokenizer.sampling_defaults().has_any_sampling() && sampling.temperature == 0.0f) {
            sampling.temperature = 0.7f;
            sampling.top_p = 0.95f;
        }
        return interactive_chat(ctx, model, tokenizer, system, sampling, steps, true, graph, true, behavior_defaults);
    }
    const auto preset_images = load_images(image_paths);
    std::unique_ptr<MoeRouteTrace> route_trace;
    if (!route_trace_path.empty()) route_trace = std::make_unique<MoeRouteTrace>(route_trace_path);
    if (route_trace)
        std::clog << "MoE route trace: collect offline heat with sampled decoding (request temp 1.0); "
                     "greedy temp 0 loops fake high repeat-hit rates\n";
    ctx.moe_route_trace = route_trace.get();
    CudaServeLifecycle lifecycle;
    lifecycle.idle = {idle_sleep, idle_unload};
    lifecycle.dashboard_port = dashboard_port;
    lifecycle.behavior = behavior_defaults;
    lifecycle.on_load = load_cuda_assets;
    lifecycle.on_unload = [&] {
        vision.reset();
        draft.reset();
    };
    const std::string periodic_fprof_path = !placement.save_heat_profile.empty()
        ? placement.save_heat_profile
        : (!placement.no_heat_profile ? cli::default_fprof_cache_path(path) : std::string{});
    size_t next_fprof_milestone = 256;
    if (!periodic_fprof_path.empty()) {
        lifecycle.on_turn_complete = [&model, periodic_fprof_path, &next_fprof_milestone] {
            const size_t obs = model.cuda_moe_lifetime_observations();
            if (obs < next_fprof_milestone) return;
            if (model.save_moe_fprof_cuda(periodic_fprof_path, next_fprof_milestone)) {
                std::clog << "auto-config: checkpointed MoE fprof (" << obs << " observations) -> "
                          << periodic_fprof_path << '\n';
                next_fprof_milestone = obs + 4096;
            }
        };
    }
    if (!mmproj.empty()) {
        lifecycle.vision_info = &vision_plan.info();
        lifecycle.has_vision = [&] { return true; };
        lifecycle.vision = [&] { return vision.get(); };
    }
    if (!speculative.draft_path.empty()) lifecycle.draft = [&] { return draft.get(); };
    serve_http(ctx, model, tokenizer, model_filename(path), host, port, graph, vision.get(), preset_images,
               {speculative.ngram, draft.get(), speculative.proposal_limit(), speculative.mtp, speculative.p_min,
                speculative.auto_draft_tokens(), speculative.load_corpus(tokenizer, model.config().vocab_size),
                speculative.dflash2_checkpoint, speculative.adaptive_draft, speculative.dflash2_pin_graph},
               {}, block_diffusion, std::move(lifecycle));
    return 0;
#endif
}

#ifdef FUSIONRT_ENABLE_VULKAN
void load_vulkan_model(VkContext& ctx, FusionModel& model, const std::string& path, int max_seq) {
    std::string error;
    const bool ok = is_gguf(path) ? model.load_gguf_vulkan(ctx, path, &error, max_seq)
                                  : model.load_safetensors_vulkan(ctx, path, &error, max_seq);
    if (!ok) throw std::runtime_error("Error loading model on Vulkan: " + error);
}

std::vector<GenerationStats> bench_model_vulkan(VkContext& ctx, FusionModel& model, int pp, int tg,
                                                 int reps, int decode_prefix, OpTrace* trace, bool speculative) {
    using Clock = std::chrono::steady_clock;
    if (benchmark_context(pp, decode_prefix, tg) > model.config().dense.max_seq_len)
        throw std::invalid_argument("Benchmark exceeds model context");
    std::mt19937 rng(42);
    std::uniform_int_distribution<int32_t> pick(0, model.config().vocab_size - 1);
    std::vector<int32_t> prompt(pp), steps(tg), prefix(decode_prefix);
    for (auto* ids : {&prompt, &steps, &prefix})
        std::generate(ids->begin(), ids->end(), [&] { return pick(rng); });

    const auto prefill = [&](const std::vector<int32_t>& ids, GenerationStats* stats) {
        const auto begin = Clock::now();
        model.forward_prefill_vulkan(ctx, ids, 0);
        if (stats) {
            stats->prompt_tokens = stats->prefilled_tokens = static_cast<int>(ids.size());
            stats->prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
            stats->prefill_tok_per_s = 1000.0 * ids.size() / stats->prefill_ms;
        }
    };
    const auto decode = [&] {
        for (int pos = 0; pos < tg; ++pos)
            model.forward_token_vulkan(ctx, steps[pos], decode_prefix + pos);
    };
    std::vector<GenerationStats> samples(reps);
    for (int rep = -1; rep < reps && pp > 0; ++rep) {
        model.reset_kv_and_state_vulkan(ctx);
        prefill(prompt, rep < 0 ? nullptr : &samples[rep]);
    }
    for (int rep = -1; rep < reps && tg > 0; ++rep) {
        if (speculative) {
            GenerationStats decode_stats;
            model.generate_vulkan(ctx, prefix, tg, &decode_stats);
            if (rep >= 0) {
                const auto& prefill_stats = samples[rep];
                decode_stats.prefill_ms = prefill_stats.prefill_ms;
                decode_stats.prefill_tok_per_s = prefill_stats.prefill_tok_per_s;
                samples[rep] = decode_stats;
            }
            continue;
        }
        model.reset_kv_and_state_vulkan(ctx);
        prefill(prefix, nullptr);
        const auto begin = Clock::now();
        decode();
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
        if (rep >= 0) {
            samples[rep].generated_tokens = tg;
            samples[rep].decode_ms = ms;
            samples[rep].decode_tok_per_s = 1000.0 * tg / ms;
        }
    }
    if (trace) {
        trace->mode = tg > 0 ? "decode" : "prefill";
        model.reset_kv_and_state_vulkan(ctx);
        if (tg > 0) prefill(prefix, nullptr);
        ctx.set_op_trace(trace);
        if (tg > 0) decode();
        else prefill(prompt, nullptr);
        ctx.set_op_trace(nullptr);
    }
    return samples;
}
#endif

int cmd_bench_model(int argc, char** argv) {
    std::string path, backend = "cuda";
    int vk_dev = 0;
    int pp = 128, tg = 64, reps = 5, decode_prefix = 0, ubatch = 512;
    bool ubatch_auto = false, ubatch_explicit = false;
    std::optional<DType> kv_dtype;
    std::optional<bool> graph_option;
    std::string profile_ops;
    ProfileSelection profile;
    CudaPlacementOptions placement;
    SpeculativeArgs speculative;
    auto parse_int = [](std::string_view option, std::string_view arg) {
        const int value = parse_integer(option, arg);
        if (value < 0) throw std::invalid_argument("Expected a nonnegative integer for " + std::string(option));
        return value;
    };
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (placement.parse_flag(a)) continue;
        if (a == "--no-profile") profile.disabled = true;
        else if (a == "--graph" || a == "--no-graph") graph_option = a == "--graph";
        else if (a == "--profile" && i + 1 < argc) profile.path = argv[++i];
        else if (a == "--profile-ops" && i + 1 < argc) profile_ops = argv[++i];
        else if ((a == "--kv-type" || a == "--kv-dtype") && i + 1 < argc) kv_dtype = parse_kv_type(argv[++i]);
        else if (a == "--backend" && i + 1 < argc) backend = argv[++i];
        else if (a == "--vk-device" && i + 1 < argc) vk_dev = parse_int(a, argv[++i]);
        else if (a == "--model" && i + 1 < argc) path = argv[++i];
        else if (a == "--pp" && i + 1 < argc) pp = parse_int(a, argv[++i]);
        else if (a == "--tg" && i + 1 < argc) tg = parse_int(a, argv[++i]);
        else if (a == "--ubatch" && i + 1 < argc) {
            ubatch_explicit = true;
            const std::string_view val = argv[++i];
            if (val == "auto") ubatch_auto = true;
            else ubatch = parse_int(a, val);
        }
        else if (a == "--decode-prefix" && i + 1 < argc) decode_prefix = parse_int(a, argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = parse_int(a, argv[++i]);
        else if (a == "--spec-mtp") speculative.mtp = true;
        else if (a == "--no-spec-mtp") speculative.no_mtp = true;
        else if (a == "--no-spec-ngram") speculative.no_ngram = true;
        else if (i + 1 < argc && speculative.parse(a, argv[i + 1])) ++i;
        else if (i + 1 < argc && placement.parse(a, argv[i + 1])) ++i;
        else throw std::invalid_argument("Unknown or incomplete bench-model option: " + a);
    }
    if (path.empty() || reps == 0 || (pp == 0 && tg == 0)) {
        throw std::invalid_argument("bench-model requires --model, positive --reps and at least one nonzero token count");
    }
    if (ubatch_auto) {
        if (backend != "cuda") throw std::invalid_argument("--ubatch auto requires the CUDA backend");
    } else if (const int limit = backend == "cuda" ? kExplicitCudaUbatchMax : 8192;
               ubatch <= 0 || ubatch > limit) {
        throw std::invalid_argument("--ubatch must be between 1 and " + std::to_string(limit));
    }
    if (decode_prefix != 0 && tg == 0) {
        throw std::invalid_argument("--decode-prefix requires a positive generation count and a valid context length");
    }
    speculative.validate(true);
    if (placement.fit_explicit && backend != "cuda") throw std::invalid_argument("--fit requires CUDA");
    if (speculative.enabled() && (backend != "vulkan" || tg == 0 || !profile_ops.empty()))
        throw std::invalid_argument("Speculative benchmark requires Vulkan generation without operation profiling");
    profile.discover(argv[0]);
    const int prefix_len = speculative.enabled() ? std::max(1, decode_prefix) : decode_prefix;
    [[maybe_unused]] const auto max_seq = benchmark_context(pp, prefix_len, tg);
    std::vector<GenerationStats> samples;
    double load_ms = 0.0;
    bool graph_used = false;
    OpTrace trace;
    [[maybe_unused]] auto* op_trace = profile_ops.empty() ? nullptr : &trace;
    if (backend == "cuda") {
#ifdef FUSIONRT_ENABLE_CUDA
        CudaContext ctx(0, 0, cuda_prefill_scratch_mib(ubatch_auto ? 0 : ubatch));
        ctx.set_kv_dtype(kv_dtype);
        FusionModel model(placement.configure());
        placement.apply(ctx, model);
        ctx.set_prefill_batch(ubatch);
        const auto load_start = std::chrono::steady_clock::now();
        configure_cuda_model_profile(ctx, model, profile, true, graph_option);
        load_cuda_model(ctx, model, path, max_seq);
        load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_start).count();
        // Cold-expert MoE with an elastic window streams far better at large-T;
        // engage auto ubatch by default unless the user pinned --ubatch.
        if (!ubatch_explicit && cuda_moe_auto_ubatch(ctx, model, max_seq) > 0) ubatch_auto = true;
        if (ubatch_auto) {
            ubatch = cuda_moe_auto_ubatch(ctx, model, max_seq);
            ctx.set_prefill_batch(ubatch);
        }
        samples = model.bench_model_cuda(ctx, pp, tg, reps, graph_option.value_or(model.recommended_cuda_graph()),
                                         op_trace, decode_prefix);
        graph_used = samples.front().used_cuda_graph;
        if (graph_option.value_or(false) && !graph_used) {
            const auto& layers = model.moe_layers();
            const bool cold = std::any_of(layers.begin(), layers.end(), [](const auto& layer) {
                return layer.cfg.gpu_resident_experts < layer.cfg.num_experts;
            });
            std::clog << "--graph requested, benchmark used eager because "
                      << (samples.front().prefill_rows_pruned ? "prefill row pruning was active" :
                          cold ? "the MoE placement or CUDA Graph capture did not permit replay" :
                                 "CUDA Graph capture was unavailable") << '\n';
        }
        ubatch = std::min(pp, model.prefill_batch_limit(ctx));
        if (op_trace) trace.write(profile_ops, model_filename(path), &ctx.device_profile());
#else
        throw std::runtime_error("CUDA backend was not enabled in this build");
#endif
    } else if (backend == "vulkan") {
#ifdef FUSIONRT_ENABLE_VULKAN
        if (placement.cuda_only) throw std::invalid_argument("KV budgets and CPU thread settings require CUDA");
        VkContext ctx(static_cast<uint32_t>(vk_dev), 0, 0);
        ctx.set_kv_dtype(kv_dtype);
        ctx.set_prefill_batch(ubatch);
        ctx.set_device_profile(profile.load(true, ctx.device_identity()));
        FusionModel model(placement.configure());
        model.set_moe_gpu_experts(ctx, placement.experts);
        model.enable_native_mtp(ctx, speculative.mtp);
        const auto load_start = std::chrono::steady_clock::now();
        BpeTokenizer tokenizer;
        if (!speculative.draft_path.empty()) load_tokenizer(tokenizer, path);
        const auto draft = load_vulkan_draft(ctx, tokenizer, speculative, max_seq);
        load_vulkan_model(ctx, model, path, max_seq);
        speculative.apply(model, draft.model.get());
        load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_start).count();
        if (graph_option.value_or(false))
            std::clog << "--graph requested, using eager decoding because the backend is Vulkan\n";
        samples = bench_model_vulkan(ctx, model, pp, tg, reps, prefix_len, op_trace, speculative.enabled());
        ubatch = ctx.prefill_batch();
        if (op_trace) trace.write(profile_ops, model_filename(path), &ctx.device_profile());
#else
        throw std::runtime_error("Vulkan backend was not enabled in this build");
#endif
    } else {
        throw std::invalid_argument("Unknown backend: " + backend);
    }
    auto report = [&](const char* name, int tokens, double GenerationStats::* rate) {
        if (tokens == 0) return;
        std::vector<double> speeds;
        for (const auto& sample : samples) speeds.push_back(sample.*rate);
        std::sort(speeds.begin(), speeds.end());
        double median = (speeds[(reps - 1) / 2] + speeds[reps / 2]) * 0.5;
        double mean = std::accumulate(speeds.begin(), speeds.end(), 0.0) / reps;
        std::cout << name << tokens << " median=" << median << " tok/s mean=" << mean << " tok/s\n";
    };
    std::cout << "model=" << model_filename(path)
              << " backend=" << backend << " graph=" << (graph_used ? "true" : "false") << " reps=" << reps
              << " ubatch=" << ubatch << " load_ms=" << load_ms
              << " row_prune=" << (samples.front().prefill_rows_pruned ? "true" : "false")
              << '\n' << std::fixed << std::setprecision(2);
    report("pp", pp, &GenerationStats::prefill_tok_per_s);
    report("tg", tg, &GenerationStats::decode_tok_per_s);
    return 0;
}

int cmd_bench_real(int argc, char** argv) {
    std::string path, backend = "cuda", output;
    std::vector<std::string> fixture_args, prefill_args;
    int reps = 1, decode_tokens = 128, max_seq = 0, ubatch = 512;
    bool ubatch_explicit = false, json_stdout = false, report_token_ids = false;
    std::optional<DType> kv_dtype;
    std::optional<bool> graph_option;
    ProfileSelection profile;
    CudaPlacementOptions placement;
    SpeculativeArgs speculative;
    SamplingParams bench_sampling;
    bench_sampling.temperature = 0.0f;
    bench_sampling.top_k = 1;
    bench_sampling.repeat_penalty = 1.0f;
    auto parse_int = [](std::string_view option, std::string_view arg) {
        const int value = parse_integer(option, arg);
        if (value < 0) throw std::invalid_argument("Expected a nonnegative integer for " + std::string(option));
        return value;
    };
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (placement.parse_flag(a)) continue;
        if (a == "--no-profile") profile.disabled = true;
        else if (a == "--json") json_stdout = true;
        else if (a == "--token-ids") report_token_ids = true;
        else if (a == "--spec-corpus" && i + 1 < argc) speculative.add_corpus(argv[++i]);
        else if (a == "--graph" || a == "--no-graph") graph_option = a == "--graph";
        else if (a == "--model" && i + 1 < argc) path = argv[++i];
        else if (a == "--backend" && i + 1 < argc) backend = argv[++i];
        else if ((a == "-t" || a == "--fixtures" || a == "--tasks") && i + 1 < argc) fixture_args.push_back(argv[++i]);
        else if ((a == "-p" || a == "--prefill") && i + 1 < argc) prefill_args.push_back(argv[++i]);
        else if ((a == "-r" || a == "--reps") && i + 1 < argc) reps = parse_int(a, argv[++i]);
        else if ((a == "--decode-tokens" || a == "--tg") && i + 1 < argc) decode_tokens = parse_int(a, argv[++i]);
        else if (a == "--max-seq" && i + 1 < argc) max_seq = parse_int(a, argv[++i]);
        else if (a == "--ubatch" && i + 1 < argc) {
            ubatch = parse_int(a, argv[++i]);
            ubatch_explicit = true;
        }
        else if (a == "--output" && i + 1 < argc) output = argv[++i];
        else if (a == "--profile" && i + 1 < argc) profile.path = argv[++i];
        else if (speculative.parse_adaptive(a)) continue;
        else if (speculative.parse_dflash2_pin_graph(a)) continue;
        else if ((a == "--kv-type" || a == "--kv-dtype") && i + 1 < argc) kv_dtype = parse_kv_type(argv[++i]);
        else if (a == "--spec-mtp") speculative.mtp = true;
        else if (a == "--no-spec-mtp") speculative.no_mtp = true;
        else if (a == "--no-spec-ngram") speculative.no_ngram = true;
        else if (i + 1 < argc && speculative.parse(a, argv[i + 1])) ++i;
        else if (i + 1 < argc && parse_sampling(a, argv[i + 1], bench_sampling)) ++i;
        else if (i + 1 < argc && placement.parse(a, argv[i + 1])) ++i;
        else throw std::invalid_argument("Unknown or incomplete bench-real option: " + a);
    }
    if (path.empty()) throw std::invalid_argument("bench-real requires --model");
    bench_sampling.validate();
    if (reps <= 0 || decode_tokens <= 0) throw std::invalid_argument("bench-real requires positive --reps and --decode-tokens");
    if (backend != "cuda") throw std::invalid_argument("bench-real requires the CUDA backend");
    if (placement.fit_explicit && backend != "cuda") throw std::invalid_argument("--fit requires CUDA");
    if (speculative.mtp && !speculative.draft_tokens_set) {
        speculative.draft_tokens = 0;
    }
    speculative.apply_corpus_default();
    speculative.validate(true, /*allow_dflash2=*/true);

    std::string fixture_list;
    for (const auto& name : fixture_args) fixture_list += (fixture_list.empty() ? "" : ",") + name;
    std::string prefill_list;
    for (const auto& value : prefill_args) prefill_list += (prefill_list.empty() ? "" : ",") + value;
    const auto fixtures = bench::parse_real_fixtures(fixture_list.empty() ? "all" : fixture_list);
    const auto lengths = bench::parse_prefill_lengths(prefill_list.empty() ? "0" : prefill_list);
    if (*std::max_element(lengths.begin(), lengths.end()) > (1 << 20))
        throw std::invalid_argument("--prefill lengths above 1048576 tokens are not supported");

#ifndef FUSIONRT_ENABLE_CUDA
    (void)fixtures;
    (void)lengths;
    throw std::runtime_error("bench-real requires a CUDA build");
#else
    profile.discover(argv[0]);
    if (ubatch_explicit && (ubatch <= 0 || ubatch > kExplicitCudaUbatchMax))
        throw std::invalid_argument("--ubatch must be between 1 and " + std::to_string(kExplicitCudaUbatchMax));
    const int longest = *std::max_element(lengths.begin(), lengths.end());
    const size_t bench_scratch_mib = (!ubatch_explicit && longest == 0)
        ? std::min<size_t>(cuda_prefill_scratch_mib(0), 128)
        : cuda_prefill_scratch_mib(ubatch_explicit ? ubatch : 0);
    CudaContext ctx(0, 0, bench_scratch_mib);
    ctx.set_kv_dtype(kv_dtype);
    FusionModel model(placement.configure());
    placement.apply(ctx, model);
    model.enable_native_mtp(speculative.mtp);
    if (!speculative.mtp_model.empty()) model.set_mtp_sidecar(speculative.mtp_model);
    model.set_mtp_draft_head(speculative.mtp_draft_head);
    if (ubatch_explicit) ctx.set_prefill_batch(ubatch);
    BpeTokenizer tokenizer;
    load_tokenizer(tokenizer, path);
    const int context = max_seq > 0 ? max_seq : std::max(4096, longest + decode_tokens + 16);
    configure_cuda_model_profile(ctx, model, profile, true, graph_option);
    const auto load_start = std::chrono::steady_clock::now();
    auto draft = load_draft_model(ctx, tokenizer, speculative, context);
    load_cuda_model(ctx, model, path, context, dflash2_attachment_bytes(speculative.dflash2_checkpoint),
                    draft.get(), !speculative.dflash2_checkpoint.empty());
    if (!speculative.dflash2_checkpoint.empty())
        model.load_dflash2_cuda(ctx, speculative.dflash2_checkpoint);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_start).count();
    if (!ubatch_explicit) {
        const int auto_ubatch = cuda_moe_auto_ubatch(ctx, model, context);
        if (auto_ubatch > 0) ctx.set_prefill_batch(auto_ubatch);
    }
    const bool graph = graph_option.value_or(model.recommended_cuda_graph());
    const int capacity = model.config().dense.max_seq_len;

    bench::RealBenchReport report;
    report.model = model_filename(path);
    report.backend = backend;
    report.kv_dtype = dtype_name(model.cuda_kv_dtype());
    report.graph = graph ? "true" : "false";
    report.load_ms = load_ms;

    bench::RealBenchMeasureOptions measure;
    measure.decode_tokens = decode_tokens;
    measure.reps = reps;
    measure.graph = graph;
    measure.spec_mtp = speculative.mtp;
    measure.spec_ngram = speculative.ngram;
    measure.spec_corpus = speculative.load_corpus(tokenizer, model.config().vocab_size);
    measure.spec_tokenizer = &tokenizer;
    measure.report_token_ids = report_token_ids;
    measure.draft_model = draft.get();
    measure.dflash2_checkpoint = speculative.dflash2_checkpoint;
    measure.adaptive_draft = speculative.adaptive_draft;
    measure.dflash2_pin_graph = speculative.dflash2_pin_graph;
    measure.draft_tokens = speculative.proposal_limit();
    measure.spec_p_min = speculative.p_min;
    measure.auto_draft_tokens = speculative.auto_draft_tokens();
    measure.sampling = bench_sampling;

    for (const auto fixture : fixtures) {
        for (const int length : lengths) {
            int target = length;
            const int limit = std::max(1, capacity - decode_tokens - 1);
            if (target > limit) {
                std::clog << "bench-real: clamping " << bench::real_fixture_name(fixture) << " prompt from " << target
                          << " to " << limit << " tokens (context limit)\n";
                target = limit;
            }
            auto prompt = bench::build_real_prompt(fixture, target, tokenizer);
            if (static_cast<int>(prompt.size()) > limit) prompt.resize(static_cast<size_t>(limit));
            bench::RealBenchStats base;
            base.fixture = std::string(bench::real_fixture_name(fixture));
            base.prompt_kind = target > 0 ? "ctx" + std::to_string(target) : "natural";
            auto stats = bench::measure_real_fixture(ctx, model, prompt, std::move(base), measure);
            std::clog << "bench-real: " << stats.fixture << " " << stats.prompt_kind
                      << " prompt_tokens=" << stats.prompt_tokens << " cold=" << stats.cold_tok_s
                      << " tok/s warm=" << stats.warm_tok_s << " tok/s\n";
            report.runs.push_back(std::move(stats));
        }
    }

    const auto json = JsonValue(report.json()).dump(2);
    if (!output.empty()) {
        std::ofstream out(utf8_path(output), std::ios::binary);
        if (!out) throw std::runtime_error("Cannot write " + output);
        out << json << '\n';
    }
    if (json_stdout) std::cout << json << '\n';
    else std::cout << report.markdown();
    if (!placement.save_heat_profile.empty()) {
        if (model.save_moe_fprof_cuda(placement.save_heat_profile))
            std::clog << "MoE global arena saved fprof " << placement.save_heat_profile << '\n';
        else
            std::clog << "MoE global arena could not write fprof " << placement.save_heat_profile << '\n';
    }
    return 0;
#endif
}

int cmd_eval_ppl(int argc, char** argv) {
    std::string path, prompt, loop_spec;
    bool prompt_set = false;
    int eval_tokens = 128, max_seq = 0;
    bool use_fused = true;
    std::optional<DType> kv_dtype;
    std::optional<bool> graph_option;
    ProfileSelection profile;
    CudaPlacementOptions placement;
    SpeculativeArgs speculative;
    auto parse_pos_int = [](std::string_view option, std::string_view arg) {
        const int value = parse_integer(option, arg);
        if (value <= 0) throw std::invalid_argument("Expected a positive integer for " + std::string(option));
        return value;
    };
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (placement.parse_flag(a)) continue;
        if (a == "--no-profile") profile.disabled = true;
        else if (a == "--graph" || a == "--no-graph") graph_option = a == "--graph";
        else if (a == "--unfused") use_fused = false;
        else if (a == "--model" && i + 1 < argc) path = argv[++i];
        else if ((a == "--prompt" || a == "--prompt-file") && i + 1 < argc) {
            if (prompt_set) throw std::invalid_argument("Specify only one eval-ppl prompt");
            prompt_set = true;
            prompt = argv[++i];
            if (a == "--prompt-file") {
                std::ifstream input(utf8_path(prompt), std::ios::binary | std::ios::ate);
                const auto bytes = input.tellg();
                if (bytes <= 0 || bytes > (64 << 20))
                    throw std::invalid_argument("Expected a readable, nonempty prompt file up to 64 MiB");
                prompt.resize(static_cast<size_t>(bytes));
                if (!input.seekg(0).read(prompt.data(), static_cast<std::streamsize>(bytes)))
                    throw std::runtime_error("Could not read eval-ppl prompt file");
            }
        }
        else if (a == "--tokens" && i + 1 < argc) eval_tokens = parse_pos_int(a, argv[++i]);
        else if (a == "--max-seq" && i + 1 < argc) max_seq = parse_pos_int(a, argv[++i]);
        else if (a == "--profile" && i + 1 < argc) profile.path = argv[++i];
        else if ((a == "--kv-type" || a == "--kv-dtype") && i + 1 < argc) kv_dtype = parse_kv_type(argv[++i]);
        else if (a == "--spec-mtp") speculative.mtp = true;
        else if (a == "--no-spec-mtp") speculative.no_mtp = true;
        else if (a == "--experimental-loop-layers" && i + 1 < argc) loop_spec = argv[++i];
        else if (i + 1 < argc && speculative.parse(a, argv[i + 1])) ++i;
        else if (i + 1 < argc && placement.parse(a, argv[i + 1])) ++i;
        else throw std::invalid_argument("Unknown or incomplete eval-ppl option: " + a);
    }
    if (path.empty()) throw std::invalid_argument("eval-ppl requires --model");
    if (speculative.ngram != 0 || !speculative.draft_path.empty())
        throw std::invalid_argument("eval-ppl supports only standard decoding and native MTP");
    if (speculative.mtp && !speculative.draft_tokens_set) {
        speculative.draft_tokens = 2;
    }
    speculative.validate(true);
    validate_experimental_loop_cli(
        loop_spec,
#ifdef FUSIONRT_ENABLE_CUDA
        Backend::CUDA,
#else
        Backend::CPU,
#endif
        !speculative.dflash2_checkpoint.empty(),
        speculative.mtp || !speculative.mtp_model.empty(),
        placement.fit_explicit && placement.fit);
#ifndef FUSIONRT_ENABLE_CUDA
    (void)eval_tokens;
    (void)max_seq;
    (void)use_fused;
    (void)kv_dtype;
    (void)graph_option;
    (void)profile;
    (void)prompt;
    throw std::runtime_error("eval-ppl requires CUDA");
#else
    if (prompt.empty()) {
        prompt =
            "Modern sparse Mixture-of-Experts language models achieve strong quality per FLOP by activating "
            "only a small subset of feed-forward experts per token while maintaining large total capacity across "
            "all layers. Under tight GPU memory budgets such as a 12 GB laptop adapter, only the hottest subset "
            "of routed experts fits inside device HBM, while the remaining cold experts reside in host memory "
            "and execute on CPU workers or stream dynamically over PCIe. To keep decode throughput high, the "
            "runtime tracks exponential moving averages of per-layer expert frequency, avoids evicting active "
            "residents during transient spikes, and isolates speculative draft proposals so rejected guesses "
            "never pollute the resident working set.\n\n"
            "```python\n"
            "def balanced_partition(weights, capacity):\n"
            "    selected, total = [], 0\n"
            "    for idx, w in sorted(enumerate(weights), key=lambda kv: -kv[1]):\n"
            "        if total + w <= capacity:\n"
            "            selected.append(idx)\n"
            "            total += w\n"
            "    return sorted(selected)\n"
            "```\n\n"
            "Thermodynamic equilibrium in coupled ocean-atmosphere circulation distributes solar heating "
            "across latitudes through baroclinic eddies, deep convection, and slow abyssal overturning. "
            "Accurate numerical modeling requires balancing spatial resolution against memory bandwidth.";
    }
    profile.discover(argv[0]);
    CudaContext ctx(0, 0, std::min<size_t>(cuda_prefill_scratch_mib(0), 128));
    ctx.set_kv_dtype(kv_dtype);
    FusionModel model(placement.configure());
    if (!loop_spec.empty()) model.set_experimental_loop_layers(loop_spec);
    placement.apply(ctx, model);
    model.enable_native_mtp(speculative.mtp);
    if (!speculative.mtp_model.empty()) model.set_mtp_sidecar(speculative.mtp_model);
    model.set_mtp_draft_head(speculative.mtp_draft_head);
    BpeTokenizer tokenizer;
    load_tokenizer(tokenizer, path);
    auto token_ids = tokenizer.encode(prompt, false);
    if (token_ids.size() < 2)
        throw std::invalid_argument("eval-ppl prompt tokenized to fewer than 2 tokens");
    const size_t eval_span = static_cast<size_t>(eval_tokens) + 1;
    if (token_ids.size() > eval_span) token_ids.resize(eval_span);
    const int context = max_seq > 0 ? max_seq : std::max(512, static_cast<int>(token_ids.size()) + 16);
    configure_cuda_model_profile(ctx, model, profile, true, graph_option);
    load_cuda_model(ctx, model, path, context);
    const bool graph = graph_option.value_or(model.recommended_cuda_graph());
    const EvalPplResult res = model.eval_ppl_cuda(
        ctx, token_ids, use_fused, graph,
        speculative.mtp, speculative.draft_tokens, speculative.p_min, 1);
    std::cout << std::fixed << std::setprecision(4)
              << "eval-ppl: model=" << model_filename(path)
              << " mode=" << (speculative.mtp ? "mtp" : "bare")
              << " tokens=" << res.tokens
              << " ppl=" << res.ppl
              << " mean_nll=" << std::defaultfloat << std::setprecision(std::numeric_limits<double>::max_digits10) << res.mean_nll
              << std::fixed << std::setprecision(2)
              << " tok_s=" << res.tok_s
              << " vram_hit_pct=" << res.vram_hit_pct
              << " mtp_accept_pct=" << res.mtp_accept_pct
              << " l1_slots=" << res.l1_slots << '\n';
    return 0;
#endif
}

#if defined(FUSIONRT_ENABLE_CUDA) || defined(FUSIONRT_ENABLE_VULKAN)
struct LogitDiffStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double cos = 1.0;
    int32_t argmax_a = -1;
    int32_t argmax_b = -1;
};

LogitDiffStats compare_logit_rows(const std::vector<float>& a, const std::vector<float>& b) {
    LogitDiffStats s;
    const size_t n = std::min(a.size(), b.size());
    if (n == 0) return s;
    double diff_sq = 0.0, a_sq = 0.0, b_sq = 0.0, dot = 0.0;
    float best_a = -std::numeric_limits<float>::infinity();
    float best_b = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        const double d = std::abs(va - vb);
        if (d > s.max_abs) s.max_abs = d;
        diff_sq += d * d;
        a_sq += va * va;
        b_sq += vb * vb;
        dot += va * vb;
        if (a[i] > best_a) { best_a = a[i]; s.argmax_a = static_cast<int32_t>(i); }
        if (b[i] > best_b) { best_b = b[i]; s.argmax_b = static_cast<int32_t>(i); }
    }
    s.rel_l2 = std::sqrt(diff_sq) / std::max(std::sqrt(a_sq), 1e-12);
    s.cos = (a_sq > 0.0 && b_sq > 0.0) ? (dot / (std::sqrt(a_sq) * std::sqrt(b_sq))) : 0.0;
    return s;
}

std::vector<int32_t> parse_token_id_csv(std::string_view csv) {
    std::vector<int32_t> ids;
    size_t pos = 0;
    while (pos < csv.size()) {
        size_t comma = csv.find(',', pos);
        if (comma == std::string_view::npos) comma = csv.size();
        auto part = csv.substr(pos, comma - pos);
        while (!part.empty() && std::isspace(static_cast<unsigned char>(part.front()))) part.remove_prefix(1);
        while (!part.empty() && std::isspace(static_cast<unsigned char>(part.back()))) part.remove_suffix(1);
        if (!part.empty()) {
            const int val = parse_integer("--token-ids", part);
            if (val < 0) throw std::invalid_argument("Expected non-negative token ID in --token-ids");
            ids.push_back(static_cast<int32_t>(val));
        }
        pos = comma + 1;
    }
    if (ids.empty()) throw std::invalid_argument("--token-ids requires at least one integer token ID");
    return ids;
}

void write_logits_binary(const std::string& path, int32_t rows, int32_t vocab, const std::vector<float>& data) {
    std::ofstream out(utf8_path(path), std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open --output file for writing: " + path);
    const char magic[4] = {'F', 'R', 'L', 'G'};
    out.write(magic, 4);
    out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    out.write(reinterpret_cast<const char*>(&vocab), sizeof(vocab));
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(float)));
    if (!out) throw std::runtime_error("Failed writing logits binary: " + path);
}

int cmd_eval_logits(int argc, char** argv) {
    std::string path, prompt, token_ids_csv, output_path, layer_trace, loop_spec;
    std::string mode = "both";
#if defined(FUSIONRT_ENABLE_VULKAN) && !defined(FUSIONRT_ENABLE_CUDA)
    std::string backend = "vulkan";
#else
    std::string backend = "cuda";
#endif
    int vk_dev = 0, max_seq = 0;
    bool use_fused = true;
    bool elastic_vram = true;
    std::optional<DType> kv_dtype;
    std::optional<bool> graph_option;
    ProfileSelection profile;
    CudaPlacementOptions placement;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (placement.parse_flag(a)) continue;
        if (a == "--no-profile") profile.disabled = true;
        else if (a == "--graph" || a == "--no-graph") graph_option = a == "--graph";
        else if (a == "--unfused") use_fused = false;
        else if (a == "--elastic-vram") elastic_vram = true;
        else if (a == "--no-elastic-vram") elastic_vram = false;
        else if (a == "--model" && i + 1 < argc) path = argv[++i];
        else if (a == "--backend" && i + 1 < argc) backend = argv[++i];
        else if (a == "--vk-device" && i + 1 < argc) vk_dev = parse_integer(a, argv[++i]);
        else if (a == "--token-ids" && i + 1 < argc) token_ids_csv = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--output" && i + 1 < argc) output_path = argv[++i];
        else if (a == "--trace-layers" && i + 1 < argc) layer_trace = argv[++i];
        else if (a == "--experimental-loop-layers" && i + 1 < argc) loop_spec = argv[++i];
        else if (a == "--max-seq" && i + 1 < argc) max_seq = parse_integer(a, argv[++i]);
        else if (a == "--profile" && i + 1 < argc) profile.path = argv[++i];
        else if ((a == "--kv-type" || a == "--kv-dtype") && i + 1 < argc) kv_dtype = parse_kv_type(argv[++i]);
        else if (i + 1 < argc && placement.parse(a, argv[i + 1])) ++i;
        else throw std::invalid_argument("Unknown or incomplete eval-logits option: " + a);
    }
    if (path.empty()) throw std::invalid_argument("eval-logits requires --model");
    if (token_ids_csv.empty() && prompt.empty())
        throw std::invalid_argument("eval-logits requires --token-ids or --prompt");
    if (mode != "both" && mode != "step" && mode != "prefill")
        throw std::invalid_argument("Expected --mode both|step|prefill");
    validate_experimental_loop_cli(
        loop_spec, parse_cli_backend(backend),
        false, false, placement.fit_explicit && placement.fit);

    std::vector<int32_t> tokens;
    if (!token_ids_csv.empty()) {
        tokens = parse_token_id_csv(token_ids_csv);
    } else {
        BpeTokenizer tok;
        load_tokenizer(tok, path);
        tokens = tok.encode(prompt, true);
        if (tokens.empty()) throw std::invalid_argument("eval-logits prompt tokenized to 0 tokens");
    }
    const int context = max_seq > 0 ? max_seq : std::max(128, static_cast<int>(tokens.size()) + 16);

    const auto emit_result = [&](const HybridModelConfig& cfg, std::string_view kv_dt_name, bool used_graph,
                                 const std::vector<std::vector<float>>& step_rows,
                                 const std::vector<float>& prefill_last,
                                 const std::vector<float>& reuse_last) {
        const int32_t vocab = cfg.vocab_size;
        if (!output_path.empty()) {
            std::vector<float> flat;
            int32_t num_rows = 0;
            if (!step_rows.empty()) {
                num_rows = static_cast<int32_t>(step_rows.size());
                flat.reserve(static_cast<size_t>(num_rows) * static_cast<size_t>(vocab));
                for (const auto& r : step_rows) flat.insert(flat.end(), r.begin(), r.end());
            } else if (!prefill_last.empty()) {
                num_rows = 1;
                flat = prefill_last;
            }
            write_logits_binary(output_path, num_rows, vocab, flat);
        }
        JsonObject out;
        out["backend"] = backend;
        out["arch"] = cfg.arch;
        out["model_arch"] = cfg.model_architecture;
        out["vocab_size"] = cfg.vocab_size;
        out["num_layers"] = cfg.num_layers;
        out["hidden_size"] = cfg.dense.hidden_size;
        out["weight_dtype"] = std::string(dtype_name(cfg.dense.weight_dtype));
        out["kv_dtype"] = std::string(kv_dt_name);
        out["graph"] = used_graph;
        out["fused"] = use_fused;
        out["mode"] = mode;
        JsonArray tok_arr;
        for (int32_t id : tokens) tok_arr.push_back(static_cast<int64_t>(id));
        out["tokens"] = std::move(tok_arr);
        if (!step_rows.empty()) {
            JsonArray argmax_arr;
            for (const auto& r : step_rows) {
                const auto it = std::max_element(r.begin(), r.end());
                argmax_arr.push_back(static_cast<int64_t>(it - r.begin()));
            }
            out["step_argmax"] = std::move(argmax_arr);
            out["step_rows"] = static_cast<int64_t>(step_rows.size());
        }
        if (!prefill_last.empty()) {
            const auto it = std::max_element(prefill_last.begin(), prefill_last.end());
            out["prefill_argmax"] = static_cast<int64_t>(it - prefill_last.begin());
            if (!step_rows.empty()) {
                const auto d = compare_logit_rows(step_rows.back(), prefill_last);
                out["prefill_vs_step_max_abs"] = d.max_abs;
                out["prefill_vs_step_rel_l2"] = d.rel_l2;
                out["prefill_vs_step_cos"] = d.cos;
            }
        }
        if (!reuse_last.empty() && !step_rows.empty()) {
            const auto d = compare_logit_rows(step_rows.back(), reuse_last);
            out["kv_reuse_argmax"] = static_cast<int64_t>(d.argmax_b);
            out["kv_reuse_max_abs"] = d.max_abs;
            out["kv_reuse_rel_l2"] = d.rel_l2;
            out["kv_reuse_cos"] = d.cos;
        }
        if (!output_path.empty()) out["output"] = output_path;
        std::cout << JsonValue(std::move(out)).dump(0) << '\n';
    };

    if (backend == "cuda") {
#ifndef FUSIONRT_ENABLE_CUDA
        throw std::runtime_error("CUDA backend was not enabled in this build");
#else
        profile.discover(argv[0]);
        CudaContext ctx(0, 0, std::min<size_t>(cuda_prefill_scratch_mib(0), 128));
        ctx.set_kv_dtype(kv_dtype);
        FusionModel model(placement.configure());
        if (!loop_spec.empty()) model.set_experimental_loop_layers(loop_spec);
        placement.apply(ctx, model);
        configure_cuda_model_profile(ctx, model, profile, elastic_vram, graph_option);
        load_cuda_model(ctx, model, path, context);
        const bool use_graph = graph_option.value_or(false);
        std::vector<std::vector<float>> step_rows;
        std::vector<float> prefill_last, reuse_last;
        if (mode == "step" || mode == "both") {
            model.reset_kv_and_state(ctx);
            step_rows.reserve(tokens.size());
            for (size_t i = 0; i < tokens.size(); ++i) {
                step_rows.push_back(model.forward_token_cuda(ctx, tokens[i], static_cast<int>(i), use_fused, use_graph));
            }
        }
        if (mode == "prefill" || mode == "both") {
            model.reset_kv_and_state(ctx);
            if (!layer_trace.empty()) {
                LayerTrace trace;
                int prefilled = 0;
                prefill_last = model.prefill_cached_cuda(ctx, tokens, use_fused, &prefilled, &trace);
                trace.write(layer_trace, model_filename(path));
            } else {
                prefill_last = model.forward_prefill_cuda(ctx, tokens, 0, use_fused);
            }
        }
        if (mode == "both" && tokens.size() >= 2) {
            const size_t split = std::max<size_t>(1, tokens.size() / 2);
            model.reset_kv_and_state(ctx);
            std::vector<int32_t> prefix(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(split));
            (void)model.forward_prefill_cuda(ctx, prefix, 0, use_fused);
            for (size_t i = split; i < tokens.size(); ++i) {
                reuse_last = model.forward_token_cuda(ctx, tokens[i], static_cast<int>(i), use_fused, use_graph);
            }
        }
        emit_result(model.config(), dtype_name(model.cuda_kv_dtype()), use_graph, step_rows, prefill_last, reuse_last);
        return 0;
#endif
    } else if (backend == "vulkan") {
#ifndef FUSIONRT_ENABLE_VULKAN
        throw std::runtime_error("Vulkan backend was not enabled in this build");
#else
        if (vk_dev < 0) throw std::invalid_argument("Expected --vk-device >= 0");
        VkContext ctx(static_cast<uint32_t>(vk_dev), 0, 0);
        ctx.set_kv_dtype(kv_dtype);
        ctx.set_device_profile(profile.load(elastic_vram, ctx.device_identity()));
        FusionModel model(placement.configure());
        model.set_moe_gpu_experts(ctx, placement.experts);
        load_vulkan_model(ctx, model, path, context);
        std::vector<std::vector<float>> step_rows;
        std::vector<float> prefill_last, reuse_last;
        if (mode == "step" || mode == "both") {
            model.reset_kv_and_state_vulkan(ctx);
            step_rows.reserve(tokens.size());
            for (size_t i = 0; i < tokens.size(); ++i) {
                step_rows.push_back(model.forward_token_vulkan(ctx, tokens[i], static_cast<int>(i)));
            }
        }
        if (mode == "prefill" || mode == "both") {
            model.reset_kv_and_state_vulkan(ctx);
            prefill_last = model.forward_prefill_vulkan(ctx, tokens, 0);
        }
        if (mode == "both" && tokens.size() >= 2) {
            const size_t split = std::max<size_t>(1, tokens.size() / 2);
            model.reset_kv_and_state_vulkan(ctx);
            std::vector<int32_t> prefix(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(split));
            (void)model.forward_prefill_vulkan(ctx, prefix, 0);
            for (size_t i = split; i < tokens.size(); ++i) {
                reuse_last = model.forward_token_vulkan(ctx, tokens[i], static_cast<int>(i));
            }
        }
        emit_result(model.config(), kv_dtype ? dtype_name(*kv_dtype) : "auto", false, step_rows, prefill_last, reuse_last);
        return 0;
#endif
    } else {
        throw std::invalid_argument("Unknown --backend: " + backend);
    }
}
#else
int cmd_eval_logits(int, char**) {
    throw std::runtime_error("eval-logits requires a CUDA or Vulkan build");
}
#endif

int cmd_run(int argc, char** argv) {
    std::string arch = "hybrid";
    std::string dtype_s = "f32";
#if defined(FUSIONRT_ENABLE_VULKAN) && !defined(FUSIONRT_ENABLE_CUDA)
    std::string backend_s = "vulkan";
#else
    std::string backend_s = "cuda";
#endif
    std::string model_path;
    std::string mmproj;
    std::vector<std::string> image_paths;
    std::string prompt = "Hello fusionrt";
    std::optional<int> steps_option, ubatch;
    SpeculativeArgs speculative;
    int max_seq = 4096, slots = 1, warmup = 0;
    int vk_dev = 0;
    std::optional<bool> graph_option;
    std::optional<DType> kv_dtype;
    CudaPlacementOptions placement;
    SamplingParams sampling;
    ServeBehaviorDefaults cli_sampling_overrides;
    std::string profile_ops, layer_trace, route_trace_path, chat_template_name, chat_template_file, loop_spec;
    ProfileSelection profile;
    bool stream = false, json_grammar = false, trace_moe = false, cpu_moe_f32 = false;
    bool use_fused = true;
    bool chat_mode = false;
    bool ignore_eos = false;
    bool use_chatml = false, block_diffusion = false;
    bool no_mmproj = false;
    [[maybe_unused]] bool elastic_vram = true;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (placement.parse_flag(a)) continue;
        if (a == "--no-profile") profile.disabled = true;
        else if (a == "--no-mmproj") no_mmproj = true;
        else if (a == "--arch" && i + 1 < argc) arch = argv[++i];
        else if (a == "--dtype" && i + 1 < argc) dtype_s = argv[++i];
        else if (a == "--backend" && i + 1 < argc) backend_s = argv[++i];
        else if (a == "--vk-device" && i + 1 < argc) vk_dev = parse_integer(a, argv[++i]);
        else if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--json" || a == "--json-grammar") json_grammar = true;
        else if (speculative.parse_adaptive(a)) continue;
        else if (speculative.parse_dflash2_pin_graph(a)) continue;
        else if (a == "--spec-mtp") speculative.mtp = true;
        else if (a == "--no-spec-mtp") speculative.no_mtp = true;
        else if (a == "--no-spec-ngram") speculative.no_ngram = true;
        else if (a == "--spec-corpus" && i + 1 < argc) speculative.add_corpus(argv[++i]);
        else if (i + 1 < argc && speculative.parse(a, argv[i + 1])) ++i;
        else if (a == "--mmproj" && i + 1 < argc) mmproj = argv[++i];
        else if (a == "--image" && i + 1 < argc) image_paths.push_back(argv[++i]);
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--steps" && i + 1 < argc) steps_option = parse_integer(a, argv[++i]);
        else if (a == "--ubatch" && i + 1 < argc) ubatch = parse_integer(a, argv[++i]);
        else if (a == "--max-seq" && i + 1 < argc) max_seq = parse_integer(a, argv[++i]);
        else if (a == "--slots" && i + 1 < argc) slots = parse_integer(a, argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = parse_integer(a, argv[++i]);
        else if (a == "--trace-moe") trace_moe = true;
        else if (a == "--trace-moe-routes" && i + 1 < argc) route_trace_path = argv[++i];
        else if (a == "--cpu-moe-f32") cpu_moe_f32 = true;
        else if ((a == "--kv-type" || a == "--kv-dtype") && i + 1 < argc) kv_dtype = parse_kv_type(argv[++i]);
        else if (a == "--graph" || a == "--no-graph") graph_option = a == "--graph";
        else if (a == "--elastic-vram" || a == "--no-elastic-vram") elastic_vram = a == "--elastic-vram";
        else if (a == "--stream") stream = true;
        else if (a == "--profile" && i + 1 < argc) profile.path = argv[++i];
        else if (a == "--profile-ops" && i + 1 < argc) profile_ops = argv[++i];
        else if (a == "--trace-layers" && i + 1 < argc) layer_trace = argv[++i];
        else if (a == "--unfused" || a == "--no-fuse") use_fused = false;
        else if (a == "--chat") chat_mode = true;
        else if (a == "--ignore-eos") ignore_eos = true;
        else if (a == "--chatml") use_chatml = true;
        else if (a == "--block-diffusion") block_diffusion = true;
        else if (a == "--experimental-loop-layers" && i + 1 < argc) loop_spec = argv[++i];
        else if (a == "--enable-thinking" || a == "--no-thinking")
            cli_sampling_overrides.enable_thinking = (a == "--enable-thinking");
        else if (a == "--reasoning-effort" && i + 1 < argc)
            cli_sampling_overrides.reasoning_effort = parse_reasoning_effort_cli(argv[++i]);
        else if (a == "--chat-template" && i + 1 < argc) chat_template_name = argv[++i];
        else if (a == "--chat-template-file" && i + 1 < argc) chat_template_file = argv[++i];
        else if (i + 1 < argc && placement.parse(a, argv[i + 1])) ++i;
        else if (i + 1 < argc && parse_sampling(a, argv[i + 1], sampling, &cli_sampling_overrides)) {
            ++i;
        } else throw std::invalid_argument("Unknown or incomplete run option: " + a);
    }
    const int steps = steps_option.value_or(model_path.empty() ? 16 : 512);
    sampling.validate();
    if (placement.fit_explicit && (backend_s != "cuda" || model_path.empty()))
        throw std::invalid_argument("--fit requires a CUDA model file (--model)");
    if (placement.cuda_only && backend_s != "cuda") throw std::invalid_argument("KV budgets and CPU thread settings require CUDA");
    if (steps < 0 || max_seq <= 0) throw std::invalid_argument("Invalid --steps or --max-seq");
    if (ubatch && (backend_s != "cuda" || *ubatch <= 0 || *ubatch > kExplicitCudaUbatchMax))
        throw std::invalid_argument("--ubatch requires CUDA and a value between 1 and " +
                                    std::to_string(kExplicitCudaUbatchMax));
    if (slots < 1 || warmup < 0) throw std::invalid_argument("Expected --slots >= 1 and --warmup >= 0");
    if ((slots != 1 || warmup || trace_moe || !route_trace_path.empty() || cpu_moe_f32) && (backend_s != "cuda" || chat_mode))
        throw std::invalid_argument("--slots, --warmup, --trace-moe and --cpu-moe-f32 require non-interactive CUDA run");
    if (!model_path.empty()) profile.discover(argv[0]);
    if (!image_paths.empty() && mmproj.empty() && !no_mmproj && !chat_mode && !block_diffusion)
        mmproj = discover_vision_source(model_path, backend_s);
    if (speculative.mtp && !speculative.draft_tokens_set) {
        speculative.draft_tokens = 0;
    }
    speculative.apply_corpus_default();
    if (trace_moe && speculative.enabled()) throw std::invalid_argument("--trace-moe requires standard decoding");
    if (block_diffusion && (backend_s != "cuda" || model_path.empty() || chat_mode || speculative.enabled() ||
                            json_grammar || !mmproj.empty() || !profile_ops.empty() || !layer_trace.empty() ||
                            !route_trace_path.empty() || trace_moe))
        throw std::invalid_argument("--block-diffusion requires a non-interactive CUDA text model without speculation or tracing");
    if (block_diffusion && placement.gdn_state != DType::F32)
        throw std::invalid_argument("--gdn-state-dtype bf16 is not supported with --block-diffusion");
    if (!mmproj.empty() && no_mmproj) throw std::invalid_argument("--mmproj and --no-mmproj cannot be combined");
    if (!image_paths.empty() && mmproj.empty()) throw std::invalid_argument("--image requires --mmproj or supported embedded vision weights");
    if (!mmproj.empty() && chat_mode)
        throw std::invalid_argument("--mmproj requires non-interactive run");
    if (!image_paths.empty() && speculative.enabled() &&
        (backend_s != "cuda" || !ServeSpeculation::supports_images(speculative.mtp, speculative.dflash2_checkpoint)))
        throw std::invalid_argument("Image input requires standard decoding, CUDA native MTP or CUDA DFlash 2");
    speculative.validate(!model_path.empty(), backend_s == "cuda" && !chat_mode);
    if (json_grammar && chat_mode) throw std::invalid_argument("JSON grammar requires non-interactive run");
    if (speculative.enabled() && chat_mode)
        throw std::invalid_argument("Speculative decoding requires non-interactive run");
    validate_experimental_loop_cli(
        loop_spec, parse_cli_backend(backend_s),
        !speculative.dflash2_checkpoint.empty(),
        speculative.mtp || !speculative.mtp_model.empty(),
        placement.fit_explicit && placement.fit);

    DType wdt = DType::F32;
    if (dtype_s == "q8") wdt = DType::Q8_0;
    else if (dtype_s == "q4") wdt = DType::Q4_0;
    else if (dtype_s == "f16") wdt = DType::F16;
    else if (dtype_s == "bf16") wdt = DType::BF16;
    else if (dtype_s != "f32") throw std::invalid_argument("Unknown --dtype: " + dtype_s);

    HybridModelConfig cfg;
    cfg.arch = arch;
    cfg.vocab_size = 512;
    cfg.num_layers = 4;
    cfg.dense.max_seq_len = max_seq;
    cfg.dense.weight_dtype = wdt;
    cfg.gdn.weight_dtype = wdt;
    cfg.moe.weight_dtype = wdt;

    placement.resolve_auto_fprof(model_path);
    FusionModel model(placement.configure(cfg));
    if (!loop_spec.empty()) model.set_experimental_loop_layers(loop_spec);
    BpeTokenizer tok;
    if (model_path.empty()) tok.init_byte_fallback(cfg.vocab_size);

    if (backend_s == "cuda") {
#ifndef FUSIONRT_ENABLE_CUDA
        std::cerr << "CUDA backend was not enabled in this build.\n";
        return 1;
#else
        const size_t run_scratch_mib = (!chat_mode && !ubatch && image_paths.empty() && !model_path.empty() && prompt.size() <= 4096)
            ? std::min<size_t>(cuda_prefill_scratch_mib(0), 144)
            : cuda_prefill_scratch_mib(ubatch.value_or(0));
        CudaContext ctx(0, model_path.empty() ? 512 : 0, run_scratch_mib);
        const FlushDiskKvOnExit flush_disk_kv{ctx, model, !placement.cache_dir.empty() && placement.cache_budget != 0};
        if (ubatch) ctx.set_prefill_batch(*ubatch);
        const auto load_start = std::chrono::steady_clock::now();
        placement.apply(ctx, model);
        ctx.set_cpu_moe_q8(!cpu_moe_f32);
        model.set_num_slots(slots);
        ctx.set_kv_dtype(kv_dtype);
        std::vector<int32_t> text_ids;
        std::unique_ptr<FusionModel> draft;
        const auto vision_plan = VisionEncoder::plan_weights(model_path.empty() ? std::string{} : mmproj);
        if (!model_path.empty()) {
            load_tokenizer(tok, model_path);
            apply_chat_template_cli(tok, chat_template_name, chat_template_file);
            if (image_paths.empty() && !chat_mode) {
                text_ids = tok.encode(format_run_prompt(prompt, tok, use_chatml, 0, {}, cli_sampling_overrides), true);
                auto requested = std::max(size_t{1}, text_ids.size()) + std::max(steps, warmup);
                if (block_diffusion && std::max(steps, warmup) > 0) requested += BlockDiffusionConfig::max_block_size - 1;
                model.set_kv_commitment_tokens(static_cast<int>(std::min(requested, static_cast<size_t>(max_seq))));
            }
            model.enable_native_mtp(speculative.mtp);
            if (!speculative.mtp_model.empty()) model.set_mtp_sidecar(speculative.mtp_model);
            model.set_mtp_draft_head(speculative.mtp_draft_head);
            configure_cuda_model_profile(ctx, model, profile, elastic_vram, graph_option);
            draft = load_draft_model(ctx, tok, speculative, max_seq);
            const auto draft_bytes = dflash2_attachment_bytes(speculative.dflash2_checkpoint);
            load_cuda_model(ctx, model, model_path, max_seq, draft_bytes, draft.get(), draft_bytes != 0);
            if (!speculative.dflash2_checkpoint.empty())
                model.load_dflash2_cuda(ctx, speculative.dflash2_checkpoint);
            if (!ubatch) {
                if (const int auto_ubatch = cuda_moe_auto_ubatch(ctx, model, max_seq); auto_ubatch > 0)
                    ctx.set_prefill_batch(auto_ubatch);
            }
        } else {
            model.init_synthetic(ctx, 42);
            model.set_device_profile(ctx, profile.load(elastic_vram, ctx.device_identity()));
        }
        std::unique_ptr<VisionEncoder> vision;
        if (!mmproj.empty()) {
            if (model_path.empty())
                vision = std::make_unique<VisionEncoder>(ctx, mmproj, model.config().dense.hidden_size, 0,
                                                         model.cuda_generation_reserve_bytes());
            else vision = load_cuda_vision(ctx, model, draft.get(), vision_plan);
        }
        const bool use_graph = graph_option.value_or(model.recommended_cuda_graph());
        const bool stop_on_eos = !model_path.empty() && !ignore_eos;
        const double load_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - load_start).count();
        if (chat_mode) {
            if (!model_path.empty()) apply_cli_model_sampling(tok, sampling, cli_sampling_overrides, false);
            return interactive_chat(ctx, model, tok, "", sampling, steps, use_fused, graph_option, stop_on_eos,
                                    cli_sampling_overrides);
        }
        if (!model_path.empty()) apply_cli_model_sampling(tok, sampling, cli_sampling_overrides, !image_paths.empty());

        const auto final_prompt = format_run_prompt(prompt, tok, use_chatml, image_paths.size(),
                                                    model.config().model_architecture, cli_sampling_overrides);
        VisionPrompt prepared;
        double vision_ms = 0;
        if (image_paths.empty()) prepared.tokens = text_ids.empty() ? tok.encode(final_prompt, true) : std::move(text_ids);
        else {
            const auto image_start = std::chrono::steady_clock::now();
            const auto images = load_images(image_paths);
            prepared = encode_vision_prompt(ctx, *vision, tok, final_prompt, image_refs(images),
                                            model.config().dense.max_seq_len,
                                            model.cuda_transient_vision_reserve_bytes(), &model);
            vision_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - image_start).count();
        }
        auto& prompt_ids = prepared.tokens;
        if (prompt_ids.empty()) {
            prompt_ids.push_back(tok.bos_id() >= 0 ? tok.bos_id() : (tok.eos_id() >= 0 ? tok.eos_id() : 0));
        }
        OpTrace op_trace;
        LayerTrace trace;
        const bool addressed = tok.recipient_template() && final_prompt.ends_with("<|start|>assistant");
        agent::RecipientFilter recipients(addressed);
        Utf8StreamDecoder utf8;
        std::optional<JsonConstraint> constraint;
        if (json_grammar) constraint.emplace(tok, model.config().vocab_size);
        GenerationOptions options;
        options.sampling = sampling;
        options.sampling.prompt_tokens = prompt_ids.size();
        options.json_constraint = constraint ? &*constraint : nullptr;
        options.spec_ngram = speculative.ngram;
        options.spec_corpus = speculative.load_corpus(tok, model.config().vocab_size);
        options.spec_tokenizer = &tok;
        options.spec_mtp = speculative.mtp;
        options.spec_p_min = speculative.p_min;
        options.draft_model = draft.get();
        options.dflash2_checkpoint = speculative.dflash2_checkpoint;
        options.adaptive_draft = speculative.adaptive_draft;
        options.dflash2_pin_graph = speculative.dflash2_pin_graph;
        options.draft_tokens = speculative.proposal_limit();
        options.auto_draft_tokens = speculative.auto_draft_tokens();
        options.inputs_embeds = prepared.inputs_embeds;
        options.op_trace = profile_ops.empty() ? nullptr : &op_trace;
        options.layer_trace = layer_trace.empty() ? nullptr : &trace;
        options.warn_on_graph_fallback = graph_option.value_or(false);
        options.block_diffusion = block_diffusion;
        options.reuse_prefix = !block_diffusion && !placement.cache_dir.empty() && placement.cache_budget != 0;
        if (warmup > 0) {
            auto warm_options = options;
            warm_options.reuse_prefix = false;
            warm_options.op_trace = nullptr;
            warm_options.layer_trace = nullptr;
            model.generate_cuda(ctx, prompt_ids, warmup, use_fused, use_graph, nullptr, false, 0, -1, warm_options);
        }
        CudaMoeTiming moe_timing(trace_moe ? model.config().num_layers : 0);
        std::unique_ptr<MoeRouteTrace> route_trace;
        if (!route_trace_path.empty()) route_trace = std::make_unique<MoeRouteTrace>(route_trace_path);
        if (route_trace && sampling.temperature == 0.0f)
            std::clog << "MoE route trace: greedy decoding (temp 0) inflates repeat-hit rates; "
                         "re-collect offline heat with --temp 1.0\n";
        ctx.moe_route_trace = route_trace.get();
        using Clock = std::chrono::steady_clock;
        Clock::time_point prev_token;
        std::vector<double> decode_samples;
        if (warmup || trace_moe) decode_samples.reserve(steps);
        if (stream || stop_on_eos || warmup || trace_moe) {
            options.on_token = [&](int32_t id) {
                if (warmup || trace_moe) {
                    if (trace_moe) moe_timing.collect();
                    const auto now = Clock::now();
                    if (prev_token != Clock::time_point{})
                        decode_samples.push_back(std::chrono::duration<double, std::milli>(now - prev_token).count());
                    prev_token = now;
                    if (trace_moe) ctx.moe_timing = &moe_timing;
                }
                if (stop_on_eos && tok.is_end_of_generation(id)) return false;
                if (stream) {
                    const auto piece = tok.decode_token(id);
                    if (recipients.visible(piece)) std::cerr << utf8.push(piece) << std::flush;
                }
                return true;
            };
        }
        GenerationStats st;
        auto out_ids = model.generate_cuda(ctx, prompt_ids, steps, use_fused, use_graph, &st, false, 0,
                                           stop_on_eos ? tok.eos_id() : -1, options);
        ctx.moe_timing = nullptr;
        if (stream) std::cerr << utf8.finish() << '\n';
        const auto name = model_filename(model_path);
        if (options.op_trace) op_trace.write(profile_ops, name, &ctx.device_profile());
        if (options.layer_trace) trace.write(layer_trace, name);
        const auto& ir_st = (use_fused ? model.fused_ir_graph() : model.raw_ir_graph()).stats;
        const bool eos = st.generated_tokens > 0 && (stop_on_eos || constraint) && tok.is_end_of_generation(out_ids.back());
        std::cout << "backend=cuda arch=" << model.config().arch
                  << " dtype=" << dtype_name(model.config().dense.weight_dtype)
                  << " fused=" << (use_fused ? "true" : "false")
                  << " graph=" << (st.used_cuda_graph ? "true" : "false")
                  << " ir_ops=" << ir_st.raw_nodes << "->" << ir_st.opt_nodes
                  << " prompt_toks=" << prompt_ids.size()
                  << " load_ms=" << load_ms
                  << " gen_toks=" << st.generated_tokens
                  << " stop_reason=" << stop_reason(st.generated_tokens, steps, eos, out_ids.size() >=
                                                  static_cast<size_t>(model.config().dense.max_seq_len))
                  << " prefill_ms=" << st.prefill_ms
                  << " prefill_tok/s=" << st.prefill_tok_per_s
                  << " decode_ms=" << st.decode_ms
                  << " decode_tok/s=" << st.decode_tok_per_s;
        if (block_diffusion) {
            std::cout << " diffusion_block_size=" << model.config().block_diffusion.block_size
                      << " diffusion_blocks=" << st.diffusion_blocks << " diffusion_rounds=" << st.diffusion_rounds
                      << " diffusion_confident=" << st.diffusion_confident << " diffusion_fallbacks=" << st.diffusion_fallbacks
                      << " diffusion_replay_rows=" << st.diffusion_replay_rows
                      << " diffusion_preview_ms=" << st.diffusion_preview_ms << " diffusion_sampling_ms=" << st.diffusion_sampling_ms
                      << " diffusion_replay_ms=" << st.diffusion_replay_ms;
        }
        if (!decode_samples.empty()) {
            std::sort(decode_samples.begin(), decode_samples.end());
            auto percentile = [&](size_t p) { return decode_samples[(decode_samples.size() * p + 99) / 100 - 1]; };
            const auto kv = model.cuda_cache_memory();
            std::cout << " decode_p50_ms=" << percentile(50) << " decode_p95_ms=" << percentile(95)
                      << " kv_reserved_bytes=" << kv.kv_reserved_bytes << " kv_live_bytes=" << kv.kv_bytes;
        }
        if (!image_paths.empty()) {
            int64_t image_tokens = 0;
            for (const auto& embedding : prepared.inputs_embeds) image_tokens += embedding.rows.shape[0];
            std::cout << " image_tokens=" << image_tokens << " vision_ms=" << vision_ms;
        }
        if (speculative.enabled()) {
            const double rate = st.spec_proposed ? static_cast<double>(st.spec_accepted) / st.spec_proposed : 0.0;
            std::cout << " spec_proposed=" << st.spec_proposed << " spec_accepted=" << st.spec_accepted
                      << " accept_rate=" << rate;
            if (speculative.mtp) {
                std::cout << " mtp_cutoffs=" << st.mtp_cutoffs << " mtp_kv_reused=" << st.mtp_reused_kv_rows
                          << " mtp_kv_rewound=" << st.mtp_rewound_kv_rows
                          << " mtp_graph_verify=" << st.mtp_verify_graph_steps << " mtp_graph_draft=" << st.mtp_draft_graph_steps;
                for (size_t i = 0; i < st.mtp_proposed_by_depth.size() && st.mtp_proposed_by_depth[i]; ++i)
                    std::cout << " mtp_depth" << i + 1 << '=' << st.mtp_accepted_by_depth[i]
                              << '/' << st.mtp_checked_by_depth[i] << '/' << st.mtp_proposed_by_depth[i];
            }
        }
        std::cout << '\n';
        if (!addressed) {
            std::cout << "output_ids:";
            for (int32_t id : out_ids) std::cout << " " << id;
            std::cout << "\n";
        }
        std::vector<int32_t> gen_only(out_ids.begin() + static_cast<std::ptrdiff_t>(prompt_ids.size()), out_ids.end());
        if (addressed) {
            agent::RecipientFilter output(true);
            std::erase_if(gen_only, [&](int32_t id) { return !output.visible(tok.decode_token(id)); });
        }
        const auto output_text = tok.decode(gen_only);
        if (constraint) (void)JsonValue::parse(output_text);
        std::cout << "output_text: " << output_text << "\n";
        if (trace_moe) {
            const auto& layers = model.moe_layers();
            for (size_t i = 0; i < layers.size(); ++i) {
                const auto& layer = moe_timing.layers()[i];
                const auto& cache = layers[i].dynamic_cache;
                if (layer.hot || layer.cold || cache) {
                    std::cout << "moe_layer=" << layers[i].model_layer_index << " hot=" << layer.hot
                              << " cold=" << layer.cold << " d2h_wait_ms=" << layer.input_wait_ms
                              << " cpu_ms=" << layer.cpu_ms << " exposed_gpu_gap_ms=" << layer.gpu_gap_ms;
                    if (cache) std::cout << " cache_moves=" << cache->moves() << " cache_move_bytes=" << cache->moved_bytes();
                    std::cout << '\n';
                }
            }
        }
        if (!placement.save_heat_profile.empty()) {
            if (model.save_moe_fprof_cuda(placement.save_heat_profile))
                std::clog << "MoE global arena saved fprof " << placement.save_heat_profile << '\n';
            else
                std::clog << "MoE global arena could not write fprof " << placement.save_heat_profile << '\n';
        } else if (!placement.no_heat_profile && !model_path.empty()) {
            const auto auto_fprof = cli::default_fprof_cache_path(model_path);
            if (!auto_fprof.empty() && model.save_moe_fprof_cuda(auto_fprof, /*min_observations=*/128))
                std::clog << "auto-config: saved learned MoE fprof " << auto_fprof << '\n';
        }
        return 0;
#endif
    } else if (backend_s == "vulkan") {
#ifndef FUSIONRT_ENABLE_VULKAN
        std::cerr << "Vulkan backend was not enabled in this build.\n";
        return 1;
#else
        if (!profile_ops.empty() || !layer_trace.empty()) {
            throw std::invalid_argument("Operator/layer tracing requires the CUDA backend for run");
        }
        if (vk_dev < 0) throw std::invalid_argument("Expected --vk-device >= 0");
        VkContext ctx(static_cast<uint32_t>(vk_dev), 0, 0);
        ctx.set_kv_dtype(kv_dtype);
        ctx.set_device_profile(profile.load(elastic_vram, ctx.device_identity()));
        model.set_moe_gpu_experts(ctx, placement.experts);
        model.enable_native_mtp(ctx, speculative.mtp);
        if (!model_path.empty()) {
            load_tokenizer(tok, model_path);
            apply_chat_template_cli(tok, chat_template_name, chat_template_file);
            apply_cli_model_sampling(tok, sampling, cli_sampling_overrides, !image_paths.empty());
        }
        const auto draft = load_vulkan_draft(ctx, tok, speculative, max_seq);
        if (model_path.empty()) model.init_synthetic_vulkan(ctx, 42);
        else load_vulkan_model(ctx, model, model_path, max_seq);
        speculative.apply(model, draft.model.get(), speculative.load_corpus(tok, model.config().vocab_size));
        if (graph_option.value_or(false))
            std::clog << "--graph requested, using eager decoding because the backend is Vulkan\n";
        const bool stop_on_eos = !model_path.empty() && !ignore_eos;
        const int32_t eos_stop = stop_on_eos ? tok.eos_id() : -1;
        Utf8StreamDecoder utf8;
        std::optional<JsonConstraint> constraint;
        if (json_grammar) constraint.emplace(tok, model.config().vocab_size);
        GenerationOptions options;
        options.sampling = sampling;
        options.json_constraint = constraint ? &*constraint : nullptr;
        if (stream || stop_on_eos) {
            options.on_token = [&](int32_t id) {
                if (stop_on_eos && tok.is_end_of_generation(id)) return false;
                if (stream) std::cerr << utf8.push(tok.decode_token(id)) << std::flush;
                return true;
            };
        }
        auto finish_stream = [&] {
            if (stream) std::cerr << utf8.finish() << '\n';
        };

        if (chat_mode) {
            model.reset_kv_and_state_vulkan(ctx);
            int cur_pos = 0;
            std::string line;
            std::cout << "fusionrt interactive chat (arch=" << model.config().arch
                      << ", backend=vulkan:" << vk_dev << ", type 'exit' to quit)\n> " << std::flush;
            while (std::getline(std::cin, line)) {
                if (line == "exit" || line == "quit") break;
                agent::AgentRequest turn_req;
                turn_req.messages.push_back({agent::Role::user, {line}});
                const auto rendered = agent::render_prompt(turn_req, tok, {}, &cli_sampling_overrides);
                auto p_ids = tok.encode(rendered.text, cur_pos == 0);
                options.sampling.prompt_tokens = p_ids.size();
                GenerationStats st;
                auto out_ids = model.generate_vulkan(ctx, p_ids, steps, &st, true, cur_pos, eos_stop, options);
                finish_stream();
                cur_pos += static_cast<int>(out_ids.size());
                std::vector<int32_t> gen_only(out_ids.end() - st.generated_tokens, out_ids.end());
                std::cout << tok.decode(gen_only)
                          << "\n[prefill=" << st.prefill_ms << "ms, decode=" << st.decode_ms << "ms]\n> " << std::flush;
            }
            return 0;
        }

        const auto final_prompt = format_run_prompt(prompt, tok, use_chatml, image_paths.size(),
                                                    model.config().model_architecture, cli_sampling_overrides);
        VulkanVisionPrompt prepared;
        if (!mmproj.empty() && model.config().dense.mrope_sections != std::array<int, 3>{})
            throw std::invalid_argument("Vulkan supports text only for MRoPE models. Image positions require CUDA");
        std::unique_ptr<VulkanVisionEncoder> vision;
        if (!mmproj.empty())
            vision = std::make_unique<VulkanVisionEncoder>(ctx, mmproj, model.config().dense.hidden_size);
        double vision_ms = 0;
        if (image_paths.empty()) prepared.tokens = tok.encode(final_prompt, true);
        else {
            const auto image_start = std::chrono::steady_clock::now();
            const auto images = load_images(image_paths);
            prepared = encode_vision_prompt_vulkan(ctx, *vision, tok, final_prompt, image_refs(images),
                                                   model.config().dense.max_seq_len);
            vision_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - image_start).count();
        }
        options.inputs_embeds = prepared.inputs_embeds;
        auto& prompt_ids = prepared.tokens;
        if (prompt_ids.empty()) {
            prompt_ids.push_back(tok.bos_id() >= 0 ? tok.bos_id() : (tok.eos_id() >= 0 ? tok.eos_id() : 0));
        }
        options.sampling.prompt_tokens = prompt_ids.size();
        GenerationStats st;
        auto out_ids = model.generate_vulkan(ctx, prompt_ids, steps, &st, false, 0, eos_stop, options);
        finish_stream();
        const bool eos = st.generated_tokens > 0 && (stop_on_eos || constraint) && tok.is_end_of_generation(out_ids.back());
        std::cout << "backend=vulkan:" << vk_dev << " device=\"" << ctx.info().name << "\""
                  << " arch=" << model.config().arch
                  << " dtype=" << dtype_name(model.config().dense.weight_dtype)
                  << " prompt_toks=" << prompt_ids.size()
                  << " gen_toks=" << st.generated_tokens
                  << " stop_reason=" << stop_reason(st.generated_tokens, steps, eos, out_ids.size() >=
                                                  static_cast<size_t>(model.config().dense.max_seq_len))
                  << " prefill_ms=" << st.prefill_ms
                  << " prefill_tok/s=" << st.prefill_tok_per_s
                  << " decode_ms=" << st.decode_ms
                  << " decode_tok/s=" << st.decode_tok_per_s;
        if (speculative.enabled()) {
            const auto rate = st.spec_proposed ? static_cast<double>(st.spec_accepted) / st.spec_proposed : 0.0;
            std::cout << " spec_proposed=" << st.spec_proposed << " spec_accepted=" << st.spec_accepted
                      << " spec_accept_rate=" << rate;
        }
        if (!prepared.inputs_embeds.empty()) {
            int64_t image_tokens = 0;
            for (const auto& embedding : prepared.inputs_embeds) image_tokens += embedding.host_rows.desc.shape[0];
            std::cout << " image_tokens=" << image_tokens << " vision_ms=" << vision_ms;
        }
        std::cout << '\n';
        std::cout << "output_ids:";
        for (int32_t id : out_ids) std::cout << " " << id;
        std::cout << "\n";
        std::vector<int32_t> gen_only(out_ids.end() - st.generated_tokens, out_ids.end());
        const auto output_text = tok.decode(gen_only);
        if (constraint) (void)JsonValue::parse(output_text);
        std::cout << "output_text: " << output_text << "\n";
        return 0;
#endif
    } else {
        std::cerr << "Unknown --backend: " << backend_s << "\n";
        return 1;
    }
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    int wargc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    std::vector<std::string> utf8_args;
    std::vector<char*> utf8_ptrs;
    if (wargv && wargc > 0) {
        utf8_args.reserve(static_cast<size_t>(wargc));
        utf8_ptrs.reserve(static_cast<size_t>(wargc));
        for (int i = 0; i < wargc; ++i) {
            int len = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
            std::string s(len > 0 ? static_cast<size_t>(len - 1) : 0, '\0');
            if (len > 1) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, s.data(), len, nullptr, nullptr);
            utf8_args.push_back(std::move(s));
        }
        for (auto& s : utf8_args) utf8_ptrs.push_back(s.data());
        LocalFree(wargv);
        argc = wargc;
        argv = utf8_ptrs.data();
    }
#endif
    try {
        if (argc < 2) {
            print_usage();
            return 0;
        }
        std::string cmd = argv[1];
        const auto is_help = [](std::string_view arg) { return arg == "-h" || arg == "--help"; };
        if (is_help(cmd) || (argc >= 3 && is_help(argv[2]))) {
            print_usage(is_help(cmd) ? "" : cmd == "generate" ? "run" : cmd);
            return 0;
        }
        if (cmd == "--version" || cmd == "-v") {
            std::cout << "fusionrt " << FUSIONRT_VERSION << "\n";
            return 0;
        }
        if (cmd == "info") return cmd_info();
        if (cmd == "presets") return cmd_presets(argc, argv);
        std::vector<std::string> expanded_args;
        std::vector<char*> expanded_ptrs;
        {
            std::vector<std::string> raw_args;
            raw_args.reserve(static_cast<size_t>(argc));
            for (int i = 0; i < argc; ++i) raw_args.emplace_back(argv[i]);
            std::string preset_log;
            if (auto expanded = cli::expand_preset_args(raw_args, &preset_log)) {
                if (!preset_log.empty()) std::clog << preset_log << '\n';
                expanded_args = std::move(*expanded);
                expanded_ptrs.reserve(expanded_args.size());
                for (auto& s : expanded_args) expanded_ptrs.push_back(s.data());
                argc = static_cast<int>(expanded_ptrs.size());
                argv = expanded_ptrs.data();
            }
        }
        if (cmd == "run" || cmd == "generate") return cmd_run(argc, argv);
        if (cmd == "inspect" || cmd == "chat" || cmd == "serve") return cmd_daily(cmd, argc, argv);
        if (cmd == "bench-model") return cmd_bench_model(argc, argv);
        if (cmd == "bench-real") return cmd_bench_real(argc, argv);
        if (cmd == "eval-ppl") return cmd_eval_ppl(argc, argv);
        if (cmd == "eval-logits") return cmd_eval_logits(argc, argv);
        if (cmd == "bench") {
            std::string suite = "all";
            std::string output = "bench_report.v1.json";
            std::optional<int> vk_dev;
            for (int i = 2; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--suite" && i + 1 < argc) suite = argv[++i];
                else if (a == "--output" && i + 1 < argc) output = argv[++i];
                else if (a == "--vk-device" && i + 1 < argc) vk_dev = parse_integer(a, argv[++i]);
                else throw std::invalid_argument("Unknown or incomplete bench option: " + a);
            }
            return bench::run_benchmark_suite(suite, output, vk_dev);
        }
        print_usage();
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << "\n";
        return 2;
    }
}
