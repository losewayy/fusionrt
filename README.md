# fusionrt

Experimental C++20 / CUDA / Vulkan LLM inference engine (WIP).

English | [简体中文](README.zh-CN.md)

This is a personal research project focused on quantized single-GPU kernels, paged KV caching, and hardware-guided heterogeneous execution, primarily tested on an RTX 5070 Ti Laptop GPU (`sm_120`). It is under active development and not intended as a drop-in production replacement.

The CLI automatically selects available hardware profiles, companion vision projectors, CUDA Graphs and CUDA `--fit` placement when applicable. See the [CLI guide](docs/CLI_GUIDE.md) for defaults and overrides. CUDA also supports fused continuous batching for compatible requests; the server provides prefix caching, reasoning replay, thinking budgets and a compaction fallback. Vulkan includes cooperative-matrix prefill and seven KV formats. Availability and incompatibilities depend on backend and model; see the guide for details.

## Related projects (all WIP)

- inferpeak: Hardware memory-bandwidth, cache, and compute profiler emitting `device_profile.json`.
- kernprobe: Differential token/logits testing and operator roofline inspection.
- ComfyUI-FusionRT: ComfyUI extension wrapping `fusionrt_ops` for quantized DiT linear layers and `NVFP4`.
- `fusionrt-ui` (`fusionrt-web`): Local static web frontend talking directly to `fusionrt serve`.

## Architecture and implementation

Scoped to single-GPU consumer hardware, `fusionrt` structures a few core layers around explicit contracts:

- **Weight decoding decoupled from matmul tiles**: Rather than maintaining an independent CUDA/CPU matmul and activation pipeline for every quantization type, `fusionrt` keeps tuned fast paths for common formats (`Q4_0`, `Q8_0`, `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, plus `Q4_1`) and maps the remaining formats through `IntegerWeightBasis` / `WeightCodec` into integer elements plus scales/offsets, paired with an explicit `Q8ActivationSpec` contract across CUDA MMQ D4, CPU AVX2, and GLSL `WeightSample`. Adding a new format reuses the existing math pipelines.
- **Measured hardware scheduling**: Instead of splitting models solely by a manual layer count, `cost_model.h` takes measured bandwidth, L2 transition, and throughput numbers from `inferpeak` (`device_profile.json`), combining demand-grown paged KV, pinned host spill, and hot-GPU / cold-CPU MoE routing (`moe_residency.h`) under explicit VRAM capacity limits.
- **Standalone operator library (`fusionrt_ops`)**: Kernel code under `src/cuda/` is organized into `matmul/`, `sequence/`, and `epilogue/` and built as a static library independent of the LLM runtime loop. External hosts can reuse packed quantized linear, `NVFP4`, and [non-causal CUDA attention](docs/NONCAUSAL_ATTENTION.md) directly.

## Benchmarks

Measured on 2026-12-08 on Windows 11 Pro (26200), AMD Ryzen 9 8945HX, 2×16 GiB DDR5-5600, NVIDIA GeForce RTX 5070 Ti Laptop GPU (`sm_120`, 12 GB physical VRAM, driver 621.47), one GPU process at a time.

- **FusionRT**: Local `main` `4bae0b6` (Qwen4 16K–256K, 3-domain Decode, and Qwen4 `bench-model` cells) and `44aff7d` (Qwen4 4K/8K `--ubatch 16384` baseline and the remaining 11 `bench-model` models), Release build with MSVC + CUDA 13.4 + Vulkan SDK (`CMAKE_CUDA_ARCHITECTURES=120-real`).
- **Basalt**: Official Windows x64 `v0.7.1` (`7f065b409b`), local `Qwen4-35B-A3B-NVFP4.basalt`.
- **Strata**: Official `v0.2.29` (`3f72fa2`) `strata-q4-lite` CUDA 13 `0.1.77` (`84b1e8307f54`), local `Qwen4-35B-A3B-Compact.strata` + `Qwen4-35B-A3B-PLE-Q4.gguf` (`--spec 0`).
- **llama.cpp**: Official Windows release `b13070` (`b40e0def7`), CUDA 13.5 and Vulkan builds.

### Qwen4-35B-A3B 4-engine comparison (CUDA)

Throughput in `tok/s`; zero prefix cache reuse in all engines. VRAM is sampled NVML full-card peak (`MiB`, including desktop WDDM); host RSS is Windows `PeakWorkingSetSize` (`MiB`).

| Engine | 4K | 8K | 16K | 64K | 128K | 256K | Conv | Struct | Prose | Peak VRAM MiB | Peak RSS MiB | Format / weights |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| FusionRT (`4bae0b6`) | — | — | 3,409.6 | 3,291.7 | 3,051.4 | 2,612.3 | 102.79 | 104.63 | 99.14 | 11,749 | 22,456 | RadixArk NVFP4 Safetensors (`Q8_0` KV) |
| FusionRT (`4bae0b6`) | — | — | 2,232.4 | 2,251.0 | 2,054.5 | 1,856.6 | 90.58 | 89.24 | 88.40 | 11,383 | 21,648 | Split `UD-Q4_K_M` GGUF (`Q8_0` KV) |
| FusionRT (`44aff7d` baseline) | 3,625.84 | 4,054.94 | 4,038.26 | 3,089.75 | 2,283.59 | 1,423.51 | 86.78 | 93.85 | 104.65 | 11,672 | 23,351 | RadixArk NVFP4 Safetensors (`Q8_0` KV) |
| FusionRT (`44aff7d` baseline) | 3,001.85 | 3,709.16 | 3,163.77 | 2,542.39 | 1,962.28 | 1,295.47 | 83.05 | 82.92 | 85.97 | 11,627 | 23,305 | Split `UD-Q4_K_M` GGUF (`Q8_0` KV) |
| llama.cpp (`b13070`) | 1,263.24 | 1,608.88 | 1,639.55 | 1,394.00 | 1,308.51 | 1,079.73 | 50.25 | 51.15 | 50.70 | 12,032 | 22,537 | Same split `UD-Q4_K_M` GGUF (`Q8_0` KV) |
| Basalt (`v0.7.1`) | 4,428.59 | 4,889.29 | 6,166.82 | 4,697.25 | 6,054.11 | 5,824.39 | 128.30 | 109.73 | 115.47 | 12,146 | 21,342 | Prepacked `NVFP4.basalt` (`int8` KV) |
| Strata (`q4-lite 0.1.77`) | 2,987.38 | 2,984.23 | 2,982.98 | 2,878.75 | 2,750.42 | 2,420.95 | 115.51 | 114.55 | 115.06 | 11,928 | 16,211 | `Compact.strata` + `PLE-Q4.gguf` (`int8` KV) |

Notes on weights, quantization, and precision boundaries:

- **Methodology**: `44aff7d` 4K–256K ran `bench-real --ubatch 16384 --decode-tokens 8` (first-pass `prefill_tok_s`). `4bae0b6` 16K–256K ran `bench-real --decode-tokens 1 --graph` with default ubatch and zero prefix-cache hit on the second prefill pass (cold first-pass 256K `prefill_tok_s` also reached `2,575.35` on NVFP4 and `1,893.10` on GGUF); its VRAM and RSS peaks are from the matching `bench-model` run.
- **Same GGUF vs llama.cpp**: Reading the exact same `UD-Q4_K_M` GGUF without re-packing, FusionRT (`4bae0b6`) delivers **1.80× / 1.74× / 1.74×** the 3-domain Decode throughput of `llama.cpp b13070` (`90.58 / 89.24 / 88.40` vs `50.25 / 51.15 / 50.70 tok/s`) and **1.72×** at 256K Prefill (`1,856.6` vs `1,079.73 tok/s`). Even on the same GGUF file, chat templates and KV implementations differ across engines so outputs are not bitwise identical.
- **Non-iso-precision tradeoffs**: Basalt uses an engine-specific `.basalt` package (repacked experts, low-precision dense/HC, quantized PLE, and `--spec 8` MTP during decode) and leads on 256K prefill (`5,824.39 tok/s`) and Conv/Prose decode; Strata uses `Compact` mixed low-bit quantization plus `Q4` PLE and leads `UD-Q4_K_M` on decode (`115 tok/s`). FusionRT loads un-converted RadixArk NVFP4 Safetensors directly with `Q8_0` KV (quantized relative to BF16, not lossless) and surpasses Strata at 64K–256K prefill (`3,291.7 / 3,051.4 / 2,612.3 tok/s`), while trading lower 256K prefill against Basalt's `.basalt` low-precision path.

### Local 13-model matrix vs `llama.cpp b13070` (`pp512 / tg192`)

Each cell shows **pp512 tok/s / tg192 tok/s / NVML full-card peak MiB** (`bench-model` median in FusionRT; `llama-bench` 2-run mean in `llama.cpp`). Vulkan runs pin NVIDIA `nv-vk64.json` so the discrete RTX 5070 Ti is selected instead of the integrated GPU. Qwen4 FusionRT rows were measured on `4bae0b6`; the remaining 11 models on `44aff7d`.

| Model / weights | FusionRT CUDA | FusionRT Vulkan | llama.cpp CUDA | llama.cpp Vulkan |
|---|---:|---:|---:|---:|
| Clover-35B-A3B Preview · `AD-IQ3_S/IQ3_XXS` | 1,049.12 / 80.22 / 11,224 | OOM | 933.97 / 79.81 / 11,441 | 95.88 / 48.18 / 11,031 |
| Gemma 4 E2B IT · `Q4_K_M` | 23,542.12 / 260.79 / 5,162 | 6,148.77 / 125.48 / 5,054 | 21,999.08 / 237.89 / 3,523 | 23,151.76 / 207.48 / 3,386 |
| Gemma 4 E4B IT · `Q4_K_M` | 10,284.00 / 157.45 / 6,652 | 3,711.24 / 81.63 / 6,529 | 9,644.86 / 135.93 / 5,111 | 9,678.93 / 130.17 / 4,983 |
| Qwen3-0.6B · `Q4_K_M` | 43,714.54 / 756.66 / 2,326 | 21,688.62 / 411.29 / 2,125 | 32,543.59 / 617.49 / 2,965 | 33,971.49 / 499.93 / 2,881 |
| Qwen3-0.6B · `Q6_K` | 36,027.51 / 644.73 / 2,440 | 20,385.35 / 371.97 / 2,215 | 27,446.40 / 539.33 / 3,059 | 30,523.97 / 490.39 / 2,974 |
| Qwen3.5-2B · `Q4_K_M` | 17,036.14 / 358.81 / 3,142 | Unsupported | 15,629.91 / 307.38 / 3,223 | 15,169.38 / 262.55 / 3,161 |
| Qwen3.5-2B · `Q6_K` | 14,467.65 / 296.41 / 3,480 | Unsupported | 13,998.86 / 278.19 / 3,501 | 14,635.32 / 248.89 / 3,437 |
| Qwen3.5-2B · `UD-Q4_K_XL` | 16,497.42 / 338.68 / 3,230 | Unsupported | 15,836.98 / 304.98 / 3,379 | 15,491.40 / 258.31 / 3,217 |
| Qwen3.8-27B CRACK · `IQ2_M` | 1,001.52 / 40.12 / 11,618 | Unsupported | 1,033.87 / 38.15 / 11,121 | 109.94 / 28.62 / 10,635 |
| Qwen3VL-4B Instruct · `Q4_K_M` | 7,455.49 / 200.36 / 4,368 | Unsupported | 8,014.79 / 168.34 / 5,309 | 7,398.07 / 165.29 / 5,765 |
| Qwen4-35B-A3B · `UD-Q4_K_M` | 370.42 / 83.56 / 11,383 | Unsupported | 495.45 / 49.35 / 10,921 | 264.93 / 29.46 / 11,383 |
| Qwen4-35B-A3B · `NVFP4` | 268.03 / 101.35 / 11,749 | Unsupported | Unsupported | Unsupported |
| Ternary Bonsai 2.5 27B · `PTQ1_0-MTP` | 1,482.95 / 75.11 / 8,626 | Unsupported | Unsupported | Unsupported |

Observed gaps and compatibility limits:

- FusionRT CUDA `pp512` trails `llama.cpp` on `Qwen4 UD-Q4_K_M` (`370.42` vs `495.45`), `Qwen3VL-4B` (`7,455.49` vs `8,014.79`), and `Qwen3.8-27B CRACK IQ2_M` (`1,001.52` vs `1,033.87`), while leading Decode across all 11 mutually supported CUDA models.
- FusionRT Vulkan trails `llama.cpp` Vulkan on small dense models (`Gemma 4 E2B/E4B`, `Qwen3-0.6B`), runs out of scratch memory on `Clover`, requires CUDA for `Qwen4`, and hits MRoPE backend limits on the tested `Qwen3.5`, `Qwen3VL`, `CRACK`, and `Bonsai` variants.
- `llama.cpp b13070` does not open the local `Bonsai PTQ1_0` GGUF (`ggml type 143`) or raw `NVFP4` Safetensors directories.

### Vulkan KV cache

FusionRT `91e51d1`, NVIDIA Vulkan adapter, Qwen3-0.6B Q4_K_M, pp512 / tg64. Vulkan tiled prefill supports all seven formats on compatible hardware and head dimensions.

| KV | Prefill tok/s | Decode tok/s |
| :--- | ---: | ---: |
| F32 | 20175.95 | 494.08 |
| F16 | 20187.78 | 468.81 |
| BF16 | 19315.65 | 452.58 |
| FP8 | 17562.51 | 413.38 |
| Q8_0 | 17384.11 | 483.16 |
| K8V4 | 17070.55 | 465.95 |
| K4V4 | 17325.86 | 479.71 |

### HTTP continuous batching

FusionRT `91e51d1`, Qwen3-0.6B Q4_K_M, F16 KV. Each trial submits four concurrent greedy requests with a 256-token output limit. Throughput is the median aggregate completion rate across three trials; mismatches compare replies against the one-slot arm.

| Scenario | Aggregate completion tok/s | Greedy mismatches |
| :--- | ---: | ---: |
| Four slots, fused | 784.60 | 0/12 |
| Four slots, interleaved | 220.21 | 0/12 |
| One slot, serial | 729.92 | — |

### Agent prefix reuse

FusionRT `91e51d1`, Ternary-Bonsai PTQ1_0, K8V4, native MTP, one slot. The client replays reasoning and replaces older conversation turns with a summary in the compaction case. Prefill timings come from the server log, not request wall time.

| Scenario | Cached / prompt tokens | Prefill (ms) |
| :--- | ---: | ---: |
| Cold first turn | 0 / 3786 | 3324.13 |
| Multi-turn reasoning replay | 3881 / 3903 | 73.39 |
| Client-side conversation compaction | 3762 / 3788 | 78.95 |
| Retry after streaming cancellation | 3786 / 3786 | 0.47 |
| Resume after a background request | 3762 / 3812 | 89.82 |

### Earlier end-to-end measurements

The following `run` and vision checks were documented in `dc1028a` and were not rerun on `91e51d1`.

In a separate real `run` with a 2048-token repeated-word prompt and 16 generated tokens, Gemma E2B default `row-prune=last` measured 6906.24 tok/s versus 5145.08 tok/s with pruning `off` (three independently loaded processes, cold prefill). These are end-to-end prefill measurements and are not the microbenchmark values above.

Native MTP and AR were measured with the same short prompt and 128 generated tokens, three independent runs: Bonsai AR / MTP **73.96 / 75.66 tok/s**, CRACK AR / MTP **8.24 / 9.14 tok/s**. The first AR and MTP output token sequences matched for both models. CRACK streamed 7 layers in the AR run and 10 with MTP. Clover (`IQ3_S/IQ3_XXS`) AR / block diffusion measured **16.24 / 5.86 tok/s**, one run each with 64 generated tokens; its experts are split across CPU and GPU, so bandwidth and placement affect both modes.

#### Image question answering

One run per model used the same 128×128 color gradient and question, with the matching vision projector and a 64-token output limit. Prefill and decode are tokens/s; vision encoding time is not included in prefill. Each model described colors consistent with the image.

| Model | Prompt tokens | Image tokens | Prefill | Decode |
| :--- | ---: | ---: | ---: | ---: |
| Gemma 4 E4B | 99 | 81 | 543.45 | 79.46 |
| Qwen3.5-2B UD-Q4_K_XL | 33 | 16 | 312.2 | 263.57 |
| Qwen3.5-2B Q6_K | 33 | 16 | 445.01 | 243.5 |
| Qwen3VL-4B | 33 | 16 | 449.66 | 163.24 |
| Ternary-Bonsai | 33 | 16 | 198.51 | 68.53 |

Bonsai described the colors in its reasoning but did not reach a final answer within 64 generated tokens. Qwen3.6 also identified the colors in its reasoning, but did not produce a final answer within 512 generated tokens. Neither is counted as a completed answer.

## Scope and current state

### Working paths (tested on real weights)

- **Architectures**: Dense GQA (Llama 3, Qwen2 / 2.5 / 3, SmolLM2), Qwen3.5 GatedDeltaNet hybrid, Gemma 4 E4B (`head_dim` 512/256, shared KV, PLE), and sparse MoE (`Qwen3-30B-A3B` with GPU-resident hot experts and CPU cold-expert offload).
- **Quantization (`21` GGUF formats)**: Tuned paths for `Q4_0`, `Q8_0`, `Q2_K`, `Q4_K`, `Q5_K`, and `Q6_K` (plus `Q4_1`), alongside `IntegerWeightBasis` / `WeightCodec` covering `Q3_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `TQ1_0`, `TQ2_0`, `Q2_0`, `PQ2_0`, and `PTQ1_0` with synthetic parity coverage. Includes `PTQ1_0` / `Q2_K` / `IQ2_S` INT8 MMQ prefill, blockwise FWHT into D4 MMA tiles, AVX2 integer-basis row reuse for CPU MoE offload, and native `sm_120f` `NVFP4` conversion inside `fusionrt_ops`.
- **KV cache and scheduling**: Demand-grown paged `F16`, `Q8_0`, and `K8V4` (`Q8_0` key / `Q4_0` value) KV caches, head-major pipelined compressed-KV prefill, `--slots N` copy-on-write prefix reuse, bounded GDN turn checkpoints, pinned host RAM spill for paused slots (`--kv-vram-mb`, `--host-kv-mb`); the active request must fit in device KV, CUDA Graph decode capture, and cost-model dispatch (`cost_model.h`) driven by `inferpeak` profiles.
- **Speculative decoding and protocols**: Prompt lookup (`--spec-ngram`), draft GGUF (`--draft-model`), and native NextN MTP (`--spec-mtp`) with Graph verification and `--draft-tokens auto`. Local HTTP server exposing `/v1/completions`, `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, Qwen XML/JSON tool syntax, prefix-cache accounting, and single-root JSON grammar constraints.
- **Multimodal input (CUDA)**: `--mmproj` and `--image` / base64 images (non-interlaced 8-bit PNG, 24/32-bit uncompressed BMP, PPM, PGM), tested on Gemma 4 E4B (`gemma4v`).

### Experimental / incomplete (WIP)

- **Additional weight formats**: GGUF `IQ1_S`, `IQ1_M`, `Q8_K`, `F8_E4M3`, and `NVFP4` use the shared weight codecs. CUDA runs packed LLM NVFP4 through the portable GEMV/MMQ paths.
- **Hugging Face checkpoints**: Pass a Safetensors file, a directory with `config.json` and `tokenizer.json`, or its `model.safetensors.index.json` to `--model`. Supported model architectures can use FP16, BF16, FP8 (E4M3/E5M2) and ModelOpt or compressed-tensors NVFP4 weights. FP8 weights with nontrivial scale sidecars are expanded on load.
- **CUDA prefill row pruning**: The default `FUSIONRT_PREFILL_ROW_PRUNE=last` evaluates only the last row of a proven read-only shared-KV tail. Set `skip` to omit unused chunks without compacting the final chunk, or `off` to disable it. `last` can change last-row logits through different kernel shapes; it does not drop KV writes or disable decode Graphs. `bench-model` uses eager prefill when this same IR plan can prune rows and reports `row_prune=true` when it did.
- **CUDA weight streaming (`--fit`)**: Budget active KV and runtime growth against live device headroom (on WDDM, use the lower of CUDA free memory and DXGI process headroom and leave a local-residency cushion). If all trunk layers do not fit, keep a contiguous GPU prefix and stream the tail from host RAM. Two staging slots overlap PCIe copies with GPU work when supported and affordable; otherwise copies use a single slot. CUDA Graph can replay an eligible resident prefix while the streamed tail runs eagerly. Active KV stays on-device; `--host-kv-mb` still applies only to paused slots.
- **KV cache types**: CUDA and Vulkan GQA accept `--kv-dtype bf16|fp8|k4v4` in addition to `f32|f16|q8_0|k8v4`. `fp8` uses E4M3. The block formats require a head dimension divisible by 32. Host KV spill requires CUDA; Vulkan supports copy-on-write prefix slots.
- **Vulkan backend**: Supports quantized decode, cooperative-matrix prefill, GDN, MoE, vision encoding, and speculative decoding (`--backend vulkan`), with a shared GLSL `WeightSample` fallback. INT8 cooperative-matrix prefill for Q8 weights requires a supported 16×16×32 signed INT8 device shape; the FP16 and scalar paths remain available. End-to-end throughput still trails CUDA on large models.
- **Clover block diffusion**: Use `run --block-diffusion` or `serve --block-diffusion` with the CUDA Clover preview model. `--graph` captures the device-resident preview or its GPU prefix before cold experts; completed blocks still use causal replay. Block diffusion accepts fresh text prompts without image input, speculative decoding, or JSON grammar.
- **Multimodal & MLA**: CUDA supports Qwen3-VL and Qwen3.5 image prompts with matching Qwen vision projectors, interleaved M-RoPE, and Qwen3-VL DeepStack. CUDA DeepSeek MLA stores a single latent KV plane in F32, F16, or Q8_0 (Q8_0 requires a latent width divisible by 32).
- **Synthetic or partial coverage**: DeepSeek MLA absorbed attention (`test_kernels_cuda` / synthetic fixtures) and `Qwen3.5 MoE` / `Gemma 4 MoE` loaders lack full real-weight validation.
- **Known limits**: Single-GPU focus only (no multi-GPU tensor or pipeline parallelism). Model loading checks available device VRAM plus reserved headroom and refuses allocations that exceed capacity. `MTP` verification and `PTQ1_0` prefill still have tuning headroom compared with per-model hand-written kernels.

## Module layout

- `src/io/`: GGUF / Safetensors parsers, tokenizers, and raster image decoders.
- `src/core/`: Tensor storage, `IntegerWeightBasis`, graph IR, sampler, cost model, and AVX2/AVX-512 CPU MoE execution.
- `src/cuda/`: Kernel modules split into `matmul/`, `sequence/`, and `epilogue/` (`fusionrt_ops` static library).
- `src/vulkan/`: Experimental Vulkan backend and `shaders/` GLSL compute pipelines.
- `src/models/`: Weight placement, KV/GDN session management, CUDA Graph / IR executors, Clover loader, and Vulkan runtime.
- `src/server/`, `src/cli/`, `src/bench/`: HTTP endpoints, CLI entrypoints, and benchmark harnesses.

## Build

Requires CMake 3.24+ and a C++20 compiler. CUDA (`sm_80`–`sm_120`, Toolkit 12.0+; 12.8+ for `sm_120` NVFP4) and Vulkan (`VULKAN_SDK` + `glslc`) are optional.

On `sm_120` builds with NVIDIA CUDA 12.9+, set `FUSIONRT_MXFP4_NATIVE=1` before starting FusionRT to enable native FP4 MMA for supported MXFP4 prefill projections. This rounds activations to FP4 and can change generated tokens. When FusionRT allocates the GGUF weight arena, eligible projections keep an additional packed weight copy for reuse during prefill. By default, and on unsupported hardware or shapes, MXFP4 keeps its Q8_1 activation path.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Multi-architecture CUDA compile (`sm_80` through `sm_120`):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFUSIONRT_ENABLE_CUDA=ON -DFUSIONRT_ENABLE_VULKAN=OFF -DCMAKE_CUDA_ARCHITECTURES="80;86;89;90;120"
cmake --build build -j
```

### GPU release gate

The [GPU release workflow](.github/workflows/gpu-release.yml) validates sibling revisions on Windows WDDM `sm_120` and Linux `sm_80` or `sm_89`. It builds the native extension, checks packed linear and rectangular strided attention with kernprobe, exports an inferpeak profile, and compares real-model decode against a baseline. The Windows job also runs a real Qwen-Image ComfyUI workflow.

Run `python scripts/verify_gpu_release.py --mode wddm` from a Visual Studio x64 developer shell, or use `--mode portable` on Linux. Use the ComfyUI host Python and place the three companion checkouts beside `fusionrt`. Set `COMFYUI_DIR`, `COMFYUI_RELEASE_REF`, `FUSIONRT_BASELINE_BIN`, and `FUSIONRT_RELEASE_LLM` to the host checkout, pinned host commit, reference executable, and test GGUF. On Windows set `FUSIONRT_RELEASE_QWEN_GGUF`, `FUSIONRT_RELEASE_QWEN_TEXT_ENCODER`, and `FUSIONRT_RELEASE_QWEN_VAE` to the Qwen-Image-2.1 assets and install the ComfyUI-GGUF pack in the host.

## Usage examples

```bash
./build/fusionrt inspect --model /path/to/model.gguf
./build/fusionrt run --model /path/to/model.gguf --fit --kv-dtype k8v4 --max-seq 32768 --prompt "Hello" --steps 64
./build/fusionrt serve --model /path/to/model.gguf --kv-dtype q8_0 --slots 2 --max-seq 32768
./build/fusionrt run --model /path/to/clover.gguf --block-diffusion --chatml --prompt "What is photosynthesis?" --steps 64
```

CUDA `serve --slots N` (`N > 1`) interleaves prefill chunks and autoregressive decode steps across live requests. When 2–8 compatible text sequences are ready, dense or MoE GQA models fuse their decode forward while keeping independent KV pages, positions and sampling/stop state. Other rows (including image turns, GDN and MLA) keep the scalar interleaved path. `--slots 1`, speculation, block diffusion and MoE route tracing retain the existing exclusive path. Use explicit `max_tokens` / `max_completion_tokens` to leave KV budget for other requests. `/health` reports `continuous_batching`, `scheduler_slots` and `fused_decode_enabled`; completed requests log `fused_decode_steps`. Set `FUSIONRT_DISABLE_FUSED_CB=1` to keep interleaved scheduling but disable fused decode.

For stripped Clover GGUFs without embedded preview weights, keep `bd_gdn_conv_right_weight.safetensors` and `bd_gdn_softmax_scalars.safetensors` alongside the model file.

## License

MIT ([LICENSE](LICENSE))
