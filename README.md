# fusionrt

Experimental C++20 / CUDA / Vulkan LLM inference engine (WIP).

English | [简体中文](README.zh-CN.md)

This is a personal research project focused on quantized single-GPU kernels, paged KV caching, and hardware-guided heterogeneous execution, primarily tested on an RTX 5070 Ti Laptop GPU (`sm_120`). It is under active development and not intended as a drop-in production replacement.

The CLI automatically selects available hardware profiles, companion vision projectors, CUDA Graphs, native MTP and CUDA `--fit` placement when applicable. See the [CLI guide](docs/CLI_GUIDE.md) for defaults and overrides. CUDA also supports fused continuous batching for compatible requests; the server provides prefix caching, reasoning replay, thinking budgets and a compaction fallback. Vulkan includes cooperative-matrix prefill and seven KV formats. Availability and incompatibilities depend on backend and model; see the guide for details.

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

![CUDA decode throughput](docs/benchmarks_decode.svg)

![CUDA and Vulkan prefill throughput](docs/benchmarks_prefill_kv.svg)

Measured on 2026-12-02 on Windows WDDM with an RTX 5070 Ti Laptop GPU (12 GB), one GPU process at a time. FusionRT is `91e51d1`; the reference is the official llama.cpp CUDA 13.5 release `b12921` (`08dc1cea9`), except Bonsai, which uses PrismML `43f31f4`. Unless noted, throughput is the mean of three repetitions in tokens/s, ubatch 512. These are `bench-model` / `llama-bench` measurements, not end-to-end `run` throughput.

### Single-stream CUDA, F16 KV

| Model / quantization | Prompt / generation | Reference prefill / decode | FusionRT prefill / decode |
| :--- | ---: | ---: | ---: |
| Gemma 4 E2B Q4_K_M | 2048 / 128 | 25004.79 / 222.07 | 26389.79 / 243.16 |
| Gemma 4 E4B Q4_K_M | 2048 / 128 | 10056.86 / 122.18 | 9189.67 / 145.10 |
| Qwen3-0.6B Q4_K_M | 512 / 64 | 30547.59 / 573.04 | 40873.92 / 705.68 |
| Qwen3-0.6B Q6_K | 512 / 64 | 29027.18 / 517.06 | 31952.26 / 602.41 |
| Qwen3.5-2B UD-Q4_K_XL | 512 / 64 | 14725.18 / 273.50 | 15042.32 / 298.43 |
| Qwen3.5-2B Q6_K | 512 / 64 | 12864.12 / 242.32 | 12990.90 / 261.49 |
| Qwen3VL-4B Q4_K_M | 512 / 64 | 7480.83 / 152.17 | 6606.24 / 180.46 |
| Ternary-Bonsai PTQ1_0 | 2048 / 128 | 1285.34 / 66.88 | 1332.71 / 68.69 |
| Qwen3.8-27B CRACK IQ2_M | 512 / 64 | 936.91 / 34.98 | 666.09 / 32.36 |

FusionRT reported `row_prune=true` on both Gemma runs; the default policy uses eager prefill when it can prune the shared-KV tail.

CRACK uses default placement and graph policy on both engines. FusionRT kept 64/64 repeating layers resident, streamed 0 and reported `graph=false`. In a matching verbose run, llama.cpp reported 66/66 layers offloaded (its counter includes non-trunk layers). A separate CUDA trace confirmed graph launches.

### Long-context CUDA, K8V4

One repetition per test. Prefill processes 31,800 tokens from an empty cache; decode generates 128 tokens after a separate 31,800-token prefix. The references use `q8_0` keys, `q4_0` values and Flash Attention (`-fa on`). Placement is automatic; Qwen3.6 splits work across CPU and GPU.

| Model | Reference pp31800 / tg128 | FusionRT pp31800 / tg128 |
| :--- | ---: | ---: |
| Gemma 4 E2B Q4_K_M | 15190.52 / 148.80 | 10096.87 / 130.97 |
| Ternary-Bonsai PTQ1_0 | 1000.06 / 33.09 | 1116.77 / 45.52 |
| Qwen3.6-35B-A3B UD-Q3_K_XL | 924.19 / 44.42 | 613.99 / 27.80 |

Both references stored quantized KV. In runs where the prebuilt Flash Attention vector kernel lacked the `q8_0`/`q4_0` pair, it converted K and V to F16 for attention. For Qwen3.6, llama.cpp used `-fitt 1024 -fitc 31928`: its default all-GPU placement allocated a model buffer larger than physical VRAM, so that run was stopped before timing.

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
