# fusionrt

Experimental C++20 / CUDA / Vulkan LLM inference engine (WIP).

English | [简体中文](README.zh-CN.md)

This is a personal research project focused on quantized single-GPU kernels, paged KV caching, and hardware-guided heterogeneous execution, primarily tested on an RTX 5070 Ti Laptop GPU (`sm_120`). It is under active development and not intended as a drop-in production replacement.

## Related projects (all WIP)

- [inferpeak](https://github.com/losewayy/inferpeak): Hardware memory-bandwidth, cache, and compute profiler emitting `device_profile.json`.
- [kernprobe](https://github.com/losewayy/kernprobe): Differential token/logits testing and operator roofline inspection.
- [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT): ComfyUI extension wrapping `fusionrt_ops` for quantized DiT linear layers and `NVFP4`.
- `fusionrt-ui` (`fusionrt-web`): Local static web frontend talking directly to `fusionrt serve`.

## Architecture and implementation

Scoped to single-GPU consumer hardware, `fusionrt` structures a few core layers around explicit contracts:

- **Weight decoding decoupled from matmul tiles**: Rather than maintaining an independent CUDA/CPU matmul and activation pipeline for every quantization type, `fusionrt` keeps tuned fast paths for common formats (`Q4_0`, `Q8_0`, `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, plus `Q4_1`) and maps the remaining formats through `IntegerWeightBasis` / `WeightCodec` into integer elements plus scales/offsets, paired with an explicit `Q8ActivationSpec` contract across CUDA MMQ D4, CPU AVX2, and GLSL `WeightSample`. Adding a new format reuses the existing math pipelines.
- **Measured hardware scheduling**: Instead of splitting models solely by a manual layer count, `cost_model.h` takes measured bandwidth, L2 transition, and throughput numbers from `inferpeak` (`device_profile.json`), combining demand-grown paged KV, pinned host spill, and hot-GPU / cold-CPU MoE routing (`moe_residency.h`) under explicit VRAM capacity limits.
- **Standalone operator library (`fusionrt_ops`)**: Kernel code under `src/cuda/` is organized into `matmul/`, `sequence/`, and `epilogue/` and built as a static library independent of the LLM runtime loop, so external hosts such as `ComfyUI-FusionRT` can reuse packed quantized linear and `NVFP4` kernels directly.

## Benchmarks

Measured on a single RTX 5070 Ti Laptop GPU (`sm_120`, 12 GB VRAM, CUDA 13.4, Windows WDDM) using `F16` KV cache, `ubatch=512`, CUDA Graph enabled, and idle-GPU multi-run means. `Qwen3-0.6B` and `Qwen3.5-2B` use `pp2048 / tg64` (3-run means on `main` `0c12d21`); `Gemma 4 E4B/E2B` and `Ternary-Bonsai-2.5-27B` use `pp2048 / tg128` (5-run means on the integrated `0c12d21` codebase); `Qwen3-30B-A3B` (`17.3 GiB` MoE exceeding VRAM) uses `pp512 / tg64` (5-run means, with `llama-bench` using `-fitt 1024 -fitc 2048` at `pp2048 / tg64` while `fusionrt` places experts via `inferpeak` calibration). `Ternary-Bonsai-2.5-27B` is compared against `PrismML llama.cpp` (`43f31f4`); the remaining models are compared against upstream `llama.cpp` (`7874988b4`).

| Model | Baseline | Baseline (tok/s) | `fusionrt` (tok/s) | Delta (prefill / decode) |
| :--- | :--- | ---: | ---: | :--- |
| `Qwen3-0.6B` (`Q4_K_M`, `pp2048 / tg64`) | `llama.cpp` `7874988b4` | 20273.42 / 496.89 | 31516.54 / 642.45 | +55.5% / +29.3% |
| `Qwen3.5-2B` (`Q4_K_M`, GDN, `pp2048 / tg64`) | `llama.cpp` `7874988b4` | 10818.51 / 231.91 | 13939.52 / 299.46 | +28.8% / +29.1% |
| `Gemma 4 E4B` (`Q4_K_M`, `pp2048 / tg128`) | `llama.cpp` `7874988b4` (`tg64`) | 8054.11 / 106.46 | 5989.54 / 157.89 | -25.6% / +48.3% |
| `Gemma 4 E2B` (`Q4_K_M`, `pp2048 / tg128`) | `llama.cpp` `7874988b4` (`tg64`) | 18882.58 / 194.21 | 10398.66 / 262.10 | -44.9% / +34.9% |
| `Qwen3-30B-A3B` (`Q4_K_M`, MoE offload, `pp512 / tg64`) | `llama.cpp` `7874988b4` (`pp2048`) | 647.07 / 32.03 | 184.91 / 41.67 | mixed `pp` / +30.1% decode |
| `Ternary-Bonsai-2.5-27B` (`PTQ1_0`, `pp2048 / tg128`) | `PrismML llama.cpp` `43f31f4` (`tg64`) | 1215.66 / 62.25 | 1429.27 / 70.52 | +17.6% / +13.3% |

Additional measured points on the same integrated `0c12d21` build: `Bonsai 27B` with `--spec-mtp --draft-tokens 3` (64-token stream) speeds up from `78.06` to `89.00 tok/s` (`54.2%` acceptance, `64/64` token parity); `Gemma 4 E4B` stochastic decoding (`--temp 0.7 --top-k 40`) improves from `82.97` to `98.78 tok/s` (`+19.1%`, `128/128` token parity) via device-side `topk_f32`; `Qwen3-30B-A3B` reaches `41.65` (`Q8_0` KV) and `41.77 tok/s` (`K8V4` KV) decode means.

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
- **KV cache types**: CUDA and Vulkan GQA accept `--kv-dtype bf16|fp8|k4v4` in addition to `f32|f16|q8_0|k8v4`. `fp8` uses E4M3. The block formats require a head dimension divisible by 32. Host spill and prefix slots still require CUDA.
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

## Usage examples

```bash
./build/fusionrt inspect --model /path/to/model.gguf
./build/fusionrt serve --model /path/to/model.gguf --kv-dtype q8_0 --slots 2 --max-seq 32768
./build/fusionrt run --model /path/to/clover.gguf --block-diffusion --chatml --prompt "What is photosynthesis?" --steps 64
```

For stripped Clover GGUFs without embedded preview weights, keep `bd_gdn_conv_right_weight.safetensors` and `bd_gdn_softmax_scalars.safetensors` alongside the model file.

## License

MIT ([LICENSE](LICENSE))
