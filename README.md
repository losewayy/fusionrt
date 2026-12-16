# fusionrt

Single-GPU quantized LLM inference engine in C++20, CUDA, and Vulkan.

English | [简体中文](README.zh-CN.md)

`fusionrt` runs 35B MoE models, hybrid GatedDeltaNet models, vision-language models, and 256K-token contexts natively on consumer hardware (12 GB RTX 5070 Ti Laptop GPU) directly from upstream **GGUF** or **Hugging Face Safetensors** (`FP16`, `BF16`, `FP8`, `NVFP4`)—no offline conversion into proprietary weight packs required.

## How it works

```mermaid
flowchart LR
    W["GGUF (21+ quants) / HF Safetensors"] --> P["inferpeak hardware profile<br/>(cost_model.h)"]
    P --> S["Bounded VRAM Scheduler<br/>Hot L1 GPU Experts · Tiered Host MoE · Paged KV"]
    S --> B["CUDA Graph + MMQ / NVFP4<br/>or Vulkan CoopMat"]
    B --> O["CLI (run / bench) · OpenAI/Anthropic HTTP (:v1) · WebUI · ComfyUI"]
```

- **Zero conversion**: Load upstream GGUF (`Q4_K`/`Q6_K`/`Q8_0`/`IQ*`/`MXFP4`/`PTQ1_0`/`NVFP4`) or Hugging Face `config.json` + Safetensors directories straight from disk.
- **Fits beyond VRAM**: Combines demand-grown paged KV (`F16`, `Q8_0`, `K8V4`, `K4V4`, `FP8`), hot-GPU / cold-CPU tiered MoE arenas, and WDDM-aware `--fit` streaming without hitting OS paging cliffs.
- **Full serving stack**: Continuous batching (`serve --slots N`) with fused decode, prefix caching, speculative decoding (`--spec-ngram`, `--draft-model`, `--spec-mtp`, `--dflash2`), vision (`--mmproj`), Clover block diffusion (`--block-diffusion`), and JSON grammar constraints.
- **Reusable kernel library**: `src/cuda/` builds as standalone `fusionrt_ops` (linear, `NVFP4`, and [non-causal attention](docs/NONCAUSAL_ATTENTION.md)), reused directly by [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT).

## Quick start

```bash
# 1. Build (CMake 3.24+, C++20; CUDA 12.0+ / 12.8+ for sm_120 NVFP4, Vulkan optional)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# 2. Run a prompt with auto-fit and quantized KV
./build/fusionrt run --model /path/to/model.gguf --fit --kv-dtype k8v4 --max-seq 32768 --prompt "Hello" --steps 64

# 3. Start OpenAI / Anthropic compatible server with prefix caching
./build/fusionrt serve --model /path/to/model.gguf --kv-dtype q8_0 --slots 2 --max-seq 32768
```

See [docs/CLI_GUIDE.md](docs/CLI_GUIDE.md) for all flags (`inspect`, `--block-diffusion`, `FUSIONRT_MXFP4_NATIVE=1`).

On compatible CUDA targets, the server can use native MTP or DFlash 2 after image input. DFlash 2 requires a matching checkpoint. The target verifies every proposed token. See the [CLI guide](docs/CLI_GUIDE.md) for setup.

With the [dashboard assets](webui/README.md#dashboard-without-the-launcher) beside the engine, open `/dashboard` on the serving port to watch requests as they run. `GET /health` advertises the loaded model’s reasoning controls. `GET /v1/telemetry/stream` streams progress for all clients.

## Benchmarks (RTX 5070 Ti Laptop, 12 GB)

All benchmarks were run single-process on Windows 11 (Ryzen 9 8945HX, 32 GB DDR5-5600, driver 621.47) with **zero prefix cache reuse**.

### Qwen4-35B-A3B · 4-engine comparison

![Qwen4-35B-A3B 4-engine benchmark comparison](docs/benchmarks_qwen4_engines.svg)

- **Test conditions**: Single-process runs on Windows 11 with zero prefix cache reuse. FusionRT loads upstream RadixArk NVFP4 (`Q8_0` KV) and split `UD-Q4_K_M` GGUF (`Q8_0` KV) directly; `llama.cpp b13070` loads the same `UD-Q4_K_M` GGUF (`Q8_0` KV); Basalt `v0.7.1` runs prepacked `NVFP4.basalt` (`int8` KV, decode `--spec 8`); Strata `q4-lite 0.1.77` runs `Compact.strata` + `PLE-Q4.gguf` (`int8` KV, `--spec 0`). Each engine's format and quantization path differs, so throughput reflects its respective configuration rather than iso-precision kernels.

<details>
<summary>Exact Qwen4 numbers & peak VRAM / host RSS</summary>

| Engine | 16K | 64K | 128K | 256K | Conv | Struct | Prose | Peak VRAM MiB | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FusionRT (NVFP4) | 3,409.6 | 3,291.7 | 3,051.4 | 2,612.3 | 102.79 | 104.63 | 99.14 | 11,749 | 22,456 |
| FusionRT (UD-Q4_K_M) | 2,232.4 | 2,251.0 | 2,054.5 | 1,856.6 | 90.58 | 89.24 | 88.40 | 11,383 | 21,648 |
| llama.cpp (`b13070`) | 1,639.55 | 1,394.00 | 1,308.51 | 1,079.73 | 50.25 | 51.15 | 50.70 | 12,032 | 22,537 |
| Basalt (`v0.7.1`) | 6,166.82 | 4,697.25 | 6,054.11 | 5,824.39 | 128.30 | 109.73 | 115.47 | 12,146 | 21,342 |
| Strata (`q4-lite 0.1.77`) | 2,982.98 | 2,878.75 | 2,750.42 | 2,420.95 | 115.51 | 114.55 | 115.06 | 11,928 | 16,211 |

</details>

### 13-model suite vs `llama.cpp b13070` (`pp512 / tg192`)

![13-model decode throughput](docs/benchmarks_decode.svg)

![13-model short-prompt prefill throughput](docs/benchmarks_prefill_kv.svg)

Vulkan runs pin `nv-vk64.json` so the discrete RTX 5070 Ti is selected over the integrated GPU. Missing bars mark unsupported formats or backend memory/architecture limits for that configuration.

<details>
<summary>Exact 13-model numbers (pp512 / tg192 / NVML peak MiB)</summary>

| Model / weights | FusionRT CUDA | FusionRT Vulkan | llama.cpp CUDA | llama.cpp Vulkan |
|---|---:|---:|---:|---:|
| Clover-35B-A3B · `AD-IQ3_S/XXS` | 1,049.12 / 80.22 / 11,224 | OOM | 933.97 / 79.81 / 11,441 | 95.88 / 48.18 / 11,031 |
| Gemma 4 E2B IT · `Q4_K_M` | 23,542.12 / 260.79 / 5,162 | 6,148.77 / 125.48 / 5,054 | 21,999.08 / 237.89 / 3,523 | 23,151.76 / 207.48 / 3,386 |
| Gemma 4 E4B IT · `Q4_K_M` | 10,284.00 / 157.45 / 6,652 | 3,711.24 / 81.63 / 6,529 | 9,644.86 / 135.93 / 5,111 | 9,678.93 / 130.17 / 4,983 |
| Qwen3-0.6B · `Q4_K_M` | 43,714.54 / 756.66 / 2,326 | 21,688.62 / 411.29 / 2,125 | 32,543.59 / 617.49 / 2,965 | 33,971.49 / 499.93 / 2,881 |
| Qwen3-0.6B · `Q6_K` | 36,027.51 / 644.73 / 2,440 | 20,385.35 / 371.97 / 2,215 | 27,446.40 / 539.33 / 3,059 | 30,523.97 / 490.39 / 2,974 |
| Qwen3.5-2B · `Q4_K_M` | 17,036.14 / 358.81 / 3,142 | Unsupported | 15,629.91 / 307.38 / 3,223 | 15,169.38 / 262.55 / 3,161 |
| Qwen3.5-2B · `Q6_K` | 14,467.65 / 296.41 / 3,480 | Unsupported | 13,998.86 / 278.19 / 3,501 | 14,635.32 / 248.89 / 3,437 |
| Qwen3.5-2B · `UD-Q4_K_XL` | 16,497.42 / 338.68 / 3,230 | Unsupported | 15,836.98 / 304.98 / 3,379 | 15,491.40 / 258.31 / 3,217 |
| Qwen3.8-27B CRACK · `IQ2_M` | 1,001.52 / 40.12 / 11,618 | Unsupported | 1,033.87 / 38.15 / 11,121 | 109.94 / 28.62 / 10,635 |
| Qwen3VL-4B · `Q4_K_M` | 7,455.49 / 200.36 / 4,368 | Unsupported | 8,014.79 / 168.34 / 5,309 | 7,398.07 / 165.29 / 5,765 |
| Qwen4-35B-A3B · `UD-Q4_K_M` | 370.42 / 83.56 / 11,383 | Unsupported | 495.45 / 49.35 / 10,921 | 264.93 / 29.46 / 11,383 |
| Qwen4-35B-A3B · `NVFP4` | 268.03 / 101.35 / 11,749 | Unsupported | Unsupported | Unsupported |
| Ternary Bonsai 2.5 27B · `PTQ1_0-MTP` | 1,482.95 / 75.11 / 8,626 | Unsupported | Unsupported | Unsupported |

</details>

## Ecosystem

- [inferpeak](https://github.com/losewayy/inferpeak) — Hardware memory-bandwidth and compute profiler generating `device_profile.<backend>.json`.
- [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT) — ComfyUI extension powered by `fusionrt_ops` for GGUF and `NVFP4` diffusion models.
- [webui](webui/README.md) — Precision Instrument desktop console and Go launcher for `fusionrt serve` (`webui/`).
- [kernprobe](https://github.com/losewayy/kernprobe) — Differential logits parity and operator roofline toolkit.

## License

MIT ([LICENSE](LICENSE))
