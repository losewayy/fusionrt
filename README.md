# fusionrt

Single-GPU quantized LLM inference engine in C++20, CUDA, and Vulkan.

English | [简体中文](README.zh-CN.md)

`fusionrt` runs 35B MoE models, hybrid GatedDeltaNet models, vision-language models, and 256K-token contexts natively on consumer hardware (12 GB RTX 5070 Ti Laptop GPU) directly from upstream **GGUF** or **Hugging Face Safetensors** (`FP16`, `BF16`, `FP8`, `NVFP4`, native `MXFP4`)—no offline conversion into proprietary weight packs required.

## How it works

```mermaid
flowchart LR
    W["GGUF (21+ quants) / HF Safetensors"] --> P["inferpeak hardware profile<br/>(cost_model.h)"]
    P --> S["Bounded VRAM Scheduler<br/>Hot L1 GPU Experts · Elastic Pinned L2 · Paged KV (NVFP4/Q8_0)"]
    S --> B["CUDA Graph / Conditional WHILE · MMQ / NVFP4<br/>or Vulkan CoopMat"]
    B --> O["CLI (run / bench) · OpenAI/Anthropic HTTP (:v1) · WebUI · ComfyUI"]
```

- **Zero conversion & broad architecture coverage**: Load upstream GGUF (`Q4_K`/`Q6_K`/`Q8_0`/`IQ*`/`MXFP4`/`PTQ1_0`/`NVFP4`) or Hugging Face `config.json` + Safetensors directories straight from disk across 30+ verified Dense, MoE, MLA/DSA, and hybrid architectures ([compatibility matrix](docs/MODEL_COMPATIBILITY.md)).
- **Fits beyond VRAM without OS page-cache cliffs**: Combines demand-grown paged KV (`F16`, `Q8_0`, `K8V4`, `K4V4`, `FP8`, Blackwell native `NVFP4`, `TQ3`), elastic VRAM borrowing (`--elastic-vram`), Direct-I/O elastic `pinned L2` host expert pools (`--pin-l2`), and WDDM-aware `--fit` streaming.
- **Unified speculative decoding & serving**: Continuous batching (`serve --slots N`) with fused decode, prefix caching, DFlash 2 + ShadowSAM (`--dflash2`, adaptive width across greedy and lossless stochastic sampling), native MTP (`--spec-mtp`, CUDA 12.4+ Conditional `WHILE` Graph early exit), FastMTP (`--mtp-model`), vision (`--mmproj`), Clover block diffusion (`--block-diffusion`), and JSON grammar constraints.
- **Native model behavior out of the box**: Built-in C++20 Jinja2 + family chat templates, automatic `generation_config.json` / GGUF `general.sampling.*` loading, and native reasoning effort controls (`reasoning_effort`, `reasoning.effort`, `output_config.effort`).
- **Reusable kernel library**: `src/cuda/` builds as standalone `fusionrt_ops` (linear, `NVFP4`, and [non-causal attention](docs/NONCAUSAL_ATTENTION.md)), reused directly by [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT).

## Quick start

```bash
# 1. Build (CMake 3.24+, C++20; CUDA 12.0+ / 12.8+ for sm_120 NVFP4, Vulkan optional)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# 2. Run a prompt with auto-fit and quantized KV
./build/fusionrt run --model /path/to/model.gguf --fit --kv-dtype k8v4 --max-seq 32768 --prompt "Hello" --steps 64

# 3. Start OpenAI / Anthropic compatible server (NVFP4 KV on Blackwell, auto pinned L2 & sampling config)
./build/fusionrt serve --model /path/to/model-dir-or.gguf --kv-dtype nvfp4 --max-seq 262144
```

See [docs/CLI_GUIDE.md](docs/CLI_GUIDE.md) for all flags (`inspect`, `--dflash2`, `--spec-mtp`, `--mtp-model`, `--pin-l2`, `--block-diffusion`).

On compatible CUDA targets, the server can use native MTP or DFlash 2 after image input. DFlash 2 requires a matching checkpoint; the target verifies every proposed token. See the [CLI guide](docs/CLI_GUIDE.md) for setup.

With the [dashboard assets](webui/README.md#dashboard-without-the-launcher) beside the engine, open `/dashboard` on the serving port to watch requests as they run. `GET /health` advertises the loaded model's reasoning controls, warmup state, and placement. `GET /v1/telemetry/stream` streams live progress for all clients.

## Benchmarks (RTX 5070 Ti Laptop, 12 GB)

All benchmarks were run single-process on Windows 11 (Ryzen 9 8945HX, 32 GB DDR5-5600, driver `621.47`, 140 W performance profile, hybrid display mode) with **zero prefix cache reuse**, comparing current FusionRT against the latest upstream releases of `llama.cpp` (`b13467`), `Basalt` (`v0.9.0`), and `Strata` (`0.1.84` / `v0.2.34`) under each engine's optimal settings.

### Qwen4-35B-A3B · 4-engine comparison (256K context)

![Qwen4-35B-A3B 4-engine benchmark comparison](docs/benchmarks_qwen4_engines.svg)

- **Test conditions**: Single-process runs on Windows 11 with zero prefix cache reuse, 256K context (`--max-seq 262144`), and identical Basalt `conv` (1,200 tok, `T=0.7`), `struct` (7,230 tok JSON, greedy), and `prose` (1,200 tok, `T=0.7`) decode fixtures.
  - **FusionRT**: Loads upstream RadixArk `Qwen4-35B-A3B-NVFP4` (`--kv-dtype nvfp4`, `--dflash2`, warm `pinned_l2`) and split `UD-Q4_K_M` GGUF (`--kv-dtype nvfp4`, pure AR, warm `pinned_l2`) straight from disk (**0 s offline conversion**).
  - **llama.cpp (`b13467`)**: Loads the same `UD-Q4_K_M` GGUF (`-fa 1 -ctk q8_0 -ctv q8_0 -ngl 99 -ncmoe 26..34 -b 2048 -ub 2048`, pure AR; decode measured via `llama-bench tg192`).
  - **Basalt (`v0.9.0`, `e013a79b3a`)**: Runs prepacked 23.9 GiB `NVFP4.basalt` (**291 s offline conversion**), `--kv nvfp4 --drafter dflash2`, `basalt-bench -r 2` (2-rep mean).
  - **Strata (`q4-lite 0.1.84`, `v0.2.34`)**: Runs split & repacked `UD-Q4_K_M` + Q4_0 DFlash 2 pack (**101 s offline conversion**), official `qwen4_strp_ranks.bin`, `--ple-io direct --expert-cache auto --kv-grow --prefill 4096 --kv int8 --draft dflash2 --spec 7`.
- Each engine's format and quantization path differs, so throughput reflects its respective optimal configuration rather than iso-precision kernels.

<details>
<summary>Exact Qwen4 256K numbers & peak VRAM / host RSS</summary>

| Engine | Offline Pack | 16K | 64K | 128K | 256K | Conv (1.2K) | Struct (7.2K) | Prose (1.2K) | Peak VRAM MiB | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FusionRT (`NVFP4` + DFlash 2) | 0 s | 4,581.9 | 5,966.4 | 5,534.0 | 4,664.9 | 117.3 | 379.9 | 100.4 | 10,995 | 15,295 |
| FusionRT (`UD-Q4_K_M`, AR) | 0 s | 2,719.6 | 3,783.5 | 3,824.7 | 3,491.2 | 63.7 | 64.2 | 64.7 | 11,035 | 17,364 |
| llama.cpp (`b13467`, `UD-Q4_K_M`, AR) | 0 s | 1,370.5 | 1,435.8 | 1,438.1 | 1,267.1 | 39.5\* | 39.5\* | 39.5\* | 11,804 | 23,802 |
| Basalt (`v0.9.0`, `.basalt` + DFlash 2) | 291 s | 5,766.0 | 6,930.0 | 6,731.0 | 6,380.0 | 118.0 | 379.3 | 141.6 | 10,894 | 18,838 |
| Strata (`0.1.84`, `UD-Q4_K_M` + DFlash 2) | 101 s | 2,680.1 | 2,781.4 | 2,615.0 | 2,322.9 | 89.8 | 215.8 | 89.4 | 10,149 | 19,848 |

\* `llama.cpp b13467` decode reported from `llama-bench -p 0 -n 192` under optimal `-ncmoe 26`. Basalt RSS is the peak WorkingSet of `basalt.exe`. FusionRT `Struct` peaked at `401.6 tok/s` on rep 2 (`358.2 / 401.6`, mean `379.9`).

</details>

### Speculative decoding & official stochastic sampling (CUDA)

All stochastic rows use the model's full official sampling parameters (`T=1.0, top_p=0.95, top_k=20`) with mathematically lossless target verification (no temperature lowering or thinking truncation).

| Model / Speculative Path | Workload | Greedy (tok/s) | Official Stochastic (tok/s) | Notes |
|---|---|---:|---:|---|
| **Qwen4-35B-A3B** · `NVFP4` + DFlash 2 | Code (512 tok) | 243.5 | 203.3 | Warm `pinned_l2`, `serve`, `16K` ctx |
| **Qwen4-35B-A3B** · `NVFP4` + DFlash 2 | Thinking (512 tok) | 178.7 | 148.5 | Warm `pinned_l2`, `serve`, `16K` ctx |
| **Ternary Bonsai 2.5 27B** · `PTQ1_0` + Native MTP | Code / Math / JSON (256 tok) | 90.0 / 98.1 / 95.4 | 76.7 / 84.5 / 87.0 | Conditional `WHILE` Graph, 3/3 AR==MTP exact parity |
| **Qwen3.8-27B CRACK** · `IQ2_M` + FastMTP | Code / Math / JSON (256 tok) | 55.0 / 73.9 / 68.4 | 63.7 / 85.2 / 72.4 | `--mtp-model` sidecar (vs 43.2 AR) |

### 13-model suite vs `llama.cpp b13467` (`pp512 / tg192`)

![13-model decode throughput](docs/benchmarks_decode.svg)

![13-model short-prompt prefill throughput](docs/benchmarks_prefill_kv.svg)

Vulkan runs pin `nv-vk64.json` so the discrete RTX 5070 Ti is selected over the integrated GPU. Missing bars mark unsupported formats or backend memory/architecture limits. Note that `bench-model` launches a fresh process per model, so `Qwen4-35B-A3B` rows reflect cold startup without background `pinned_l2` warmup (see the 4-engine table above for warm serving throughput).

<details>
<summary>Exact 13-model numbers (pp512 / tg192 / NVML peak MiB)</summary>

| Model / weights | FusionRT CUDA | FusionRT Vulkan | llama.cpp `b13467` CUDA | llama.cpp `b13467` Vulkan |
|---|---:|---:|---:|---:|
| Clover-35B-A3B · `AD-IQ3_S/XXS` | 582.77 / 84.16 / 10,715 | OOM | 997.35 / 59.43 / 10,858 | 684.53 / 40.28 / 11,706 |
| Gemma 4 E2B IT · `Q4_K_M` | 15,927.53 / 242.46 / 3,964 | 6,072.86 / 91.21 / 4,017 | 16,000.74 / 222.46 / 2,318 | 12,826.70 / 156.87 / 2,136 |
| Gemma 4 E4B IT · `Q4_K_M` | 6,713.82 / 148.84 / 5,438 | 3,134.79 / 76.22 / 5,492 | 6,315.02 / 121.10 / 3,800 | 6,291.72 / 125.83 / 3,625 |
| Qwen3-0.6B · `Q4_K_M` | 25,959.28 / 509.92 / 1,123 | 13,917.43 / 283.22 / 1,070 | 19,898.85 / 427.82 / 987 | 21,584.28 / 379.14 / 861 |
| Qwen3-0.6B · `Q6_K` | 22,008.44 / 434.04 / 1,237 | 13,159.62 / 286.19 / 1,160 | 18,092.34 / 371.60 / 1,057 | 20,649.12 / 418.57 / 950 |
| Qwen3.5-2B · `Q4_K_M` | 10,613.49 / 287.90 / 1,936 | Unsupported | 9,761.08 / 238.53 / 1,987 | 9,985.13 / 246.29 / 1,883 |
| Qwen3.5-2B · `Q6_K` | 9,310.97 / 279.06 / 2,274 | Unsupported | 8,670.30 / 261.03 / 2,267 | 9,623.73 / 186.15 / 2,157 |
| Qwen3.5-2B · `UD-Q4_K_XL` | 10,655.26 / 293.94 / 2,021 | Unsupported | 10,239.14 / 228.90 / 2,143 | 9,924.78 / 191.61 / 1,938 |
| Qwen3.8-27B CRACK · `IQ2_M` | 971.30 / 43.22 / 10,428 | Unsupported | 941.08 / 37.85 / 9,975 | 920.40 / 29.32 / 9,877 |
| Qwen3VL-4B · `Q4_K_M` | 4,882.57 / 185.39 / 3,165 | Unsupported | 5,986.38 / 159.90 / 3,009 | 4,321.12 / 147.68 / 2,884 |
| Qwen4-35B-A3B · `UD-Q4_K_M` | 154.04 / 50.64 / 10,818 | Unsupported | 376.80 / 39.45 / 11,804 | 243.57 / 22.08 / 11,585 |
| Qwen4-35B-A3B · `NVFP4` | 780.05 / 85.51 / 10,715 | Unsupported | Unsupported | Unsupported |
| Ternary Bonsai 2.5 27B · `PTQ1_0-MTP` | 1,311.43 / 74.61 / 7,432 | Unsupported | Unsupported | Unsupported |

</details>

## Ecosystem

- [inferpeak](https://github.com/losewayy/inferpeak) — Hardware memory-bandwidth and compute profiler generating `device_profile.<backend>.json`.
- [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT) — ComfyUI extension powered by `fusionrt_ops` for GGUF and `NVFP4` diffusion models.
- [webui](webui/README.md) — Precision Instrument desktop console and Go launcher for `fusionrt serve` (`webui/`).
- [kernprobe](https://github.com/losewayy/kernprobe) — Differential logits parity and operator roofline toolkit.

## License

MIT ([LICENSE](LICENSE))
