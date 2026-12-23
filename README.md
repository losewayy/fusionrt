# fusionrt

Single-GPU quantized LLM inference engine in C++20, CUDA, and Vulkan.

English | [简体中文](README.zh-CN.md)

`fusionrt` runs GGUF and Hugging Face Safetensors weights directly on consumer GPUs without converting them into a separate engine format. It is built primarily around running large sparse MoE models, hybrid attention models, and long contexts up to 256K tokens on a 12 GB card.

## Overview

- **Direct weight loading**: Reads upstream GGUF (`Q4_K`, `Q6_K`, `Q8_0`, `IQ*`, `MXFP4`, `PTQ1_0`, `NVFP4`, and more) and Hugging Face `config.json` + Safetensors directories (`FP16`, `BF16`, `FP8`, `NVFP4`, native `MXFP4`) across Dense, MoE, MLA/DSA, and hybrid architectures. See [docs/MODEL_COMPATIBILITY.md](docs/MODEL_COMPATIBILITY.md).
- **Memory & KV management**: Uses demand-grown paged KV caches (`F16`, `Q8_0`, `K8V4`, `K4V4`, `FP8`, `NVFP4`, `TQ3`), temporary VRAM borrowing during prefill, a two-tier Direct-I/O elastic host L2 cache (DMA-pinned slab + separate pageable CPU-L2 tier for cold experts via cold-first multi-pool splitting, both floored by `--ram-reserve-mib`) with L1↔L2 recycling for offloaded MoE experts, and WDDM budget awareness for `--fit` placement on Windows.
- **Decoding & serving**: Includes a CLI (`run`, `chat`, `bench`, `serve`) and an OpenAI/Anthropic compatible HTTP server with continuous batching, prefix caching, DFlash 2, native MTP, FastMTP, vision input, Clover block diffusion, and JSON grammar constraints.
- **Templates & sampling defaults**: Includes a C++20 Jinja2 engine and family fallbacks, reads `generation_config.json` and GGUF `general.sampling.*` metadata when present, and maps standard reasoning-effort parameters to each model's native format.
- **Standalone CUDA library**: `src/cuda/` builds as `fusionrt_ops` (quantized matmul, `NVFP4`, and [non-causal attention](docs/NONCAUSAL_ATTENTION.md)), used directly by [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT).

## Build & usage

Requires CMake 3.24+ and a C++20 compiler. CUDA 12.0+ is required for GPU execution (CUDA 12.8+ for `sm_120` NVFP4 kernels); Vulkan is optional.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Single prompt with automatic layer placement and quantized KV:

```bash
./build/fusionrt run --model /path/to/model.gguf --fit --kv-dtype k8v4 --max-seq 32768 --prompt "Hello" --steps 64
```

For [split GGUF weights](docs/MODEL_COMPATIBILITY.md#split-gguf-weights), keep the shards together and pass the first file to `--model`, for example `model-00001-of-00003.gguf`.

OpenAI / Anthropic compatible server (NVFP4 KV on Blackwell, auto pinned L2 expert cache and model sampling config):

```bash
./build/fusionrt serve --model /path/to/model-dir-or.gguf --kv-dtype nvfp4 --max-seq 262144
```

For Qwen4-35B-A3B, [use a matching DFlash 2 draft with either split GGUF or RadixArk NVFP4 Safetensors](docs/CLI_GUIDE.md#qwen4-35b-a3b-在-blackwell-上使用-dflash-2). The GGUF row in the four-engine benchmark used autoregressive decoding.

The [mixed NVFP4/FP8 Swift-Qwen4 checkpoint](docs/MODEL_COMPATIBILITY.md#swift-qwen4) loads directly on CUDA using zero-bloat 128B-aligned planar `ChannelFp8` experts across fused Gate+Up+activation / BF16 down-projection Tensor Core prefill, packed-row PLE `PrefetchVirtualMemory` deduplication, hardware FP8 CUDA decode with M=2..8 verify dedup, zero-copy AVX-512/AVX2 CPU cold-expert execution, and L1/L2 caches. Text, vision, tool calls, and RadixArk DFlash 2 (faster than AR on short and 14K contexts) passed; full 256K long-context quality and head-to-head comparisons against original Qwen4 remain unverified. The Qwen4 benchmark numbers below apply to different weights.

See [docs/CLI_GUIDE.md](docs/CLI_GUIDE.md) for speculative decoding (`--dflash2`, `--spec-mtp`, `--mtp-model`), vision (`--mmproj`), placement, and server options. On supported CUDA models, native MTP and DFlash 2 also work after image inputs.

If the [webui assets](webui/README.md#dashboard-without-the-launcher) are placed alongside the binary, `/dashboard` serves a live request view on the same port. `GET /health` reports warmup progress, memory placement, and reasoning controls; `GET /v1/telemetry/stream` streams active request metrics.

CUDA `serve --lazy` defers loading weights until the first inference request passes input validation. That request pays the load cost. To release resources between requests, set `--idle-sleep SEC` to keep weights loaded or `--idle-unload SEC` to unload them. Both timers start when the queue becomes idle and default to off. Check `lifecycle` in `GET /health` for `unloaded`, `ready`, or `sleeping`.

A sleeping or unloaded server returns HTTP 200 with `service_ready=false` and can still accept inference requests. If `GET /health` returns HTTP 503 with `lifecycle=fatal_gpu_error`, record `fatal_error` and restart the server. When the stall watchdog (`FUSIONRT_WATCHDOG_S`, default `60` s) detects a hung turn, `GET /health` also returns HTTP 503 with `status="stalled"` and `service_ready=false`. For streaming requests, check the stream for errors even after HTTP 200. Chat and Completions can send `[DONE]` after an error.

`--max-seq` defaults to `4096` (the startup log warns when it is below the model metadata context length). On CUDA models with QSA sparse attention, live `pooled_k` buffers stay outside frontier checkpoints and archive backups are shared across slots to avoid duplicate memory. Vulkan fails fast on CUDA-only flags (KV budgets, CPU thread settings, MoE route tracing, `--fit`) and on `qwen3vl_merger` vision projectors. `inferpeak` `device_profile.v1` profiles with `heuristic_l2_bytes`, `pcie_d2h_latency_us`, `pcie_latency_source`, and `null` optional ceilings load cleanly.

On CUDA, set `--kv-cache-dir` to a private directory to reuse long text prefixes across restarts. Allow idle unload to finish before stopping the server. Resend the full history after restart and check `disk_prefix.hits` and `disk_prefix.restored_tokens` in `GET /health`. In-memory reuse also contributes to the request log’s `cached_tokens`.

To size a text or image request before trimming history, send its body to `POST /v1/messages/count_tokens` or `POST /v1/responses/input_tokens`. Both return `input_tokens` without loading the model. See [input counting](docs/CLI_GUIDE.md#生成前计算输入长度) for cache accounting.

After a disconnect during generation, resend the full prompt. CUDA and Vulkan can reuse a cached text prefix. To continue a partial answer, include the received text in the new input. Check `cached_tokens` and `prefilled_tokens` in `GET /v1/telemetry` for the retry. Failed requests include `failure_phase` and `error_category` so clients can distinguish, for example, an invalid request during preparation from a device fault during decoding. These fields omit exception text.

With `serve --slots 4`, check `scheduler_slots` in `GET /health` for the actual concurrency limit. CUDA requests draw pages from one KV pool as they grow. Under pressure, a later request can pause while an earlier one finishes. A positive `fused_decode_steps` in a request log confirms that the request shared decode work with another request. Vulkan schedules one request at a time. Its cache slots share one pool of 128-token pages sized for a single context. If alternating sessions keep missing, check `kv_pages` against the combined histories. See [batching and prefix reuse](docs/CLI_GUIDE.md#多槽调度与前缀复用).

For an agent that takes successive screenshots, keep earlier images in their original positions. Replacing an image invalidates the prefix from that image onward. CUDA can process a long text continuation separately and let another request advance between prefill chunks.

For `/v1/completions`, read `usage.prompt_tokens_details.cached_tokens` to see how many input tokens were reused. Streaming clients can send `"stream_options":{"include_usage":true}` and read the final usage event with empty `choices` before `[DONE]`.

Check `fusionrt_diagnostics` on the response or the stream event carrying `finish_reason`. A positive `spec_proposed` confirms the draft actually proposed tokens. With `--draft-model`, compare `draft_cached_tokens` and `draft_prefilled_tokens` to see how much prompt work the draft repeated. Vulkan can reuse the target prefix while the external draft still processes the entire prompt. See [request diagnostics](docs/CLI_GUIDE.md#请求级前缀复用) for the timing and DFlash 2 fields.

For repeatable sampling tests, pass `--seed 42` to `run` or put `"seed": 42` in each HTTP request. The seed controls random draws. Adaptive DFlash 2 verification and dynamic MoE placement can still change the output. See [how to compare seeded requests](docs/CLI_GUIDE.md#固定种子复测).

Clover preview GGUF uses autoregressive decoding by default. Add `--block-diffusion` to CUDA `run` or `serve` for block decoding. The CLI reports `diffusion_preview_ms`, `diffusion_sampling_ms` and `diffusion_replay_ms` separately. Keep the decoding mode and sampling settings fixed when comparing timings.

## Benchmarks

These historical numbers use the workloads below. For regression testing, follow the [fixed reference and ABBA protocol](docs/BENCHMARK.md). A 16K context limit for decoding and a 16K prompt in a 256K window are different tests.

Measured on a single RTX 5070 Ti Laptop GPU (12 GB, 140 W performance profile, hybrid display mode), Ryzen 9 8945HX, 32 GB DDR5-5600, Windows 11, driver `621.47`. All runs are single-process with zero prefix cache reuse against `llama.cpp` (`b13467`), `Basalt` (`v0.9.0`), and `Strata` (`0.1.84` / `v0.2.34`).

### Qwen4-35B-A3B (256K context)

![Qwen4-35B-A3B 4-engine benchmark comparison](docs/benchmarks_qwen4_engines.svg)

Each engine ran under its own optimal configuration at 256K context (`--max-seq 262144`) using the same Basalt decode fixtures (`conv` 1.2K tok at `T=0.7`, `struct` 7.2K tok JSON greedy, `prose` 1.2K tok at `T=0.7`):

- **FusionRT**: Loads upstream RadixArk `Qwen4-35B-A3B-NVFP4` (`--kv-dtype nvfp4`, `--dflash2`, warm `pinned_l2`) and split `UD-Q4_K_M` GGUF (`--kv-dtype nvfp4`, pure AR, warm `pinned_l2`) directly from disk (0 s offline conversion).
- **llama.cpp (`b13467`)**: Same `UD-Q4_K_M` GGUF (`-fa 1 -ctk q8_0 -ctv q8_0 -ngl 99 -ncmoe 26..34 -b 2048 -ub 2048`, pure AR; decode from `llama-bench tg192` at `-ncmoe 26`).
- **Basalt (`v0.9.0`, `e013a79b3a`)**: Prepacked 23.9 GiB `NVFP4.basalt` (291 s offline conversion), `--kv nvfp4 --drafter dflash2`, `basalt-bench -r 2` mean.
- **Strata (`q4-lite 0.1.84`, `v0.2.34`)**: Split and repacked `UD-Q4_K_M` + Q4_0 DFlash 2 pack (101 s offline conversion), `qwen4_strp_ranks.bin`, `--ple-io direct --expert-cache auto --kv-grow --prefill 4096 --kv int8 --draft dflash2 --spec 7`.

Because weight formats and quantization paths differ across engines, these numbers reflect each engine's best practical setup rather than iso-precision kernels.

<details>
<summary>Exact Qwen4 256K numbers &amp; peak VRAM / host RSS</summary>

| Engine | Offline Pack | 16K | 64K | 128K | 256K | Conv (1.2K) | Struct (7.2K) | Prose (1.2K) | Peak VRAM MiB | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FusionRT (`NVFP4` + DFlash 2) | 0 s | 6,774.0 | 7,248.6 | 7,094.1 | 6,628.3 | 117.3 | 379.9 | 100.4 | 10,995 | 15,295 |
| FusionRT (`UD-Q4_K_M`, AR) | 0 s | 2,828.5 | 3,834.7 | 4,080.3 | 4,233.9 | 63.7 | 64.2 | 64.7 | 11,035 | 17,364 |
| llama.cpp (`b13467`, `UD-Q4_K_M`, AR) | 0 s | 1,370.5 | 1,435.8 | 1,438.1 | 1,267.1 | 39.5\* | 39.5\* | 39.5\* | 11,804 | 23,802 |
| Basalt (`v0.9.0`, `.basalt` + DFlash 2) | 291 s | 5,766.0 | 6,930.0 | 6,731.0 | 6,380.0 | 118.0 | 379.3 | 141.6 | 10,894 | 18,838 |
| Strata (`0.1.84`, `UD-Q4_K_M` + DFlash 2) | 101 s | 2,680.1 | 2,781.4 | 2,615.0 | 2,322.9 | 89.8 | 215.8 | 89.4 | 10,149 | 19,848 |

\* `llama.cpp b13467` decode is from `llama-bench -p 0 -n 192` at `-ncmoe 26`. Basalt RSS is peak WorkingSet of `basalt.exe`. FusionRT `Struct` ran `358.2 / 401.6 tok/s` across 2 reps (mean `379.9`).

</details>

### Speculative decoding (CUDA)

Stochastic rows use each model's recommended sampling parameters (`T=1.0, top_p=0.95, top_k=20`) with exact target rejection sampling. Setting `top_k=0` removes the candidate count limit and can change both the distribution and runtime. Keep it fixed across comparisons. See [full-vocabulary sampling](docs/CLI_GUIDE.md#全词表采样).

| Model / Speculative Path | Workload | Greedy (tok/s) | Stochastic (tok/s) | Notes |
|---|---|---:|---:|---|
| **Qwen4-35B-A3B** · `NVFP4` + DFlash 2 | Code (512 tok) | 243.5 | 203.3 | Warm `pinned_l2`, `serve`, `16K` ctx |
| **Qwen4-35B-A3B** · `NVFP4` + DFlash 2 | Thinking (512 tok) | 178.7 | 148.5 | Warm `pinned_l2`, `serve`, `16K` ctx |
| **Ternary Bonsai 2.5 27B** · `PTQ1_0` + Native MTP | Code / Math / JSON (256 tok) | 90.0 / 98.1 / 95.4 | 76.7 / 84.5 / 87.0 | Conditional `WHILE` Graph, greedy AR==MTP exact |
| **Qwen3.8-27B CRACK** · `IQ2_M` + FastMTP | Code / Math / JSON (256 tok) | 55.0 / 73.9 / 68.4 | 63.7 / 85.2 / 72.4 | `--mtp-model` sidecar (vs 43.2 AR) |

### 13-model suite vs `llama.cpp b13467` (`pp512 / tg192`)

![13-model decode throughput](docs/benchmarks_decode.svg)

![13-model short-prompt prefill throughput](docs/benchmarks_prefill_kv.svg)

Vulkan runs pin `nv-vk64.json` to select the discrete RTX 5070 Ti over the iGPU. Missing bars indicate unsupported formats or backend limits. Because `bench-model` starts a fresh process per model, `Qwen4-35B-A3B` rows here reflect cold startup without background `pinned_l2` warmup (see the 4-engine table above for warm `serve` numbers).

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

## Related projects

- [inferpeak](https://github.com/losewayy/inferpeak) — Hardware memory-bandwidth and compute profiler generating `device_profile.<backend>.json`.
- [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT) — ComfyUI extension backed by `fusionrt_ops` for GGUF and `NVFP4` diffusion models.
- [webui](webui/README.md) — In-tree desktop UI and Go launcher. The standalone `fusionrt-ui` checkout can differ; record which launcher and assets you tested.
- [kernprobe](https://github.com/losewayy/kernprobe) — Differential logits parity and operator roofline tool.

## License

MIT ([LICENSE](LICENSE))
