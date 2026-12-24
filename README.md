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

For Qwen4-35B-A3B, [use a matching DFlash 2 draft with either split GGUF or RadixArk NVFP4 Safetensors](docs/CLI_GUIDE.md#qwen4-35b-a3b-在-blackwell-上使用-dflash-2).

The [mixed NVFP4/FP8 Swift-Qwen4 checkpoint](docs/MODEL_COMPATIBILITY.md#swift-qwen4) loads directly on CUDA using zero-bloat 128B-aligned planar `ChannelFp8` experts across fused Gate+Up+activation / BF16 down-projection Tensor Core prefill, packed-row PLE `PrefetchVirtualMemory` deduplication, hardware FP8 CUDA decode with M=2..8 verify dedup, zero-copy AVX-512/AVX2 CPU cold-expert execution, and L1/L2 caches. Text, vision, tool calls, and RadixArk DFlash 2 (faster than AR on short and 14K contexts) passed; full 256K long-context quality and head-to-head comparisons against original Qwen4 remain unverified. The Qwen4 benchmark numbers below apply to different weights.

See [docs/CLI_GUIDE.md](docs/CLI_GUIDE.md) for speculative decoding (`--dflash2`, `--spec-mtp`, `--mtp-model`), vision (`--mmproj`), placement, and server options. On supported CUDA models, native MTP and DFlash 2 also work after image inputs.

With the [dashboard assets](webui/README.md#build-and-install) installed alongside the binary, open `/dashboard` on the API port to view live requests. `GET /health` reports warmup progress, memory placement, and reasoning controls; `GET /v1/telemetry/stream` streams active request metrics.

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

December 24, 2026 · Windows 11 · RTX 5070 Ti Laptop 12 GB · driver 621.47 · Ryzen 9 8945HX · 32 GB DDR5. Engines ran sequentially on one machine, one request at a time. All rates are measured **tokens/s** without clock normalization. Prefill counts new input tokens. Decode counts generated tokens. Rates exclude loading and offline conversion.

FusionRT [c5cc238](https://github.com/losewayy/fusionrt/commit/c5cc23830355742aa587b5291fba310059a7de40) vs the official Windows releases available at the start of testing: [llama.cpp b13683](https://github.com/ggml-org/llama.cpp/releases/tag/b13683), [Basalt v0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0) and [Strata v0.2.41](https://github.com/Niko1221/Strata/releases/tag/v0.2.41) (q4-lite 0.1.93). The [historical results](https://github.com/losewayy/fusionrt/blob/2ad7e6cb4436dbf4bef43d566fb9e5a1331c5d01/README.md#benchmarks) and [regression reference](docs/BENCHMARK.md) remain pinned to 2ad7e6c. Desktop VRAM use differed between runs, so comparing these tables across dates cannot establish a regression.

### Qwen4-35B-A3B: long prompts and generation

![Prefill and decode throughput across four engines, scaled by row](docs/benchmarks_qwen4_engines.svg)

**Prefill** with a 262,144-token window. Columns show actual input tokens. Each test processes fresh input from a repeated document with minor differences in prefix and slicing.

| Engine / weights | 16,384 | 65,536 | 131,072 | ≈256K |
| --- | ---: | ---: | ---: | ---: |
| FusionRT · RadixArk NVFP4 | 5,042.8 | 6,546.1 | 6,423.0 | 6,136.0 |
| FusionRT · GGUF | 3,678.1 | 4,477.3 | 4,465.9 | 4,206.3 |
| llama.cpp · GGUF | 1,420.9 | 1,488.0 | 1,458.2 | 1,382.3 |
| Basalt · RadixArk pack | 5,693.0 | 7,245.0 | 7,123.0 | 6,730.0 |
| Strata · GGUF | 3,419.5 | 4,534.3 | 4,332.6 | 3,913.5 |
| FusionRT · ThinkingCap NVFP4 | 5,261.1 | 6,519.8 | 6,434.2 | 6,124.1 |

**Decode** on a conversation, a 200-object JSON array and English prose. Window denotes capacity. The prompts contain 38, 98 and 19 tokens respectively. ThinkingCap is a separate fine-tune.

| Engine / weights | Window | Conversation | JSON | Prose |
| --- | ---: | ---: | ---: | ---: |
| FusionRT · RadixArk NVFP4 · DFlash 2 | 256K | 179.3 | 450.5 | 143.0 |
| FusionRT · GGUF · DFlash 2 | 256K | 110.3 | 245.3 | 102.1 |
| llama.cpp · GGUF · DFlash 2 | 256K | 48.5 | 112.4 | 43.2 |
| Basalt · RadixArk pack · DFlash 2 | 256K | 150.9 | 411.4 | 153.4 |
| Strata · GGUF · DFlash 2 | 256K | 102.9 | 239.2 | 104.6 |
| FusionRT · ThinkingCap NVFP4 · DFlash 2 | 256K | 158.4 | 420.7 | 157.4 |
| llama.cpp · GGUF · AR | 16K | 58.4 | 65.7 | 64.0 |
| llama.cpp · GGUF · MTP | 16K | 52.9 | 62.8 | 47.2 |
| llama.cpp · GGUF · DFlash 2 | 16K | 49.3 | 121.1 | 44.1 |

The last prefill column is approximate: 262,143 tokens for FusionRT and llama.cpp, 262,110 for Basalt and 262,108 for Strata. JSON lengths differ even for correct answers. The first RadixArk run stopped at the 8,192-token cap. The completed retry used a 12,288-token cap and generated 10,030 tokens, versus 7,230 for FusionRT GGUF and 7,630 for llama.cpp with the explicit cache. The HTTP responses in the table matched all 200 requested objects. Basalt and Strata report throughput only.

<details>
<summary>Configuration, tuning and comparability</summary>

- FusionRT: direct RadixArk NVFP4, ThinkingCap NVFP4 or split UD-Q4_K_M, NVFP4 KV, CUDA Graphs, elastic VRAM, global expert placement and adaptive DFlash 2. The original and GGUF runs loaded existing expert profiles. ThinkingCap ran without a profile.
- llama.cpp: the same UD-Q4_K_M, one slot, Flash Attention, direct I/O and (at 16K) explicit `--moe-cache-fit --moe-cache-cpu-share 0.95`. The 16K DFlash 2 run used `-ncmoe 32 -b 1024 -ub 1024 -fitt 900`, Q8_0 KV and up to seven draft tokens. The small-batch cache hit rate was 38.6%. AR and native MTP were measured separately since the fastest mode depends on the task.
- llama.cpp at 256K: Q4_0 KV. Prefill used `-ncmoe 32 -b 2048 -ub 2048 -fitt 690` (295 MiB automatic cache). Generation used `-ncmoe 34 -b 1024 -ub 512 --moe-cache-mib 768` with DFlash 2. With automatic cache sizing and `-ub 1024`, no cache fit and rates were 43.6 / 96.2 / 36.7. At 16K, AR used the DFlash placement without a draft. MTP used `-ncmoe 28 -b 2048 -ub 1024` and three draft tokens; automatic sizing left no cache.
- Basalt: converted RadixArk pack, `basalt-bench -r 1`, NVFP4 KV, direct PLE reads and DFlash 2. Strata: converted UD-Q4_K_M trunk, supplied expert profile, direct PLE reads, auto expert cache, INT8 KV, 4,096-token chunks and DFlash 2 with `--spec 7`. With `STRATA_KV_AUTO_RESIDENT=0` and `--kv-grow`, the expert arena fit in RAM (partially pinned). Automatic KV spilling left the arena 0.75 GiB short. The installed drafts did not include a Strata Q8_0 MTP sidecar.
- Conversation and prose used temperature 0.6, top-p 0.95, top-k 20 and allowed 1,200 tokens each. JSON used greedy decoding. Each cell represents one measured run. Output lengths can differ. The two HTTP servers use tokens after the first divided by decode time. Other tools report engine rates. Quantization, KV precision, sampling and preprocessing vary. These results measure the listed configurations and do not score answer quality.

</details>

### FusionRT short tasks: speculative decoding on CUDA

16K window, up to 512 generated tokens. Code implements a C++ ring buffer. Sampled code uses temperature 1.0 and conversation uses 0.6, both with top-p 0.95 and top-k 20.

| Model / draft | Code · greedy | Code · sampled | Conversation · sampled |
| --- | ---: | ---: | ---: |
| RadixArk · DFlash 2 | 180.1 | 181.5 | 145.6 |
| ThinkingCap · DFlash 2 | 175.6 | 168.6 | 147.5 |
| Bonsai 2.5 · MTP | 130.8 | 129.2 | 100.0 |
| Qwen3.8 · FastMTP | 94.3 | 89.2 | 72.6 |

All four drafts proposed tokens. FastMTP fell back to eager execution for some CUDA Graph steps due to low VRAM headroom. The code prompts share a prefix; only decoding is reported here.

Clover Preview, 32K window: 16K prefill / sampled code decode was **2,916.9 / 93.8** for FusionRT and **1,176.4 / 76.5** for llama.cpp (22 CPU MoE layers, 1,800 MiB expert cache). FusionRT block diffusion reached 24.9 on the same code prompt, so the comparison uses AR.

### 14 weight variants: short prompts and sustained generation

Each cell shows **512-token prefill / 192-token decode**, averaged over three repetitions in separate `bench-model` and `llama-bench` processes without an external draft. FusionRT requests CUDA Graphs on CUDA. llama.cpp enables Flash Attention. Vulkan selects the discrete GPU. Short prompts are sensitive to initial weight transfers. This llama-bench build lacks the server's dynamic expert cache controls. See the server tables above for tuned MoE and long-input results.

![Short prefill across 14 weight variants](docs/benchmarks_prefill_kv.svg)

![Decode across 14 weight variants](docs/benchmarks_decode.svg)

<details>
<summary>Exact rates and missing measurements</summary>

| Weights | FusionRT CUDA | llama.cpp CUDA | FusionRT Vulkan | llama.cpp Vulkan |
| --- | ---: | ---: | ---: | ---: |
| Clover 35B A3B · AD-IQ3_S / IQ3_XXS | 448.3 / 81.0 | 854.6 / 68.1 | — | 346.5 / 43.4 |
| Gemma 4 E2B IT · Q4_K_M | 22,926.6 / 253.8 | 21,036.4 / 241.1 | 5,935.7 / 123.2 | 21,707.8 / 241.8 |
| Gemma 4 E4B IT · Q4_K_M | 9,951.0 / 153.6 | 9,298.8 / 133.1 | 3,797.1 / 78.9 | 9,629.0 / 92.4 |
| Qwen3 0.6B · Q4_K_M | 42,652.4 / 751.4 | 30,669.0 / 671.3 | 21,221.7 / 403.9 | 31,464.6 / 637.1 |
| Qwen3 0.6B · Q6_K | 35,359.5 / 635.2 | 28,401.2 / 592.1 | 19,275.6 / 393.2 | 30,161.5 / 564.8 |
| Qwen3.5 2B · Q4_K_M | 16,674.6 / 344.5 | 16,235.2 / 336.9 | 11,055.9 / 223.1 | 16,155.6 / 300.3 |
| Qwen3.5 2B · Q6_K | 13,976.6 / 287.5 | 14,205.6 / 293.7 | 9,769.1 / 203.0 | 14,428.5 / 265.9 |
| Qwen3.5 2B · UD-Q4_K_XL | 16,091.8 / 319.5 | 16,303.0 / 326.2 | 7,288.6 / 154.2 | 15,162.0 / 286.1 |
| Qwen3.8 27B CRACK · IQ2_M | 1,001.8 / 40.5 | 1,272.8 / 38.0 | — | 449.6 / 5.8 |
| Qwen3 VL 4B · Q4_K_M | 7,316.3 / 190.2 | 7,031.1 / 165.7 | — | 6,865.3 / 164.7 |
| Qwen4 35B A3B · UD-Q4_K_M | 157.1 / 88.5 | 378.7 / 47.0 | — | 261.9 / 35.2 |
| Qwen4 35B A3B · RadixArk NVFP4 | 714.2 / 125.1 | — | — | — |
| Qwen4 ThinkingCap · NVFP4 | 677.8 / 133.0 | — | — | — |
| Bonsai 2.5 27B · PTQ1_0 | 1,474.3 / 73.9 | — | 125.0 / 36.1 | — |

An empty cell (—) means no comparable run. llama.cpp used GGUF. For PTQ1_0, both backends put only 100 MiB of weights on the GPU and fell back to CPU tensors, so the one-token probes are excluded. FusionRT Vulkan could not run Qwen4 or DeepStack, lacked memory for Qwen3.8 and timed out on Clover after reducing the batch. llama-bench used 99 GPU layers except Qwen3.8 Vulkan (54). CPU MoE layers for Clover and Qwen4 were 20 and 30 on CUDA, 30 and 30 on Vulkan. Where multiple placements completed, each pair uses the placement with faster decode.

</details>

## Related projects

- [inferpeak](https://github.com/losewayy/inferpeak) — Hardware memory-bandwidth and compute profiler generating `device_profile.<backend>.json`.
- [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT) — ComfyUI extension backed by `fusionrt_ops` for GGUF and `NVFP4` diffusion models.
- [webui](webui/README.md) — Live dashboard served by `fusionrt serve`. No separate server is needed.
- [kernprobe](https://github.com/losewayy/kernprobe) — Differential logits parity and operator roofline tool.

## License

MIT ([LICENSE](LICENSE))
