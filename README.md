# FusionRT

**English** · [简体中文](README.zh-CN.md)　|　[Quick start](#quick-start) · [Model compatibility](docs/MODEL_COMPATIBILITY.md) · [Benchmarks](#benchmarks) · [CLI guide](docs/CLI_GUIDE.md)

FusionRT runs large language models locally on a single consumer GPU. Load a GGUF file or a Hugging Face Safetensors directory directly, then generate text in a terminal or serve a local API for coding agents and chat clients.

**What if the model is larger than VRAM?** A mixture-of-experts (MoE) model uses only a subset of its experts for each token. On CUDA, FusionRT keeps frequently used experts on the GPU and can store the rest in system RAM. As the conversation grows, it adjusts how much VRAM goes to experts and how much goes to the context cache.

On a laptop with **12 GB of VRAM and 32 GB of RAM**, FusionRT processed a 64K-token prompt at **6,546 tokens/s** with Qwen4-35B-A3B NVFP4. In a separate short-prompt conversation, it generated **179 tokens/s** with DFlash 2. [See test conditions and other engines](#benchmarks).

## Quick start

You'll need CMake 3.24+, a C++20 compiler and a [tested model](docs/MODEL_COMPATIBILITY.md#local-real-checkpoint-validation-status). Choose a backend for your GPU:

| Backend | Build requirements | When to use it |
| --- | --- | --- |
| CUDA | NVIDIA CUDA Toolkit 12.0+; NVFP4 kernels targeting `sm_120` require 12.8+ | Offloading large models, placing individual experts and batching concurrent requests |
| Vulkan | Vulkan SDK with `glslc` | Running compatible models on Vulkan devices. Weights and runtime buffers must fit without CUDA's `--fit` offload. |

### 1. Build

If you already have the source, skip the first two lines and run CMake from the repository root. Check the configure output to confirm that your backend is enabled.

```sh
git clone https://github.com/losewayy/fusionrt.git
cd fusionrt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target fusionrt --parallel
```

The examples use `./build/fusionrt`. On Windows with the Visual Studio multi-config generator, use `.\build\Release\fusionrt.exe` instead.

### 2. Run a model

Replace `model.gguf` with a local file. For [split GGUF](docs/MODEL_COMPATIBILITY.md#split-gguf-weights), keep the shards together and pass the first one. For Safetensors, pass the directory containing the config, tokenizer and weights.

```sh
./build/fusionrt run --model model.gguf --prompt "What is a key-value cache?" --steps 64
```

If both backends are available, CUDA is the default. Append `--backend vulkan` to select Vulkan.

### 3. Connect a chat client or coding agent

Start with just the model path. The server listens on your computer at `127.0.0.1:21493` by default.

```sh
./build/fusionrt serve --model model.gguf
```

**How much context do you need?** The default is 4,096 tokens shared by the input and reply. System instructions, tool descriptions and chat history count toward the limit. If the prompt fills the window, the server returns HTTP 400.

For longer conversations, set `--max-seq` to a size your model and hardware support. For example, to use 32K, start the server with this command instead:

```sh
./build/fusionrt serve --model model.gguf --max-seq 32768
```

If the port is busy, choose a free port with `--port` and update the client URLs.

| Client setting | Value |
| --- | --- |
| OpenAI-compatible base URL | `http://127.0.0.1:21493/v1` |
| Model name | Copy `data[0].id` from the [model list](http://127.0.0.1:21493/v1/models) |
| Anthropic Messages endpoint | `POST http://127.0.0.1:21493/v1/messages` |

Check [server health](http://127.0.0.1:21493/health) for loading progress. To monitor prefill, decode and cache hits, [install the dashboard assets](webui/README.md#build-and-install) and open the [dashboard](http://127.0.0.1:21493/dashboard) on the same port.

<details>
<summary>Example: accelerate Qwen4-35B-A3B generation with DFlash 2 on Blackwell</summary>

This example uses a 256K window and NVFP4 KV. Download a matching draft model. Replace both directory names with local paths and use this command instead of the server command above.

```sh
./build/fusionrt serve --model Qwen4-35B-A3B-NVFP4 --dflash2 RadixArk-Qwen4-35B-A3B-Dflash2 --kv-dtype nvfp4 --max-seq 262144
```

`--kv-dtype` selects the context cache precision and leaves model weights unchanged. A positive `fusionrt_diagnostics.spec_proposed` in a response confirms the draft proposed tokens. [DFlash 2 configuration](docs/CLI_GUIDE.md#qwen4-35b-a3b-with-dflash-2-on-blackwell)

</details>

## Benchmarks

**Qwen4-35B-A3B on an RTX 5070 Ti Laptop (12 GB).** The first four rows measure how fast the engine reads new input. The last three measure generation from short prompts with DFlash 2. The 256K window is a capacity limit; the decode tests start with just 19 to 98 tokens.

![Prefill and decode throughput across four engines, scaled by row](docs/benchmarks_qwen4_engines.svg)

<details>
<summary>Four engines: exact rates, ThinkingCap and test settings</summary>

December 24, 2026 · Windows 11 · RTX 5070 Ti Laptop 12 GB · driver 621.47 · Ryzen 9 8945HX · 32 GB DDR5. Engines ran sequentially on one machine, one request at a time. All rates are measured **tokens/s** without clock normalization. Prefill counts new input tokens. Decode counts generated tokens. Rates exclude loading and offline conversion.

FusionRT [c5cc238](https://github.com/losewayy/fusionrt/commit/c5cc23830355742aa587b5291fba310059a7de40) vs the official Windows releases available at the start of testing: [llama.cpp b13683](https://github.com/ggml-org/llama.cpp/releases/tag/b13683), [Basalt v0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0) and [Strata v0.2.41](https://github.com/Niko1221/Strata/releases/tag/v0.2.41) (q4-lite 0.1.93). The [historical results](https://github.com/losewayy/fusionrt/blob/2ad7e6cb4436dbf4bef43d566fb9e5a1331c5d01/README.md#benchmarks) and [regression reference](docs/BENCHMARK.md) remain pinned to 2ad7e6c. Desktop VRAM use differed between runs, so comparing these tables across dates cannot establish a regression.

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

**Engine settings**

- FusionRT: direct RadixArk NVFP4, ThinkingCap NVFP4 or split UD-Q4_K_M, NVFP4 KV, CUDA Graphs, elastic VRAM, global expert placement and adaptive DFlash 2. The original and GGUF runs loaded existing expert profiles. ThinkingCap ran without a profile.
- llama.cpp: the same UD-Q4_K_M, one slot, Flash Attention, direct I/O and (at 16K) explicit `--moe-cache-fit --moe-cache-cpu-share 0.95`. The 16K DFlash 2 run used `-ncmoe 32 -b 1024 -ub 1024 -fitt 900`, Q8_0 KV and up to seven draft tokens. The small-batch cache hit rate was 38.6%. AR and native MTP were measured separately since the fastest mode depends on the task.
- llama.cpp at 256K: Q4_0 KV. Prefill used `-ncmoe 32 -b 2048 -ub 2048 -fitt 690` (295 MiB automatic cache). Generation used `-ncmoe 34 -b 1024 -ub 512 --moe-cache-mib 768` with DFlash 2. With automatic cache sizing and `-ub 1024`, no cache fit and rates were 43.6 / 96.2 / 36.7. At 16K, AR used the DFlash placement without a draft. MTP used `-ncmoe 28 -b 2048 -ub 1024` and three draft tokens; automatic sizing left no cache.
- Basalt: converted RadixArk pack, `basalt-bench -r 1`, NVFP4 KV, direct PLE reads and DFlash 2. Strata: converted UD-Q4_K_M trunk, supplied expert profile, direct PLE reads, auto expert cache, INT8 KV, 4,096-token chunks and DFlash 2 with `--spec 7`. With `STRATA_KV_AUTO_RESIDENT=0` and `--kv-grow`, the expert arena fit in RAM (partially pinned). Automatic KV spilling left the arena 0.75 GiB short. The installed drafts did not include a Strata Q8_0 MTP sidecar.
- Conversation and prose used temperature 0.6, top-p 0.95, top-k 20 and allowed 1,200 tokens each. JSON used greedy decoding. Each cell represents one measured run. FusionRT also used `--graph --adaptive-draft --dflash2-pin-graph` in this comparison. Output lengths can differ. The two HTTP servers use tokens after the first divided by decode time. Other tools report engine rates. Quantization, KV precision, sampling and preprocessing vary. These results measure the listed configurations and do not score answer quality.

</details>

<details>
<summary>FusionRT short tasks: speculative decoding on CUDA</summary>

16K window, up to 512 generated tokens. Code implements a C++ ring buffer. Sampled code uses temperature 1.0 and conversation uses 0.6, both with top-p 0.95 and top-k 20.

| Model / draft | Code · greedy | Code · sampled | Conversation · sampled |
| --- | ---: | ---: | ---: |
| RadixArk · DFlash 2 | 180.1 | 181.5 | 145.6 |
| ThinkingCap · DFlash 2 | 175.6 | 168.6 | 147.5 |
| Bonsai 2.5 · MTP | 130.8 | 129.2 | 100.0 |
| Qwen3.8 · FastMTP | 94.3 | 89.2 | 72.6 |

All four drafts proposed tokens. FastMTP fell back to eager execution for some CUDA Graph steps due to low VRAM headroom. The code prompts share a prefix; only decoding is reported here.

Clover Preview, 32K window: 16K prefill / sampled code decode was **2,916.9 / 93.8** for FusionRT and **1,176.4 / 76.5** for llama.cpp (22 CPU MoE layers, 1,800 MiB expert cache). FusionRT block diffusion reached 24.9 on the same code prompt, so the comparison uses AR.

</details>

<details>
<summary>14 weight variants: short prompts and sustained generation</summary>

Each cell shows **512-token prefill / 192-token decode**, averaged over three repetitions in separate `bench-model` and `llama-bench` processes without an external draft. FusionRT requests CUDA Graphs on CUDA. llama.cpp enables Flash Attention. Vulkan selects the discrete GPU. Short prompts are sensitive to initial weight transfers. This llama-bench build lacks the server's dynamic expert cache controls. See the server tables above for tuned MoE and long-input results.

![Short prefill across 14 weight variants](docs/benchmarks_prefill_kv.svg)

![Decode across 14 weight variants](docs/benchmarks_decode.svg)

**Exact rates and missing measurements**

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

## Documentation

- [Model support by backend and weight format](docs/MODEL_COMPATIBILITY.md)
- [CLI flags, memory placement, vision and speculative decoding](docs/CLI_GUIDE.md)
- [Tool calls and multi-turn conversations](docs/CLI_GUIDE.md#multi-turn-responses)
- [Concurrent requests and prefix caching](docs/CLI_GUIDE.md#multi-slot-scheduling-and-prefix-reuse)
- [Health checks and streaming errors](docs/CLI_GUIDE.md#health-checks-and-streaming-errors)
- [Measuring cache reuse and draft acceptance](docs/CLI_GUIDE.md#request-level-prefix-reuse)
- [Non-causal attention in the standalone CUDA library](docs/NONCAUSAL_ATTENTION.md)
- [Reproducing performance comparisons](docs/BENCHMARK.md)

## Related projects

- [inferpeak](https://github.com/losewayy/inferpeak): Hardware memory-bandwidth and compute profiler generating `device_profile.<backend>.json`.
- [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT): ComfyUI extension backed by `fusionrt_ops` for GGUF and `NVFP4` diffusion models.
- [kernprobe](https://github.com/losewayy/kernprobe): Differential logits parity and operator roofline tool.

## License

MIT ([LICENSE](LICENSE))
