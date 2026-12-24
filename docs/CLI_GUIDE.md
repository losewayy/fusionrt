# FusionRT CLI and automatic scheduling

**English** | [简体中文](CLI_GUIDE.zh-CN.md)

## Defaults and when they apply

A basic server needs only the model path. Substitute the path to your local weights:

```bash
fusionrt serve --model /path/to/model.gguf
```

Without a preset or explicit overrides, the server listens only on `127.0.0.1:21493` and uses a 4,096-token window, even if the model advertises a larger context. Input (including templates, system instructions, history and tool definitions) shares the window with the generated reply. Input that fills the window returns HTTP 400 (`context_length_exceeded`). Choose `--max-seq` for your model and hardware, leaving room for a reply. If the port is busy, specify a free one with `--port` and update the client URL.

For standard split GGUF, keep all shards in one directory with their original filenames. Pass the first shard to `--model`, e.g. `model-00001-of-00003.gguf`. No merge is necessary. Even if the first shard contains only metadata, `fusionrt inspect --model` counts tensors and parameters across all shards.

FusionRT selects defaults based on hardware, weights and available resources. Use the following options to override them.

| Feature | Default behavior | Disable or override |
|---|---|---|
| **Device profile (`--profile`)** | Check `FUSIONRT_DEVICE_PROFILE` first. If unset, search the working directory, executable directory and `~/.fusionrt/` in order. In each directory prefer `device_profile.cuda.json` or `device_profile.vulkan.json` for the selected backend, then `device_profile.json`. CUDA matches the UUID and logs the reason for an auto-discovered mismatch. | `--profile FILE` requires a matching file. `--no-profile` disables the environment variable and discovery. |
| **CUDA Graphs** | Follow the device profile. With `--fit`, eligible GPU-resident layer prefixes can replay. Unavailable on Vulkan. | `--graph` / `--no-graph` |
| **Elastic VRAM (`--elastic-vram`)** | On. CUDA lets hot experts borrow free memory, reclaiming mapped pages as KV and sparse attention indices grow. On WDDM both ordinary decoding and speculative verification check memory pressure. Vulkan can pause or resume dynamic expert cache admission based on available VRAM. | `--no-elastic-vram` |
| **KV cache precision (`--kv-dtype`)** | `auto` selects the format at load time. Prefix reuse depends on history and recoverable state. Cancellation clears the slot history if the checkpoint cannot be restored. CUDA also supports `nvfp4` (native 4-bit on Blackwell) and `tq3`. | `--kv-dtype f16\|bf16\|fp8\|q8_0\|k8v4\|k4v4\|nvfp4\|tq3\|f32` |
| **Elastic host L2 (`--pin-l2`)** | `auto` for hybrid CUDA MoE. Cold experts use DMA-accessible pinned memory first, then pageable RAM. The read-only expert pool evicts entries under pressure and tries to refill during subsequent requests or decoding. | `--pin-l2 GiB`, `--pin-l2 0`, `--no-pin-l2` or `--ram-reserve-mib MiB` |
| **MoE popularity profile (`--moe-fprof`)** | Look beside the weights for `<model-name>.fprof` or in `~/.fusionrt/fprof/<model-name>.fprof`. If neither exists, reorder resident experts by usage during the first prefill. | `--moe-fprof FILE`, `--save-moe-fprof FILE` or `--no-moe-fprof` |
| **Automatic layer offload (`--fit`)** | On for CUDA only. When the model fits, CUDA Graphs stay active with no offload overhead. Otherwise, stream overflow layers from RAM. | `--no-fit` rejects models that exceed VRAM. |
| **Physical core affinity for hybrid MoE** | `auto` spreads CPU cold experts over physical cores to reduce sibling thread contention. Fully GPU-resident models start no CPU pool. | `--cpu-affinity none` or `--threads N` |
| **Sampling and chat templates** | Read `generation_config.json` or GGUF `general.sampling.*` metadata and the embedded Jinja2 or model-family template. Use the model's recommended defaults when the client omits parameters. | `--temp` / `--top-p` / `--top-k` / `--chat-template` / `--chat-template-file` |
| **Native MTP / FastMTP** | Off. For built-in MTP / NextN weights, use `--spec-mtp`. CUDA 12.4+ automatically supports device-side early exit via conditional `WHILE` graphs. Supply external FastMTP weights with `--mtp-model GGUF`. | `--draft-tokens N` fixes depth, `--draft-tokens auto` adapts it, `--mtp-draft-head auto\|native\|q4` |
| **Vision projector (`--mmproj`)** | `serve` without block diffusion, `run --image` and `inspect --device-memory` scan adjacent `mmproj*.gguf` files for a matching model identity and output width. CUDA can also use a supported vision encoder embedded in the model. | `--mmproj PATH` selects a vision source; `--no-mmproj` disables it. |
| **IR fusion and shared KV tail pruning** | Both enabled (`row-prune=last`). | `--unfused` / `FUSIONRT_PREFILL_ROW_PRUNE=off` |

Each automatically selected device profile or companion `mmproj` gets an `auto-config:` entry in the startup log.

### Qwen4-35B-A3B with DFlash 2 on Blackwell

On CUDA, both split `UD-Q4_K_M` GGUF and RadixArk NVFP4 Safetensors can use a matching DFlash 2 draft directory directly. Replace the paths and choose the command for your weights. The context size and KV format below were tested on an RTX 5070 Ti Laptop GPU with 12 GB of VRAM.

```sh
fusionrt serve --model /models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --kv-dtype nvfp4 --max-seq 262144 --dflash2 /models/RadixArk-Qwen4-35B-A3B-Dflash2
fusionrt serve --model /models/Qwen4-35B-A3B-NVFP4 --kv-dtype nvfp4 --max-seq 262144 --dflash2 /models/RadixArk-Qwen4-35B-A3B-Dflash2
```

* Replace `--spec-ngram 7` with `--dflash2 DIR`. N-gram speculation also works on its own without draft weights.
* Check that `/health` reports `speculative_mode` as `dflash2`. Inspect `fusionrt_diagnostics.speculative_active`, `spec_proposed` and `spec_accepted` on each request for actual verification and acceptance.
* Check `warmup_state` in `/health` for the current state. To compare first and warm requests, use each request's `warmup_at_start`. With lazy loading, `/v1/telemetry/stream` emits `lifecycle` when the model loads, sleeps or unloads, even without completed requests. The dashboard uses those events to update memory usage.

### Swift-Qwen4 mixed quantization

The following command uses autoregressive decoding. Append `--dflash2 /models/RadixArk-Qwen4-35B-A3B-Dflash2` for speculation. Point to the original directory containing the configuration, tokenizer and all shards. `--kv-dtype nvfp4` sets only the KV cache format. Experts keep their NVFP4 or FP8 weights. FP8 experts use the same 128-byte-aligned planar `ChannelFp8` layout without expansion on CPU, CUDA Tensor Cores and in both cache levels, with elastic two-tier host L2 and L1↔L2 swap reclamation.

```sh
fusionrt serve --model /models/Swift-Qwen4-35B-A3B-mixed-NVFP4-FP8-PLE-NVFP4 --kv-dtype nvfp4 --max-seq 262144
```

This configuration was tested on an RTX 5070 Ti Laptop GPU with 12 GB of VRAM. The path uses fused planar `ChannelFp8` gate/up/activation and BF16 down-projection Tensor Core prefill, deduplicated compact-row PLE prefetch via `PrefetchVirtualMemory` and hardware FP8 decoding. Basic text, vision, tool calls and [multi-turn cache replay](#multi-turn-agent-cache-regression) passed. RadixArk DFlash 2 outperformed autoregressive decoding on short and 14K contexts. Quality at a full 256K and comparisons with original Qwen4 on long tasks remain unverified. See [weight layout and limitations](MODEL_COMPATIBILITY.md#swift-qwen4).

---

## Option reference

### 1. Basic options and server endpoints

| Option | Default | Purpose | Limits and notes |
|---|---|---|---|
| `--model PATH` | Required | Main model (`.gguf` or Safetensors directory) | |
| `--backend cuda\|vulkan` | `cuda` when compiled in | Compute backend | Vulkan does not support `--fit`, `--cpu-affinity`, `--threads`, byte-based KV budgets or `--block-diffusion`. |
| `--vk-device N` | `0` | Vulkan device index | `--backend vulkan` only |
| `--host` / `--port` | `127.0.0.1` / `21493` | Bind address and port for `serve` | |
| `--dashboard-port` | No extra listener | Run a read-only dashboard on a separate loopback port with `serve`. | Install `dashboard/` and choose a free port distinct from the API port. |
| `--preset NAME` / `--preset-file PATH` | Off | Prepend arguments from `presets.json` to the command line. | Search `FUSIONRT_PRESETS_FILE`, `./presets.json`, the executable directory and `~/.fusionrt/presets.json` in order. Later arguments override the preset. List presets with `fusionrt presets`. |
| `--max-seq N` | `4096` | Per-sequence context limit | Startup warns if below the model's `context_length`. For 32K/256K, increase as needed and use compressed KV. |
| `--slots N` | `1` | Requested slot count | CUDA can schedule concurrent requests. Vulkan caches several prefixes. Multiple slots do not automatically enable single-slot `--spec-mtp`. |

On Vulkan, `GET /health` reports prefix cache slots in `slots` and concurrent requests in `scheduler_slots` (currently 1). `kv_dtype_requested` records the startup setting; `kv_dtype` shows the format selected at load time. Memory pressure and session resets leave the allocated layout unchanged for both automatic and explicit settings. `kv_pages` counts physical pages. `kv_bytes` and `kv_reserved_bytes` both measure the fixed KV pool in bytes, counting shared layers once. `ssm_bytes` includes recurrent state, rollback buffers and per-slot checkpoints.

#### Multi-slot scheduling and prefix reuse

After starting `serve --slots 4`, check the effective configuration with `GET /health`.

| Question | What to check |
|---|---|
| Can multiple requests advance concurrently? | `scheduler_slots` counts scheduling slots. With more than one, `continuous_batching` is true. CUDA schedules serially during speculation, block diffusion or MoE route tracing. |
| Which requests decoded together? | `fused_decode_enabled` indicates the loaded model supports fusion and the server enabled it. It is false before lazy loading. A positive `fusionrt_diagnostics.fused_decode_steps` in the response or the corresponding field of a completed request in `/v1/telemetry` confirms participation. The count may be zero with one ready request, image input or GDN layers. |
| How much did a retry reuse? | Compare `cached_tokens`, `prefilled_tokens` and `first_token_ms` across attempts. CUDA weighs prefill savings against host or disk reads among recoverable prefixes. Without MTP it prefers checkpoints with final logits for the complete prompt. Standard attention retains one logit row per slot for the latest prompt and can recompute the final token if needed. |

For example, `cached_tokens == prompt_tokens` and `prefilled_tokens == 0` on a repeated prompt indicate no new prefill. Restoring state may still take time. The completed request then omits `prefill_tok_s`. Fixed costs dominate the rate for very short additions. Compare time to first token for identical histories and additions.

CUDA slots share one KV pool. `--max-seq` limits each conversation; `--kv-vram-mb` limits the pool's VRAM. With an automatic budget and fully resident weights, remaining VRAM can increase capacity up to one full context per slot. The startup log gives the ceiling in `pool_budget_bytes`. Allocation is on demand. In `/health`, `kv_vram_budget_bytes` and `kv_reserved_bytes` show the current budget and allocation. A zero budget means no separate limit or a model that has yet to load.

Requests need not reserve full contexts. CUDA adds pages during generation. Under pressure, earlier requests take priority and later ones may pause. The engine reserves backing pages for states it cannot recompute. It can replay text from existing tokens without resampling or resending output. Concurrent requests may advance in turns. Check `fused_decode_steps` to confirm shared decode work.

Switching conversations can require moving pages back to VRAM even with a complete prompt hit. `host_kv_pages` and `nvme_kv_pages` show current counts. Compare `kv_page_ins` and `kv_page_outs` across two `/health` snapshots of the same pool. These counters accumulate successful physical page transfers into and out of VRAM. Evicting a shared page counts once; a two-way swap counts once in each direction. Pool release resets them. Persistent prefix imports do not count.

For recurrent CUDA models, reuse after editing an earlier prompt depends on retained checkpoints. The engine balances recent and older history. QSA sparse indices keep `pooled_k` in live buffers outside frontier checkpoints and share archive backups to save memory. With automatic budgets, required checkpoints use remaining pageable RAM and can borrow spare host KV capacity. When other requests need those pages the engine may release unshared older checkpoints. Less space can mean more recomputation after rollback.

Vulkan slots share one context's worth of KV pages, 128 tokens each. Increasing `--slots` only increases the number of trackable conversations. If alternating retries keep missing, check `kv_pages` in `/health`. For unrelated conversations, divide each cached history length (including generation) by 128, round up separately and sum. Count shared full prefix pages once.

For example, four unrelated 719-token prompts with 16 generated tokens each take six pages apiece, 24 total. `--max-seq 2048` provides only 16 pages, so cycling through all four may require prefill every time. Where VRAM and context allow, `--max-seq 4096` provides 32 pages and can retain all four histories.

When retrying identical text on Vulkan, the original slot has priority and new output replaces the old answer. Send the full history to continue from the prior answer. Use `prefilled_tokens` in the log to interpret recomputation:

| Retry condition | Prefill behavior |
|---|---|
| Complete prompt retained, still using ordinary greedy decoding | Reuse the preferred token ID with zero recomputation. |
| Complete prompt retained, random sampling or JSON constraints | Store up to one raw score row per slot on the host (vocabulary size × 4 bytes). On a hit, resample or apply current constraints. Even a new seed may require zero recomputation. |
| Switching between ordinary greedy and modes requiring raw scores | Records are incompatible. Recompute the final row even for identical prompt tokens. |
| GDN state or native MTP | Neither final-row optimization applies. GDN needs a matching checkpoint and may recompute multiple tokens. |

In CUDA fused decoding, each request has independent sampling history and RNG state. CPU sampling rows within one batch, such as full-vocabulary sampling with `top_k=0`, can run in parallel. GPU Top-K and JSON-constrained rows use separate paths.

For concurrent throughput, divide total tokens generated by elapsed time from the first request sent to the last complete response received. Per-request `decode_ms` intervals overlap. Fix inputs, sampling and request order. Record the effective KV format, prefix hit length and fused steps. A change in prefix hits can change prefill batch width. Later output can differ even with the same seed or greedy decoding.

#### Repeating a test with a fixed seed

`run`, `chat` and `bench-real` accept `--seed 42`. For `serve` pass `"seed": 42` in each request body instead of at startup. Omitting `seed` or sending `null` gives the request a fresh seed.

`bench-real` defaults to greedy decoding (`--temp 0 --top-k 1`). For stochastic tests specify both temperature and candidate range. For example, to reproduce Qwen4-35B-A3B NVFP4 generation settings use `--temp 1 --top-k 20 --top-p 0.95 --seed 42`. Changing temperature alone leaves just one candidate.

Scheduling and compute paths can affect output with a fixed seed. Hold weights, input token IDs, sampling, output length and request order constant. Record cold starts and prefix hits separately.

When changing external displays on a laptop, check actual placement at each startup. A desktop on a discrete GPU consumes VRAM. For dense CUDA models inspect `placement.gpu_resident_layers`, `total_layers` and `host_streamed_weight_bytes` in `/health`. With 25 of 52 layers resident, for example, forward passes stream the other 27 layers in batches. For MoE record `gpu_resident_experts` and pinned cache warmup too. Group results by display configuration and placement to avoid crediting a version change for extra resident layers.

Measure the first long request after readiness, consecutive long requests and a long request following extended decoding separately. Times can differ even with no prefix hits. Compare `prefill_ms` for identical inputs, then time to the first nonempty chunk and first visible answer text at the client. Record actual lengths and report early completions separately.

[bench_regression_suite.py](../scripts/bench_regression_suite.py) provides a quick screen. A paired `PASS` cannot replace [serial ABBA against the fixed reference](BENCHMARK.md). Run the reference with `--output base.json`, then the candidate with `--compare base.json --output candidate.json`. Pass `--bin` and the same `--models-root` both times. Keep model files, filters and `--quick` identical. Regenerate old reports missing `args` with the reference binary. The script only compares selected cases. Check both case lists and actual placement.

- `bench-model` compares median `pp` and `tg` throughput separately. Quick mode skips 28K and 64K. Test 256K sessions separately.
- `bench-real` compares first-prefill throughput for each input and mean warm decode throughput across cases. Check `runs` in the JSON for actual input and output lengths.
- To diagnose CUDA MoE waits, set `FUSIONRT_MOE_WAIT_PROFILE=1` and inspect `MoE async wait` after normal shutdown releases the expert pool. Single-row and multi-row counters accumulate nanoseconds of GPU waits for asynchronous experts across layers. They include scheduling and compute waits and cannot isolate disk or PCIe time. Unset the variable for formal timing.

- **DFlash 2** selects verification width using measured timings and other signals. Changes can reorder proposals and random draws. Try `--no-adaptive-draft` to fix width while preserving sampling parameters. Compare `spec_proposed`, `spec_accepted` and output text. Different text alone does not demonstrate sampling bias.
- **Dynamic MoE** can give numerically different expert results on CPU and GPU even without speculation. Compare two ordinary decode runs before testing speculation. If they already diverge, [compare hot and cold logits](MODEL_COMPATIBILITY.md#3-check-cuda-moe-placement) on identical input token IDs.

#### Retrying after a disconnect

Resend the complete prompt after a client disconnect during generation. Include any partial answer you want to continue. Cache hits reduce prefill work; generation still uses the current request settings.

- CUDA tries to roll back to a recoverable prompt prefix. Recurrent models need complete checkpoints.
- Vulkan paged caching can retain a fully prefilled text prompt and drop cancelled generation. GDN models roll back to the prefill checkpoint. For example, a hit on 2,304 of 2,428 prompt tokens leaves 124 to recompute. Do not rely on this for mid-prefill cancellation or image requests.

Check `recent` in `GET /v1/telemetry` for `phase` set to `cancelled` on the original request, then check `cached_tokens` and `prefilled_tokens` on the retry. The original may show `completed` if generation finished before disconnection.

Set `FUSIONRT_TRACE_PREFIX=1` before startup to trace CUDA prefix selection. `longest_common` is the longest common prefix among evaluated candidates, `selected_common` the chosen candidate's common prefix and `restored` the actual reuse. If a long match restores little, check `CUDA checkpoint` logs for host budget eviction, rolling prompt replacement or per-slot limits. Logs include lengths, source flags and reasons only, never token contents. Evicted history is excluded.

In `active` during `phase=prefill`, `prefill_progress` measures progress on the new portion of this prompt. With `prefill_partial=true` it includes completed layers of the current chunk. `prefilled_tokens` may still be zero with positive progress. The percentage does not predict reusable tokens on retry.

CUDA layer-wise prefill of long Qwen4 prompts checks cancellation at layer boundaries. Submitted GPU work must complete and borrowed expert VRAM must be restored. In a 4,155-token example, disconnecting at about 2.48% required a full retry. Disconnecting after the first generated chunks reused all 4,155 tokens. Both runs used Qwen4-35B-A3B NVFP4 with DFlash 2. Actual reuse depends on retained checkpoints.

#### Full-vocabulary sampling

With positive temperature, `--top-k 0` in the CLI or `"top_k": 0` in a request removes the candidate limit. Omission may leave a model or service limit in effect. `top_p` and `min_p` still apply. With `top_k=20`, for example, `top_p` computes its threshold over the top 20 candidates' total weight. With `top_k=0` the threshold uses all eligible tokens.

For effective parameters check `fusionrt_diagnostics.sampling` in Chat, Responses and Messages. For `/v1/completions` check the request's `sampling` field in `/v1/telemetry/stream`.

The shared CPU sampler groups scores into ranges, then sorts by descending raw score and ascending token ID for ties. Grouping drops no candidates. Each full-vocabulary row sorted in parallel needs temporary host memory. For 262,144 eligible candidates on 64-bit Windows, candidate copies take about 4 MiB and group offsets about 108 KiB. Account for simultaneous requests and speculative verification rows when estimating peak usage.

#### Multi-turn Responses

For `/v1/responses` and `/v1/responses/input_tokens`, place retained messages, tool calls and results in `input` in order, then append the current question. Clients using hosted templates must expand them first and pass instructions and messages in `instructions` and `input` respectively. Local KV can only reuse prefixes present in the request.

The server cannot retrieve external conversations, prior responses or hosted templates by ID. Any value other than `null` for `conversation`, `previous_response_id` or `prompt` returns HTTP 400 on either endpoint before inference. Omit the fields or pass `null` explicitly.

#### Counting input before generation

Send text or multimodal requests to `POST /v1/messages/count_tokens` or `POST /v1/responses/input_tokens` and read the top-level `input_tokens`. Use the same system prompt, history, tool definitions and reasoning settings as generation. The local template and tokenizer count the complete prompt even beyond the current window, so the client can decide how much history to trim.

Counting bypasses the inference queue and does not load or wake the model. With a vision encoder configured, CPU image decoding uses generation resize and merge rules to count image and boundary tokens, including preset images. Images without an encoder return 400. Counts include reusable prefixes. Compare against `usage.input_tokens` in Responses; in Messages add `usage.cache_read_input_tokens` to the input count.

#### Detecting truncated output

Both streamed and non-streamed responses retain completed tool calls when later text or reasoning reaches the output limit. `/v1/chat/completions` returns `finish_reason` set to `length`; `/v1/messages` returns `stop_reason` set to `max_tokens`. If the last block is a complete tool call, these fields instead read `tool_calls` and `tool_use` respectively.

When `/v1/responses` hits the limit during text or reasoning, `status` on both the response and final item is `incomplete` and `incomplete_details.reason` is `max_output_tokens`. On `response.output_item.done`, streaming clients must also check `item.status`. This event marks the end of deltas for that item. Earlier complete calls stay `completed`; truncated arguments survive only as text.

When replaying calls, Chat `tool_calls[].function.arguments` and Responses `function_call.arguments` accept a JSON object or a string encoding it. Retain Chat `id` or Responses `call_id` to match results. The server still returns `arguments` as a string.

#### Ordering parallel tool results

Send parallel results in completion order, each with the matching call ID even for repeated calls to one tool. Native templates order consecutive results by call order, keeping images and errors with the corresponding result. IDs preserve ordering across reasoning summaries and assistant messages. Reordering never crosses user text. Custom Jinja templates receive the original message order and call IDs.

In Responses streams, concatenate `response.function_call_arguments.delta` by `item_id`, which matches the output item's `id`. Return the result using `call_id`. Reasoning items also consume `output_index`, so the first function may start at index 1. If you only need complete arguments, wait for `response.completed` and read `response.output` to avoid executing both deltas and final results.

This Python example extracts two `lookup` calls from a completed response and simulates reverse completion with local data. `request` is the original request with array `input`. `response` is the completion event's `response` object. Send `followup` to `/v1/responses` to continue.

```python
import json

codes = {"Paris": "COBALT-731", "Tokyo": "JADE-572"}
results = []
for item in reversed(response["output"]):
    if item["type"] != "function_call":
        continue
    if item["status"] != "completed" or item["name"] != "lookup":
        raise ValueError("Unexpected tool call")
    city = json.loads(item["arguments"])["city"]
    results.append({"type": "function_call_output",
                    "call_id": item["call_id"], "output": codes[city]})

followup = {**request, "tool_choice": "auto",
            "input": request["input"] + response["output"] + results}
```

#### Tool names and aliases

Chat and Responses can restrict functions for this turn with `tool_choice`. Declare functions in `tools`, then pass the appropriate object:

- Chat: `{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[{"type":"function","function":{"name":"lookup"}}]}}`.
- Responses: `{"type":"allowed_tools","mode":"required","tools":[{"type":"function","name":"lookup"}]}`.

`auto` permits a direct answer; `required` requires at least one allowed function. Only listed declarations reach the template. Output must match a function name exactly. Changing the list may affect prefix reuse. Undeclared names, non-function tools and empty required lists return 400.

Without `allowed_tools` the parser first checks exact names among all declared tools, then attempts unique alias recovery. For example, with `mcp__fs__edit` and `mcp_fs_edit` both declared, `mcp.fs.edit` is ambiguous and cannot become a tool call. Even if `tool_choice` selects the former, the latter's arguments cannot be redirected to it.

#### Forced calls and stop strings

When a tool is mandatory or named, natural termination or a stop string before the first valid call completes returns HTTP 500 for non-streaming and an error event for an open stream. Check streaming errors to avoid executing incomplete arguments. Token limits still use each protocol's length reporting.

Qwen4 disables reasoning for a turn when `tool_choice` requires a tool or specifies a function. In `fusionrt_diagnostics.reasoning`, even with `requested_effort` set to `high`, `effective_effort` may be `off` with `source` set to `forced_tool`. After tool results, use `auto` on the next turn to allow direct answers. Changes to reasoning settings or tool prefixes can cause zero hits despite full history. Check `usage.input_tokens_details.cached_tokens` for actual Responses reuse.

#### At most one call per turn

By default a model can propose multiple calls per turn. For serial execution set `"parallel_tool_calls": false` on `/v1/chat/completions` or `/v1/responses`. For `/v1/messages` use `"tool_choice": {"type": "auto", "disable_parallel_tool_use": true}`.

Streaming and non-streaming responses return only the first successfully parsed call. Auto mode may answer directly. Execute the tool and send the call ID and result with the next request. This constraint applies only to the current output; parallel calls in history are preserved.

### 2. Device profiles, VRAM and KV scheduling

| Option | Default | Purpose | Notes |
|---|---|---|---|
| `--profile FILE` / `--no-profile` | Auto-detect | Load a hardware profile from `inferpeak` with measured GPU, CPU and PCIe bandwidth and a graph recommendation. | Export with `inferpeak --backend cuda --device 0 --calibrate --profile-dir ~/.fusionrt` (create the directory first). `device_profile.v1` supports `heuristic_l2_bytes` with `l2_size_bytes` as a fallback, `pcie_d2h_latency_us`, `pcie_latency_source` and nullable optional limits. |
| `--graph` / `--no-graph` | Auto | Force CUDA Graph on or off. | Streaming `--fit` only replays eligible resident prefixes. Vulkan does not support this option. |
| `--elastic-vram` / `--no-elastic-vram` | On | CUDA allocates spare VRAM across expert pools based on mapped pages. On WDDM it checks headroom at request boundaries, on the first decode step, when entering a new KV page and before graph capture. When WDDM demotes local memory, FusionRT releases space held by experts with host copies first and avoids immediately reclaiming it. | Turning this off keeps a conservative WDDM reserve and disables feedback from demotions. |
| `--kv-dtype` | `auto` | KV cache format: `auto`, `f32`, `f16`, `bf16`, `fp8`, `q8_0`, `k8v4` or `k4v4`. CUDA also supports `nvfp4` and `tq3`. | Fixed at load time. For a 256K context on Blackwell, use `nvfp4`. For other GPUs, try `q8_0` or `k8v4`. |
| `--fit` / `--no-fit` | On (CUDA) | Stream layers automatically when a dense model exceeds available VRAM. | No streaming uploads if the model fits. Streaming uses asynchronous double-buffered prefetch when the budget allows, otherwise a single buffer. |
| `--kv-vram-mb` / `--host-kv-mb` | Auto (CUDA `serve`) | Set the GPU KV pool and host KV paging budgets in MiB. | Omit `--host-kv-mb` to plan host capacity based on weight loading, available RAM, reserves, context length and pinning headroom. Recurrent state is allocated as snapshots require it. Essential snapshots may borrow unused automatic KV capacity. An explicit value fixes the host budget. `--host-kv-mb 0` disables host KV paging but leaves prefix caching enabled. |
| `--nvme-kv-dir PATH` / `--nvme-kv-gb GiB` | No directory / automatic budget (CUDA) | Set the directory and whole-GiB budget for runtime KV paging. Set the budget to 0 to disable NVMe paging for this pool. | A directory alone does not guarantee paging. Check `nvme_kv_budget_bytes`, `nvme_kv_bytes` and page counts in `/health`. Use `--kv-cache-dir` separately to reuse text prefixes across restarts. |
| `--gdn-state-dtype` | `fp32` | GDN recurrent state storage: `fp32` or `bf16`. | CUDA only. `bf16` halves state memory per slot, doubling the savings with two slots. Recurrence still accumulates in FP32, rounding once to nearest even on writeback. BF16 state uses per-token prefill and disables the chunked fast path and r1 register path. It is incompatible with `--block-diffusion`. Check long-context quality with `kernprobe quality-diff` before enabling it. |

#### Load on demand and release memory when idle (CUDA serve)

```sh
fusionrt serve --model ./model.gguf --lazy --idle-sleep 60 --idle-unload 300
```

`--lazy` reads model metadata at startup and loads weights on the first inference request that passes input parsing. `GET /health`, invalid JSON and empty message lists do not wake the model. Memory allocations at load time determine the usable context length, so even an oversized request can trigger a load.

In this example, the model sleeps after 60 seconds with an idle queue and unloads after 300 seconds of total idle time. Both timers default to 0 (off) and work independently. If the unload timeout is shorter than or equal to the sleep timeout, the server unloads directly. Idle timers never interrupt generation.

| `lifecycle` in `GET /health` | `loaded` | `sleeping` | Next inference request |
|---|---|---|---|
| `unloaded` | false | false | Load weights |
| `sleeping` | true | true | Wake the loaded model |
| `ready` | true | false | Use the current model |

#### Health checks and streaming errors

Check both the HTTP status and `lifecycle` in `GET /health`. Restarting the server solely because `service_ready=false` interrupts normal on-demand loading.

| Observation | Client action |
|---|---|
| HTTP 200, `unloaded` or `sleeping` | Send an inference request. With `--lazy`, polling until `ready` cannot trigger the first load. |
| HTTP 200, `ready` | Send requests normally. Even with `warmup_state=warming`, inference can run while the pinned cache warms in the background. |
| HTTP 503, `fatal_gpu_error` | Stop sending inference requests to this process, record `fatal_error` and restart the server. The triggering request retains its original error. New requests, queued requests and other active non-streaming requests return 503. Other streams already in progress report the error over SSE. |

A full queue can also cause a 503 on inference. Check `/health` first. If `stalled=true`, `GET /health` returns HTTP 503 (`status="stalled"`, `service_ready=false`). Use `stall_phase`, `stall_detail` and `stall_seconds` to locate the stall. A stall warning alone does not stop active generation.

Once SSE starts, the HTTP status cannot reflect later inference failures. Clients of `/v1/completions` and `/v1/chat/completions` should check the top-level `error` field of every JSON data frame. If an error arrives, mark the request as failed even if `[DONE]` follows. Clients of `/v1/responses` and `/v1/messages` should handle `event: error`.

#### Reuse text prefixes across processes (CUDA)

Set `--kv-cache-dir` for `serve` or `run` and point it at the same directory on the next start. This example uses a private local directory.

```sh
fusionrt serve --model /path/to/model.gguf --max-seq 65536 --kv-dtype nvfp4 --kv-cache-dir ./private-cache --idle-unload 60
```

The server tries to save recoverable state when unloading after an idle period. Wait for unloading to finish before stopping the process. A forced exit can lose unfinished snapshots. After a restart, the client must still send the full request including history. Check `cached_tokens`, `prefilled_tokens` and `prefill_ms` in the server logs for tokens reused, tokens recomputed and prefill time, respectively. Model loading is timed separately.

Some sparse attention models need indices or compression windows in addition to KV pages. Disk snapshots currently omit this state. Models with a separate DSA index can reuse prefixes only in the original session slot. Models with a separate compression window repeat prefill. Both skip disk prefix reads and writes. If either the target or the draft uses a compression window that cannot rewind, CUDA falls back to ordinary decoding with reason `state_not_rewindable`. For other models, new snapshots zero KV rows beyond the respective valid lengths of the main model and native MTP. Existing files are left unchanged.

After the CUDA server loads a model, compare `disk_prefix` in `GET /health` before and after a request. `enabled` indicates whether persistence is enabled for this model. `attempts` counts actual import attempts after matching. `hits` counts successful restores and `restored_tokens` totals the prefix tokens restored. Memory hits and unmatched requests do not increment these counters. Each snapshot tried adds one to `attempts`. If a snapshot is unreadable or fails validation, the server retains usable prefixes in other slots and memory archives and only tries further disk snapshots that could restore a longer prefix. Falling back to memory does not count as a disk hit. A single request can therefore increment `attempts` several times, while `hits` tracks successful restores only. Reconfiguring the cache resets the counters. With no model loaded, persistence shows as disabled and counters read zero. `nvme_kv_bytes` counts only temporarily paged-out KV data.

* Disk prefix reuse is off by default. Once enabled, `--kv-cache-gb` sets the disk budget (16 GiB by default, 0 to disable). `--kv-cache-min-tokens` sets the minimum prefix length for both saving and restoring snapshots (default 4096). Restores count only directly reusable tokens. Recurrent models use the available checkpoint position. Dense models subtract the last token if it must be recomputed. Shorter prefixes skip disk reads. This limit does not apply to in-memory reuse.
* Reuse depends on weight fingerprints, runtime parameters, the actual token prefix and available checkpoints. For GGUF and Safetensors the file list includes all loaded shards, external MTP weights and PLE tables. If no usable snapshot exists, FusionRT recomputes the prefix. Sessions containing images are never saved. The speculative draft may need to rebuild its working window.
* Model file fingerprints include size, modification time and the first and last 64 KiB. Changing only the modification time forces a cold start. If replacement weights retain all these attributes, use a new cache directory to avoid restoring stale state. Snapshots from before this fingerprint scheme no longer match.
* Snapshots contain input tokens and model state. Use a trusted local directory with restricted access. Clear the corresponding cache after replacing weights at the same path because fingerprints sample only part of each file. Keep snapshots out of repositories and do not share them with other users.

#### Measure time to first answer after a restart

Record process start, model readiness in `/health`, client request time, first nonempty `delta.reasoning_content` and first nonempty `delta.content` separately. A role-only SSE event does not count toward either output time. If no reasoning arrives, record only the answer. Restart the server for each comparison with the same model, settings and request. Alternate between an empty directory and one containing snapshots.

In one test, `24b3b6f` loaded Qwen4-35B-A3B UD-Q4_K_M on an RTX 5070 Ti Laptop 12 GB with CUDA, a 262144-token context, NVFP4 KV, 4041 GPU expert slots, the same expert frequency file and N-gram 7. Each run sent the same 21542-token marker recall request as soon as the server was ready, with the default high effort, temperature 1, top-p 0.95, top-k 20, min-p 0, no penalties and seed 42. The four starts used empty, populated, populated and empty directories, in that order. All four returned the three requested markers. Each disk hit restored 21504 tokens and recomputed 38.

| Average wait over two requests | Empty directory | Existing snapshot |
|---|---:|---:|
| Request to first reasoning text | 16.42 s | 0.93 s |
| Request to first answer text | 18.07 s | 2.70 s |
| Process start to first answer text | 28.30 s | 11.80 s |

This example excludes the previous snapshot write. A cache hit still requires model loading. To investigate CUDA MoE startup costs, look for `MoE readonly uploads: phase=load` in the unload log. `mmap_pack_ns` includes reading and packing, `slot_wait_ns` measures time waiting for an upload slot and `submit_ns` measures time the host spent submitting transfers. Asynchronous uploads may overlap with other weight loading, so do not add these times to startup time.

#### Request-level prefix reuse

After the CUDA server compares prefixes, `fusionrt_diagnostics` and request history in `/v1/telemetry` report `prefix_common_tokens` (the longest common prefix among candidates examined) and `prefix_restore_gap_tokens` (the portion of that prefix not reused). For example, with 1000 input tokens, 990 matching and 800 cached, 10 tokens fall outside the match and 190 matching tokens need recomputation. Checkpoint positions, restore costs or recomputing the last row can all contribute to this gap. It cannot identify the cause on its own. Unmeasured fields are omitted. These diagnostics do not require storing prompts.

When investigating retry latency, check the main model and draft separately. A main model log of `prompt_tokens=411 cached_tokens=384` leaves 27 tokens to prefill. If you also see `draft_prefilled_tokens=411`, the draft recomputed the entire prompt. When `spec_proposed=0` and both draft prefill and cache hits are zero, do not infer a full draft cache hit.

In `/v1/completions`, `usage.prompt_tokens_details.cached_tokens` counts tokens reused on this request. They are already included in `prompt_tokens`. For streaming, set both `"stream":true` and `"stream_options":{"include_usage":true}`. Read the usage event with `choices: []` after the finish reason and before `[DONE]`. Streams omit this event by default.

`graph_enabled` in `/health` reports the server configuration. Check `fusionrt_diagnostics.cuda_graph` in the response to see whether the main model used CUDA Graph at least once during generation. Even a subset of layers or steps counts as `true`. Generating only the first token, using another backend or failing graph capture can yield `false`. Check the server log for capture failure details.

**Multi-turn screenshot tasks.** Replay the same sequence: an initial image, more text, another image, then more text. Hold image contents and order, message history, model, sampling and context settings constant. Record the following for each turn.

| What to distinguish | How to check |
|---|---|
| New input vs. recomputed history | Record `prompt_tokens`, `cached_tokens` and `prefilled_tokens` together. If the previous input had 1,046 tokens and the current request has 3,763 with 1,046 cached, all previous input was reused. The remaining 2,717 may include the previous answer and template tokens. Cache hit percentage alone cannot tell you whether history was lost. |
| Image processing vs. prefill | Compare `queue_ms`, `prepare_ms`, `prefill_ms` and `first_token_ms` in `/v1/telemetry`. Preparation includes templating, tokenization and any vision encoding. The first generated token may belong to reasoning or a tool call. For short text additions, compare time to first token first. |
| Expert weight transfers | CUDA tiered MoE can borrow scratch space for batched prefill even with existing image position offsets. The log entry `MoE single-sweep prefill` identifies this path. `window_calls` counts window calls. For actual upload volume, check `phase=prefill` and `bytes` in `MoE readonly uploads` and note the reporting interval. |
| Failure vs. cancellation | For requests that entered the queue and ended as `failed`, inspect `failure_phase` and `error_category`. A disconnected client may appear as `cancelled`. During prefill, `prefill_partial` marks partial progress. Throughput observed before the run stops is provisional. |

HTTP responses can arrive before telemetry updates. Match by request `id` across `active` and `recent` in automated replays instead of assuming `recent[0]` is the right record. If one client has exclusive use of the server, record known request IDs and wait for a new ID in `recent`. If the server continues generation internally to close a reasoning block, logs may show a second prefill. Telemetry still counts one external request. Check actual output lengths before comparing total times.

With the tiered CUDA backbone, a nonzero rotary position offset from earlier images allows segmented CUDA Graph replay for ordinary decoding and DFlash 2 verification. QSA attention that depends on image positions runs outside the graph for the current request. Limited VRAM headroom can still force eager execution at some verification widths. `MoE single-sweep prefill` in the prefill log does not guarantee graph replay during decoding. Check `cuda_graph` alongside `spec_proposed`. A positive proposal count confirms that the draft is still proposing candidates.

For speculative decoding, check the top-level `fusionrt_diagnostics` field. In streams it appears in the event containing `finish_reason` and is omitted from the later usage event. The draft may recompute the whole prompt even on a main-model prefix hit.

| Question | What to check |
|---|---|
| Was warmup still running for this request? | With pinned L2 on CUDA, `warmup_at_start` records a snapshot after dequeue and model loading, before image processing and prefill. If `pinned_l2_active` is true, a background task was still populating the cache or registering pinned pages. Read-only expert pools that lacked space at startup may try again later, so slot counts can change even after warmup. Compare `pinned_l2_slots` with `pinned_l2_target_slots` for populated and target slots. `progress` measures warmup progress. Check expert hit rate separately. After completion, the same snapshot appears under `recent` in `/v1/telemetry`. |
| How many candidates did the draft propose? | Check `spec_proposed`. Compute `spec_accepted / spec_proposed` only when proposals exceed zero. A short request can show `speculative_active: true` without any proposals. |
| Why did N-gram give no speedup? | If `fusionrt_diagnostics.speculative_disabled_reason` in a non-streaming response is `no_proposals`, the backend enabled N-gram but this request had no proposals. A positive `spec_proposed` with zero `spec_accepted` means all candidates were rejected. |
| How much work did a separate draft repeat? | For text requests with `--draft-model`, `draft_cached_tokens` and `draft_prefilled_tokens` count reused and newly computed prompt tokens, respectively. `draft_prefill_ms` measures draft prefill time. CUDA can reuse draft prefixes. Vulkan prefills the whole draft prompt. With a separate draft, `--draft-tokens auto` first times ordinary decoding for each request, confirms timing on the next step if space permits, then picks a depth based on measured catch-up, proposal and verification costs. Draft prefill is skipped if the output budget cannot fit the first token, calibration (auto only), proposals and the extra token. |
| How much history can DFlash 2 see? | At the end of prefill, `draft_window_tokens` counts visible tokens and `draft_window_expected_tokens` is the smaller of the prompt length and sliding window size. After a restart, the draft may see only the recomputed tail and regain history as decoding progresses. Both fields also appear in `recent` in the telemetry stream. They are omitted when no draft window is in use. |

When checking graph replay, match telemetry to the request first. Some versions include the following optional fields in completed records. Missing fields do not imply zero counts:

- `cuda_graph_widths` lists `graph_steps`, `eager_steps`, `capture_failed`, `headroom_denied` and `recovered` by verification width. Even when `cuda_graph` is true, check `cuda_graph_partial_fallback` and the step counts at each width. Report recovery after fallback separately from uninterrupted replay.
- `transition_profile` records active state transitions such as time and bytes spent writing KV to NVMe. Distinguish bytes written this time, current occupancy and budget. Host waits, copies and computation may overlap, so adding them does not give total request time.
- For unusual acceptance rates or speeds, compare visible draft windows and actual proposal counts on identical inputs, then inspect `cpu_fallback_routes` and `total_expert_routes`. Match warmup, cache state and inputs before using the [benchmark guide](BENCHMARK.md).

Vulkan GDN text models can restore only at positions with saved recurrent state. Non-speculative chat can save a shared checkpoint at an existing prefill batch boundary within the system prompt. Short system prompts may have no such boundary. Speculative rollback overwrites the shared checkpoint. Each slot still keeps its own checkpoint, so CUDA and Vulkan may reuse different lengths of the same text.

### 3. Hybrid MoE scheduling

| Option | Default | Purpose | Notes |
|---|---|---|---|
| `--threads N` | `0` (physical core count) | Set CPU threads for cold experts. | CUDA hybrid MoE only. |
| `--cpu-affinity auto\|spread\|none` | `auto` (spread across physical cores) | Windows assigns preferred physical cores and permits rescheduling under load. Linux binds threads across physical cores. | `auto` and `spread` are equivalent. Leave the default for normal use. |
| `--moe-gpu-experts N` | `-1` (automatic) | Set the number of GPU-resident hot experts per layer. | Usually best left to the planner. |
| `--moe-global-arena` / `--no-moe-global-arena` | On (CUDA) | Allow compatible partially resident MoE models to share an expert pool across layers. | Activation depends on the model, weight layout and actual placement. Compare frequency profiles, expert residency, CPU fallback routes and request times together. Disable only for controlled diagnostics. |
| `--moe-dynamic-cache` | Off | Swap cold experts into the GPU dynamically based on usage. | Without `--moe-route-profile`, allocation spreads evenly across layers instead of putting all experts of the first layers on GPU. Benchmark before enabling. |
| `--moe-pcie-frac auto\|0..1` | `auto` | The CUDA tiered expert window chooses how many experts to transfer based on misses, replaceable slots, CPU compute and upload costs. Auto mode prefers host-to-device latency from inferpeak and falls back to generic latency in a bidirectional profile. | Explicit ratios are also limited by replaceable slots. Zero disables uploads on this path. This option does not control the global expert pool. |
| `--moe-fprof FILE` / `--no-moe-fprof` / `--save-moe-fprof FILE` | Auto-detect | Load or save a binary MoE frequency profile (`.fprof`) to place experts in GPU L1 and host L2 by frequency at startup. | Searches beside the model and in `~/.fusionrt/fprof/`. Mixed quantization buckets share the host pinned memory budget. |
| `--pin-l2 auto\|0\|GiB` / `--no-pin-l2` | `auto` | Control the CUDA hybrid MoE host expert cache. Supports Direct I/O. The CPU can read ordinary memory and the GPU can receive direct transfers from pinned pages. | `0` or `--no-pin-l2` disables it. A positive value caps all pools together. Both tiers respect `--ram-reserve-mib`. WDDM pinning must also reserve pending allocations for KV, checkpoints and paging buffers. |
| `--moe-route-profile FILE` | None | Load an offline routing frequency profile for expert placement. | Collect with `--trace-moe-routes`. |
| `--trace-moe-routes FILE` | None | Export runtime MoE routing traces. Summary rows include routing entropy `H`, `unique_experts` and `expert_coverage`. | Offline sampling only. This disables continuous batching. Collect profiles with sampling enabled (`--temp 1.0` for `run`, `temperature 1.0` in `serve` requests). Default greedy decoding (temp 0) can repeat in a loop and inflate hit rates, skewing `--moe-route-profile` placement. The CLI warns at temp 0. |

Windows uses separate criteria for pinning new pages and retaining cached data. In the absence of a system low-memory warning, a brief dip below the pinning threshold limits new pins. All expert pools use the same lower retention threshold to decide when to evict. An explicit `--ram-reserve-mib` always takes precedence. Distinguish estimated startup capacity from pages actually pinned after loading. File mappings do not count as pinned memory.

All CUDA expert pools for a model share one `--pin-l2` budget. The loader checks physical RAM reserves and the WDDM shared memory budget when available. Elastic host L2 has two reserve floors. The nonpageable DMA slab reserves `1/6` of total RAM, clamped to `3–6 GiB`. The separate pageable CPU-L2 tier reserves `1/12`, clamped to `2–3 GiB`, and only fills in actual cold experts across pools in cold-first order. `--ram-reserve-mib` sets a minimum reserve for both tiers. With no remaining budget, FusionRT skips expert L2 and can still read weights on demand.

CUDA MoE shared double-window prefill reads unpinned cold experts ahead of time. After pinned warmup for the current pool, later layers can reuse raw memory-mapped weights directly if available physical RAM after reserves can hold a full window. The first layer, weights requiring conversion and low-memory cases use the original upload path.

With pinned caching enabled on Windows, CUDA can reuse resident weights during both expert restoration and decoding. On a pinned cache miss, CUDA checks the mapped pages of the source weights before uploading. If the entire range is in the process working set, it copies directly from memory. Any missing page, unavailable residency information or required conversion keeps the existing Direct I/O and mapping fallback path. Initial loading is unchanged.

When diagnosing disk reads during decoding, check warmup for each expert pool first. A completed warmup means the planned pinned slots are full. Some experts may still be uncovered. When a read-only expert cache is released, `MoE readonly uploads` summarizes nonzero transfers by phase. Compare `bytes` (bytes transferred on this upload path) with `direct_io_bytes` (the subset read via Direct I/O) for `phase=decode`. Their difference does not measure system-wide disk reads saved.

### 4. Multimodal input, speculative decoding and block diffusion

| Option | Default | Purpose | Notes |
|---|---|---|---|
| `--mmproj PATH` / `--no-mmproj` | Auto-detect (`serve` and `run --image`) | Specify a GGUF projector file. CUDA also accepts a matching Safetensors directory. | Incompatible with `--block-diffusion`. |
| `--image PATH` | None | Supply an image path. Repeat for multiple images. | All platforms support non-interlaced 8-bit PNG, uncompressed 24/32-bit BMP, PPM and PGM. Windows can also decode JPEG, TIFF and other formats via WIC depending on installed codecs. |
| `--spec-mtp` / `--mtp-model GGUF` / `--no-spec-mtp` | Off | Enable native MTP / NextN or external FastMTP speculative decoding. | Incompatible with `--spec-ngram`, `--draft-model` and `--block-diffusion`. In `serve` it disables continuous batching with `--slots > 1`. Optional settings: `--mtp-draft-head auto\|native\|q4` and `--mtp-draft-q2`. |
| `--draft-tokens N\|auto` | In `run`, `serve` and `bench-real`: MTP `auto`, DFlash 2 cap `7`, separate draft `4` | Set draft length. `auto` selects depth dynamically. | `auto` supports `--spec-mtp`, `--mtp-model` and `--draft-model`. |
| `--dflash2 HF_DIR` | Off | Load matching DFlash 2 weights for a CUDA target that can export draft features. Works with ShadowSAM suffix matching. | Supports `run`, `serve` and `bench-real`. Mutually exclusive with other speculative modes. |
| `--adaptive-draft` / `--no-adaptive-draft` | Auto when eligible | Adjust verification width each round using draft confidence, acceptance and measured time. Supports greedy decoding and sampling. | `--dflash2` only. Requires partial expert offload, CUDA Graph, non-streaming weight loading and 2 to 7 available draft positions. Explicit activation still requires these conditions. |
| `--spec-p-min F` | `0.1` | MTP draft probability cutoff (0 to 1). | Only with `--spec-mtp` / `--mtp-model`. |
| `--draft-model GGUF` / `--spec-ngram K` / `--spec-corpus PATH` | Off | Use a smaller draft model or SAM suffix matching with an optional static corpus directory. | Useful for models without native MTP. `--spec-corpus` defaults to `--spec-ngram 7`. |
| `--block-diffusion` | Off | Enable block diffusion decoding for Clover preview GGUF. | CUDA and Clover only. Incompatible with `--mmproj`, speculative decoding, route tracing and continuous batching. |

Clover preview defaults to autoregressive decoding. With `--block-diffusion` in CUDA `run` or `serve`, the model completes an entire block before emitting tokens in order. Leave room in the context for the final block. This mode requires FP32 GDN state, skips request prefix reuse and does not support JSON grammar constraints or explicit reasoning budgets. Check `block_diffusion` in `GET /health`. In `run`, `diffusion_rounds` counts preview passes. `diffusion_preview_ms`, `diffusion_sampling_ms` and `diffusion_replay_ms` are already included in `decode_ms`.

In Responses, `function_call_output.output` accepts a string or an ordered array of `input_text` and `input_image` items. Use `{"type":"input_image","image_url":"data:image/png;base64,..."}` for images and `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}` for images in Chat tool messages. A vision encoder must be configured. The server does not fetch remote images or resolve hosted file IDs. The specialized Gemma 4, DeepSeek and Mistral tool-result formats do not yet support images and return 400 for results containing them.

In `serve`, custom Jinja templates receive text and images through the `message.content` string. Preserve every image position in order. Omitting, duplicating or reordering images returns 400. A literal `<image>` in the text remains text. A preset `--image` goes at the start of the first user message, so chat requests with a preset image must include a user message.

The same image can use different token counts across models. Qwen derives its grid from the processor pixel budget and model spatial merge size. When diagnosing time to first token for high-resolution screenshots, match the grid and image order first. Then compare `prepare_ms` (including image loading) and `prefill_ms` (prompt prefill) separately. CUDA batches attention by query row as VRAM allows. Each row still sees the full key range.

On Windows, WIC rotates or mirrors JPEG and TIFF images according to EXIF orientation. When host RAM permits, the CUDA server retains vision features from the latest request containing images. After reordering attachments or dropping an image, the same encoder can reuse features for images with identical dimensions and RGB values. Text KV requires matching prefix order. `cached_tokens` does not indicate whether vision encoding was skipped.

The CUDA server can reuse prompt prefixes containing identical images. Replacing an image invalidates cached tokens from that image onward. Both CUDA `serve` and `run --image` can continue with native MTP or matching DFlash 2 after image prefill. They share vision weight placement. When only some experts fit in the global pool, FusionRT uploads the vision encoder layer by layer to preserve GPU expert slots. DFlash 2 uses features from the main model after image processing. The main model verifies every candidate. Image-dependent positions can be handled directly without capturing a CUDA Graph for each image size. The server disables separate text drafts (`--draft-model`) and N-gram for requests with images. `run --image` rejects those combinations.

The multi-slot CUDA server schedules around whole images. When long text alternates with images, other requests can keep generating between segments. A single image can still occupy a long time slice. To investigate latency after a screenshot, compare new token counts, prefill time and time to first token together.

Qwen vision models resize images according to the pixel budget in the processor configuration or GGUF projector and align them to the model's patch and merge grid. High-resolution screenshots can consume more context. Before a long multi-image conversation, estimate total input with `POST /v1/responses/input_tokens` and the same request body. This count includes images from history. Cache hits determine how much actually needs prefill.

#### Qwen4-35B-A3B GGUF with embedded vision weights

If you already have the full NVFP4 Safetensors directory for the same model, CUDA can read vision weights there while the language model uses GGUF. Substitute local paths below. For sharded GGUF, point to the first shard.

```sh
fusionrt run --backend cuda --chatml --model /models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --mmproj /models/Qwen4-35B-A3B-NVFP4 --dflash2 /models/RadixArk-Qwen4-35B-A3B-Dflash2 --image red.ppm --image blue.ppm --prompt "Name the solid colors of the two images in order. Reply with only two uppercase English words separated by a comma." --seed 42
```

With two solid-color 448 × 448 images, testing red then blue and blue then red returned `RED, BLUE` and `BLUE, RED` respectively. Both runs reported `image_tokens=392`. Check `spec_proposed` and `spec_accepted` to confirm how many candidates the draft proposed and the main model accepted. Start `serve` with the same `--model`, `--mmproj` and `--dflash2` to send images from a client. When using the NVFP4 directory itself as the main model, omit `--mmproj` to let CUDA discover the embedded vision weights.

### 5. Sampling and debugging

- **Sampling and templates**: `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `--presence-penalty`, `--seed`, `--json` (JSON grammar constraints), `--reasoning-effort off|low|medium|high|xhigh`, `--enable-thinking` / `--no-thinking`, `--chat-template auto|chatml|qwen35|qwen4|llama3|gemma|gemma4|deepseek|mistral|phi|glm|harmony|jinja|plain`, `--chat-template-file PATH`.
  - Both CLI and HTTP require nonnegative temperature, a repeat penalty of at least 1 and a presence penalty in `[-2, 2]`. For deterministic token selection, use `--temp 0` or `"temperature": 0`. Disable the repeat penalty with `--repeat-penalty 1` or `"repeat_penalty": 1`.
- **Server loop protection**: `--max-identical-token-run N` stops generation after `N` identical tokens in a row (default `256`, `0` disables it). Streams time out only on sustained network write stalls. Long reasoning has no fixed total time limit.
- **Debugging and benchmarks**: `--unfused` (disable IR fusion), `--cpu-moe-f32` (disable CPU MoE Q8 activations), `--profile-ops FILE`, `--trace-layers FILE`, `--trace-moe`, `--warmup N`.
  - With layered CUDA decoding (for example Qwen4), `run --profile-ops FILE` needs at least two output tokens to report decode events. Rows marked `layered_decode_stage` aggregate CUDA events for the same stage across decode steps. `calls` counts steps. Unmodeled bytes and FLOPs appear as 0 and cannot support utilization estimates. Tracing synchronizes execution and disables graph replay. Measure throughput separately without tracing.
  - For CUDA MoE prefill checks, save an untraced baseline using `eval-logits --mode prefill`. Enabling `--trace-layers` or operator tracing may split a single prefill into chunks. Even with identical input IDs and expert slot counts, operation order and low-order score bits can change. Compare `logical_rows`, `window_calls` and `cpu_routes` on both sides, then verify again without tracing once you identify the issue. `eval-ppl` uses only the token-by-token path and cannot test this difference.
  - In CUDA benchmarks, `traced_wall_ms` measures an extra sampling run including collection overhead. Do not subtract trace `total_ms` from throughput run wall time to infer CPU time. CUDA event intervals may also include time the GPU spent waiting for host submissions.

On CUDA, run `fusionrt bench --suite mmq --output mmq.json` to measure candidate production INT8 MMQ kernels for Q5_KA. Import the results into the same GPU's profile with `inferpeak --backend cuda --device 0 --calibrate --mmq-measurements mmq.json --export-profile profile.json`. The scheduler uses only measurements matching the format, matrix dimensions and L2 residency conditions.
  - For MoE, `moe_host_ms` separately records input waits, cold weight packing and submission, CPU projection and dynamic cache swaps. These can overlap GPU work. Do not add them directly to event times. `cpu_weight_scans` estimates weight bytes scanned from actual layouts and tile counts. It is not a DDR hardware counter. `routes.cold` includes `routes.cpu` and `routes.streamed`.
- **`[experimental]` Virtual loop layers (`--experimental-loop-layers`)**: `--experimental-loop-layers START:END[:REPEATS[:LAMBDA[:pin]]]` (off by default, CUDA only, available in `run`, `serve`, `eval-ppl` and `eval-logits`). A virtual execution schedule runs physical layers `[START, END]` an additional `REPEATS` times (`1 + REPEATS` passes in total, default `1` extra pass, `0` disables looping). Repeat passes have separate KV/GDN/QSA slots and preserve pass 0 temporal state. `LAMBDA` (finite and positive, default `1.0`) controls residual mixing at the end of the repeated block. The optional `:pin` reuses pass 0 MoE routes on repeat passes. Incompatible with `--dflash2`, `--spec-mtp`, `--mtp-model` and `--fit` (pass `--no-fit`). The selected range cannot contain shared KV or supply KV to other layers. **Experimental only:** zero-shot repetition on pretrained weights without a trained loop adapter increases latency and hurts real task quality.
- **Environment variables**:
  - `FUSIONRT_DEVICE_PROFILE`: global hardware profile path.
  - `FUSIONRT_PREFILL_ROW_PRUNE=off|skip|last`: shared KV tail pruning policy (default `last`).
  - `FUSIONRT_DISABLE_FUSED_CB=1`: disable fused multi-request decoding while retaining continuous scheduling.
  - `FUSIONRT_PRESETS_FILE`: override the default `presets.json` lookup path.
  - `FUSIONRT_DFLASH2_PIN_GRAPH=1`: fallback setting. Prefer the CLI flags `--dflash2-pin-graph` / `--no-dflash2-pin-graph`. With `--dflash2`, pinning enables segmented CUDA Graph for all verification widths `2..8`. By default, capture runs only when adaptive width is enabled or the width is `8`.

#### Runtime and debugging environment variables

| Variable | Default | Purpose |
|---|---|---|
| `FUSIONRT_WATCHDOG_S` | `60` | Inference stall watchdog threshold in seconds. `0` disables it. Above the threshold, `GET /health` returns HTTP 503 and `status="stalled"`. |
| `FUSIONRT_SHADER_DIR` | Auto-detect | Override the search directory for Vulkan SPIR-V shaders (`.spv`). |
| `FUSIONRT_HOST_PIN_LIMIT_MIB` | Auto (physical RAM estimate) | Cap CUDA host pinned memory on Windows in MiB. |
| `FUSIONRT_DISABLE_NVME_KV` | `0` (enabled) | Set to `1` to disable the default 8 GiB temporary NVMe KV spill tier. |
| `FUSIONRT_DISABLE_VMM_MOE` | `0` (enabled) | Set to `1` to disable elastic CUDA MoE VMM pools. |
| `FUSIONRT_VK_DISABLE_COOPMAT` | `0` (enabled) | Set to `1` to disable Vulkan `VK_KHR_cooperative_matrix`. |
| `FUSIONRT_VK_DISABLE_NV_COOPMAT` | `0` (enabled) | Set to `1` to disable the Vulkan `VK_NV_cooperative_matrix_2` path. |
| `FUSIONRT_SPEC_PROFILE` | Off | Set to `1` to write `[SPEC_PROFILE]` draft, expert pool and verification width statistics to `stderr` after decoding (see below). |
| `FUSIONRT_NVRTC_JIT_EXPERIMENTAL` | `0` (allowlist only) | Experimental. Set to `1` to let the CUDA NVRTC decode JIT warm up shapes outside the release allowlist. |
| `FUSIONRT_MEGAKERNEL` | `0` (off) | Experimental. Set to `1` to enable single-slot CUDA persistent megakernel decoding. Standard dense `qwen3` only, without streaming, MTP, PLE, MLA or sliding windows. |

  - `FUSIONRT_SPEC_PROFILE=1` writes `[SPEC_PROFILE]` draft, expert pool and verification width statistics to `stderr` after decoding. Unset it before timed runs.
    - DFlash 2 `draft_phases` skips the first proposal and accumulates milliseconds per request. Divide anchor upload host time by `anchors`, graph replay host time and device stream duration each by `graphs`, and target state update time overlapping the draft by `folds`. Each value is meaningful only with a positive denominator.
    - `graph_host_ms` includes `sync_host_ms` spent waiting for the main stream. Device-side `graph_stream_ms` and `fold_stream_ms` can overlap and include queueing and scheduling effects. Use these breakdowns to locate waits. Do not sum them or interpret them as pure kernel times.
    - Asynchronous expert work is attributed to the phase that launched it. The last prefill chunk may finish cleanup during the first decode step and still stays out of these pool and width statistics. Compare `wait_ms` summed across pools with `wait_ms_per_step × (calls + cap)` summed across widths, allowing for rounding.
    - Read each verification width separately. `cap` counts new captures. `calls` excludes them. `graph` counts calls using graph replay. To detect eager fallback at a given width, check `graph/calls` for that width when `calls > 0`. One request can use both paths.
    - `mean_ms` measures time per verification excluding new captures. `mean_tok` measures the corresponding mean tokens delivered. `wait_ms_per_step` spreads GPU wait time for cold experts over `calls + cap`. This wait occurs during verification, so do not add it again. Overall decode speed also reflects drafting, sampling and initial capture.
    - If Windows reports `insufficient WDDM headroom`, check subsequent replays first. After a memory-related fallback, common layered speculative verification widths (M=2, 4, 6, 8) retry once on the next use of that width. If denied again, the same request may recheck headroom after entering a new KV page. Recovery still requires a full budget check including pending KV allocations. Other capture errors do not trigger this retry.
    - For comparison, round the logged byte shortfall up to whole MiB and try `--vram-reserve-mib N`. This reduces space for resident experts. Record replays, resident counts, accepted tokens, prefill time and total request time together. Desktop load changes the shortfall, so avoid setting a fixed default from a single measurement.

---

### 6. Server monitoring and reasoning effort

Run `npm ci` in `webui/`. For development, configure CMake with `-DFUSIONRT_BUILD_DASHBOARD=ON` to sync dashboard assets when building the CLI. Alternatively, run `npm run dashboard` and place the generated `build/dashboard/` directory beside the engine executable. The server loads the page at startup. After starting `serve`, open `/dashboard` on the API port. For an additional read-only port, if 5190 is free for example, add `--dashboard-port 5190` and open `http://127.0.0.1:5190/` for the same dashboard.

- `GET /v1/telemetry` returns active requests and the latest 50 records. `GET /v1/telemetry/stream` sends SSE updates roughly every 100 milliseconds when busy. Statistics cover streaming and non-streaming requests. Match them by the `X-FusionRT-Request-ID` response header. Input and output contents are excluded.
- In request history, non-reasoning tokens per total second subtracts reported reasoning tokens from generated tokens, then divides by server time including queueing, prefill and generation. This still counts tool calls and delimiters. It measures neither visible text speed nor task correctness. The value is hidden when reasoning counts are unavailable. Generation speed covers decoding only and includes reasoning. The same view shows fallback step counts for partial CUDA Graph fallback.
- For recovery across restarts, check that `disk_prefix.hits` increases in `/health`, then inspect `cached_tokens` and `prefilled_tokens` for the request. Check the DFlash 2 draft window separately. For example, restoring 21,504 of 21,542 input tokens from disk leaves only 38 tokens for the main model to prefill. `draft_window_tokens` can be just 38 even if `draft_window_expected_tokens` is 2,048.
- For a Chat request, find its entry in `recent` by response header request ID. Compare `usage.prompt_tokens`, `usage.completion_tokens` and `usage.completion_tokens_details.reasoning_tokens` with `prompt_tokens`, `generated_tokens` and `reasoning_tokens` respectively. Streaming requests need `stream_options.include_usage=true` for the final usage event. The event with `finish_reason` reports speculative acceptances and CUDA Graph use.
- If the model emits EOS early during reasoning, the server may insert a reasoning terminator and continue once. The completed record retains the original input and cache hit counts and combines output usage and speculative statistics across both segments. The inserted terminator consumes output budget. Decode speed counts only actual decode steps across both segments.
- Prefill counts only input that needs processing. In batched execution, progress estimated from completed layers is marked **≈**. Fully processed tokens are counted separately. Live generation speed counts confirmed tokens over roughly the last half second, including reasoning and excluding rejected drafts. The final value is the backend average over the whole generation.
- `reasoning` in `GET /health` lists the template, supported effort levels and default. Chat uses `reasoning_effort`, Responses uses `reasoning.effort` and Messages uses `output_config.effort`. Qwen4 supports `off / low / high / xhigh` and Qwen3.8 supports `off / low / medium / xhigh`. The original Muse Glimmer 1.5 template supports `low / medium / high / xhigh`, defaulting to `xhigh`. It maps `minimal` to `low` and both `max` and `on` to `xhigh`. This template cannot disable reasoning or set a reasoning token budget. Models supporting only on/off show a switch. Explicit reasoning budgets are handled separately. Effort levels do not impose minimum reasoning lengths. Check request details for effective settings.
- Qwen4 defaults to the native template. When `--chat-template jinja` explicitly selects a recognized built-in Qwen4 template, both paths default to `high` and accept `max` as an alias for `xhigh`. Chat requests can cap reasoning tokens with `thinking_budget`. Check `fusionrt_diagnostics.reasoning` in the response for the applied level and budget and `usage.completion_tokens_details.reasoning_tokens` for actual consumption. This rule excludes custom templates loaded with `--chat-template-file`.
- When host RAM permits, the CUDA server reuses matching image features from the last image request, including images at the same position with identical dimensions and pixels. Sleeping or unloading the encoder releases this cache. Image requests automatically disable incompatible draft decoding.

## Common examples

Run each command independently. The context lengths, cache formats and slot counts below are examples.

```bash
# 1. Start with the defaults (4K context)
fusionrt serve --model /path/to/model.gguf

# 2. Example: 32K context with K8V4 cache selected at startup
fusionrt serve --model /path/to/model.gguf --max-seq 32768 --kv-dtype k8v4

# 3. Request four CUDA slots. Check /health and request logs for actual batching.
fusionrt serve --model /path/to/model.gguf --slots 4

# 4. Override automatic policies for a pure AR comparison or text-only use without vision
fusionrt serve --model /path/to/model.gguf --no-spec-mtp --no-mmproj

# 5. Estimate CUDA GGUF memory use and weight placement before startup
fusionrt serve --model /path/to/model.gguf --max-seq 32768 --kv-dtype k8v4 --preflight
```

`serve --preflight` uses the same load configuration and CUDA placement planner. It reads model structure, measures the device memory budget, prints `fusionrt.placement.v1` JSON and exits. For CUDA servers supporting layer-by-layer vision uploads, `attached_device_bytes` includes the DFlash 2 reserve. The vision encoder chooses between residency and layered uploads only after main model placement, so this field excludes its weights. Results reflect available VRAM at preflight time. After loading, `placement` in `/health` reports the actual initial placement. JSON fields `host_kv_budget_bytes` and `host_checkpoint_budget_bytes` report the applied host KV spill and recurrent checkpoint budgets, whether explicit or adaptive.

### Multi-turn agent cache regression

Start a fresh dedicated local server and wait for warmup. This example assumes port 21493, a model supporting images and tool calls, and enough context for the test log. The script deliberately disconnects during one generation. Do not run it on a shared active server.

```sh
python scripts/replay_agent.py --port 21493 --vision --rows 128
```

- `--rows` sets the number of synthetic log rows. For long contexts, try 2048 rows. Check `prompt_tokens` for the actual length. Omit `--vision` for text only.
- Replay fixed tool calls, reasoning and assistant replies, then introduce two synthetic color patches, text follow-ups and a history branch. The cancellation case uses a separate tool-free text request, disconnects on a generation chunk and retries after the server records cancellation. Finally, replay completed reasoning and repeat requests through Chat Completions, Responses and Messages separately.
- Each stdout line is JSON with a request body digest, cache hits, preparation time, prefill time and time to first token. The test checks API and telemetry usage, prefix reuse on appended turns, tool history retained after branching and full cache hits on cancellation retries and same-protocol resends. Failures exit nonzero. Templates can differ across protocols, so the first cross-protocol hit count is informational.
- Check `prompt_tokens`, `cached_tokens` and `prefilled_tokens` together. For example, a request with 28,933 input tokens and 28,880 cached needs only 53 tokens of prefill. Fixed costs dominate short additions. Compare `prefill_ms` and `first_token_ms` for the same turn to understand latency. If `prefilled_tokens` is still in the tens of thousands, inspect where history diverged and which long prefill path ran.
- Requests use fixed sampling settings and short outputs to test server behavior. They do not assess answer quality or tool selection. Compare versions with the same model, configuration and row count. Match `sha256` by `case`. Cancellation timing depends on when the connection closes.

### CUDA prefill diagnostics

Set `FUSIONRT_PREFILL_PROFILE=1` to log Qwen4 stage timings in `PREFILL_PROF` and `PREFILL_INNER` on non-graph paths. Calls eligible for CUDA Graph skip synchronized stage timing to avoid interrupting capture. `PREFILL_GRAPH` means at least one segment was captured for that width. Check later logs for capture failures or fallback. Diagnostics change synchronization and scheduling. Unset the variable and restart before timing end-to-end performance.

To investigate Qwen4 prefill numerical differences, set `FUSIONRT_CANONICAL_PREFILL=1` before startup. This disables CPU work sharing that varies with residency and timing in shared expert windows. It may increase short-prompt prefill latency. This mode has a separate disk cache version. Regenerate snapshots from earlier versions of the mode. Match chunk boundaries when comparing restoration with recomputation because different block lengths can select different kernels.

Run `python scripts/compare_logits.py --window-reserves A B -- --model MODEL --prompt TEXT --profile PROFILE` to compare two VRAM reserves. A and B must be distinct nonnegative MiB values. TEXT must be long enough to trigger a shared expert window. The tool runs CUDA `eval-logits --mode prefill` twice in sequence with automatic tiering and the same CPU sharing settings. It reports planned expert counts, planned shares per pool and actual CPU routes. The comparison is invalid if the shared window did not run, the initial resident totals were equal or window call counts differed. Exit code 0 means bitwise identical final-row scores, 1 means different scores and 2 means an invalid comparison or execution failure. Score differences alone cannot determine answer correctness.

### Compare Vulkan Q4_K INT8 prefill

`FUSIONRT_VK_FORCE_Q4_K_INT8_PREFILL=1` enables the KHR INT8 candidate for eligible Q4_K linear layers in Vulkan text models. The device must support 16×16×32 INT8×INT8→INT32 cooperative matrices and subgroup32 arithmetic. The candidate handles contiguous matrices with 16 to 512 rows per batch, output width at least 32 and K divisible by 256. Activation workspace is capped at 32 MiB. Each K32 activation block is packed once and shared by all output tiles. Other shapes retain the existing dispatch.

Keep the same device, model, KV type and hardware profile. Measure throughput in ABBA order. Collect separate traces to confirm the candidate actually ran.

```powershell
$q4Bench = @('bench-model', '--backend', 'vulkan', '--vk-device', '0',
             '--model', 'model-Q4_K.gguf', '--no-profile', '--kv-dtype', 'f16',
             '--pp', '512', '--tg', '0', '--ubatch', '512')
foreach ($route in @('0', '1', '1', '0')) {
    $env:FUSIONRT_VK_FORCE_Q4_K_INT8_PREFILL = $route
    fusionrt @q4Bench --reps 5
}
foreach ($route in @('0', '1')) {
    $env:FUSIONRT_VK_FORCE_Q4_K_INT8_PREFILL = $route
    fusionrt @q4Bench --reps 1 --profile-ops "q4k-vulkan-$route.json"
}
Remove-Item Env:FUSIONRT_VK_FORCE_Q4_K_INT8_PREFILL
```

Compare `device_uuid` in both traces. The candidate trace should include both `pack_q4k_int8_activation` and `gemm_q4k_int8_prefill` as `execution` values with equal call counts. Include packing time in comparisons and judge gains by untraced prefill throughput.

Run `fusionrt_tests --vulkan-q4k-int8` to check candidate INT8 accuracy and tail tiles independently.

On an RTX 5070 Ti Laptop with Qwen3.5-2B Q4_K_M and `pp512 / ubatch512`, an ABBA comparison measured 9887 and 8758 tok/s on the default path and 3292 and 3307 tok/s on the candidate, about 35% of default throughput. Call records confirmed both activation packing and INT8 GEMM. The candidate remains opt-in.

### Compare CUDA wide FFN gated MMQ

`FUSIONRT_WIDE_GATED_MMQ=1` enables the existing MiniGraph fusion rule for eligible wide FFN prefill and produces Q8_1 activations directly for the down projection. The default path retains the 512-column threshold. Run `fusionrt_tests --cuda-gated-mmq` to verify CUDA Graph capture and replay and the `16 × M × I` logical bytes saved per batch, where `I` is the intermediate FFN width.

For a real-model comparison, keep `--profile` and `--kv-dtype f16 --pp 2048 --tg 0 --ubatch 512 --graph` fixed and alternate the switch in `0/1/1/0` order. Collect a separate run with `--profile-ops` to confirm `cuda_gated_mmq` ran. On an RTX 5070 Ti Laptop with Qwen3-VL-4B Q4_K_M, throughput dropped 9.0% from about 6098 tok/s off to 5546 tok/s on. The 16 greedy output token IDs matched on a single long prompt. This option remains off by default.
