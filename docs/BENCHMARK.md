# FusionRT performance checks

**English** · [简体中文](BENCHMARK.zh-CN.md)

The fixed reference is `main @ 2ad7e6cb4436dbf4bef43d566fb9e5a1331c5d01`. See its [README](https://github.com/losewayy/fusionrt/blob/2ad7e6cb4436dbf4bef43d566fb9e5a1331c5d01/README.md) or run `git show 2ad7e6c:README.md` offline. Keep the historical results even when the branch moves or a recent run scores lower.

Before changing the reference, demonstrate a speedup under identical conditions with no regressions on key workloads and obtain maintainer approval. Update the pinned commit here and in the [checker](../scripts/check_perf_baseline.py) together.

## Choose the comparison

| Question | Evidence | Invalid inference |
|---|---|---|
| Can we reproduce a published result? | Original device state, input, sampling, context window and execution path | A similar prompt of the same length reproduces the original |
| Did performance regress? | Run fixed build A and candidate B serially on one machine in A1, B1, B2, A2 order | Beating the last dev build means beating A |
| Which change affected speed? | Bisect the same workload, vary one option, time each stage and check the active paths | A diagnostic configuration or special resource conditions can stand in for the official run |

Report features unavailable in A separately. When display load or available RAM or VRAM differs, retain the README peaks as historical data and judge regressions by the interleaved runs under current conditions. Mark historical reproduction unavailable if the original input is missing. Label incomplete comparisons “unverified against main”.

## Workloads

- **Decode:** Historical Qwen4 NVFP4 + DFlash 2 Code and Thinking runs used a 16K **window**, warm `pinned_l2` and 512 output tokens. Separate greedy and recommended random sampling. Do not infer a missing prompt from a published score.
- **Prefill:** In a 256K window, measure 16K, 64K, 128K and 256K **inputs** separately. Leave room for output using actual token counts and verify zero prefix reuse. The historical four-engine JSON comparison generated 7.2K tokens. A 2,048-token run is a different workload.
- **Context transitions:** Run the same short input in regular and large windows, then a long input, a retry, the first short request, a second short request and a return to the long session. Record prefix preparation, recomputation, archive I/O, residency and elapsed time. Report absolute rates alongside recovery ratios. Shortened tests cannot validate a full window.
- **Real tasks:** Cover affected formats, backends, conversation branches, images, tools, cancellation and multi-slot paths. Use [agent replay](CLI_GUIDE.md#multi-turn-agent-cache-regression) with an independent answer check. Verify success before comparing time to completion. Report differences in sampled output length or cache workload separately and avoid equal-work speedup claims.

## Collect and validate results

1. Build A from a clean checkout with the same toolchain and options as B. Record both commits, build logs and binary SHA-256 hashes. For an uncommitted candidate, include the diff and actual binary hash alongside HEAD.
2. Fix the non-sensitive requests or generator, order, model and draft weights, sampling, thinking budget, KV settings, concurrency, device profile, heat table, warmup and cache policy in advance. Hashes verify inputs but cannot recreate them. Record power mode, display load, free VRAM and RAM, actual expert placement and pinned-memory warmup. Investigate material asymmetry first.
3. Serialize runs on a single GPU. Retain every sample in order, including slow runs, failures and fallbacks. Join logs and telemetry by request ID. Check draft history, proposals, acceptance, graph replay, CPU fallback and prefix reuse. See [request diagnostics](CLI_GUIDE.md#request-level-prefix-reuse). Tracing can change chunking, so repeat with tracing off.
4. For equal work, divide actual prefilled tokens by prefill time. Measure decode after the first token and omit the rate for a single output token. Report time to first token, prefill, decode, client elapsed time and cache usage separately. Aggregate rates as total work divided by total time. Avoid clock normalization, recovery ratios, peaks or cross-task averages that hide regressions.
5. Report request success, active path, completeness, visible answer or tool call, correctness and performance comparability separately. Reasoning alone or truncated output cannot establish correctness. Mark unevaluated results and leave missing fields missing. A performance-only change that adds complexity must also show a stable end-to-end gain of at least 3%. This is not a regression allowance.

## Time to a successful result

Measure from the client's first request until the result is usable, including queuing, reasoning, tool round trips and retries. Define success in advance: specified tests pass, a tool runs successfully with correct arguments, or structured output is complete with correct fields. Keep normal sampling, thinking and cache settings. Report successes, attempts and elapsed times. Fixed-token probes measure throughput. If truncated, retain the record and run the same task separately with equal, ample budgets and natural termination. Keep the original settings for historical reproduction.

For ordered JSON object arrays, prepare the raw request bytes, an independently constructed complete answer (a nonempty UTF-8 array of objects), and each run's non-streaming `/v1/completions` response and `evidence.json`:

```sh
python -B scripts/check_json_task.py --request build/items.request.json --expected build/items.expected.json build/A1/items.reply.json build/B1/items.reply.json build/B2/items.reply.json build/A2/items.reply.json
python -B -m unittest discover -s tests -p test_json_task.py -v
```

Each evidence file contains a unique `run_id` and `rows`. Match exactly one row by task name (`items` in the filename) and `body_sha256` of the raw request. Check request `id`, `phase=completed`, `status` (`completed` for natural termination, `length` at the limit), `prompt_tokens` and `generated_tokens`. Use client `wall_ms`. Record `reply_sha256` of the raw reply at collection time. Older records without it cannot establish that the reply file is unchanged.

Check object order, key order, types, numeric spelling and string values, ignoring JSON whitespace outside strings. Report `completion_ms` only for an exact match with natural termination. On truncation or error, count complete correct objects before the first error. Divide by wall seconds for `prefix_objects_per_wall_s` and aggregate by total count over total time. Formatting affects how many objects fit in a token budget. An unclosed array is unusable even with a correct prefix. Exit 0 means all completed, 1 indicates errors or truncation, and 2 indicates invalid evidence. Check ABBA comparability separately with the fixed-reference check below.

### Multi-turn latency with a real agent

For long contexts, prefix caching, tool calls or reasoning speed, keep individual prefill, transition and fixed-output probes for diagnosis. Evaluate daily use with a real client. Start each engine separately with equivalent commands, a fresh server, the same weights, window and normal accelerators. Record versions, model, arguments, profile and server logs. Run once after each server is ready:

```sh
python scripts/bench_pi_agent.py --port 21493 --rows 850 --timeout 420
```

The [headless Pi test](../scripts/bench_pi_agent.py) uses local Pi, Responses and High in a temporary workspace with user configuration, automatic retries and session persistence disabled. It permits only task file reads and targeted edits. The agent selects release changes from build records, edits configuration, reads it back and answers. The script never runs model-generated code. Output retains checks, tool steps and request metrics. Verify the answer, file, workflow and telemetry. Count failures and timeouts as attempts. Wall time spans Pi launch through exit, including startup but excluding weight loading.

Increase the record count for longer workloads, for example `--rows 3000`. Rows are not tokens. Check actual first-turn input and cache hits per turn. Fix the Pi version, task hash, timeout and arguments and alternate in ABBA order. Lead with the task, actual input, initial prefill, incremental prefill and overall decode (`throughput`, tok/s). Divide total processed tokens by total time per stage, excluding cache hits and the first token of each decode. Also report per-turn waits, recomputation, reasoning share, active paths, success rate and full task time. Truncation, compaction or insufficient input invalidates a length claim. This file-editing task does not establish performance on screenshots, arbitrary development work, other clients or practical million-token sessions.

## Offline check for fixed workloads

Install [kernprobe](https://github.com/losewayy/kernprobe) with `request-replay` or add its source root to `PYTHONPATH` for this process. From the repository root:

```sh
python -B scripts/check_perf_baseline.py --reference-exe build/reference/fusionrt.exe build/a1.json build/b1.json build/b2.json build/a2.json
python -B -m unittest discover -s tests -p test_perf_baseline.py -v
```

The four files use the kernprobe request record format. Each contains:

- Top level: unique `run_id`, actual `exe_sha256`, full `source_commit`, `expected_requests` including warmup, `config` and ordered `rows`. Both A runs must match the pinned SHA. The checker hashes the supplied A binary independently. Retain build provenance because a reported commit and file hash alone cannot prove origin.
- `config`: `model_sha256`, `profile_sha256`, `heat_sha256`, `spec_policy`, `draft_sha256` (`none` without a separate draft), `device`, `kv_dtype`, `max_seq`, `slots`, `warmup_policy`. Include every other setting affecting execution. All four configurations must match exactly. For absent profile or heat files, hash a manifest explicitly recording their absence.
- Every row: `name`, `body_sha256`, `status`, `generated_tokens`, `spec_active`. The first `warmup` row is untimed and may omit `spec_active`, but termination status and generated counts must match across runs. Use `kernprobe.request_replay.request_row` with raw request bytes, response and telemetry. Use lowercase hexadecimal digests.
- Measured rows: require `status=length` and `expected_tokens` equal to actual output. Include `prompt_tokens`, `prefilled_tokens`, `first_token_ms` and `wall_ms`. Supply `prefill_ms` for prefill and `decode_ms` for more than one output token. A one-token prefill probe has no decode score. Decode timing starts after the first token. Batch timing that includes it is unsuitable. Evaluate natural stops and unequal workloads separately for quality and elapsed time. Never fabricate missing fields.

Exit **2** indicates missing or incomparable evidence. **1** indicates a higher mean stage time requiring investigation. **0** means only that evidence passed and no mean stage time increased. The checker cannot establish statistical significance, answer quality, coverage or historical reproduction. Standalone `kernprobe request-replay` checks requests, configuration and completion. Use `bench_regression_suite.py` for screening and `spec_regression_gate.py` for speculative decoding diagnostics. Compare measured decode rates per workload, using clock frequency only to explain results. Reject missing timings or mismatched tasks and work.

## Report format

Start with the reference SHA, candidate SHA or binary hash, and workload. For each item show historical results, A1/A2, B1/B2, differences, raw evidence, comparability and quality. Lead with regressions, missing coverage and reproduction limits, then report gains. Keep raw inputs and responses in protected local storage. Exclude models, private prompts and machine paths from commits.
