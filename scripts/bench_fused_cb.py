"""Lease-gated, no-window HTTP continuous-batching A/B/C benchmark (Windows)."""

import argparse
import concurrent.futures as futures
import json
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import threading
import time
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
ARMS = (("fused4", 4, False), ("interleaved4", 4, True), ("serial1", 1, True))


def http(port, path, body=None, timeout=180):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data,
                                 {"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as response:
        return json.load(response)


def local_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def await_server(port, runner, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if runner.poll() is not None:
            raise RuntimeError(f"server exited during load ({runner.returncode})")
        try:
            return http(port, "/health", timeout=1)
        except (OSError, ValueError):
            time.sleep(0.2)
    raise TimeoutError("server did not become healthy")


def timed_group(port, bodies, timeout):
    gate = threading.Barrier(len(bodies) + 1, timeout=timeout)

    def one(body):
        gate.wait()
        start = time.monotonic()
        reply = http(port, "/v1/chat/completions", body, timeout)
        choice, usage = reply["choices"][0], reply["usage"]
        return {"prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
                "latency_s": time.monotonic() - start, "finish": choice["finish_reason"],
                "text": choice["message"].get("content"),
                "reasoning": choice["message"].get("reasoning_content")}

    with futures.ThreadPoolExecutor(max_workers=len(bodies)) as pool:
        tasks = [pool.submit(one, body) for body in bodies]
        start = time.monotonic()
        gate.wait()
        rows = [task.result() for task in tasks]
        wall = time.monotonic() - start
    return rows, wall


def run_arm(args, arm, repetition, bodies):
    name, slots, disable = arm
    port = local_port()
    log_path = args.out / f"trial-{repetition}-{name}.log"
    env = os.environ.copy()
    for var in ("FUSIONRT_DISABLE_FUSED_CB", "FUSIONRT_PROFILE", "GGML_CUDA_FORCE_MMQ",
                "GGML_CUDA_FORCE_CUBLAS", "GGML_CUDA_DISABLE_GRAPHS"):
        env.pop(var, None)
    if disable:
        env["FUSIONRT_DISABLE_FUSED_CB"] = "1"
    cmd = [str(args.exe), "serve", "--backend", "cuda", "--model", str(args.model), "--host", "127.0.0.1",
           "--port", str(port), "--max-seq", str(args.max_seq), "--slots", str(slots), "--kv-dtype", args.kv_dtype]
    if args.kv_vram_mb is not None:
        cmd.extend(["--kv-vram-mb", str(args.kv_vram_mb)])
    if args.graph != "auto":
        cmd.append("--graph" if args.graph == "on" else "--no-graph")
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with log_path.open("wb") as log:
        runner = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                  creationflags=creationflags)
        try:
            health = await_server(port, runner, args.timeout)
            if (health.get("scheduler_slots") != slots or health.get("continuous_batching") != (slots > 1) or
                    health.get("fused_decode_enabled") != (name == "fused4")):
                raise RuntimeError(f"{name}: unexpected /health mode: {health}")
            warm = {**bodies[0], "messages": [{"role": "user", "content": "Warmup: list a few Greek letter names."}],
                    "max_tokens": 16}
            http(port, "/v1/chat/completions", warm, args.timeout)
            rows, wall = timed_group(port, bodies, args.timeout)
        finally:
            if runner.poll() is None:
                runner.terminate()
                try:
                    runner.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    runner.kill()
                    runner.wait(timeout=10)
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    fused_rows = sum(map(int, re.findall(r"\bfused_decode_steps=(\d+)", log_text)))
    tokens = sum(row["completion_tokens"] for row in rows)
    if name == "fused4" and fused_rows == 0:
        raise RuntimeError(f"No fused decode observed in {log_path}; check KV budget, prompt and early EOS")
    if disable and fused_rows != 0:
        raise RuntimeError(f"The {name} control executed fused work")
    result = {"arm": name, "trial": repetition, "wall_s": wall, "tokens": tokens,
              "tokens_per_s": tokens / wall, "fused_decode_rows": fused_rows,
              "fused_fraction": fused_rows / max(1, tokens - len(rows)), "rows": rows, "log": str(log_path)}
    print(f"{name:14} trial {repetition}: {tokens/wall:8.1f} completion tok/s, "
          f"{wall:6.2f}s, {fused_rows}/{max(0, tokens-len(rows))} fused decode rows", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-gpu-lease", action="store_true")
    parser.add_argument("--model", type=Path, required=True)
    exe_ext = ".exe" if os.name == "nt" else ""
    parser.add_argument("--exe", type=Path, default=ROOT / f"build-fused-cb/fusionrt{exe_ext}")
    parser.add_argument("--out", type=Path, default=ROOT / "build-fused-cb/ab")
    parser.add_argument("--kv-dtype", choices=("auto", "f16", "q8_0", "k8v4", "bf16", "fp8", "k4v4", "nvfp4", "tq3", "f32"), default="f16")
    parser.add_argument("--max-seq", type=int, default=4096)
    parser.add_argument("--kv-vram-mb", type=int)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--graph", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--prompts", type=Path, help="optional UTF-8 JSON array of exactly four user prompts")
    parser.add_argument("--check-kernels", action="store_true", help="first run the CUDA correctness suite")
    parser.add_argument("--require-identical", action="store_true", help="fail if greedy replies differ between arms")
    args = parser.parse_args()
    if not args.confirm_gpu_lease:
        parser.error("do not run until the GPU lease is granted; then pass --confirm-gpu-lease")
    if min(args.max_tokens, args.repetitions, args.max_seq, args.timeout) <= 0:
        parser.error("token, context, repeat and timeout limits must be positive")
    if not args.model.exists() or not args.exe.is_file():
        parser.error("model or release executable path does not exist")
    args.out.mkdir(parents=True, exist_ok=True)
    prompts = json.loads(args.prompts.read_text(encoding="utf-8")) if args.prompts else [
        f"Write 120 numbered one-sentence observations on {topic}. Begin with item 1. "
        "Keep writing until item 120, no preamble or conclusion. " + "Use a distinct example for each item. " * (i * 7)
        for i, topic in enumerate(("forest ecosystems", "knots and ropes", "ocean currents", "ancient cities"))
    ]
    if not isinstance(prompts, list) or len(prompts) != 4 or not all(isinstance(p, str) and p for p in prompts):
        parser.error("--prompts must contain exactly four nonempty strings")
    bodies = [{"messages": [{"role": "user", "content": prompt}], "temperature": 0,
               "max_tokens": args.max_tokens, "stream": False} for prompt in prompts]
    if args.check_kernels:
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        with (args.out / "cuda-correctness.log").open("wb") as log:
            subprocess.run([str(args.exe.with_name(f"fusionrt_fused_decode_tests{exe_ext}"))], check=True,
                           creationflags=creationflags, stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
    all_runs = []
    mismatches = []
    for trial in range(args.repetitions):
        order = ARMS[trial % 3:] + ARMS[:trial % 3]
        runs = {arm[0]: run_arm(args, arm, trial + 1, bodies) for arm in order}
        all_runs.extend(runs.values())
        for name in ("fused4", "interleaved4"):
            for row, (actual, expected) in enumerate(zip(runs[name]["rows"], runs["serial1"]["rows"])):
                fields = ("text", "reasoning", "finish", "completion_tokens")
                if any(actual[k] != expected[k] for k in fields):
                    mismatches.append({"trial": trial + 1, "arm": name, "row": row})
    medians = {name: statistics.median(r["tokens_per_s"] for r in all_runs if r["arm"] == name)
               for name, *_ in ARMS}
    speedup = {name: medians["fused4"] / medians[name] for name in ("interleaved4", "serial1")}
    summary = {"median_tokens_per_s": medians, "fused_speedup": speedup, "greedy_mismatches": mismatches}
    (args.out / "summary.json").write_text(json.dumps({**summary, "trials": all_runs}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if args.require_identical and mismatches:
        raise SystemExit("Greedy output differs; review summary.json before claiming a quality-matched speedup")


if __name__ == "__main__":
    main()
