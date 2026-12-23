#!/usr/bin/env python3
"""Speculative-decoding speed diagnostics and greedy parity for FusionRT.

Compare measured decode throughput. Clock and power readings are diagnostic only.
Use the repository's fixed-reference ABBA check for release decisions.

Features (stdlib Python only):
  - Built-in machine presets: bonsai_mtp, qwen38_fastmtp, qwen4_dflash2
  - Modes: greedy (T=0) and official stochastic (T=1.0, top_p=0.95, top_k=20)
  - Warmup control: --warmup cold (fire immediately on /health service_ready=True)
                    --warmup warm (wait for /health warmup.complete == True)
  - Continuous 250ms GPU telemetry + FusionRT MTP/DFlash2 profile log parsing
  - Paired comparison: --compare baseline.json candidate.json (flags raw decode drops)
  - Multi-turn exact greedy parity: --parity (Bonsai AR vs auto MTP across consecutive turns)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import tempfile
import os
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


@dataclasses.dataclass(frozen=True)
class ModelConfig:
    name: str
    model_path: str
    serve_args: tuple[str, ...]
    ar_args: tuple[str, ...]
    profile_env: tuple[tuple[str, str], ...]
    description: str


_MODELS_DIR = Path(os.environ.get("FUSIONRT_MODELS_DIR", "models"))
_DFLASH2_DIR = os.environ.get(
    "FUSIONRT_DFLASH2_DIR",
    str(_MODELS_DIR / "RadixArk-Qwen4-35B-A3B-Dflash2"),
)


BUILTIN_CONFIGS: dict[str, ModelConfig] = {
    "bonsai_mtp": ModelConfig(
        name="bonsai_mtp",
        model_path=str(_MODELS_DIR / "Ternary-Bonsai-2.5-27B" / "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"),
        serve_args=(
            "--no-mmproj",
            "--max-seq", "16384",
            "--slots", "1",
            "--kv-dtype", "f16",
            "--graph",
            "--spec-mtp",
            "--draft-tokens", "auto",
        ),
        ar_args=(
            "--no-mmproj",
            "--max-seq", "16384",
            "--slots", "1",
            "--kv-dtype", "f16",
            "--graph",
        ),
        profile_env=(("FUSIONRT_MTP_PROFILE", "1"),),
        description="Ternary Bonsai 2.5 27B PTQ1_0 with native MTP auto draft depth",
    ),
    "qwen38_fastmtp": ModelConfig(
        name="qwen38_fastmtp",
        model_path=str(_MODELS_DIR / "Qwen3.8-27B-CRACK-IQ2_M" / "Qwen3.8-27B-CRACK-IQ2_M.gguf"),
        serve_args=(
            "--no-mmproj",
            "--max-seq", "8192",
            "--slots", "1",
            "--kv-dtype", "q8_0",
            "--graph",
            "--mtp-model",
            str(_MODELS_DIR / "Qwen3.8-27B-FastMTP" / "Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-FastMTP-32K.gguf"),
            "--draft-tokens", "auto",
        ),
        ar_args=(
            "--no-mmproj",
            "--max-seq", "8192",
            "--slots", "1",
            "--kv-dtype", "q8_0",
            "--graph",
        ),
        profile_env=(("FUSIONRT_MTP_PROFILE", "1"),),
        description="Qwen3.8 27B IQ2_M with external FastMTP auto draft depth",
    ),
    "qwen4_dflash2": ModelConfig(
        name="qwen4_dflash2",
        model_path=str(_MODELS_DIR / "Qwen4-35B-A3B-NVFP4"),
        serve_args=(
            "--max-seq", "16384",
            "--slots", "1",
            "--kv-dtype", "nvfp4",
            "--graph",
            "--dflash2",
            _DFLASH2_DIR,
            "--adaptive-draft",
        ),
        ar_args=(
            "--max-seq", "16384",
            "--slots", "1",
            "--kv-dtype", "nvfp4",
            "--graph",
        ),
        profile_env=(("FUSIONRT_DFLASH2_PROFILE", "1"),),
        description="Qwen4-35B-A3B NVFP4 with DFlash 2 block-feature speculative drafting",
    ),
}

BUILTIN_TASKS: dict[str, list[dict[str, str]]] = {
    "code_impl": [
        {
            "role": "system",
            "content": "You are a concise systems programmer. Answer directly with clean C++20 code.",
        },
        {
            "role": "user",
            "content": (
                "Implement a fixed-capacity ring buffer template RingBuffer<T, N> in C++20 with "
                "push, pop, peek, size, empty, and full methods, plus a brief usage example."
            ),
        },
    ],
    "reasoning_math": [
        {
            "role": "system",
            "content": "You are a concise mathematician. Show key steps and the final answer.",
        },
        {
            "role": "user",
            "content": (
                "A cache holds 64 entries with 8-way set associativity and 64-byte lines. "
                "Compute the number of sets, index bits, offset bits, and tag bits for a 48-bit "
                "physical address, then verify total tag storage overhead in bytes."
            ),
        },
    ],
    "structured_json": [
        {
            "role": "system",
            "content": "Respond with clean structured JSON only.",
        },
        {
            "role": "user",
            "content": (
                "Generate a JSON array of 6 GPU kernel benchmark entries, each containing keys "
                "kernel, dtype, m, n, k, bandwidth_gbps, and latency_us with realistic numbers."
            ),
        },
    ],
}

PARITY_TURNS: list[str] = [
    "Write a short C function `uint32_t next_pow2(uint32_t v)` that rounds up to the next power of two.",
    "Now explain what happens for v == 0 and v == 0x80000001u, and show the exact corrected version.",
    "Summarize both edge cases in two numbered bullet points of under 15 words each.",
]

MODE_PARAMS: dict[str, dict[str, Any]] = {
    "greedy": {
        "temperature": 0.0,
    },
    "stochastic": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
    },
}


def default_binary_path() -> Path:
    root = Path(__file__).resolve().parents[1]
    exe = "fusionrt.exe" if os.name == "nt" else "fusionrt"
    for rel in (
        Path("build") / "next" / "wg" / exe,
        Path("build") / "Release" / exe,
        Path("build") / exe,
    ):
        cand = root / rel
        if cand.is_file():
            return cand
    return root / "build" / "next" / "wg" / exe


def pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float | None = 30.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = {"raw_error": body}
        return e.code, parsed


class GpuTelemetrySampler:
    """Continuously samples GPU graphics clock (MHz), power (W), and temp (C) via nvidia-smi."""

    def __init__(self, gpu_index: int = 0, interval_ms: int = 250) -> None:
        self.gpu_index = gpu_index
        self.interval_s = max(0.05, interval_ms / 1000.0)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[tuple[float, float | None, float | None, float | None]] = []
        self._lock = threading.Lock()
        self._error: str | None = None

    @staticmethod
    def _parse_float(tok: str) -> float | None:
        s = tok.strip()
        if not s or s.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]"):
            return None
        try:
            return float(s)
        except ValueError:
            return None

    def _query_once(self) -> tuple[float | None, float | None, float | None] | None:
        cmd = [
            "nvidia-smi",
            f"--id={self.gpu_index}",
            "--query-gpu=clocks.current.graphics,power.draw,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=2.0,
            )
        except (OSError, subprocess.SubprocessError) as e:
            self._error = str(e)
            return None
        if proc.returncode != 0:
            self._error = proc.stderr.strip() or f"nvidia-smi rc={proc.returncode}"
            return None
        line = proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else ""
        parts = line.split(",")
        if len(parts) < 3:
            return None
        return (
            self._parse_float(parts[0]),
            self._parse_float(parts[1]),
            self._parse_float(parts[2]),
        )

    def _loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            sample = self._query_once()
            if sample is not None:
                with self._lock:
                    self._samples.append((t0, sample[0], sample[1], sample[2]))
            elif self._error and "No such file" in self._error:
                break
            elapsed = time.monotonic() - t0
            wait = self.interval_s - elapsed
            if wait > 0:
                self._stop.wait(wait)

    def start(self) -> None:
        self._stop.clear()
        self._samples.clear()
        self._error = None
        self._thread = threading.Thread(target=self._loop, name="gpu-telemetry", daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        with self._lock:
            samples = list(self._samples)
        clocks = [c for _, c, _, _ in samples if c is not None and c > 0]
        powers = [p for _, _, p, _ in samples if p is not None]
        temps = [t for _, _, _, t in samples if t is not None]
        out: dict[str, Any] = {
            "sample_count": len(samples),
            "interval_ms": int(round(self.interval_s * 1000)),
        }
        if clocks:
            out["mean_clock_mhz"] = round(statistics.fmean(clocks), 2)
            out["p50_clock_mhz"] = round(statistics.median(clocks), 2)
            out["min_clock_mhz"] = round(min(clocks), 2)
            out["max_clock_mhz"] = round(max(clocks), 2)
        if powers:
            out["mean_power_w"] = round(statistics.fmean(powers), 2)
            out["max_power_w"] = round(max(powers), 2)
        if temps:
            out["mean_temp_c"] = round(statistics.fmean(temps), 2)
            out["max_temp_c"] = round(max(temps), 2)
        if self._error and not samples:
            out["error"] = self._error
        return out


# Summary fields are extensible (e.g. prefix_prepare_ms, graph_steps).
TURN_FIELD = re.compile(r"(?:^|\s)([\w/]+)=([^\s]+)")
TURN_COUNTS = ("prompt_tokens", "prefilled_tokens", "cached_tokens", "generated_tokens")
TURN_TIMES = ("prefill_ms", "decode_ms", "decode_tok/s")
DRAFT_RE = re.compile(
    r"(?P<tag>MTP|DFlash 2)\s+draft\s+calls=(?P<calls>\d+)\s+mean_ms=(?P<mean_ms>[0-9.eE+-]+)"
    r"(?:\s+draft_temp_scale=(?P<temp_scale>[0-9.eE+-]+)\s+overlap=(?P<overlap>[0-9.eE+-]+))?"
)
VERIFY_RE = re.compile(
    r"(?P<tag>MTP|DFlash 2)\s+verify\s+M=(?P<m>\d+)\s+calls=(?P<calls>\d+)\s+mean_ms=(?P<mean_ms>[0-9.eE+-]+)"
)
ROUNDS_RE = re.compile(
    r"(?P<tag>MTP|DFlash 2)\s+rounds=(?P<rounds>\d+)\s+graph_rounds=(?P<graph_rounds>\d+)\s+"
    r"hybrid_sam_rounds=(?P<hybrid_sam_rounds>\d+)\s+adaptive=(?P<adaptive>\d+)\s+fallback=(?P<fallback>\d+)"
)


def parse_server_logs(lines: list[str]) -> dict[str, Any]:
    """Parse FusionRT server turn summary and MTP/DFlash2 profile breakdown lines."""
    parsed: dict[str, Any] = {
        "verify_breakdown": {},
    }
    for line in lines:
        if "prompt_tokens=" in line:
            fields = dict(TURN_FIELD.findall(line))
            if all(k in fields for k in TURN_COUNTS + TURN_TIMES):
                parsed.update({k: int(fields[k]) for k in TURN_COUNTS})
                for k in TURN_TIMES:
                    parsed[k.replace("/", "_")] = float(fields[k])
                for k in ("spec_proposed", "spec_accepted"):
                    if k in fields:
                        parsed[k] = int(fields[k])
                    else:
                        parsed.pop(k, None)
                continue
        m = DRAFT_RE.search(line)
        if m:
            parsed["spec_tag"] = m.group("tag")
            parsed["draft_calls"] = int(m.group("calls"))
            parsed["draft_mean_ms"] = round(float(m.group("mean_ms")), 4)
            if m.group("temp_scale") is not None:
                parsed["draft_temp_scale"] = float(m.group("temp_scale"))
            if m.group("overlap") is not None:
                parsed["draft_overlap"] = float(m.group("overlap"))
            continue
        m = VERIFY_RE.search(line)
        if m:
            parsed["spec_tag"] = m.group("tag")
            key = f"M{int(m.group('m'))}"
            parsed["verify_breakdown"][key] = {
                "calls": int(m.group("calls")),
                "mean_ms": round(float(m.group("mean_ms")), 4),
            }
            continue
        m = ROUNDS_RE.search(line)
        if m:
            parsed["spec_tag"] = m.group("tag")
            parsed["rounds"] = int(m.group("rounds"))
            parsed["graph_rounds"] = int(m.group("graph_rounds"))
            parsed["hybrid_sam_rounds"] = int(m.group("hybrid_sam_rounds"))
            parsed["adaptive"] = bool(int(m.group("adaptive")))
            parsed["adaptive_fallback"] = bool(int(m.group("fallback")))
    return parsed


class ManagedServer:
    """Starts and cleanly stops a single fusionrt serve instance with non-blocking log capture."""

    def __init__(
        self,
        bin_path: Path,
        model_path: str,
        extra_args: list[str],
        port: int,
        host: str = "127.0.0.1",
        extra_env: dict[str, str] | None = None,
        echo_logs: bool = False,
    ) -> None:
        self.bin_path = bin_path
        self.model_path = model_path
        self.extra_args = extra_args
        self.host = host
        self.port = port
        self.extra_env = extra_env or {}
        self.echo_logs = echo_logs
        self.base_url = f"http://{host}:{port}"
        self._heat_dir: tempfile.TemporaryDirectory | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._logs: list[str] = []
        self._lock = threading.Lock()
        self._reader: threading.Thread | None = None

    def _drain(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            text = line.rstrip("\r\n")
            with self._lock:
                self._logs.append(text)
            if self.echo_logs:
                print(f"  [srv] {text}", flush=True)

    def log_cursor(self) -> int:
        with self._lock:
            return len(self._logs)

    def logs_since(self, cursor: int) -> list[str]:
        with self._lock:
            return list(self._logs[cursor:])

    def start(self) -> None:
        cmd = [
            str(self.bin_path),
            "serve",
            "--model",
            self.model_path,
            "--host",
            self.host,
            "--port",
            str(self.port),
            *self.extra_args,
        ]
        # --moe-fprof selects input only. Never train the daily cache on probes.
        self._heat_dir = tempfile.TemporaryDirectory(prefix="fusionrt-spec-")
        cmd.extend(["--save-moe-fprof", str(Path(self._heat_dir.name) / "probe.fprof")])
        env = dict(os.environ)
        env.update(self.extra_env)
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        self._reader = threading.Thread(target=self._drain, name="fusionrt-log-drain", daemon=True)
        self._reader.start()

    def wait_ready(self, warmup: str, timeout_s: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        last_health: dict[str, Any] = {}
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                tail = "\n".join(self.logs_since(max(0, self.log_cursor() - 30)))
                raise RuntimeError(
                    f"fusionrt serve exited early with rc={self._proc.returncode}\n{tail}"
                )
            try:
                status, body = http_json(f"{self.base_url}/health", timeout=2.0)
                if status == 200 and isinstance(body, dict):
                    last_health = body
                    service_ready = bool(body.get("service_ready", False))
                    if service_ready:
                        if warmup == "cold":
                            return body
                        w = body.get("warmup")
                        if isinstance(w, dict):
                            if w.get("complete") is True:
                                return body
                        elif body.get("warmup_state") == "complete":
                            return body
            except (OSError, urllib.error.URLError, ValueError):
                pass
            time.sleep(0.1)
        tail = "\n".join(self.logs_since(max(0, self.log_cursor() - 25)))
        raise TimeoutError(
            f"Timed out after {timeout_s:.0f}s waiting for /health (warmup={warmup}); "
            f"last_health={json.dumps(last_health)}\n{tail}"
        )

    def stop(self) -> None:
        try:
            self._stop_worker()
        finally:
            if self._heat_dir is not None:
                self._heat_dir.cleanup()
                self._heat_dir = None

    def _stop_worker(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5.0)
        finally:
            if self._reader is not None:
                self._reader.join(timeout=2.0)
                self._reader = None
            self._proc = None

    def __enter__(self) -> ManagedServer:
        try:
            self.start()
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()


def compute_clock_normalized(tok_s: float, mean_clock_mhz: float | None) -> float | None:
    if tok_s <= 0.0 or not mean_clock_mhz or mean_clock_mhz <= 0.0:
        return None
    return round(tok_s / (mean_clock_mhz / 1000.0), 3)


def run_chat_request(
    server: ManagedServer,
    messages: list[dict[str, str]],
    mode: str,
    max_tokens: int,
    seed: int,
    gpu_index: int,
    poll_ms: int,
    request_timeout: float | None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": False,
        **MODE_PARAMS[mode],
    }
    if mode == "stochastic":
        body["seed"] = seed
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort

    health_before: dict[str, Any] = {}
    try:
        _, health_before = http_json(f"{server.base_url}/health", timeout=2.0)
    except Exception:
        pass

    cursor = server.log_cursor()
    sampler = GpuTelemetrySampler(gpu_index=gpu_index, interval_ms=poll_ms)
    sampler.start()
    t0 = time.perf_counter()
    try:
        status, resp = http_json(f"{server.base_url}/v1/chat/completions", payload=body, timeout=request_timeout)
    finally:
        wall_s = time.perf_counter() - t0
        gpu = sampler.stop()

    # Allow the server's final std::clog line to flush into the pipe.
    deadline = time.monotonic() + 1.5
    logs: list[str] = []
    log_stats: dict[str, Any] = {}
    while time.monotonic() < deadline:
        logs = server.logs_since(cursor)
        log_stats = parse_server_logs(logs)
        if "decode_tok_s" in log_stats:
            break
        time.sleep(0.05)

    if status != 200:
        raise RuntimeError(f"HTTP {status} from /v1/chat/completions: {json.dumps(resp)[:400]}")

    health_after: dict[str, Any] = {}
    try:
        _, health_after = http_json(f"{server.base_url}/health", timeout=2.0)
    except Exception:
        pass

    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = resp.get("usage") or {}
    diag = resp.get("fusionrt_diagnostics") or {}

    gen_tokens = int(log_stats.get("generated_tokens", usage.get("completion_tokens", 0)))
    tok_s = float(log_stats.get("decode_tok_s", 0.0))
    decode_ms = log_stats.get("decode_ms", 0.0)
    if gen_tokens < 2 or not all(math.isfinite(v) and v > 0 for v in (tok_s, decode_ms)):
        raise RuntimeError("No valid decode measurement; wall time includes prefill")
    if "completion_tokens" in usage and gen_tokens != usage["completion_tokens"]:
        raise RuntimeError("Server log and response token counts differ")

    spec_proposed = int(log_stats.get("spec_proposed", diag.get("spec_proposed", 0)))
    spec_accepted = int(log_stats.get("spec_accepted", diag.get("spec_accepted", 0)))
    accept_rate = (spec_accepted / spec_proposed) if spec_proposed > 0 else 0.0
    rounds = int(log_stats.get("rounds", 0))
    mean_accept_len = (1.0 + spec_accepted / rounds) if rounds > 0 else None

    mean_clock_mhz = gpu.get("mean_clock_mhz")
    tok_s_per_ghz = compute_clock_normalized(tok_s, mean_clock_mhz)

    result: dict[str, Any] = {
        "tok_s": round(tok_s, 3),
        "tok_s_per_ghz": tok_s_per_ghz,
        "wall_s": round(wall_s, 3),
        "prefill_ms": round(float(log_stats.get("prefill_ms", 0.0)), 2),
        "decode_ms": round(float(log_stats.get("decode_ms", 0.0)), 2),
        "prompt_tokens": int(log_stats.get("prompt_tokens", usage.get("prompt_tokens", 0))),
        "cached_tokens": int(log_stats.get("cached_tokens", 0)),
        "generated_tokens": gen_tokens,
        "finish_reason": choice.get("finish_reason"),
        "spec_active": bool(diag.get("speculative_active", spec_proposed > 0)),
        "spec_mode": diag.get("speculative_mode", ""),
        "spec_proposed": spec_proposed,
        "spec_accepted": spec_accepted,
        "accept_rate": round(accept_rate, 4),
        "accept_pct": round(accept_rate * 100.0, 2),
        "mean_accept_len": round(mean_accept_len, 3) if mean_accept_len is not None else None,
        "rounds": rounds,
        "graph_rounds": int(log_stats.get("graph_rounds", 0)),
        "draft_mean_ms": log_stats.get("draft_mean_ms"),
        "verify_breakdown": log_stats.get("verify_breakdown", {}),
        "gpu": gpu,
        "warmup_before": health_before.get("warmup"),
        "warmup_after": health_after.get("warmup"),
        "process_ram_bytes_after": health_after.get("process_ram_bytes"),
        "content": msg.get("content") or "",
        "reasoning_content": msg.get("reasoning_content") or "",
    }
    return result


def format_verify_summary(breakdown: dict[str, Any]) -> str:
    if not breakdown:
        return "-"
    parts = []
    for k in sorted(breakdown.keys(), key=lambda x: int(x[1:]) if x.startswith("M") and x[1:].isdigit() else 999):
        entry = breakdown[k]
        if isinstance(entry, dict) and "mean_ms" in entry:
            parts.append(f"{k}:{entry['mean_ms']:.1f}ms({entry.get('calls', 0)})")
    return " ".join(parts) if parts else "-"


def aggregate_repeats(runs: list[dict[str, Any]]) -> dict[str, Any]:
    if len(runs) == 1:
        r = dict(runs[0])
        r.pop("content", None)
        r.pop("reasoning_content", None)
        return r
    tok_s_vals = [float(r["tok_s"]) for r in runs if r.get("tok_s") is not None]
    norm_vals = [float(r["tok_s_per_ghz"]) for r in runs if r.get("tok_s_per_ghz") is not None]
    clk_vals = [float(r["gpu"]["mean_clock_mhz"]) for r in runs if r.get("gpu", {}).get("mean_clock_mhz")]
    pwr_vals = [float(r["gpu"]["mean_power_w"]) for r in runs if r.get("gpu", {}).get("mean_power_w")]
    tmp_vals = [float(r["gpu"]["mean_temp_c"]) for r in runs if r.get("gpu", {}).get("mean_temp_c")]
    merged = dict(runs[-1])
    merged.pop("content", None)
    merged.pop("reasoning_content", None)
    merged["repeats"] = len(runs)
    intervals = sum(r["generated_tokens"] - 1 for r in runs)
    elapsed = sum(r["decode_ms"] for r in runs)
    if elapsed <= 0 or intervals <= 0:
        raise ValueError("invalid cumulative decode timing")
    merged["tok_s"] = round(1000.0 * intervals / elapsed, 3)
    merged["total_decode_intervals"] = intervals
    merged["total_decode_ms"] = round(elapsed, 3)
    merged["repeat_work"] = [
        [r["prompt_tokens"], r["cached_tokens"], r["generated_tokens"], r["finish_reason"]] for r in runs
    ]
    merged["tok_s_per_ghz"] = round(statistics.median(norm_vals), 3) if norm_vals else None
    proposed = sum(r["spec_proposed"] for r in runs)
    accepted = sum(r["spec_accepted"] for r in runs)
    merged["spec_proposed"], merged["spec_accepted"] = proposed, accepted
    rate = accepted / proposed if proposed else 0.0
    merged["accept_pct"], merged["accept_rate"] = round(100 * rate, 2), round(rate, 4)
    merged["gpu"] = dict(merged.get("gpu", {}))
    if clk_vals:
        merged["gpu"]["mean_clock_mhz"] = round(statistics.median(clk_vals), 2)
    if pwr_vals:
        merged["gpu"]["mean_power_w"] = round(statistics.median(pwr_vals), 2)
    if tmp_vals:
        merged["gpu"]["mean_temp_c"] = round(statistics.median(tmp_vals), 2)
    merged["repeat_tok_s"] = [round(v, 3) for v in tok_s_vals]
    merged["repeat_tok_s_per_ghz"] = [round(v, 3) for v in norm_vals]
    return merged


def run_benchmark(args: argparse.Namespace) -> int:
    bin_path = Path(args.bin)
    if not bin_path.is_file():
        print(f"error: fusionrt binary not found: {bin_path}", file=sys.stderr)
        return 2

    config_names = [c.strip() for c in args.configs.split(",") if c.strip()]
    mode_names = [m.strip() for m in args.modes.split(",") if m.strip()]
    task_names = [t.strip() for t in args.tasks.split(",") if t.strip()]

    for name in config_names:
        if name not in BUILTIN_CONFIGS:
            print(f"error: unknown config '{name}' (choices: {', '.join(BUILTIN_CONFIGS)})", file=sys.stderr)
            return 2
    for mode in mode_names:
        if mode not in MODE_PARAMS:
            print(f"error: unknown mode '{mode}' (choices: {', '.join(MODE_PARAMS)})", file=sys.stderr)
            return 2
    for task in task_names:
        if task not in BUILTIN_TASKS:
            print(f"error: unknown task '{task}' (choices: {', '.join(BUILTIN_TASKS)})", file=sys.stderr)
            return 2

    report: dict[str, Any] = {
        "schema_version": "spec_regression_gate.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bin": str(bin_path),
        "warmup": args.warmup,
        "max_tokens": args.max_tokens,
        "repeats": args.repeats,
        "seed": args.seed,
        "reasoning_effort": args.reasoning_effort,
        "poll_ms": args.poll_ms,
        "cases": {},
    }

    failed = False
    for cfg_name in config_names:
        cfg = BUILTIN_CONFIGS[cfg_name]
        model_path = args.model or cfg.model_path
        if not Path(model_path).exists():
            print(f"[SKIP] {cfg_name}: model path missing: {model_path}", file=sys.stderr)
            report["cases"][cfg_name] = {"skipped": True, "reason": f"missing model: {model_path}"}
            continue

        # For cold warmup, start a fresh server per (mode, task) so each task truly hits t+0s cold state.
        # For warm warmup, start once per config and wait until /health warmup.complete == True.
        if args.warmup == "cold":
            for mode in mode_names:
                for task in task_names:
                    case_key = f"{cfg_name}/{mode}/{task}"
                    runs: list[dict[str, Any]] = []
                    try:
                        for rep in range(args.repeats):
                            port = args.port or pick_free_port(args.host)
                            print(f"==> {case_key} [cold rep {rep + 1}/{args.repeats}]", flush=True)
                            with ManagedServer(
                                bin_path,
                                model_path,
                                list(cfg.serve_args),
                                port=port,
                                host=args.host,
                                extra_env=dict(cfg.profile_env),
                                echo_logs=args.verbose,
                            ) as srv:
                                srv.wait_ready(warmup="cold", timeout_s=args.startup_timeout)
                                res = run_chat_request(
                                    srv,
                                    BUILTIN_TASKS[task],
                                    mode=mode,
                                    max_tokens=args.max_tokens,
                                    seed=args.seed + rep,
                                    gpu_index=args.gpu_index,
                                    poll_ms=args.poll_ms,
                                    request_timeout=args.request_timeout,
                                    reasoning_effort=args.reasoning_effort,
                                )
                                runs.append(res)
                        summary = aggregate_repeats(runs)
                        summary["config"] = cfg_name
                        summary["mode"] = mode
                        summary["task"] = task
                        report["cases"][case_key] = summary
                        _print_case_line(case_key, summary)
                    except Exception as e:
                        print(f"  [FAIL] {case_key}: {e}", file=sys.stderr)
                        report["cases"][case_key] = {"config": cfg_name, "mode": mode, "task": task, "error": str(e)}
                        failed = True
        else:
            port = args.port or pick_free_port(args.host)
            print(f"==> Starting {cfg_name} ({cfg.description}) on {args.host}:{port} [warmup=warm]", flush=True)
            try:
                with ManagedServer(
                    bin_path,
                    model_path,
                    list(cfg.serve_args),
                    port=port,
                    host=args.host,
                    extra_env=dict(cfg.profile_env),
                    echo_logs=args.verbose,
                ) as srv:
                    health = srv.wait_ready(warmup="warm", timeout_s=args.startup_timeout)
                    w = health.get("warmup") or {}
                    print(
                        f"    ready: warmup.complete={w.get('complete')} "
                        f"l2_slots={w.get('pinned_l2_slots', 0)}/{w.get('pinned_l2_target_slots', 0)}",
                        flush=True,
                    )
                    for mode in mode_names:
                        for task in task_names:
                            case_key = f"{cfg_name}/{mode}/{task}"
                            runs = []
                            try:
                                for rep in range(args.repeats):
                                    res = run_chat_request(
                                        srv,
                                        BUILTIN_TASKS[task],
                                        mode=mode,
                                        max_tokens=args.max_tokens,
                                        seed=args.seed + rep,
                                        gpu_index=args.gpu_index,
                                        poll_ms=args.poll_ms,
                                        request_timeout=args.request_timeout,
                                        reasoning_effort=args.reasoning_effort,
                                    )
                                    runs.append(res)
                                summary = aggregate_repeats(runs)
                                summary["config"] = cfg_name
                                summary["mode"] = mode
                                summary["task"] = task
                                report["cases"][case_key] = summary
                                _print_case_line(case_key, summary)
                            except Exception as e:
                                print(f"  [FAIL] {case_key}: {e}", file=sys.stderr)
                                report["cases"][case_key] = {
                                    "config": cfg_name,
                                    "mode": mode,
                                    "task": task,
                                    "error": str(e),
                                }
                                failed = True
            except Exception as e:
                print(f"  [FAIL] {cfg_name} startup: {e}", file=sys.stderr)
                report["cases"][cfg_name] = {"config": cfg_name, "error": str(e)}
                failed = True

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote report: {out_path}", flush=True)

    return 1 if failed else 0


def _print_case_line(case_key: str, s: dict[str, Any]) -> None:
    gpu = s.get("gpu") or {}
    clk = gpu.get("mean_clock_mhz")
    pwr = gpu.get("mean_power_w")
    tmp = gpu.get("mean_temp_c")
    clk_str = f"{clk:.0f}MHz" if clk is not None else "n/a"
    pwr_str = f"{pwr:.0f}W" if pwr is not None else "n/a"
    tmp_str = f"{tmp:.0f}C" if tmp is not None else "n/a"
    ver_str = format_verify_summary(s.get("verify_breakdown") or {})
    print(
        f"  {case_key}: {s['tok_s']:.2f} tok/s "
        f"({clk_str}, {pwr_str}, {tmp_str}) | accept={s['accept_pct']:.1f}% "
        f"({s['spec_accepted']}/{s['spec_proposed']}) | verify=[{ver_str}]",
        flush=True,
    )


def first_diff_snippet(a: str, b: str, context: int = 32) -> str:
    n = min(len(a), len(b))
    idx = n
    for i in range(n):
        if a[i] != b[i]:
            idx = i
            break
    lo = max(0, idx - context)
    return f"offset={idx} ar={a[lo:idx + context]!r} vs spec={b[lo:idx + context]!r}"


def run_parity(args: argparse.Namespace) -> int:
    bin_path = Path(args.bin)
    if not bin_path.is_file():
        print(f"error: fusionrt binary not found: {bin_path}", file=sys.stderr)
        return 2

    cfg_name = args.configs.split(",")[0].strip() if args.configs else "bonsai_mtp"
    if cfg_name not in BUILTIN_CONFIGS:
        print(f"error: unknown config '{cfg_name}'", file=sys.stderr)
        return 2
    cfg = BUILTIN_CONFIGS[cfg_name]
    model_path = args.model or cfg.model_path
    if not Path(model_path).exists():
        print(f"error: model path missing: {model_path}", file=sys.stderr)
        return 2

    def run_multi_turn(label: str, serve_args: tuple[str, ...]) -> list[dict[str, Any]]:
        port = args.port or pick_free_port(args.host)
        print(f"==> Parity [{label}] starting {cfg_name} on {args.host}:{port}", flush=True)
        turns_out: list[dict[str, Any]] = []
        history: list[dict[str, str]] = [
            {"role": "system", "content": "You are a precise systems assistant. Keep answers deterministic and concise."}
        ]
        with ManagedServer(
            bin_path,
            model_path,
            list(serve_args),
            port=port,
            host=args.host,
            extra_env=dict(cfg.profile_env),
            echo_logs=args.verbose,
        ) as srv:
            srv.wait_ready(warmup=args.warmup, timeout_s=args.startup_timeout)
            for idx, prompt in enumerate(PARITY_TURNS, start=1):
                history.append({"role": "user", "content": prompt})
                res = run_chat_request(
                    srv,
                    history,
                    mode="greedy",
                    max_tokens=args.parity_max_tokens,
                    seed=args.seed,
                    gpu_index=args.gpu_index,
                    poll_ms=args.poll_ms,
                    request_timeout=args.request_timeout,
                    reasoning_effort=args.reasoning_effort,
                )
                asst_msg: dict[str, str] = {"role": "assistant", "content": res["content"]}
                if res["reasoning_content"]:
                    asst_msg["reasoning_content"] = res["reasoning_content"]
                history.append(asst_msg)
                turns_out.append(res)
                print(
                    f"  [{label}] turn {idx}/{len(PARITY_TURNS)}: gen={res['generated_tokens']} tok "
                    f"cached={res['cached_tokens']} tok_s={res['tok_s']:.2f} "
                    f"accept={res['spec_accepted']}/{res['spec_proposed']}",
                    flush=True,
                )
        return turns_out

    ar_turns = run_multi_turn("AR", cfg.ar_args)
    spec_turns = run_multi_turn("SPEC", cfg.serve_args)

    print("\n| Turn | AR tok | Spec tok | Spec Accept | Content Match | Reasoning Match | Status |")
    print("| :--- | ---: | ---: | ---: | :--- | :--- | :--- |")
    all_ok = True
    total_proposed = 0
    turn_reports: list[dict[str, Any]] = []
    for idx, (ar, sp) in enumerate(zip(ar_turns, spec_turns), start=1):
        content_eq = ar["content"] == sp["content"]
        reason_eq = ar["reasoning_content"] == sp["reasoning_content"]
        tokens_eq = ar["generated_tokens"] == sp["generated_tokens"]
        total_proposed += int(sp["spec_proposed"])
        ok = content_eq and reason_eq and tokens_eq
        if not ok:
            all_ok = False
        status = "PASS" if ok else "MISMATCH"
        print(
            f"| Turn {idx} | {ar['generated_tokens']} | {sp['generated_tokens']} | "
            f"{sp['spec_accepted']}/{sp['spec_proposed']} ({sp['accept_pct']:.1f}%) | "
            f"{'YES' if content_eq else 'NO'} | {'YES' if reason_eq else 'NO'} | {status} |"
        )
        detail: dict[str, Any] = {
            "turn": idx,
            "ar_tokens": ar["generated_tokens"],
            "spec_tokens": sp["generated_tokens"],
            "spec_proposed": sp["spec_proposed"],
            "spec_accepted": sp["spec_accepted"],
            "content_match": content_eq,
            "reasoning_match": reason_eq,
            "pass": ok,
        }
        if not content_eq:
            diff = first_diff_snippet(ar["content"], sp["content"])
            detail["content_diff"] = diff
            print(f"  content diff (turn {idx}): {diff}", file=sys.stderr)
        if not reason_eq:
            diff = first_diff_snippet(ar["reasoning_content"], sp["reasoning_content"])
            detail["reasoning_diff"] = diff
            print(f"  reasoning diff (turn {idx}): {diff}", file=sys.stderr)
        turn_reports.append(detail)

    if total_proposed == 0:
        print("error: speculative run proposed 0 tokens (speculation did not activate)", file=sys.stderr)
        all_ok = False

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "schema_version": "spec_regression_parity.v1",
                    "config": cfg_name,
                    "pass": all_ok,
                    "total_spec_proposed": total_proposed,
                    "turns": turn_reports,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
    return 0 if all_ok else 1


def _extract_case_metrics(entry: dict[str, Any]) -> tuple[float, float | None, float | None, float]:
    tok_s = float(entry.get("tok_s", entry.get("warm_tok_s", 0.0)))
    gpu = entry.get("gpu") or {}
    clk = gpu.get("mean_clock_mhz", entry.get("mean_clock_mhz"))
    clk_f = float(clk) if clk is not None and float(clk) > 0 else None
    norm = entry.get("tok_s_per_ghz")
    if norm is None and clk_f is not None and tok_s > 0:
        norm = tok_s / (clk_f / 1000.0)
    norm_f = float(norm) if norm is not None else None
    acc = float(entry.get("accept_pct", 0.0))
    return tok_s, clk_f, norm_f, acc


def compare_reports(baseline_path: Path, candidate_path: Path, max_drop_pct: float) -> int:
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    cand = json.loads(candidate_path.read_text(encoding="utf-8"))
    base_cases: dict[str, Any] = base.get("cases", {})
    cand_cases: dict[str, Any] = cand.get("cases", {})

    if not math.isfinite(max_drop_pct) or max_drop_pct < 0:
        print("error: invalid max drop", file=sys.stderr)
        return 2
    if base_cases.keys() != cand_cases.keys() or any(
        base.get(k) != cand.get(k) for k in ("warmup", "max_tokens", "repeats", "seed", "reasoning_effort")
    ):
        print("error: case set or workload differs", file=sys.stderr)
        return 2
    shared = list(cand_cases)
    if not shared:
        print("error: no matching cases found between baseline and candidate JSON", file=sys.stderr)
        return 2

    print(
        "| Case | Base tok/s | Cand tok/s | Raw Delta | Base GHz | Cand GHz | "
        "Base tok/s/GHz | Cand tok/s/GHz | Norm Delta | Accept% (B->C) | Verify (Cand) | Status |"
    )
    print(
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |"
    )

    regressions = 0
    compared = 0
    incomplete = False

    for name in shared:
        b = base_cases[name]
        c = cand_cases[name]
        if (b.get("error") or c.get("error") or b.get("skipped") or c.get("skipped")
                or any(b.get(k) != c.get(k) for k in ("generated_tokens", "prompt_tokens", "cached_tokens", "finish_reason", "repeat_work"))):
            incomplete = True
            print(f"| {name} | - | - | - | - | - | - | - | - | - | - | SKIP/ERR |")
            continue

        b_tps, b_clk, b_norm, b_acc = _extract_case_metrics(b)
        c_tps, c_clk, c_norm, c_acc = _extract_case_metrics(c)
        if not all(math.isfinite(v) and v > 0 for v in (b_tps, c_tps)):
            print(f"error: {name} missing valid decode throughput", file=sys.stderr)
            incomplete = True
            continue
        raw_delta = (c_tps - b_tps) / b_tps * 100.0

        if b_norm is not None and c_norm is not None and b_norm > 0:
            norm_delta: float | None = (c_norm - b_norm) / b_norm * 100.0
        else:
            norm_delta = None

        flags: list[str] = []
        if raw_delta < -max_drop_pct:
            flags.append("REGRESS")
            regressions += 1
        elif raw_delta > max_drop_pct:
            flags.append("IMPROVED")
        else:
            flags.append("PASS")
        compared += 1

        b_ghz_s = f"{b_clk / 1000.0:.2f}" if b_clk else "-"
        c_ghz_s = f"{c_clk / 1000.0:.2f}" if c_clk else "-"
        b_norm_s = f"{b_norm:.2f}" if b_norm is not None else "-"
        c_norm_s = f"{c_norm:.2f}" if c_norm is not None else "-"
        norm_d_s = f"{norm_delta:+.1f}%" if norm_delta is not None else "-"
        ver_s = format_verify_summary(c.get("verify_breakdown") or {})
        print(
            f"| {name} | {b_tps:.2f} | {c_tps:.2f} | {raw_delta:+.1f}% | "
            f"{b_ghz_s} | {c_ghz_s} | {b_norm_s} | {c_norm_s} | {norm_d_s} | "
            f"{b_acc:.1f}%->{c_acc:.1f}% | {ver_s} | {' '.join(flags)} |"
        )

    print(
        f"\nSummary: compared={compared}, regressions={regressions}, threshold=-{max_drop_pct:.1f}% measured tok/s"
    )
    if incomplete or compared == 0:
        return 2
    return 1 if regressions > 0 else 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Measured speculative decoding throughput and greedy parity suite for FusionRT."
    )
    ap.add_argument("--bin", default=str(default_binary_path()), help="Path to fusionrt executable")
    ap.add_argument(
        "--configs",
        default="bonsai_mtp,qwen38_fastmtp,qwen4_dflash2",
        help="Comma-separated built-in configs (default: bonsai_mtp,qwen38_fastmtp,qwen4_dflash2)",
    )
    ap.add_argument("--model", default=None, help="Override model path for a single selected config")
    ap.add_argument(
        "--modes",
        default="greedy,stochastic",
        help="Comma-separated sampling modes: greedy, stochastic (T=1.0, top_p=0.95, top_k=20)",
    )
    ap.add_argument(
        "--tasks",
        default=",".join(BUILTIN_TASKS.keys()),
        help=f"Comma-separated prompt tasks ({', '.join(BUILTIN_TASKS.keys())})",
    )
    ap.add_argument(
        "--warmup",
        choices=("cold", "warm"),
        default="warm",
        help="cold: fire at t+0s on /health service_ready=True; warm: wait for warmup.complete==True",
    )
    ap.add_argument("--max-tokens", type=int, default=256, help="Max output tokens per benchmark task")
    ap.add_argument("--repeats", type=int, default=1, help="Repeats per (config, mode, task); total decode intervals divided by total decode time")
    ap.add_argument("--seed", type=int, default=42, help="Base seed for stochastic mode")
    ap.add_argument("--reasoning-effort", default=None, help="Optional reasoning_effort override sent in request")
    ap.add_argument("--host", default="127.0.0.1", help="Server bind host")
    ap.add_argument("--port", type=int, default=0, help="Server bind port (0 = auto free port)")
    ap.add_argument("--gpu-index", type=int, default=0, help="GPU index passed to nvidia-smi")
    ap.add_argument("--poll-ms", type=int, default=250, help="GPU clock/power/temp polling interval in ms")
    ap.add_argument("--startup-timeout", type=float, default=300.0, help="Seconds to wait for /health ready")
    ap.add_argument("--request-timeout", type=float, default=None, help="Optional per-request HTTP timeout in seconds")
    ap.add_argument("--output", default=None, help="Write JSON results to this path")
    ap.add_argument("--verbose", action="store_true", help="Echo server stdout/stderr logs live")
    ap.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASELINE_JSON", "CANDIDATE_JSON"),
        default=None,
        help="Compare baseline and candidate JSON reports and flag >max-drop-pct measured decode regressions",
    )
    ap.add_argument(
        "--max-drop-pct",
        type=float,
        default=0.0,
        help="Flag measured decode throughput drops above this percentage (default: 0)",
    )
    ap.add_argument(
        "--parity",
        action="store_true",
        help="Run multi-turn greedy exact parity check (AR vs speculative, default bonsai_mtp)",
    )
    ap.add_argument(
        "--parity-max-tokens",
        type=int,
        default=128,
        help="Max output tokens per turn in --parity mode (default: 128)",
    )
    ap.add_argument("--list-configs", action="store_true", help="Print built-in machine configs and exit")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.list_configs:
        for name, cfg in BUILTIN_CONFIGS.items():
            exists = "OK" if Path(cfg.model_path).exists() else "MISSING"
            print(f"{name} [{exists}]: {cfg.model_path}")
            print(f"  serve: {' '.join(cfg.serve_args)}")
            print(f"  ar:    {' '.join(cfg.ar_args)}")
        return 0

    if args.compare:
        return compare_reports(Path(args.compare[0]), Path(args.compare[1]), args.max_drop_pct)

    if args.parity:
        if "--configs" not in (argv if argv is not None else sys.argv[1:]):
            args.configs = "bonsai_mtp"
        return run_parity(args)

    return run_benchmark(args)


if __name__ == "__main__":
    raise SystemExit(main())
