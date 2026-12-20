#!/usr/bin/env python3
"""Check CUDA MoE placement invariance using two serial eval-logits runs.

Example (choose resident counts that fit the model and device):
  python scripts/compare_logits.py --experts 82 81 -- --model MODEL --prompt "Test" --moe-dynamic-cache

Use --repeat-auto to repeat automatic expert placement with the same environment.
Use --prefill-cpu-share instead of --experts to compare the shared window
with CPU sharing disabled (reference) and automatic (candidate).
Use equal counts for a repeatability control. Step compares every position.
Prefill compares only the final row. Exit 0 for identical finite float32 bits,
1 for drift, 2 for invalid inputs or failed runs. Placement describes the
initial plan, not individual expert transfers during execution.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def read_logits_binary(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        header = f.read(12)
        if len(header) != 12 or header[:4] != b"FRLG":
            raise ValueError(f"Invalid FRLG header in {path}")
        rows, vocab = struct.unpack("<ii", header[4:])
        if rows <= 0 or vocab <= 0 or path.stat().st_size != 12 + rows * vocab * 4:
            raise ValueError(f"Invalid FRLG size for {rows}x{vocab} in {path}")
        return np.fromfile(f, dtype="<f4").reshape(rows, vocab)


def compare(ref, got):
    if ref.shape != got.shape:
        raise ValueError(f"Shape mismatch {ref.shape} vs {got.shape}")
    first = first_top1 = None
    different = top1_hits = 0
    max_abs = 0.0
    errors = []
    for pos, (a, b) in enumerate(zip(ref, got)):
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"Non-finite logits at row {pos}")
        ref_id, got_id = int(a.argmax()), int(b.argmax())
        if ref_id == got_id:
            top1_hits += 1
        elif first_top1 is None:
            first_top1 = dict(row=pos, reference=ref_id, candidate=got_id)
        mask = a.view("<u4") != b.view("<u4")
        different += int(np.count_nonzero(mask))
        if first is None and mask.any():
            col = int(mask.argmax())
            first = dict(row=pos, vocab_id=col, reference=float(a[col]), candidate=float(b[col]))
        x = a.astype(np.float64)
        norm = np.linalg.norm(x)
        diff = x - b
        max_abs = max(max_abs, float(np.abs(diff).max()))
        delta = np.linalg.norm(diff)
        errors.append(float(delta / norm) if norm else (None if delta else 0.0))
    mean = None if None in errors else sum(errors) / len(errors)
    return dict(rows=len(ref), top1_hits=top1_hits, different_values=different,
                first_difference=first, first_top1_difference=first_top1,
                max_abs=max_abs, mean_row_rel_l2=mean)


def window_plan(log, automatic):
    lines = [line for line in log.splitlines() if line.startswith("MoE readonly prefill: shared double window ")]
    if len(lines) != 1:
        raise ValueError("Expected one shared double window plan; check input length and memory budget")
    fields = dict(item.split("=", 1) for item in lines[0].split() if "=" in item)
    share = float(fields.pop("hybrid_cpu_share")) if "hybrid_cpu_share" in fields else None
    if automatic:
        if share is None or not 0 < share <= 1:
            raise ValueError("Automatic prefill did not plan hybrid CPU sharing")
    elif share is not None:
        raise ValueError("Reference unexpectedly enabled CPU sharing")
    plan = {key: int(fields[key]) for key in ("layers", "borrowed_slots", "borrowed_bytes")}
    if "donor_pools" in fields:
        plan["donor_pools"] = int(fields["donor_pools"])
    completed = [line for line in log.splitlines() if line.startswith("MoE shared prefill completed: ")]
    if len(completed) != 1:
        raise ValueError("Expected one completed shared prefill report")
    counts = dict(item.split("=", 1) for item in completed[0].split() if "=" in item)
    work = {key: int(counts[key]) for key in ("window_calls", "cpu_calls", "cpu_routes")}
    calls, cpu, routes = work["window_calls"], work["cpu_calls"], work["cpu_routes"]
    if calls <= 0 or not 0 <= cpu <= calls or routes < cpu or (cpu == 0 and routes != 0):
        raise ValueError("Inconsistent shared prefill counters")
    if automatic != (cpu > 0):
        raise ValueError("Expected CPU execution only in the automatic prefill run")
    return plan, share, work


@dataclass
class Run:
    meta: dict
    logits: np.ndarray
    slots: list[int]
    layout: str
    window: dict | None
    share: float | None
    work: dict | None


def run(exe, args, mode, count, output, automatic=False):
    cmd = [exe, "eval-logits", *args, "--mode", mode]
    env = os.environ.copy()
    check_share = count is None and automatic is not None
    if check_share:
        if automatic:
            env.pop("FUSIONRT_PREFILL_CPU_SHARE", None)
        else:
            env["FUSIONRT_PREFILL_CPU_SHARE"] = "0"
    elif count is not None:
        cmd.extend(["--moe-gpu-experts", str(count)])
    proc = subprocess.run([*cmd, "--output", str(output)], env=env, capture_output=True,
                          encoding="utf-8", errors="replace")
    if proc.returncode:
        raise ValueError(proc.stderr or proc.stdout or f"eval-logits exited {proc.returncode}")
    plans = re.findall(r"MoE placement gpu_resident_total=(\d+) .* layout=(\S+) .*?gpu_experts=([0-9,]+)", proc.stderr)
    if len(plans) != 1:
        raise ValueError("Expected one MoE placement report")
    total, layout, slots = plans[0]
    sizes = list(map(int, slots.split(",")))
    if sum(sizes) != int(total):
        raise ValueError("Inconsistent MoE placement totals")
    # Dense layers in mixed architectures report zero slots.
    if count is not None and (layout != "explicit" or count not in sizes or set(sizes) - {0, count}):
        raise ValueError(f"Requested {count} experts per layer, got {sizes}")
    if count is None and layout == "explicit":
        raise ValueError("Expected automatic expert placement")
    window, share, work = window_plan(proc.stderr, automatic) if check_share else (None, None, None)
    meta = json.loads(proc.stdout)
    logits = read_logits_binary(output)
    if not isinstance(meta["tokens"], list) or not meta["tokens"]:
        raise ValueError("Missing input token IDs")
    rows = len(meta["tokens"]) if mode == "step" else 1
    if meta["mode"] != mode or logits.shape != (rows, meta["vocab_size"]):
        raise ValueError("Inconsistent eval-logits output")
    if mode == "step":
        if meta.get("step_rows") != rows or meta.get("step_argmax") != logits.argmax(axis=1).tolist():
            raise ValueError("Step metadata disagrees with binary logits")
    elif meta.get("prefill_argmax") != int(logits[0].argmax()):
        raise ValueError("Prefill argmax disagrees with binary logits")
    return Run(meta, logits, sizes, layout, window, share, work)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exe", default="build/next/wg/fusionrt.exe")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--repeat-auto", action="store_true")
    group.add_argument("--prefill-cpu-share", action="store_true")
    group.add_argument("--experts", nargs=2, type=int, metavar=("REFERENCE", "CANDIDATE"))
    parser.add_argument("--mode", choices=("step", "prefill"))
    parser.add_argument("args", nargs=argparse.REMAINDER, help="-- followed by shared eval-logits arguments")
    opts = parser.parse_args()
    args = opts.args[1:]
    if opts.args[:1] != ["--"] or "--model" not in args:
        parser.error("Pass -- followed by --model and a prompt or token IDs")
    if {"--moe-gpu-experts", "--mode", "--output"} & set(args) or (opts.experts and min(opts.experts) < 0):
        parser.error("Use --experts with nonnegative counts and set --mode before --")
    if opts.prefill_cpu_share and opts.mode == "step":
        parser.error("--prefill-cpu-share requires prefill mode")
    mode = opts.mode or ("prefill" if opts.prefill_cpu_share else "step")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            a, b = [run(opts.exe, args, mode, n, Path(tmp) / f"{i}.frlg",
                        automatic=None if opts.repeat_auto else i == 1)
                    for i, n in enumerate(opts.experts or (None, None))]
            for key in ("tokens", "model_arch", "weight_dtype", "backend", "kv_dtype", "graph", "fused"):
                if a.meta[key] != b.meta[key]:
                    raise ValueError(f"Mismatched {key}")
            if (not opts.experts or opts.experts[0] == opts.experts[1]) and (
                    a.layout != b.layout or a.slots != b.slots or a.window != b.window):
                raise ValueError("Initial expert placement or shared window changed between runs")
            resident = [sum(a.slots), sum(b.slots)]
            if opts.experts and opts.experts[0] != opts.experts[1] and resident[0] == resident[1]:
                raise ValueError("Both runs resolved to the same resident count")
            result = compare(a.logits, b.logits)
            if opts.repeat_auto:
                result.update(layout=a.layout, gpu_experts=a.slots)
            if opts.prefill_cpu_share:
                if a.work["window_calls"] != b.work["window_calls"]:
                    raise ValueError("Shared window call count changed between runs")
                result.update(window=a.window, planned_cpu_share=[a.share, b.share], shared_prefill=[a.work, b.work])
            print(json.dumps(dict(mode=mode, experts=opts.experts, resident=resident,
                                  kv_dtype=a.meta["kv_dtype"], graph=a.meta["graph"], **result)))
            return int(result["different_values"] != 0)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
