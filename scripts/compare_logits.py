#!/usr/bin/env python3
"""Check CUDA MoE placement invariance using two serial eval-logits runs.

Example (choose resident counts that fit the model and device):
  python scripts/compare_logits.py --experts 82 81 -- --model MODEL --prompt "Test" --moe-dynamic-cache

Use equal counts for a repeatability control. Step compares every position.
Prefill compares only the final row. Exit 0 for identical finite float32 bits,
1 for drift, 2 for invalid inputs or failed runs. Placement describes the
initial plan, not individual expert transfers during execution.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
import tempfile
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
    first = None
    different = top1_hits = 0
    errors = []
    for pos, (a, b) in enumerate(zip(ref, got)):
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"Non-finite logits at row {pos}")
        top1_hits += int(a.argmax() == b.argmax())
        mask = a.view("<u4") != b.view("<u4")
        different += int(np.count_nonzero(mask))
        if first is None and mask.any():
            col = int(mask.argmax())
            first = dict(row=pos, vocab_id=col, reference=float(a[col]), candidate=float(b[col]))
        x = a.astype(np.float64)
        norm = np.linalg.norm(x)
        delta = np.linalg.norm(x - b)
        errors.append(float(delta / norm) if norm else (None if delta else 0.0))
    mean = None if None in errors else sum(errors) / len(errors)
    return dict(rows=len(ref), top1_hits=top1_hits, different_values=different,
                first_difference=first, mean_row_rel_l2=mean)


def run(exe, args, mode, count, output):
    cmd = [exe, "eval-logits", *args, "--mode", mode, "--moe-gpu-experts", str(count),
           "--output", str(output)]
    proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
    if proc.returncode:
        raise ValueError(proc.stderr or proc.stdout or f"eval-logits exited {proc.returncode}")
    match = re.search(r"MoE placement gpu_resident_total=([0-9]+) .* layout=explicit gpu_experts=([0-9,]+)", proc.stderr)
    if not match:
        raise ValueError("Missing explicit MoE placement report")
    sizes = list(map(int, match[2].split(",")))
    # Dense layers in mixed architectures report zero slots.
    if count not in sizes or set(sizes) - {0, count} or sum(sizes) != int(match[1]):
        raise ValueError(f"Requested {count} experts per layer, got {sizes}")
    meta = json.loads(proc.stdout)
    logits = read_logits_binary(output)
    rows = len(meta["tokens"]) if mode == "step" else 1
    if meta["mode"] != mode or logits.shape != (rows, meta["vocab_size"]):
        raise ValueError("Inconsistent eval-logits output")
    return meta, logits, sum(sizes)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exe", default="build/next/wg/fusionrt.exe")
    parser.add_argument("--experts", nargs=2, type=int, required=True, metavar=("REFERENCE", "CANDIDATE"))
    parser.add_argument("--mode", choices=("step", "prefill"), default="step")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="-- followed by shared eval-logits arguments")
    opts = parser.parse_args()
    args = opts.args[1:]
    if opts.args[:1] != ["--"] or "--model" not in args:
        parser.error("Pass -- followed by --model and a prompt or token IDs")
    if {"--moe-gpu-experts", "--mode", "--output"} & set(args) or min(opts.experts) < 0:
        parser.error("Use --experts with nonnegative counts and set --mode before --")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            a, b = [run(opts.exe, args, opts.mode, n, Path(tmp) / f"{i}.frlg")
                    for i, n in enumerate(opts.experts)]
            for key in ("tokens", "model_arch", "weight_dtype", "backend", "kv_dtype", "graph", "fused"):
                if a[0][key] != b[0][key]:
                    raise ValueError(f"Mismatched {key}")
            if opts.experts[0] != opts.experts[1] and a[2] == b[2]:
                raise ValueError("Both runs resolved to the same resident count")
            result = compare(a[1], b[1])
            print(json.dumps(dict(mode=opts.mode, experts=opts.experts, resident=[a[2], b[2]],
                                  kv_dtype=a[0]["kv_dtype"], graph=a[0]["graph"], **result)))
            return int(result["different_values"] != 0)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
