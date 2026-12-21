#!/usr/bin/env python3
"""Multi-model, multi-scenario FusionRT regression suite (greedy + official stochastic)."""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path


def find_first(root: Path, patterns: list[str], exclude_mmproj: bool = True) -> str | None:
    for pat in patterns:
        matches = sorted(root.glob(pat))
        for m in matches:
            if not m.exists():
                continue
            if exclude_mmproj and "mmproj" in m.name.lower():
                continue
            return str(m)
    return None


def discover_models(root: Path) -> dict[str, str | None]:
    return {
        "qwen4_nvfp4": find_first(root, ["Qwen4-35B-A3B-NVFP4", "Qwen4-35B-A3B-NVFP4*"]),
        "qwen4_dflash2": find_first(
            root,
            [
                "*Dflash2*",
                "*dflash2*",
                "Qwen4-35B-A3B-NVFP4/*dflash2*",
                "Qwen4-35B-A3B-Dflash2*",
            ],
        ),
        "qwen4_gguf": find_first(root, ["Qwen4-35B-A3B/UD-Q4_K_M/*.gguf", "Qwen4-35B-A3B/*.gguf"]),
        "qwen38_27b_iq2": find_first(root, ["Qwen3.8-27B-CRACK-IQ2_M/*.gguf", "*Qwen3.8-27B*IQ2*.gguf"]),
        "qwen38_27b_mtp": find_first(root, ["Qwen3.8-27B-FastMTP/*.gguf", "*FastMTP*/*.gguf"]),
        "clover_35b": find_first(root, ["Clover-35B-A3B-Preview/*.gguf", "*Clover*35B*/*.gguf"]),
        "qwen35_2b": find_first(root, ["Qwen3.5-2B/*.gguf", "*Qwen3.5-2B*/*.gguf"]),
    }


def run_cmd(cmd: list[str], timeout: int | None = 600) -> tuple[int, str, str, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout if (timeout and timeout > 0) else None,
    )
    return proc.returncode, proc.stdout, proc.stderr, time.perf_counter() - t0


def parse_bench_model_output(stdout: str, stderr: str) -> dict:
    combined = stdout + "\n" + stderr
    out = {}
    for phase, tokens, speed in re.findall(r"^(pp|tg)(\d+) median=([\d.]+) tok/s", combined, re.MULTILINE):
        out[phase + "_tokens"] = int(tokens)
        out[phase + "_tok_s"] = float(speed)
    load = re.search(r"\bload_ms=([\d.]+)", combined)
    if load:
        out["load_s"] = float(load.group(1)) / 1000
    m_kv = re.search(r"kv_dtype=([A-Za-z0-9_]+)", combined)
    if m_kv:
        out["kv_dtype"] = m_kv.group(1)
    return out


def build_cases(models: dict[str, str | None], quick: bool) -> list[dict]:
    cases = []
    tg_short = "128" if not quick else "64"
    fixtures = "conv,code" if quick else "conv,struct,code"

    if models["qwen4_nvfp4"]:
        if models["qwen4_dflash2"]:
            cases.append({
                "name": "qwen4_nvfp4_df2_greedy",
                "kind": "bench-real",
                "args": [
                    "bench-real", "--model", models["qwen4_nvfp4"],
                    "--dflash2", models["qwen4_dflash2"],
                    "-t", fixtures, "-p", "0", "--tg", tg_short, "--json",
                ],
            })
            cases.append({
                "name": "qwen4_nvfp4_df2_think",
                "kind": "bench-real",
                "args": [
                    "bench-real", "--model", models["qwen4_nvfp4"],
                    "--dflash2", models["qwen4_dflash2"],
                    "-t", fixtures, "-p", "0", "--tg", tg_short,
                    "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--seed", "42", "--json",
                ],
            })
            cases.append({
                "name": "qwen4_nvfp4_df2_nothink_pp",
                "kind": "bench-real",
                "args": [
                    "bench-real", "--model", models["qwen4_nvfp4"],
                    "--dflash2", models["qwen4_dflash2"],
                    "-t", fixtures, "-p", "0", "--tg", tg_short,
                    "--temp", "0.7", "--top-p", "0.8", "--top-k", "20",
                    "--presence-penalty", "1.5", "--seed", "42", "--json",
                ],
            })
        cases.append({
            "name": "qwen4_nvfp4_ar_think",
            "kind": "bench-real",
            "args": [
                "bench-real", "--model", models["qwen4_nvfp4"],
                "-t", "conv", "-p", "0", "--tg", tg_short,
                "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--seed", "42", "--json",
            ],
        })
        cases.append({
            "name": "qwen4_nvfp4_ar_nothink_pp",
            "kind": "bench-real",
            "args": [
                "bench-real", "--model", models["qwen4_nvfp4"],
                "-t", "conv", "-p", "0", "--tg", tg_short,
                "--temp", "0.7", "--top-p", "0.8", "--top-k", "20",
                "--presence-penalty", "1.5", "--seed", "42", "--json",
            ],
        })

    if models["qwen38_27b_iq2"]:
        cases.append({
            "name": "qwen38_27b_iq2_think",
            "kind": "bench-real",
            "args": [
                "bench-real", "--model", models["qwen38_27b_iq2"],
                "--fit", "-t", "conv", "-p", "0", "--tg", tg_short,
                "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--seed", "42", "--json",
            ],
        })

    if models["qwen35_2b"]:
        cases.append({
            "name": "qwen35_2b_greedy",
            "kind": "bench-real",
            "args": [
                "bench-real", "--model", models["qwen35_2b"],
                "-t", "conv", "-p", "0", "--tg", tg_short, "--json",
            ],
        })
        cases.append({
            "name": "qwen35_2b_think_pp",
            "kind": "bench-real",
            "args": [
                "bench-real", "--model", models["qwen35_2b"],
                "-t", "conv", "-p", "0", "--tg", tg_short,
                "--temp", "1.0", "--top-p", "0.95", "--top-k", "20",
                "--presence-penalty", "1.5", "--seed", "42", "--json",
            ],
        })

    if not quick and models["qwen38_27b_iq2"]:
        cases.append({
            "name": "qwen38_27b_iq2_28k",
            "kind": "bench-model",
            "args": [
                "bench-model", "--model", models["qwen38_27b_iq2"],
                "--fit", "--pp", "28672", "--tg", "32", "--reps", "1",
            ],
        })

    if not quick and models["clover_35b"]:
        cases.append({
            "name": "clover_35b_64k",
            "kind": "bench-model",
            "args": [
                "bench-model", "--model", models["clover_35b"],
                "--pp", "65536", "--tg", "64", "--reps", "1",
            ],
        })

    return cases


def summarize_bench_real(payload: dict) -> dict:
    runs = payload.get("fixtures", [])
    if not runs:
        return {}
    warm = sum(r.get("warm_tok_s", 0.0) for r in runs) / len(runs)
    cold = sum(r.get("cold_tok_s", 0.0) for r in runs) / len(runs)
    accept = sum(r.get("mtp_accept_pct", 0.0) for r in runs) / len(runs)
    accept_len = sum(r.get("speculative_acceptance_length", 0.0) for r in runs) / len(runs)
    graph = all(r.get("cuda_graph", False) for r in runs)
    return {
        "warm_tok_s": round(warm, 2),
        "cold_tok_s": round(cold, 2),
        "accept_pct": round(accept, 2),
        "accept_len": round(accept_len, 2),
        "graph": graph,
        "kv_dtype": payload.get("kv_dtype", ""),
        "runs": runs,
    }


def rates(case: dict) -> dict[str, float]:
    # Keep different prompts separate so a fast short prefill cannot mask a regression.
    if "runs" in case:
        return {f"{r['fixture']} pp{r['prompt_tokens']}": r.get("prefill_tok_s", 0)
                for r in case["runs"]} | {"warm": case["warm_tok_s"]}
    return {"pp": case.get("pp_tok_s", 0), "tg": case.get("tg_tok_s", 0)}


def compare_case(name: str, baseline: dict, current: dict, max_drop: float) -> bool:
    before, after = rates(baseline), rates(current)
    if not baseline or before.keys() != after.keys() or baseline.get("args") != current.get("args"):
        print(f"  [FAIL] {name} missing baseline or different arguments/fixtures")
        return False
    passed = True
    for phase, speed in after.items():
        old = before[phase]
        if not all(math.isfinite(x) and x > 0 for x in (old, speed)):
            print(f"  [FAIL] {name} {phase} missing or invalid throughput")
            passed = False
            continue
        delta = 100 * (speed - old) / old
        status = "PASS" if delta >= -max_drop else "REGRESS"
        passed &= status == "PASS"
        print(f"| {name} | {phase} | {old:.2f} | {speed:.2f} | {delta:+.1f}% | "
              f"{baseline.get('accept_pct', 0):.1f}% | {current.get('accept_pct', 0):.1f}% | {status} |")
    return passed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True, help="Path to fusionrt executable")
    ap.add_argument("--models-root", default=os.environ.get("FUSIONRT_MODELS_DIR", str(Path(__file__).resolve().parents[1] / "models")))
    ap.add_argument("--dflash2", default=os.environ.get("FUSIONRT_DFLASH2_DIR"), help="Explicit path to DFlash2 checkpoint")
    ap.add_argument("--filter", default=None, help="Regex filter on case names")
    ap.add_argument("--quick", action="store_true", help="Short smoke matrix (skip 28K/64K long prefill)")
    ap.add_argument("--timeout", type=int, default=0, help="Per-case subprocess timeout in seconds (0 = none)")
    ap.add_argument("--output", default=None, help="Write JSON results to path")
    ap.add_argument("--compare", default=None, help="Compare against baseline JSON and fail on >max-drop regression")
    ap.add_argument("--max-drop-pct", type=float, default=5.0)
    args = ap.parse_args()

    models = discover_models(Path(args.models_root))
    if args.dflash2:
        models["qwen4_dflash2"] = args.dflash2

    cases = build_cases(models, args.quick)
    if args.filter:
        rx = re.compile(args.filter)
        cases = [c for c in cases if rx.search(c["name"])]

    if not cases:
        ap.error("No matching benchmark cases")

    results = {"bin": args.bin, "cases": {}}
    failed = False
    for case in cases:
        cmd = [args.bin] + case["args"]
        print(f"==> {case['name']}", flush=True)
        rc, out, err, wall = run_cmd(cmd, timeout=args.timeout)
        if rc != 0:
            print(f"  [FAIL] rc={rc} wall={wall:.1f}s\n{err[-800:]}", file=sys.stderr)
            results["cases"][case["name"]] = {"error": err[-800:], "rc": rc, "wall_s": round(wall, 2)}
            failed = True
            continue
        if case["kind"] == "bench-real":
            payload = json.loads(out)
            summary = summarize_bench_real(payload)
            if not summary or not all(math.isfinite(v) and v > 0 for v in rates(summary).values()):
                print("  [FAIL] missing fixtures or throughput", file=sys.stderr)
                failed = True
                continue
            summary["wall_s"] = round(wall, 2)
            print(f"  {rates(summary)}")
            results["cases"][case["name"]] = summary
            print(
                f"  warm={summary['warm_tok_s']:.1f} cold={summary['cold_tok_s']:.1f} tok/s "
                f"accept={summary['accept_pct']:.1f}% len={summary['accept_len']:.2f} "
                f"graph={summary['graph']} kv={summary['kv_dtype']}",
                flush=True,
            )
        else:
            parsed = parse_bench_model_output(out, err)
            args_list = case["args"]
            if any(parsed.get(phase + "_tokens") != int(args_list[args_list.index("--" + phase) + 1])
                   or not parsed.get(phase + "_tok_s") for phase in ("pp", "tg")):
                print("  [FAIL] missing throughput or wrong bench-model token count", file=sys.stderr)
                failed = True
                continue
            parsed["wall_s"] = round(wall, 2)
            results["cases"][case["name"]] = parsed
            print(f"  {parsed}", flush=True)
        results["cases"][case["name"]]["args"] = case["args"]

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(results, indent=2), encoding="utf-8")

    if args.compare:
        base = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        print("\n| Case | Phase | Base tok/s | New tok/s | Delta | Base accept% | New accept% | Status |")
        print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |")
        for name, cur in results["cases"].items():
            if "error" not in cur:
                failed |= not compare_case(name, base.get("cases", {}).get(name, {}), cur, args.max_drop_pct)

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
