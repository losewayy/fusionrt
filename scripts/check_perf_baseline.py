"""Check fixed-work FusionRT ABBA evidence offline. See docs/BENCHMARK.md."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import mean

try:
    from kernprobe.request_replay import compare_runs
    from kernprobe.schema import finite_number, read_json_object
except ModuleNotFoundError as exc:
    if __name__ != "__main__" or exc.name not in ("kernprobe", "kernprobe.request_replay"):
        raise
    import sys
    print("Install kernprobe with request-replay or set PYTHONPATH; see docs/BENCHMARK.md.", file=sys.stderr)
    raise SystemExit(2) from exc

REFERENCE = "2ad7e6cb4436dbf4bef43d566fb9e5a1331c5d01"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check(runs, reference_exe: Path):
    """The supplied reference binary must come from a separately verified clean build."""
    if len(runs) != 4:
        raise ValueError("expected A1 B1 B2 A2")
    if any(not isinstance(r, dict) or not isinstance(r.get("rows"), list) for r in runs):
        raise ValueError("invalid run record")
    replay = compare_runs(*runs)
    a, b, repeat_b, repeat_a = runs
    if any(run.get("source_commit") != REFERENCE for run in (a, repeat_a)):
        raise ValueError(f"both A runs must use {REFERENCE}")
    if a["exe_sha256"] != digest(reference_exe):
        raise ValueError("reference binary does not match A")
    commit = b.get("source_commit")
    if not isinstance(commit, str) or not re.fullmatch("[0-9a-f]{40}", commit) or commit != repeat_b.get("source_commit"):
        raise ValueError("candidate source_commit missing or inconsistent")
    config = a["config"]
    for field in ("device", "kv_dtype", "warmup_policy", "draft_sha256"):
        if not isinstance(config.get(field), str) or not config[field].strip():
            raise ValueError(f"missing config.{field}")
    if not re.fullmatch("none|[0-9a-f]{64}", config["draft_sha256"]):
        raise ValueError("expected draft_sha256 or 'none'")
    for field in ("max_seq", "slots"):
        if type(config.get(field)) is not int or config[field] <= 0:
            raise ValueError(f"invalid config.{field}")

    warmups = [r["rows"][0] for r in runs]
    if any((w["status"], w["generated_tokens"]) !=
           (warmups[0]["status"], warmups[0]["generated_tokens"]) for w in warmups[1:]):
        raise ValueError("different warmup completion or work")

    results = []
    for index in range(1, a["expected_requests"]):  # exclude warmup
        rows = [r["rows"][index] for r in runs]
        label = rows[0]["name"]
        if any(type(r.get("spec_active")) is not bool for r in rows):
            raise ValueError(f"{label}: missing spec_active")
        for key in ("prompt_tokens", "prefilled_tokens", "expected_tokens"):
            values = [row.get(key) for row in rows]
            if any(type(v) is not int or v < 0 for v in values) or len(set(values)) != 1:
                raise ValueError(f"{label}: missing or different {key}")
        row = rows[0]
        if not 0 < row["prompt_tokens"] <= config["max_seq"] or row["prefilled_tokens"] > row["prompt_tokens"]:
            raise ValueError(f"{label}: inconsistent input length")
        metrics = {"first_token_ms": None, "wall_ms": None}
        if row["prefilled_tokens"]:
            metrics["prefill_ms"] = row["prefilled_tokens"]
        if row["expected_tokens"] > 1:
            metrics["decode_ms"] = row["expected_tokens"] - 1
        result = dict(name=label, index=index, metrics={})
        for key, tokens in metrics.items():
            values = [finite_number(r.get(key)) for r in rows]
            if any(v is None or v <= 0 for v in values):
                raise ValueError(f"{label}: missing or invalid {key}")
            a1, b1, b2, a2 = values
            base, candidate = mean((a1, a2)), mean((b1, b2))
            item = dict(raw_ms=values, a_ms=base, b_ms=candidate, time_delta_pct=100 * (candidate / base - 1))
            if tokens:
                item.update(a_tok_s=1000 * tokens / base, b_tok_s=1000 * tokens / candidate)
            result["metrics"][key] = item
        results.append(result)
    return dict(reference=REFERENCE, candidate=b["source_commit"], a_sha256=a["exe_sha256"],
                b_sha256=b["exe_sha256"], replay=replay, comparisons=results,
                scope="fixed-work inputs and timings only; quality and release not evaluated")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-exe", type=Path, required=True)
    parser.add_argument("inputs", type=Path, nargs=4, metavar="RUN")
    args = parser.parse_args()
    try:
        report = check([read_json_object(p) for p in args.inputs], args.reference_exe)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    # A slower phase needs review, not an automatic attribution to the candidate.
    return int(any(m["b_ms"] > m["a_ms"] for r in report["comparisons"] for m in r["metrics"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
