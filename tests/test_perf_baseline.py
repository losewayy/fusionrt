"""Offline checks for fixed-baseline evidence. No model or GPU required."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    from scripts import check_perf_baseline as gate
except ModuleNotFoundError as exc:
    if exc.name != "kernprobe":
        raise
    gate = None


@unittest.skipIf(gate is None, "requires kernprobe with request-replay")
class BaselineTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.exe = Path(d.name) / "reference"
        self.exe.write_bytes(b"synthetic A")
        self.runs = []
        for i, arm in enumerate("abba"):
            cfg = dict(model_sha256="1" * 64, profile_sha256="2" * 64, heat_sha256="3" * 64,
                       spec_policy="ar", draft_sha256="none", device="test", kv_dtype="f16",
                       max_seq=8192, slots=1, warmup_policy="warm")
            warmup = dict(name="warmup", body_sha256="4" * 64, status="completed", generated_tokens=1)
            row = dict(name="code", body_sha256="5" * 64, status="length", generated_tokens=5,
                       expected_tokens=5, spec_active=False, prompt_tokens=9, prefilled_tokens=8,
                       prefill_ms=4, decode_ms=5, first_token_ms=6, wall_ms=12)
            self.runs.append(dict(run_id=str(i), config=cfg, expected_requests=2, rows=[warmup, row],
                                  source_commit=gate.REFERENCE if arm == "a" else "b" * 40,
                                  exe_sha256=hashlib.sha256(self.exe.read_bytes()).hexdigest()
                                  if arm == "a" else "b" * 64))

    def test_documented_reference(self):
        doc = Path(__file__).resolve().parents[1] / "docs" / "BENCHMARK.md"
        self.assertIn(f"`main @ {gate.REFERENCE}`", doc.read_text(encoding="utf-8"))

    def test_unequal_warmup(self):
        self.runs[2]["rows"][0]["generated_tokens"] = 2
        with self.assertRaisesRegex(ValueError, "warmup"):
            gate.check(self.runs, self.exe)

    def test_fixed_work(self):
        metrics = gate.check(self.runs, self.exe)["comparisons"][0]["metrics"]
        self.assertEqual(metrics["prefill_ms"]["a_tok_s"], 2000)
        self.assertEqual(metrics["decode_ms"]["b_tok_s"], 800)
        for run in self.runs:
            row = run["rows"][1]
            row.update(expected_tokens=1, generated_tokens=1)
            del row["decode_ms"]
        self.assertNotIn("decode_ms", gate.check(self.runs, self.exe)["comparisons"][0]["metrics"])

    def test_invalid_evidence(self):
        from copy import deepcopy
        for index, field, val in [(0, "source_commit", "a" * 40), (3, "source_commit", None),
                                  (2, "source_commit", "d" * 40), (1, "decode_ms", 0),
                                  (2, "prefill_ms", None), (2, "first_token_ms", True),
                                  (0, "wall_ms", float("inf")), (1, "prefilled_tokens", 9),
                                  (2, "body_sha256", "e" * 64), (1, "generated_tokens", 4)]:
            with self.subTest(field=field, index=index):
                runs = deepcopy(self.runs)
                entry = runs[index] if field == "source_commit" else runs[index]["rows"][1]
                entry[field] = val
                with self.assertRaises(ValueError):
                    gate.check(runs, self.exe)
        with self.assertRaises(ValueError):
            gate.check(self.runs[:2], self.exe)
        self.exe.write_bytes(b"new file")
        with self.assertRaisesRegex(ValueError, "reference binary"):
            gate.check(self.runs, self.exe)

    def test_cli_slower_phase_despite_faster_total(self):
        files = [self.exe.parent / f"{i}.json" for i in range(4)]
        for expected in (0, 1, 2):
            row = self.runs[2]["rows"][1]
            if expected == 1:
                row.update(decode_ms=6, wall_ms=11)
            if expected == 2:
                del row["wall_ms"]
            for file, run in zip(files, self.runs):
                file.write_text(json.dumps(run), encoding="utf-8")
            proc = subprocess.run([sys.executable, "-B", gate.__file__, "--reference-exe", self.exe, *files],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, expected, proc.stderr)
