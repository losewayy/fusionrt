"""Exercise the placement comparison CLI without loading weights or using a GPU."""

import io
import json
import os
import struct
import subprocess
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import compare_logits


class PlacementTest(unittest.TestCase):
    def run_pair(self, slots="2,1", share=" hybrid_cpu_share=0.5", window="2", value=0.0, fixed=False,
                 reference=(2, 0, 0), candidate=(2, 1, 3)):
        calls = []

        def evaluate(cmd, env, **kwargs):
            second = bool(calls)
            calls.append(env.get("FUSIONRT_PREFILL_CPU_SHARE"))
            layout = "explicit" if fixed else "route_heat"
            counts = "2,2" if fixed else slots if second else "2,1"
            total = sum(map(int, counts.split(",")))
            log = f"MoE placement gpu_resident_total={total} threads=1 layout={layout} gpu_experts={counts}\n"
            if not fixed and (window or not second):
                log += (f"MoE readonly prefill: shared double window layers=2 borrowed_slots={window if second else 2}"
                        f" borrowed_bytes=128{share if second else ''}\n")
                counts_work = candidate if second else reference
                if counts_work:
                    log += "MoE shared prefill completed: window_calls=%d cpu_calls=%d cpu_routes=%d\n" % counts_work
            meta = dict(tokens=[1, 0], model_arch="x", backend="cuda", weight_dtype="q4",
                        kv_dtype="fp16", graph=True, fused=True, mode="prefill", vocab_size=2)
            Path(cmd[-1]).write_bytes(struct.pack("<4sii2f", b"FRLG", 1, 2, 1., value if second else 0.))
            return subprocess.CompletedProcess(cmd, 0, json.dumps(meta), log)

        flags = ["--experts", "2", "2", "--mode", "prefill"] if fixed else ["--prefill-cpu-share"]
        out = io.StringIO()
        with (patch("sys.argv", ["compare_logits", *flags, "--", "--model", "test", "--token-ids", "1,0"]),
              patch.dict(os.environ, FUSIONRT_PREFILL_CPU_SHARE="0"),
              patch("subprocess.run", evaluate), redirect_stdout(out), redirect_stderr(io.StringIO())):
            rc = compare_logits.main()
            self.assertEqual(os.environ["FUSIONRT_PREFILL_CPU_SHARE"], "0")
        self.assertEqual(calls, ["0", "0" if fixed else None])
        return rc, json.loads(out.getvalue())

    def test_same_top1_still_reports_drift(self):
        rc, result = self.run_pair(value=0.25)
        self.assertEqual(rc, 1)
        self.assertEqual(result["planned_cpu_share"], [None, 0.5])
        self.assertEqual(result["shared_prefill"], [dict(window_calls=2, cpu_calls=0, cpu_routes=0),
                                                     dict(window_calls=2, cpu_calls=1, cpu_routes=3)])
        self.assertEqual(result["top1_hits"], 1)
        self.assertEqual(result["different_values"], 1)
        self.assertEqual(result["max_abs"], 0.25)

    def test_missing_or_inconsistent_plans(self):
        for changes in (dict(slots="1,2"), dict(window="3"), dict(window=""), dict(share=""),
                        dict(share=" hybrid_cpu_share=nan"), dict(share=" hybrid_cpu_share=0")):
            with self.subTest(**changes), self.assertRaises(SystemExit) as failure:
                self.run_pair(**changes)
            self.assertEqual(failure.exception.code, 2)

    def test_require_actual_cpu_work_and_equal_window_calls(self):
        for changes in (dict(reference=None), dict(candidate=None), dict(reference=(2, 1, 1)),
                        dict(candidate=(2, 0, 0)), dict(candidate=(2, 0, 1)), dict(candidate=(2, 2, 1)),
                        dict(candidate=(2, 3, 3)), dict(candidate=(4, 1, 3)), dict(reference=(2, 0, -1))):
            with self.subTest(**changes), self.assertRaises(SystemExit) as failure:
                self.run_pair(**changes)
            self.assertEqual(failure.exception.code, 2)

    def test_fixed_control_and_bitwise_drift(self):
        self.assertEqual(self.run_pair(fixed=True)[0], 0)
        self.assertEqual(self.run_pair(value=-0.0, fixed=True)[0], 1)
        with self.assertRaises(SystemExit) as failure:
            self.run_pair(value=float("nan"))
        self.assertEqual(failure.exception.code, 2)
