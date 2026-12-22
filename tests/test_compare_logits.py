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

import numpy as np

from scripts import compare_logits


class PlacementTest(unittest.TestCase):
    def run_pair(self, slots="2,1", share=" hybrid_cpu_share=0.5", window="2", value=0.0, fixed=False,
                 reference=(2, 0, 0), candidate=(2, 1, 3), repeat=False, reported_top1=0, step=False,
                 reserves=None):
        calls = []

        def evaluate(cmd, env, **kwargs):
            self.assertEqual("--moe-gpu-experts" in cmd, fixed)
            second = bool(calls)
            if reserves:
                self.assertEqual(cmd.count("--vram-reserve-mib"), 1)
                self.assertEqual(cmd[cmd.index("--vram-reserve-mib") + 1], str(reserves[int(second)]))
            calls.append(env.get("FUSIONRT_PREFILL_CPU_SHARE"))
            layout = "explicit" if fixed else "route_heat"
            counts = "2,2" if fixed else slots if second else "2,1"
            total = sum(map(int, counts.split(",")))
            log = f"MoE placement gpu_resident_total={total} threads=1 layout={layout} gpu_experts={counts}\n"
            if not fixed and not repeat and (window or not second):
                log += (f"MoE readonly prefill: shared double window layers=2 borrowed_slots={window if second else 2}"
                        f" borrowed_bytes=128{share if second else ''}\n")
                counts_work = candidate if second else reference
                if counts_work:
                    log += "MoE shared prefill completed: window_calls=%d cpu_calls=%d cpu_routes=%d\n" % counts_work
            meta = dict(tokens=[1, 0], model_arch="x", backend="cuda", weight_dtype="q4",
                        kv_dtype="fp16", graph=True, fused=True, mode="prefill", vocab_size=2, prefill_argmax=reported_top1)
            scores = [1., value if second else 0.]
            if step:
                meta.update(mode="step", step_rows=2, step_argmax=[0, reported_top1])
                scores = [1., 0., *scores]
            Path(cmd[-1]).write_bytes(struct.pack(f"<4sii{len(scores)}f", b"FRLG", len(scores) // 2, 2, *scores))
            return subprocess.CompletedProcess(cmd, 0, json.dumps(meta), log)

        flags = ["--experts", "2", "2", "--mode", "prefill"] if fixed else ["--prefill-cpu-share"]
        if repeat:
            flags = ["--repeat-auto"] if step else ["--repeat-auto", "--mode", "prefill"]
        if reserves:
            flags = ["--window-reserves", *map(str, reserves)]
        out = io.StringIO()
        with (patch("sys.argv", ["compare_logits", *flags, "--", "--model", "test", "--token-ids", "1,0"]),
              patch.dict(os.environ, FUSIONRT_PREFILL_CPU_SHARE="0.25"),
              patch("subprocess.run", evaluate), redirect_stdout(out), redirect_stderr(io.StringIO())):
            rc = compare_logits.main()
            self.assertEqual(os.environ["FUSIONRT_PREFILL_CPU_SHARE"], "0.25")
        self.assertEqual(calls, ["0.25"] * 2 if fixed or repeat or reserves else ["0", None])
        return rc, json.loads(out.getvalue())

    def test_window_reserves_keep_policy_and_check_actual_work(self):
        rc, result = self.run_pair(reserves=(0, 848), slots="1,1", window="3",
                                   share=" hybrid_cpu_share=0.25 hybrid_cpu_share=0.75", value=0.125)
        self.assertEqual(rc, 1)
        self.assertEqual(result["resident"], [3, 2])
        self.assertEqual(result["reserve_mib"], [0, 848])
        self.assertEqual(result["planned_cpu_shares"], [[], [0.25, 0.75]])
        self.assertEqual(result["shared_prefill"][1]["cpu_routes"], 3)
        self.assertEqual(self.run_pair(reserves=(1, 0), slots="2,2", share="", candidate=(2, 0, 0))[0], 0)
        for changes in (dict(slots="1,2"), dict(window=""), dict(candidate=None),
                        dict(candidate=(4, 1, 2)), dict(share=""),
                        dict(share=" hybrid_cpu_share=nan hybrid_cpu_share=0.5")):
            with self.subTest(**changes), self.assertRaises(SystemExit) as failure:
                self.run_pair(reserves=(0, 848), **dict({"slots": "1,1"}, **changes))
            self.assertEqual(failure.exception.code, 2)

    def test_repeat_auto_preserves_environment_and_checks_layer_counts(self):
        rc, result = self.run_pair(repeat=True)
        self.assertEqual(rc, 0)
        self.assertEqual(result["layout"], "route_heat")
        self.assertEqual(result["gpu_experts"], [2, 1])
        with self.assertRaises(SystemExit) as failure:
            self.run_pair(repeat=True, slots="1,2")
        self.assertEqual(failure.exception.code, 2)

    def test_reject_inconsistent_reported_argmax(self):
        self.assertEqual(self.run_pair(repeat=True, step=True)[1]["rows"], 2)
        for flags in (dict(fixed=True), dict(repeat=True, step=True)):
            with self.subTest(**flags), self.assertRaises(SystemExit) as failure:
                self.run_pair(**flags, reported_top1=1)
            self.assertEqual(failure.exception.code, 2)

    def test_first_score_drift_can_precede_first_changed_choice(self):
        ref = np.array([[3, 2], [4, 1], [3, 2]], dtype="<f4")
        got = np.array([[3, 1], [0, 1], [3, 5]], dtype="<f4")
        result = compare_logits.compare(ref, got)
        self.assertEqual(result["first_difference"]["row"], 0)
        self.assertEqual(result["first_top1_difference"], dict(row=1, reference=0, candidate=1))
        self.assertEqual(result["top1_hits"], 1)

    def test_same_top1_still_reports_drift(self):
        rc, result = self.run_pair(value=0.25)
        self.assertEqual(rc, 1)
        self.assertEqual(result["planned_cpu_share"], [None, 0.5])
        self.assertEqual(result["shared_prefill"], [dict(window_calls=2, cpu_calls=0, cpu_routes=0),
                                                     dict(window_calls=2, cpu_calls=1, cpu_routes=3)])
        self.assertEqual(result["top1_hits"], 1)
        self.assertIsNone(result["first_top1_difference"])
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
