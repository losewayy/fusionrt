"""Offline checks for the speculative decode diagnostic."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from scripts import spec_regression_gate as gate


class SpecGateTests(unittest.TestCase):
    def test_extended_turn_and_ar(self):
        line = ("prompt_tokens=84 prefilled_tokens=0 cached_tokens=84 prefill_ms=0.8 "
                "prefix_prepare_ms=54.9 prefill_tok/s=0 decode_ms=876.449 decode_tok/s=108.392 ")
        stats = gate.parse_server_logs([line + "spec_proposed=113 spec_accepted=57 generated_tokens=96 graph_steps=37"])
        self.assertEqual((stats["decode_tok_s"], stats["spec_accepted"]), (108.392, 57))
        ar = gate.parse_server_logs([line + "generated_tokens=96 cancelled=false"])
        self.assertEqual(ar["generated_tokens"], 96)
        self.assertNotIn("spec_proposed", ar)

    def test_weighted_throughput_and_acceptance(self):
        common = dict(prompt_tokens=7, cached_tokens=0, generated_tokens=101, finish_reason="length")
        merged = gate.aggregate_repeats([
            dict(common, tok_s=100, decode_ms=1000, spec_accepted=40, spec_proposed=80),
            dict(common, tok_s=50, decode_ms=2000, spec_accepted=10, spec_proposed=20),
        ])
        self.assertEqual(merged["tok_s"], 66.667)
        self.assertEqual((merged["spec_accepted"], merged["spec_proposed"]), (50, 100))

    def test_clock_cannot_hide_slowdown_or_missing_cases(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            a, b = (Path(directory) / name for name in ("a.json", "b.json"))
            a.write_text(json.dumps({"cases": {"x": {"tok_s": 100, "mean_clock_mhz": 2000}}}))
            b.write_text(json.dumps({"cases": {"x": {"tok_s": 90, "mean_clock_mhz": 1000}}}))
            self.assertEqual(gate.compare_reports(a, b, 0), 1)
            b.write_text(json.dumps({"cases": {"x": {"tok_s": 110, "mean_clock_mhz": 2500}}}))
            self.assertEqual(gate.compare_reports(a, b, 0), 0)
            for cases in ({"x": {"skipped": True}}, {"other": {"tok_s": 90}}, {"x": {}}):
                b.write_text(json.dumps({"cases": cases}))
                self.assertEqual(gate.compare_reports(a, b, 0), 2)
