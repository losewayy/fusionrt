"""Regression checks for the CLI and bench-real throughput reports."""

import unittest

from scripts import bench_regression_suite as suite


class RegressionSuiteTests(unittest.TestCase):
    def test_model_medians(self):
        output = """model=gemma-4-E2B-it-Q4_K_M.gguf backend=vulkan graph=false reps=1 ubatch=512 load_ms=5669.52 row_prune=false
pp128 median=2631.56 tok/s mean=2631.56 tok/s
tg8 median=156.38 tok/s mean=156.38 tok/s"""
        base = suite.parse_bench_model_output(output, "")
        self.assertEqual(base, dict(pp_tokens=128, tg_tokens=8, pp_tok_s=2631.56,
                                    tg_tok_s=156.38, load_s=5.66952))
        self.assertTrue(suite.compare_case("model", base, base, 0))
        for change in (dict(pp_tok_s=1000), dict(tg_tok_s=100), dict(pp_tok_s=0),
                       dict(pp_tok_s=float("nan")), dict(args=["--tg", "32"])):
            self.assertFalse(suite.compare_case("model", base, base | change, 5))
        self.assertFalse(suite.compare_case("model", {}, base, 5))

    def test_prefill_by_fixture(self):
        def summary(a, b):
            return suite.summarize_bench_real({"fixtures": [
                dict(fixture="conv", prompt_tokens=38, prefill_tok_s=a, warm_tok_s=10),
                dict(fixture="code", prompt_tokens=52, prefill_tok_s=b, warm_tok_s=10),
            ]})

        base = summary(100, 100)
        self.assertTrue(suite.compare_case("real", base, summary(95, 105), 5))
        self.assertFalse(suite.compare_case("real", base, summary(80, 120), 5))
        self.assertFalse(suite.compare_case("real", base, base | dict(warm_tok_s=8), 5))
