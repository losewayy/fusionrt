"""CPU-only checks for the cross-model verifier. Run from the repository root."""

import unittest

import numpy as np

from scripts.verify_models import check_shard_parity, compare_logits, validate_eval_result


class VerifyModelsTest(unittest.TestCase):
    def setUp(self):
        self.logits = np.array([[1, 2], [3, 4]], dtype=np.float32)
        self.meta = dict(mode="both", backend="cuda", tokens=[1, 0], step_rows=2,
                         vocab_size=2, prefill_vs_step_cos=1.0, kv_reuse_cos=1.0)

    def test_shard_parity(self):
        a = dict(self.meta, output="single.bin")
        b = dict(self.meta, output="split.bin")
        x = self.logits.copy()
        x[0, 0] = 0.0
        check_shard_parity(a, x, b, x.copy())
        y = x.copy()
        y[0, 0] = -0.0
        with self.assertRaisesRegex(ValueError, "step logits"):
            check_shard_parity(a, x, b, y)
        for key in ("kv_reuse_cos", "prefill_vs_step_cos"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                check_shard_parity(a, x, {**b, key: 0.999}, x)
        with self.assertRaisesRegex(ValueError, "extra"):
            check_shard_parity(a, x, dict(b, extra=None), x)

    def test_nonfinite_scores_cannot_pass_cosine_and_kl(self):
        for value in (np.nan, np.inf, -np.inf):
            bad = self.logits.copy()
            bad[1, 0] = value
            for ref, got in ((bad, self.logits), (self.logits, bad)):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    compare_logits(ref, got)

    def test_invalid_matrices(self):
        for other in (self.logits[:1], self.logits[:, :1]):
            with self.assertRaises(ValueError):
                compare_logits(self.logits, other)
        with self.assertRaises(ValueError):
            compare_logits(self.logits[:0], self.logits[:0])

    def test_incomplete_or_mismatched_run(self):
        validate_eval_result(self.meta, self.logits, [1, 0], "cuda")
        for key, value in (("mode", "step"), ("backend", "vulkan"), ("tokens", [0, 1]),
                           ("step_rows", 1), ("vocab_size", 3), ("prefill_vs_step_cos", np.inf),
                           ("kv_reuse_cos", True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_eval_result({**self.meta, key: value}, self.logits, [1, 0], "cuda")
        for key in ("prefill_vs_step_cos", "kv_reuse_cos"):
            meta = self.meta.copy()
            del meta[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                validate_eval_result(meta, self.logits, [1, 0], "cuda")
        with self.assertRaises(ValueError):
            validate_eval_result(self.meta, self.logits[:1], [1, 0], "cuda")

    def test_single_token_has_no_prefix_split(self):
        meta = dict(self.meta, step_rows=1, tokens=[1])
        del meta["kv_reuse_cos"]
        validate_eval_result(meta, self.logits[:1], [1], "cuda")
