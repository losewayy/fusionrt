"""CPU-only checks for the cross-model verifier. Run from the repository root."""

import json
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts.verify_models import (
    build_qwen3_moe, check_shard_parity, compare_logits, run_fusionrt_eval_logits,
    run_hf_reference, validate_eval_result,
)


class VerifyModelsTest(unittest.TestCase):
    def setUp(self):
        self.logits = np.array([[1, 2], [3, 4]], dtype=np.float32)
        self.meta = dict(mode="both", backend="cuda", tokens=[1, 0], step_rows=2,
                         vocab_size=2, step_argmax=[1, 1], graph=True, kv_dtype="NVFP4",
                         prefill_vs_step_cos=1.0, kv_reuse_cos=1.0)

    def test_tiny_moe_reference_runs_in_double(self):
        built = build_qwen3_moe()
        model = built["model"]
        original = model.config._experts_implementation
        observed = []
        with model.register_forward_hook(lambda m, args, out: observed.append(out.logits.dtype)):
            logits = run_hf_reference(model, built["tokens"], use_fp64=True)
        self.assertEqual(observed, [torch.float64])
        self.assertEqual(logits.dtype, np.float32)
        self.assertEqual(model.dtype, torch.float32)
        self.assertEqual(model.config._experts_implementation, original)

    def test_fp64_errors_are_not_retried_in_float(self):
        model = build_qwen3_moe()["model"]
        original = model.config._experts_implementation
        with patch.object(model, "forward", side_effect=RuntimeError("reference failed")) as forward:
            with self.assertRaisesRegex(RuntimeError, "reference failed"):
                run_hf_reference(model, [1], use_fp64=True)
            forward.assert_called_once()
        self.assertEqual(model.dtype, torch.float32)
        self.assertEqual(model.config._experts_implementation, original)

    def test_fp64_reference_rejects_downcast_output(self):
        model = build_qwen3_moe()["model"]
        with patch.object(model, "forward") as forward:
            forward.return_value.logits = torch.zeros(1, 1, 2, dtype=torch.float32)
            with self.assertRaisesRegex(ValueError, "FP64 reference logits"):
                run_hf_reference(model, [1], use_fp64=True)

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

    def test_requested_execution_and_binary_argmax(self):
        args = ["--graph", "--kv-dtype", "nvfp4"]

        def evaluate(meta):
            result = subprocess.CompletedProcess([], 0, stdout=json.dumps(meta))
            with patch("scripts.verify_models.subprocess.run", return_value=result), \
                 patch("scripts.verify_models.read_logits_binary", return_value=self.logits):
                return run_fusionrt_eval_logits(Path("fusionrt"), Path("mock"), [1, 0], "cuda", args)

        self.assertEqual(evaluate(self.meta)[2], "")
        for key, value in (("kv_dtype", "F16"), ("graph", False), ("graph", 1),
                           ("step_argmax", [0, 1]), ("step_argmax", [1])):
            with self.subTest(key=key, value=value):
                self.assertIn(key, evaluate({**self.meta, key: value})[2])
        for key in ("kv_dtype", "graph", "step_argmax"):
            with self.subTest(missing=key):
                self.assertIn(key, evaluate({k: v for k, v in self.meta.items() if k != key})[2])
        args[:] = ["--no-graph"]
        self.assertIn("graph", evaluate(self.meta)[2])

    def test_single_token_has_no_prefix_split(self):
        meta = dict(self.meta, step_rows=1, tokens=[1], step_argmax=[1])
        del meta["kv_reuse_cos"]
        validate_eval_result(meta, self.logits[:1], [1], "cuda")
