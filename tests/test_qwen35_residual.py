"""Independent numerical checks of verified post-attention MoE residuals."""

from dataclasses import replace
from math import exp, isclose, nan, sqrt
import os
from pathlib import Path
import tempfile
import unittest

from benchmarks.real_post_moe import run as run_probe
from plasma.qwen35_residual import execute_qwen35_post_moe
from tests.test_qwen35_moe import _checkpoint


def _expected(residual, norm_weights, router_scores, epsilon):
    factor = sqrt(sum(value * value for value in residual) / 2 + epsilon)
    x, y = (residual[i] * norm_weights[i] / factor for i in range(2))
    raw = (router_scores[0] * x, router_scores[1] * x)
    scaled = tuple(exp(value - max(raw)) for value in raw)
    p0, p1 = (value / sum(scaled) for value in scaled)
    a, b = x * x / (1 + exp(-x)), y * y / (1 + exp(-y))
    gate = 1 / (1 + exp(-(0.5 * x - 0.25 * y)))
    return (residual[0] + a * (p0 + 2 * p1) + gate * 4 * a,
            residual[1] + b * (p0 + 3 * p1) + gate * 5 * b)


class PostMoEResidualTests(unittest.TestCase):
    def test_read_only_probe_reports_synthetic_input_scope(self):
        with tempfile.TemporaryDirectory() as folder:
            a = _checkpoint(Path(folder) / "a.gguf", (1, 2))
            b = _checkpoint(Path(folder) / "b.gguf", (2, 1))
            report = run_probe(a.path, b.path, top_k=1)
        self.assertEqual(report["models"], 2)
        self.assertEqual(len(report["outputs"]), 2)
        self.assertTrue(report["post_attention_inputs_are_synthetic"])
        self.assertFalse(report["independent_real_model_oracle_verified"])
        self.assertFalse(report["full_model_inference"])
        self.assertGreater(report["verified_weight_bytes"], 0)

    def test_two_files_f32_f16_independent_norm_and_residual_oracle(self):
        with tempfile.TemporaryDirectory() as folder:
            a = _checkpoint(Path(folder) / "a.gguf", (3, 1),
                            norm_weights=(2, 0.5))
            b = _checkpoint(Path(folder) / "b.gguf", (0, 5),
                            norm_weights=(1.5, -0.5), norm_type=1)
            residuals = ((3.0, 4.0), (1.0, 2.0))
            result = execute_qwen35_post_moe((a, b), residuals, 0, 2, 1e-6)
        for observed, initial, norm, scores in zip(
                result.outputs, residuals, ((2, 0.5), (1.5, -0.5)), ((3, 1), (0, 5))):
            for actual, expected in zip(observed, _expected(initial, norm, scores, 1e-6)):
                self.assertTrue(isclose(actual, expected, rel_tol=0, abs_tol=1e-6))
        self.assertNotEqual(result.normalized_inputs, residuals)
        self.assertEqual(result.windows, result.moe.windows + 1)
        self.assertEqual(result.verified_bytes, result.moe.verified_bytes + 12)
        self.assertGreaterEqual(result.ram_budget_bytes, 12)
        self.assertEqual(result.prefetched_windows, result.moe.prefetched_windows)

    def test_three_models_and_zero_vector_keep_independent_residuals(self):
        with tempfile.TemporaryDirectory() as folder:
            indices = tuple(_checkpoint(Path(folder) / f"model-{i}.gguf",
                                        (float(i + 1), 0.0)) for i in range(3))
            result = execute_qwen35_post_moe(indices,
                                             ((1.0, 0.0), (0.0, 0.0), (2.0, 1.0)),
                                             0, 1, 1e-6)
        self.assertEqual(len(result.outputs), 3)
        self.assertEqual(result.normalized_inputs[1], (0.0, 0.0))
        self.assertEqual(result.outputs[1], (0.0, 0.0))
        self.assertNotEqual(result.outputs[0], result.outputs[2])

    def test_bad_norm_and_changed_file_fail_without_residual_result(self):
        with tempfile.TemporaryDirectory() as folder:
            first = _checkpoint(Path(folder) / "a.gguf", (1, 2))
            bad = _checkpoint(Path(folder) / "bad.gguf", (1, 2),
                              norm_weights=(nan, 1.0))
            with self.assertRaisesRegex(ValueError, "invalid RMS"):
                execute_qwen35_post_moe((first, bad), ((1.0, 2.0),) * 2,
                                        0, 1, 1e-6)
            healthy = _checkpoint(Path(folder) / "b.gguf", (1, 2))
            with self.assertRaisesRegex(ValueError, "unsupported post-attention"):
                execute_qwen35_post_moe((first, healthy), ((1.0,), (1.0,)),
                                        0, 1, 1e-6)
            for epsilon in (0.0, float("nan"), True, "1e-6", 2.0):
                with self.subTest(epsilon=epsilon):
                    with self.assertRaisesRegex(ValueError, "invalid two-model"):
                        execute_qwen35_post_moe((first, healthy), ((1.0, 2.0),) * 2,
                                                0, 1, epsilon)
            alias = Path(folder) / "alias.gguf"
            os.link(first.path, alias)
            with self.assertRaisesRegex(ValueError, "invalid two-model"):
                execute_qwen35_post_moe((first, replace(first, path=str(alias))),
                                        ((1.0, 2.0),) * 2, 0, 1, 1e-6)
            with Path(healthy.path).open("ab") as stream:
                stream.write(b"tamper")
            with self.assertRaisesRegex(RuntimeError, "changed"):
                execute_qwen35_post_moe((first, healthy), ((1.0, 2.0),) * 2,
                                        0, 1, 1e-6)


if __name__ == "__main__":
    unittest.main()
