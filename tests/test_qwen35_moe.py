"""Independent numerical oracle for the two-model sparse MoE CPU subgraph."""

from dataclasses import replace
from math import exp, isclose, nan
import os
from pathlib import Path
from struct import pack
import tempfile
import unittest

from plasma.gguf_index import read_gguf_index
from plasma.qwen35_moe import execute_qwen35_moe_subgraph
from tests.test_gguf_expert import _matrix
from tests.test_gguf_matrix import _gguf


def _checkpoint(path: Path, scores: tuple[float, float],
                *, corrupt_shared: bool = False, zero_down: bool = False,
                norm_weights: tuple[float, float] = (1.0, 1.0),
                norm_type: int = 0):
    identity = [[1.0, 0.0], [0.0, 1.0]]
    down = ([[[0.0, 0.0], [0.0, 0.0]]] * 2 if zero_down else
            [identity, [[2.0, 0.0], [0.0, 3.0]]])
    tensors = [
        ("blk.0.post_attention_norm.weight", (2,), norm_type,
         pack("<2e" if norm_type == 1 else "<2f", *norm_weights)),
        ("blk.0.ffn_gate_inp.weight", (2, 2), 0,
         pack("<4f", scores[0], 0.0, scores[1], 0.0)),
        ("blk.0.ffn_gate_exps.weight", (2, 2, 2), 0,
         _matrix([identity, identity])),
        ("blk.0.ffn_up_exps.weight", (2, 2, 2), 0,
         _matrix([identity, identity])),
        ("blk.0.ffn_down_exps.weight", (2, 2, 2), 0, _matrix(down)),
        ("blk.0.ffn_gate_inp_shexp.weight", (2,), 0,
         pack("<2f", 0.5, -0.25)),
        ("blk.0.ffn_gate_shexp.weight", (2, 2), 0,
         _matrix([[[nan if corrupt_shared else 1.0, 0.0],
                   [0.0, 1.0]]])),
        ("blk.0.ffn_up_shexp.weight", (2, 2), 0,
         _matrix([identity])),
        ("blk.0.ffn_down_shexp.weight", (2, 2), 0,
         _matrix([[[4.0, 0.0], [0.0, 5.0]]])),
    ]
    path.write_bytes(_gguf(tensors, architecture="qwen35moe"))
    return read_gguf_index(path)


class MoETests(unittest.TestCase):
    def test_three_files_aggregate_two_experts_and_shared_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            scores = ((3.0, 1.0), (0.0, 5.0), (2.0, 2.0))
            indices = tuple(_checkpoint(Path(folder) / f"model-{i}.gguf", value)
                            for i, value in enumerate(scores))
            result = execute_qwen35_moe_subgraph(
                indices, ((1.0, 2.0),) * len(indices), 0, 2)
        self.assertEqual(result.selected_ids, ((0, 1), (1, 0), (0, 1)))
        self.assertEqual(result.shared_gates, (0.5, 0.5, 0.5))
        self.assertEqual(result.routed_nonzero, (4, 4, 4))
        self.assertEqual(result.shared_nonzero, (2, 2, 2))
        # Direct arithmetic oracle; the result path reads only GGUF row slices.
        activation = (1.0 / (1.0 + exp(-1.0)),
                      4.0 / (1.0 + exp(-2.0)))
        for observed, raw in zip(result.outputs, scores):
            probabilities = [exp(value - max(raw)) for value in raw]
            probabilities = [value / sum(probabilities) for value in probabilities]
            expected = (activation[0] * (probabilities[0] + 2.0 * probabilities[1])
                        + 0.5 * 4.0 * activation[0],
                        activation[1] * (probabilities[0] + 3.0 * probabilities[1])
                        + 0.5 * 5.0 * activation[1])
            for actual, want in zip(observed, expected):
                self.assertTrue(isclose(actual, want, rel_tol=0.0, abs_tol=1e-6))
        self.assertGreater(result.verified_bytes, result.ram_budget_bytes)
        self.assertEqual(result.windows, 8)  # router + 2 expert pairs + shared

    def test_top_one_and_invalid_shared_weight_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            first = _checkpoint(Path(folder) / "first.gguf", (1000.0, -1000.0))
            second = _checkpoint(Path(folder) / "second.gguf", (-1000.0, 1000.0))
            result = execute_qwen35_moe_subgraph(
                (first, second), ((1.0, 2.0),) * 2, 0, 1)
            self.assertEqual(result.selected_ids, ((0,), (1,)))
            self.assertEqual(result.routing_weights, ((1.0,), (1.0,)))
            corrupt = _checkpoint(Path(folder) / "corrupt.gguf", (1.0, 2.0),
                                  corrupt_shared=True)
            with self.assertRaisesRegex(ValueError, "nonfinite GGUF weight"):
                execute_qwen35_moe_subgraph(
                    (first, corrupt), ((1.0, 2.0),) * 2, 0, 1)
            alias = Path(folder) / "alias.gguf"
            os.link(first.path, alias)
            with self.assertRaisesRegex(ValueError, "distinct"):
                execute_qwen35_moe_subgraph(
                    (first, replace(first, path=str(alias))),
                    ((1.0, 2.0),) * 2, 0, 1)

    def test_zero_routed_down_is_reported_without_hiding_shared_output(self):
        with tempfile.TemporaryDirectory() as folder:
            first = _checkpoint(Path(folder) / "first.gguf", (1.0, 2.0))
            zero = _checkpoint(Path(folder) / "zero.gguf", (2.0, 1.0),
                               zero_down=True)
            result = execute_qwen35_moe_subgraph(
                (first, zero), ((1.0, 2.0),) * 2, 0, 2)
        self.assertEqual(result.routed_nonzero[1], 0)
        self.assertEqual(result.shared_nonzero[1], 2)
        self.assertEqual(result.shared_gates[1], 0.5)
        self.assertTrue(all(value > 0.0 for value in result.outputs[1]))


if __name__ == "__main__":
    unittest.main()
