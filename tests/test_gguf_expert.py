"""Whole selected-expert SwiGLU results from two small independent files."""

import math
import tempfile
import unittest
from pathlib import Path
from struct import pack

from plasma.gguf_expert import execute_selected_experts
from plasma.gguf_index import read_gguf_index
from tests.test_gguf_matrix import _gguf


def _matrix(experts):
    return pack("<" + "f" * sum(len(row) for expert in experts for row in expert),
                *(number for expert in experts for row in expert for number in row))


class GGUFExpertTests(unittest.TestCase):
    def test_two_distinct_selected_experts_execute_with_unselected_nan(self):
        invalid = [[float("nan"), 0.0], [0.0, float("nan")]]
        identity = [[1.0, 0.0], [0.0, 1.0]]
        gate_b = [[-1.0, 0.0], [0.0, 1.0]]
        down_a = [[2.0, 0.0], [0.0, 3.0]]
        with tempfile.TemporaryDirectory() as folder:
            indexes = []
            for name, gate, up, down in (
                    ("a", [invalid, identity], [invalid, identity], [invalid, down_a]),
                    ("b", [gate_b, invalid], [identity, invalid], [identity, invalid])):
                path = Path(folder) / f"{name}.gguf"
                path.write_bytes(_gguf([
                    ("blk.0.ffn_gate_exps.weight", (2, 2, 2), 0, _matrix(gate)),
                    ("blk.0.ffn_up_exps.weight", (2, 2, 2), 0, _matrix(up)),
                    ("blk.0.ffn_down_exps.weight", (2, 2, 2), 0, _matrix(down))]))
                indexes.append(read_gguf_index(path))
            result = execute_selected_experts(tuple(indexes), (1, 0),
                                              ((1.0, 2.0), (1.0, 2.0)), 0)
        silu_one = 1.0 / (1.0 + math.exp(-1.0))
        silu_two = 2.0 / (1.0 + math.exp(-2.0))
        silu_minus_one = -1.0 / (1.0 + math.exp(1.0))
        expected = ((2.0 * silu_one, 6.0 * silu_two),
                    (silu_minus_one, 2.0 * silu_two))
        self.assertEqual((len(result.outputs), result.windows), (2, 2))
        for observed, values in zip(result.outputs, expected):
            for actual, want in zip(observed, values):
                self.assertAlmostEqual(actual, want, places=6)
        self.assertEqual(result.verified_bytes, 96)
        self.assertEqual(result.gate_nonzero, (2, 2))
        self.assertEqual(result.hidden_nonzero, (2, 2))

    def test_reject_duplicate_file_and_invalid_expert_without_staging(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "one.gguf"
            tensor = [(f"blk.0.ffn_{kind}_exps.weight", (2, 1, 1), 0,
                       pack("<2f", 1, 2)) for kind in ("gate", "up", "down")]
            path.write_bytes(_gguf(tensor))
            index = read_gguf_index(path)
            with self.assertRaisesRegex(ValueError, "distinct"):
                execute_selected_experts((index, index), (0, 0),
                                         ((1.0, 2.0), (1.0, 2.0)), 0)
            other = Path(folder) / "other.gguf"
            other.write_bytes(_gguf(tensor))
            with self.assertRaisesRegex(ValueError, "invalid selected expert request"):
                execute_selected_experts((index, read_gguf_index(other)), (1, 0),
                                         ((1.0, 2.0), (1.0, 2.0)), 0)

    def test_unsupported_expert_encoding_rejected_before_window_hashing(self):
        # A Q5_K down matrix is indexable, but this CPU reference cannot decode it.
        gate = pack("<256f", *([0.0] * 256))
        with tempfile.TemporaryDirectory() as folder:
            indexes = []
            for name in ("a", "b"):
                path = Path(folder) / f"{name}.gguf"
                path.write_bytes(_gguf([
                    ("blk.0.ffn_gate_exps.weight", (1, 256, 1), 0, gate),
                    ("blk.0.ffn_up_exps.weight", (1, 256, 1), 0, gate),
                    ("blk.0.ffn_down_exps.weight", (256, 1, 1), 13, bytes(176)),
                ]))
                indexes.append(read_gguf_index(path))
            with self.assertRaisesRegex(ValueError, "unsupported selected expert encoding"):
                execute_selected_experts(tuple(indexes), (0, 0),
                                         ((1.0,), (1.0,)), 0)


if __name__ == "__main__":
    unittest.main()
