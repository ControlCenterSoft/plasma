"""Independent two- and three-checkpoint router row expectations."""

import math
import os
import tempfile
import unittest
from pathlib import Path
from struct import pack

from plasma.gguf_index import read_gguf_index
from plasma.gguf_expert import execute_selected_experts
from plasma.gguf_router import route_expert_candidates
from tests.test_gguf_expert import _matrix
from tests.test_gguf_matrix import _gguf


class RouterTests(unittest.TestCase):
    def test_selected_router_ids_feed_two_independent_expert_subgraphs(self):
        invalid = [[math.nan, 0.0], [0.0, math.nan]]
        identity = [[1.0, 0.0], [0.0, 1.0]]
        with tempfile.TemporaryDirectory() as folder:
            indices = []
            for name, router, gate, up, down in (
                    ("a", (3.0, 1.0), [identity, invalid],
                     [identity, invalid], [identity, invalid]),
                    ("b", (0.0, 5.0), [invalid, identity],
                     [invalid, identity], [invalid, [[2.0, 0.0], [0.0, 3.0]]])):
                path = Path(folder) / f"{name}.gguf"
                path.write_bytes(_gguf([
                    ("blk.0.ffn_gate_inp.weight", (2, 2), 0,
                     pack("<4f", router[0], 0.0, router[1], 0.0)),
                    ("blk.0.ffn_gate_exps.weight", (2, 2, 2), 0, _matrix(gate)),
                    ("blk.0.ffn_up_exps.weight", (2, 2, 2), 0, _matrix(up)),
                    ("blk.0.ffn_down_exps.weight", (2, 2, 2), 0, _matrix(down)),
                ]))
                indices.append(read_gguf_index(path))
            vectors = ((1.0, 2.0), (1.0, 2.0))
            routed = route_expert_candidates(tuple(indices), vectors, 0, 1)
            self.assertEqual(routed.selected_ids, ((0,), (1,)))
            executed = execute_selected_experts(
                tuple(indices), tuple(ids[0] for ids in routed.selected_ids),
                vectors, 0)
        silu_one = 1.0 / (1.0 + math.exp(-1.0))
        silu_two = 2.0 / (1.0 + math.exp(-2.0))
        expected = ((silu_one, 2.0 * silu_two),
                    (2.0 * silu_one, 6.0 * silu_two))
        for observed, values in zip(executed.outputs, expected):
            for actual, want in zip(observed, values):
                self.assertAlmostEqual(actual, want, places=6)

    def test_three_models_choose_distinct_top_experts_across_windows(self):
        fixtures = (("a", (0.5, 3.0, 3.0, -1.0, 2.0), (1, 2)),
                    ("b", (4.0, -2.0, 1.0, 1.0, 4.0), (0, 4)),
                    ("c", (-3.0, 2.0, 0.0, 5.0, 1.0), (3, 1)))
        with tempfile.TemporaryDirectory() as folder:
            indexes = []
            for name, weights, _ in fixtures:
                path = Path(folder) / f"{name}.gguf"
                payload = b"".join(pack("<2048f", weight, *([0.0] * 2047))
                                   for weight in weights)
                path.write_bytes(_gguf([("blk.0.ffn_gate_inp.weight",
                                        (2048, 5), 0, payload)]))
                indexes.append(read_gguf_index(path))
            vector = (1.0,) + (0.0,) * 2047
            result = route_expert_candidates(tuple(indexes),
                                             (vector,) * 3, 0, 2)
        self.assertEqual(result.selected_ids, tuple(item[2] for item in fixtures))
        self.assertEqual(result.selected_logits, ((3.0, 3.0), (4.0, 4.0),
                                                  (5.0, 2.0)))
        self.assertEqual(result.logits, tuple(item[1] for item in fixtures))
        self.assertEqual((result.windows, result.prefetched_windows), (3, 2))
        self.assertEqual((result.verified_bytes, result.ram_budget_bytes),
                         (122880, 98304))
        self.assertGreater(result.verified_bytes, result.ram_budget_bytes)

    def test_reject_duplicate_file_unsupported_format_and_invalid_k(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "first.gguf"
            path.write_bytes(_gguf([("blk.0.ffn_gate_inp.weight",
                                    (2, 2), 0, pack("<4f", 1, 2, 3, 4))]))
            index = read_gguf_index(path)
            with self.assertRaisesRegex(ValueError, "distinct"):
                route_expert_candidates((index, index),
                                        ((1.0, 0.0),) * 2, 0, 1)
            alias = Path(folder) / "hardlink.gguf"
            os.link(path, alias)
            with self.assertRaisesRegex(ValueError, "distinct"):
                route_expert_candidates((index, read_gguf_index(alias)),
                                        ((1.0, 0.0),) * 2, 0, 1)
            bad = Path(folder) / "opaque.gguf"
            bad.write_bytes(_gguf([("blk.0.ffn_gate_inp.weight",
                                   (2, 2), 3, bytes(16))]))
            with self.assertRaisesRegex(ValueError, "unsupported"):
                route_expert_candidates((index, read_gguf_index(bad)),
                                        ((1.0, 0.0),) * 2, 0, 1)
            second = Path(folder) / "second.gguf"
            second.write_bytes(path.read_bytes())
            pair = (index, read_gguf_index(second))
            for k in (0, 3, True):
                with self.subTest(top_k=k), self.assertRaises(ValueError):
                    route_expert_candidates(pair, ((1.0, 0.0),) * 2, 0, k)
            with self.assertRaisesRegex(ValueError, "invalid GGUF router request"):
                route_expert_candidates(pair, ((math.inf, 0.0),
                                               (1.0, 0.0)), 0, 1)


if __name__ == "__main__":
    unittest.main()
