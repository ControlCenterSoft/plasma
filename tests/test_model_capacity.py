"""Capacity deficit tests with independently assembled GGUF files."""

import os
import tempfile
import unittest
from pathlib import Path
from struct import pack

from plasma.model_capacity import model_capacity
from tests.test_gguf_matrix import _gguf


class ModelCapacityTests(unittest.TestCase):
    def test_exact_two_model_deficit_and_reserves(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = (Path(directory) / name for name in ("a.gguf", "b.gguf"))
            a.write_bytes(_gguf([("w", (32, 1), 2,
                                  pack("<e", 1) + bytes(16))]))
            b.write_bytes(_gguf([("w", (32, 1), 8,
                                  pack("<e", 1) + bytes(32))]))
            insufficient = model_capacity((a, b), 30, 21)
            self.assertEqual(insufficient["exact_tensor_bytes"], 52)
            self.assertEqual(insufficient["known_shortfall_bytes"], 1)
            self.assertTrue(insufficient["full_residency_impossible_from_exact_bytes"])
            self.assertFalse(insufficient["full_residency_proven"])
            self.assertEqual([model["tensor_count"] for model in
                              insufficient["models"]], [1, 1])
            headroom = model_capacity((a, b), 70, 0, ram_reserve_bytes=10)
            self.assertEqual(headroom["known_shortfall_bytes"], 0)
            self.assertFalse(headroom["full_residency_proven"])

    def test_opaque_span_does_not_create_false_impossibility_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("a.gguf", "b.gguf")]
            for path in paths:
                path.write_bytes(_gguf([("unknown", (32, 1), 63, b"opaque")]))
            result = model_capacity(tuple(paths), 0, 0)
            self.assertEqual(result["exact_tensor_bytes"], 0)
            self.assertGreater(result["opaque_span_bytes"], 0)
            self.assertEqual(result["known_shortfall_bytes"], 0)
            self.assertFalse(result["full_residency_impossible_from_exact_bytes"])
            self.assertGreater(result["span_shortfall_upper_bound_bytes"], 0)

    def test_duplicate_identity_and_invalid_budgets_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            a = Path(directory) / "a.gguf"
            b = Path(directory) / "same-file.gguf"
            a.write_bytes(_gguf([("w", (1, 1), 0, pack("<f", 1))]))
            os.link(a, b)
            with self.assertRaisesRegex(ValueError, "distinct"):
                model_capacity((a, b), 100, 100)
            with self.assertRaisesRegex(ValueError, "nonnegative integers"):
                model_capacity((a, a), True, 100)
            with self.assertRaisesRegex(ValueError, "at least two"):
                model_capacity((a,), 100, 100)


if __name__ == "__main__":
    unittest.main()
