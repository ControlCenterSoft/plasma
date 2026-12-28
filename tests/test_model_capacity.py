"""Capacity deficit tests with independently assembled GGUF files."""

import os
import tempfile
import unittest
from pathlib import Path
from struct import pack

from plasma.model_capacity import model_capacity
from plasma.gguf_index import read_gguf_index
from tests.test_gguf_matrix import _gguf, _text


def _shard(name, number, count, total, architecture=None, *, omit_total=False):
    metadata = bytearray()
    entries = 0
    if architecture is not None:
        metadata += (_text("general.architecture") + pack("<I", 8)
                     + _text(architecture))
        entries += 1
    metadata += _text("split.no") + pack("<IH", 2, number)
    metadata += _text("split.count") + pack("<IH", 2, count)
    entries += 2
    if not omit_total:
        metadata += _text("split.tensors.count") + pack("<Ii", 5, total)
        entries += 1
    directory = (_text(name) + pack("<IQQIQ", 2, 1, 1, 0, 0))
    prefix = pack("<4sIQQ", b"GGUF", 3, 1, entries) + metadata + directory
    return prefix + bytes(-len(prefix) % 32) + pack("<f", number + 1.0)


class ModelCapacityTests(unittest.TestCase):
    def test_complete_shards_are_one_model_and_secondary_can_lack_architecture(self):
        with tempfile.TemporaryDirectory() as directory:
            a = Path(directory) / "single.gguf"
            one = Path(directory) / "candidate-00001-of-00002.gguf"
            two = Path(directory) / "candidate-00002-of-00002.gguf"
            a.write_bytes(_gguf([("w", (1, 1), 0, pack("<f", 3))]))
            one.write_bytes(_shard("first.weight", 0, 2, 2, "qwen4exp"))
            two.write_bytes(_shard("second.weight", 1, 2, 2))
            self.assertEqual(read_gguf_index(two).architecture, "")
            result = model_capacity((a, (one, two)), 7, 4)
            self.assertEqual(result["model_count"], 2)
            self.assertEqual(result["exact_tensor_bytes"], 12)
            self.assertEqual(result["known_shortfall_bytes"], 1)
            self.assertEqual([model["shard_count"] for model in result["models"]],
                             [1, 2])
            self.assertEqual(result["models"][1]["tensor_count"], 2)
            self.assertEqual(result["models"][1]["architecture"], "qwen4exp")
            with self.assertRaisesRegex(ValueError, "complete ordered shard group"):
                model_capacity((one, two), 100, 100)
            with self.assertRaisesRegex(ValueError, "complete ordered shard group"):
                model_capacity((a, one), 100, 100)
            with self.assertRaisesRegex(ValueError, "distinct"):
                model_capacity((a, (one, two), two), 100, 100)

    def test_mismatched_shards_and_incomplete_metadata_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = root / "single.gguf"
            one = root / "candidate-00001-of-00002.gguf"
            two = root / "candidate-00002-of-00002.gguf"
            a.write_bytes(_gguf([("w", (1, 1), 0, pack("<f", 3))]))
            one.write_bytes(_shard("first.weight", 0, 2, 2, "qwen4exp"))
            for payload, message in (
                (_shard("second.weight", 1, 2, 3), "incompatible"),
                (_shard("first.weight", 1, 2, 2), "duplicate"),
                (_shard("second.weight", 1, 2, 2, "wrong"), "incompatible"),
                (_shard("second.weight", 0, 2, 2, "qwen4exp"), "incompatible"),
            ):
                two.write_bytes(payload)
                with self.subTest(message=message, payload=payload[:20]):
                    with self.assertRaisesRegex(ValueError, message):
                        model_capacity((a, (one, two)), 100, 100)
            two.write_bytes(_shard("second.weight", 1, 2, 2, omit_total=True))
            with self.assertRaisesRegex(ValueError, "incomplete GGUF split"):
                read_gguf_index(two)
            two.write_bytes(_shard("second.weight", 1, 2, 3))
            one.write_bytes(_shard("first.weight", 0, 2, 3, "qwen4exp"))
            with self.assertRaisesRegex(ValueError, "tensor count mismatch"):
                model_capacity((a, (one, two)), 100, 100)

    def test_merged_file_with_zero_split_count_is_one_model(self):
        with tempfile.TemporaryDirectory() as directory:
            a, merged = (Path(directory) / name
                         for name in ("a.gguf", "merged.gguf"))
            a.write_bytes(_gguf([("w", (1, 1), 0, pack("<f", 3))]))
            merged.write_bytes(_shard("other.weight", 0, 0, 1, "qwen4exp"))
            self.assertIsNone(read_gguf_index(merged).split)
            result = model_capacity((a, merged), 100, 100)
            self.assertEqual(result["model_count"], 2)
            self.assertEqual(result["models"][1]["shard_count"], 1)
            merged.write_bytes(_shard("other.weight", 0, 0, 2, "qwen4exp"))
            with self.assertRaisesRegex(ValueError, "invalid merged"):
                read_gguf_index(merged)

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
