"""Independent fixtures for bounded read-only expert-weight screening."""

import tempfile
import unittest
from pathlib import Path
from struct import pack, pack_into

from benchmarks.real_model_health import run
from plasma.gguf_health import MAX_HEALTH_WINDOW_BYTES, screen_selected_expert
from plasma.gguf_index import read_gguf_index
from tests.test_gguf_matrix import _gguf


class ExpertHealthTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "health.gguf"

    def index(self, tensors):
        self.path.write_bytes(_gguf(tensors))
        return read_gguf_index(self.path)

    def test_zero_effective_scale_proves_zero_despite_nonzero_payload(self):
        iq4 = bytearray([255] * 136)
        pack_into("<e", iq4, 0, -0.0)
        index = self.index([("blk.0.ffn_gate_exps.weight", (256, 1, 1), 23,
                             bytes(iq4))])
        result = screen_selected_expert(index, 0, 0, "ffn_gate_exps.weight")
        self.assertTrue(result.all_zero_dequantization)
        self.assertEqual((result.inspected_units, result.nonzero_units), (1, 0))
        self.assertGreater(result.nonzero_raw_bytes, 0)
        self.assertEqual((result.verified_bytes, result.windows), (136, 1))

    def test_exact_three_part_gate_and_nonzero_control(self):
        zero = bytes(176)
        one = bytearray(176)
        pack_into("<ee", one, 0, 0.5, 0.25)
        index = self.index([("blk.0.ffn_gate_exps.weight", (256, 1, 1), 13, zero),
                            ("blk.0.ffn_up_exps.weight", (256, 1, 1), 13, bytes(one)),
                            ("blk.0.ffn_down_exps.weight", (1, 1, 1), 0,
                             pack("<f", 3.0))])
        values = run(str(self.path), 0, 0)
        self.assertTrue(values["any_proven_zero_path"])
        self.assertFalse(values["full_model_validation"])
        self.assertEqual([part["all_zero_dequantization"]
                          for part in values["parts"]], [True, False, False])
        self.assertEqual(values["parts"][-1]["nonzero_units"], 1)
        with self.assertRaisesRegex(ValueError, "invalid expert"):
            screen_selected_expert(index, 0, 0, "ffn_router.weight")

    def test_selected_expert_multiple_bounded_windows_and_isolation(self):
        row = pack("<e", 1.0) + bytes([1] * 32)
        other = bytes(len(row) * 128)
        selected = row * 128
        index = self.index([("blk.0.ffn_gate_exps.weight", (32, 128, 2), 8,
                             other + selected)])
        result = screen_selected_expert(index, 0, 1, "ffn_gate_exps.weight")
        self.assertEqual(result.nonzero_units, 128)
        self.assertFalse(result.all_zero_dequantization)
        self.assertEqual(result.verified_bytes, len(selected))
        self.assertLessEqual(result.peak_host_window_bytes, MAX_HEALTH_WINDOW_BYTES)
        self.assertEqual(result.windows, 1)
        # A larger selected expert must split across multiple windows.
        row = pack("<e", 1.0) + bytes([1] * 32)
        index = self.index([("blk.0.ffn_gate_exps.weight", (32, 4096, 1), 8,
                             row * 4096)])
        result = screen_selected_expert(index, 0, 0, "ffn_gate_exps.weight")
        self.assertEqual(result.windows, 3)
        self.assertEqual(result.verified_bytes, 4096 * 34)
        self.assertLessEqual(result.peak_host_window_bytes, MAX_HEALTH_WINDOW_BYTES)

    def test_file_change_after_index_is_rejected(self):
        index = self.index([("blk.0.ffn_gate_exps.weight", (1, 1, 1), 0,
                             pack("<f", 1.0))])
        with self.path.open("ab") as stream:
            stream.write(b"tamper")
        with self.assertRaisesRegex(RuntimeError, "changed"):
            screen_selected_expert(index, 0, 0, "ffn_gate_exps.weight")

    def test_nonfinite_and_bad_shape_fail_closed(self):
        index = self.index([("blk.0.ffn_gate_exps.weight", (1, 1, 1), 0,
                             pack("<f", float("nan")))])
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            screen_selected_expert(index, 0, 0, "ffn_gate_exps.weight")
        index = self.index([("blk.0.ffn_gate_exps.weight", (65537, 1, 1), 0,
                             bytes(65537 * 4))])
        with self.assertRaisesRegex(ValueError, "layout"):
            screen_selected_expert(index, 0, 0, "ffn_gate_exps.weight")


if __name__ == "__main__":
    unittest.main()
