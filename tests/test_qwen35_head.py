"""Independent numerical checks of selected Qwen35 output logits."""

from dataclasses import replace
from math import isclose, nan, sqrt
import os
from pathlib import Path
from struct import pack, pack_into
import tempfile
import unittest

from benchmarks.real_head import run as run_probe
from plasma.gguf_index import read_gguf_index
from plasma.qwen35_head import selected_output_logits
from tests.test_gguf_matrix import _gguf


def _checkpoint(path, norm, norm_type, shape, output_type, payload):
    code = "e" if norm_type == 1 else "f"
    path.write_bytes(_gguf([
        ("output_norm.weight", (len(norm),), norm_type,
         pack("<" + code * len(norm), *norm)),
        ("output.weight", shape, output_type, payload),
    ], architecture="qwen35moe"))
    return read_gguf_index(path)


def _iq4():
    block = bytearray(136)
    pack_into("<eH", block, 0, 1.0, sum(2 << (group * 2) for group in range(8)))
    block[4], block[8] = 1, 0x98  # grid 8=1 in column 0; grid 9=13 in 16
    return bytes(block)


class Qwen35HeadTests(unittest.TestCase):
    def test_two_models_f32_f16_norm_independent_logit_oracle(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a = _checkpoint(root / "a.gguf", (2.0, 1.0), 0,
                            (2, 2), 0, pack("<4f", 1, 2, -1, 0))
            b = _checkpoint(root / "b.gguf", (1.5, -0.5), 1,
                            (2, 2), 0, pack("<4f", 0, 1, 4, 2))
            result = selected_output_logits((a, b), ((3.0, 4.0), (1.0, 2.0)),
                                            ((0, 1), (1, 0)), 1e-6)
        first = sqrt(12.5 + 1e-6)
        second = sqrt(2.5 + 1e-6)
        for observed, expected in zip(result.logits, ((14 / first, -6 / first),
                                                       (4 / second, -1 / second))):
            for value, reference in zip(observed, expected):
                self.assertTrue(isclose(value, reference, abs_tol=1e-6))
        self.assertEqual((result.windows, result.parallel_windows), (3, 2))
        self.assertEqual((result.verified_weight_bytes,
                          result.peak_logical_ram_budget_bytes), (44, 16))

    def test_three_models_quantized_output_rows_and_variable_candidates(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            q8 = pack("<e", 0.5) + bytes([2] + [0] * 31)
            a = _checkpoint(root / "a.gguf", (1.0,) * 32, 0,
                            (32, 2), 8, q8 + q8)
            b = _checkpoint(root / "b.gguf", (1.0,) * 256, 0,
                            (256, 1), 23, _iq4())
            q4 = pack("<e", 0.5) + bytes([0xA9] + [0x88] * 15)
            c = _checkpoint(root / "c.gguf", (1.0,) * 32, 0,
                            (32, 1), 2, q4)
            hidden = ((1.0,) + (0.0,) * 31,
                      (1.0,) + (0.0,) * 255,
                      (1.0,) + (0.0,) * 31)
            result = selected_output_logits((a, b, c), hidden,
                                            ((1, 0), (0,), (0,)), 1e-6)
        self.assertEqual((result.windows, result.parallel_windows), (3, 1))
        self.assertEqual(result.logits[0], (1 / sqrt(1 / 32 + 1e-6),) * 2)
        self.assertEqual(result.logits[1], (1 / sqrt(1 / 256 + 1e-6),))
        self.assertEqual(result.logits[2], (0.5 / sqrt(1 / 32 + 1e-6),))

    def test_invalid_ids_nonfinite_norm_and_changed_file_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a = _checkpoint(root / "a.gguf", (1.0, 1.0), 0,
                            (2, 2), 0, pack("<4f", 1, 0, 0, 1))
            b = _checkpoint(root / "b.gguf", (1.0, 1.0), 0,
                            (2, 2), 0, pack("<4f", 0, 1, 1, 0))
            for bad in ((-1,), (2,), (True,), ("0",), (), (0, 0),
                        tuple(range(33))):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    selected_output_logits((a, b), ((1.0, 0.0),) * 2,
                                           ((0,), bad), 1e-6)
            for epsilon in (0, True, nan, 2):
                with self.subTest(epsilon=epsilon), self.assertRaises(ValueError):
                    selected_output_logits((a, b), ((1.0, 0.0),) * 2,
                                           ((0,),) * 2, epsilon)
            alias = root / "alias.gguf"
            os.link(a.path, alias)
            with self.assertRaisesRegex(ValueError, "distinct"):
                selected_output_logits((a, replace(a, path=str(alias))),
                                       ((1.0, 0.0),) * 2, ((0,),) * 2, 1e-6)
            with Path(b.path).open("ab") as stream:
                stream.write(b"tamper")
            with self.assertRaisesRegex(RuntimeError, "changed"):
                selected_output_logits((a, b), ((1.0, 0.0),) * 2,
                                       ((0,),) * 2, 1e-6)

    def test_probe_flags_and_bad_norm(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a = _checkpoint(root / "a.gguf", (1.0, 1.0), 0,
                            (2, 1), 0, pack("<2f", 1, 2))
            b = _checkpoint(root / "b.gguf", (1.0, 1.0), 0,
                            (2, 1), 0, pack("<2f", 3, 4))
            report = run_probe(a.path, b.path, (0,), (0,))
            self.assertFalse(report["full_model_inference"])
            self.assertFalse(report["complete_vocabulary_scored"])
            self.assertTrue(report["final_hidden_inputs_are_synthetic"])
            self.assertEqual(report["generated_tokens"], 0)
            bad = _checkpoint(root / "bad.gguf", (nan, 1.0), 0,
                              (2, 1), 0, pack("<2f", 1, 2))
            with self.assertRaisesRegex(ValueError, "invalid RMS"):
                selected_output_logits((a, bad), ((1.0, 2.0),) * 2,
                                       ((0,),) * 2, 1e-6)


if __name__ == "__main__":
    unittest.main()
