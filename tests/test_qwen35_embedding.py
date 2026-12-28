"""Independent checks of bounded multi-model token-embedding row reads."""

from dataclasses import replace
from math import nan
import os
from pathlib import Path
from struct import pack, pack_into
import tempfile
import unittest

from plasma.gguf_index import read_gguf_index
from plasma.qwen35_embedding import embed_token_sequences
from tests.test_gguf_matrix import _gguf


def _model(path: Path, code: int, shape: tuple[int, int], data: bytes):
    path.write_bytes(_gguf([("token_embd.weight", shape, code, data)],
                           architecture="qwen35moe"))
    return read_gguf_index(path)


def _q8_row(scale: float, left: int, right: int) -> bytes:
    return pack("<e", scale) + bytes((left % 256, right % 256)) + bytes(30)


def _iq4_row() -> bytes:
    data = bytearray(136)
    # Every subscale except group zero is exactly zero. The first pair's
    # grid coefficients are independently known to be 1 and 13.
    pack_into("<eH", data, 0, 1.0, sum(2 << (group * 2) for group in range(8)))
    data[4] = 1
    data[8] = 0x98
    return bytes(data)


class Qwen35EmbeddingTests(unittest.TestCase):
    def test_two_quantized_files_keep_order_and_numerical_values(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a = _model(root / "a.gguf", 8, (32, 2),
                       _q8_row(0.5, 2, -2) + _q8_row(2.0, 3, 4))
            b = _model(root / "b.gguf", 23, (256, 2),
                       _iq4_row() + bytes(136))
            result = embed_token_sequences((a, b), ((1, 0), (0, 1)))
        self.assertEqual((result.windows, result.parallel_windows), (2, 2))
        self.assertEqual((result.verified_row_bytes,
                          result.peak_logical_ram_budget_bytes), (340, 170))
        self.assertEqual(result.vectors[0][0][:2], (6.0, 8.0))
        self.assertEqual(result.vectors[0][1][:2], (1.0, -1.0))
        self.assertEqual(result.vectors[1][0][0], 1.0)
        self.assertEqual(result.vectors[1][0][16], 13.0)
        self.assertEqual(result.vectors[1][0][32], 0.0)
        self.assertEqual(result.vectors[1][1], (0.0,) * 256)

    def test_three_models_variable_lengths_and_float_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            indices = (_model(root / "a.gguf", 0, (2, 2),
                              pack("<4f", 1, 2, 3, 4)),
                       _model(root / "b.gguf", 1, (2, 2),
                              pack("<4e", 5, 6, 7, 8)),
                       _model(root / "c.gguf", 2, (32, 1),
                              pack("<e", 0.5) + bytes([0xA9] * 16)))
            result = embed_token_sequences(indices, ((0, 1), (1,), (0,)))
        self.assertEqual((result.windows, result.parallel_windows), (2, 1))
        self.assertEqual(result.vectors[0], ((1.0, 2.0), (3.0, 4.0)))
        self.assertEqual(result.vectors[1], ((7.0, 8.0),))
        self.assertEqual(result.vectors[2][0][0], 0.5)
        self.assertEqual(result.vectors[2][0][16], 1.0)

    def test_invalid_ids_models_and_file_tampering_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a = _model(root / "a.gguf", 8, (32, 1), _q8_row(1, 1, 2))
            b = _model(root / "b.gguf", 8, (32, 1), _q8_row(1, 3, 4))
            for bad in ((-1,), (1,), (True,), ("0",), (), tuple(range(33))):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    embed_token_sequences((a, b), ((0,), bad))
            alias = root / "alias.gguf"
            os.link(a.path, alias)
            with self.assertRaisesRegex(ValueError, "distinct files"):
                embed_token_sequences((a, replace(a, path=str(alias))),
                                      ((0,), (0,)))
            with Path(b.path).open("ab") as stream:
                stream.write(b"tamper")
            with self.assertRaisesRegex(RuntimeError, "changed"):
                embed_token_sequences((a, b), ((0,), (0,)))

    def test_unsupported_format_and_nonfinite_decoded_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            healthy = _model(root / "a.gguf", 0, (2, 1), pack("<2f", 1, 2))
            q5 = _model(root / "q5.gguf", 13, (256, 1), bytes(176))
            with self.assertRaisesRegex(ValueError, "unsupported Qwen35"):
                embed_token_sequences((healthy, q5), ((0,), (0,)))
            bad = _model(root / "bad.gguf", 1, (2, 1), pack("<2e", nan, 0))
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                embed_token_sequences((healthy, bad), ((0,), (0,)))


if __name__ == "__main__":
    unittest.main()
