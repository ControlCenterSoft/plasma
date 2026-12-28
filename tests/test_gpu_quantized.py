"""Boundary and pair-isolation checks for the quantized CUDA ABI wrapper."""

import math
import unittest
from unittest.mock import patch

from benchmarks.real_quantized_cuda import synthetic_basis_checks
from plasma.gguf_matrix import GGUFMatrix
from plasma.gpu_quantized import QuantizedDots
from plasma.multimodel import ModelBlock, Resident


class _FakeKernel:
    argtypes = None
    restype = None

    def __init__(self, status=0):
        self.status = status
        self.calls = 0

    def __call__(self, weights, byte_count, types, vectors,
                 width, count, results):
        self.calls += 1
        assert count == 2 and width == 256 and byte_count == 408
        assert (types[0], types[1]) == (8, 23)
        # Assert each model receives its own raw bytes and its own vector.
        assert weights[0] == 17 and weights[272] == 29
        assert vectors[0] == 1 and vectors[256] == 2
        results[0], results[1] = 3.5, -4.25
        return self.status


class _FakeLib:
    def __init__(self, status=0):
        self.plasma_quantized_dots = _FakeKernel(status)


class QuantizedDotsTests(unittest.TestCase):
    def setUp(self):
        self.fake = _FakeLib()
        with patch("plasma.gpu_quantized.ctypes.CDLL", return_value=self.fake):
            self.gpu = QuantizedDots("/trusted/test.so")
        self.rows = (bytes([17]) + bytes(271), bytes([29]) + bytes(135))
        self.vectors = ((1.0,) + (0.0,) * 255,
                        (2.0,) + (0.0,) * 255)

    def test_distinct_raw_rows_and_vectors(self):
        self.assertEqual(self.gpu.dots(self.rows, (8, 23), self.vectors),
                         (3.5, -4.25))
        self.assertEqual(self.fake.plasma_quantized_dots.calls, 1)

    def test_malformed_pairs_do_not_enter_cuda(self):
        cases = ((self.rows[:1], (8,), self.vectors[:1]),
                 (self.rows, (8, 8), self.vectors),
                 (self.rows, (8, 23), (self.vectors[0], (1.0,))),
                 (self.rows, (8, True), self.vectors),
                 (self.rows, (8, 23),
                  ((math.nan,) + (0.0,) * 255, self.vectors[1])),
                 (self.rows, (8, 23),
                  ((1e100,) + (0.0,) * 255, self.vectors[1])))
        for rows, kinds, vectors in cases:
            with self.subTest(kinds=kinds), self.assertRaises(ValueError):
                self.gpu.dots(rows, kinds, vectors)
        self.assertEqual(self.fake.plasma_quantized_dots.calls, 0)

    def test_kernel_error_and_bad_basis_fail_closed(self):
        self.fake.plasma_quantized_dots.status = 2
        with self.assertRaisesRegex(RuntimeError, "status 2"):
            self.gpu.dots(self.rows, (8, 23), self.vectors)
        class BadGpu:
            def dots(self, *_):
                return (0.0, 0.0)
        with self.assertRaisesRegex(AssertionError, "basis"):
            synthetic_basis_checks(BadGpu())

    def test_synthetic_basis_matches_cpu_matrix_oracle(self):
        class ReferenceGpu:
            def dots(self, rows, kinds, vectors):
                return tuple(GGUFMatrix(ModelBlock(
                    f"model-{index}", "test", "/unused", 0, len(row), "0" * 64),
                    1, len(vector), kind).matvec(Resident(row, None), vector)[0]
                    for index, (row, kind, vector) in enumerate(
                        zip(rows, kinds, vectors)))
        self.assertEqual(synthetic_basis_checks(ReferenceGpu()), 6)


if __name__ == "__main__":
    unittest.main()
