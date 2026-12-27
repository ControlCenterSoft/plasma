"""Boundary and independent two-model output checks for the CUDA F32 ABI."""

import math
import unittest
from unittest.mock import patch

from plasma.gpu_f32 import F32Dots


class _FakeKernel:
    def __init__(self, status=0):
        self.argtypes = None
        self.restype = None
        self.status = status
        self.calls = 0

    def __call__(self, weights, vectors, width, models, results):
        self.calls += 1
        if self.status:
            return self.status
        # Deliberately different per-model rows and inputs: a broadcast of
        # one model's buffers would return the wrong independent sums.
        for model in range(models):
            results[model] = math.fsum(
                weights[model * width + col] * vectors[model * width + col]
                for col in range(width))
        return 0


class _FakeLib:
    def __init__(self, status=0):
        self.plasma_f32_dots = _FakeKernel(status)


class F32DotsTests(unittest.TestCase):
    def test_independent_rows_and_vectors(self):
        fake = _FakeLib()
        with patch("plasma.gpu_f32.ctypes.CDLL", return_value=fake):
            gpu = F32Dots("/trusted/test.so")
        self.assertEqual(gpu.dots(((1, 2, 3), (4, 5, 6)),
                                  ((2, 3, 4), (7, 8, 9))), (20, 122))
        self.assertEqual(fake.plasma_f32_dots.calls, 1)

    def test_invalid_inputs_never_reach_device(self):
        fake = _FakeLib()
        with patch("plasma.gpu_f32.ctypes.CDLL", return_value=fake):
            gpu = F32Dots("/trusted/test.so")
        cases = ((((), ()), ((), ())),
                 (((1,),), ((1,),)),
                 (((1,), (2,)), ((1,),)),
                 (((1, 2), (3,)), ((1, 2), (3, 4))),
                 (((math.nan,), (2,)), ((1,), (2,))),
                 (((1e100,), (2,)), ((1,), (2,))))
        for rows, vectors in cases:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                gpu.dots(rows, vectors)
        self.assertEqual(fake.plasma_f32_dots.calls, 0)

    def test_device_error_is_not_treated_as_a_result(self):
        with patch("plasma.gpu_f32.ctypes.CDLL", return_value=_FakeLib(2)):
            gpu = F32Dots("/trusted/test.so")
        with self.assertRaisesRegex(RuntimeError, "status 2"):
            gpu.dots(((1,), (2,)), ((1,), (1,)))


if __name__ == "__main__":
    unittest.main()
