import unittest
from plasma.quantized import Int8Matrix, quantize_rows

class QuantizedTests(unittest.TestCase):
    def test_exact_integer_rows(self):
        q = quantize_rows([[127., 0.], [-127., 127.]])
        self.assertEqual(q.matvec([2., 3.]), [254., 127.])
    def test_zero_row(self):
        q = quantize_rows([[0., 0.]])
        self.assertEqual(q.matvec([10., 20.]), [0.])
    def test_approximation(self):
        q = quantize_rows([[1., 0.2, -0.5]])
        self.assertAlmostEqual(q.matvec([1., 2., 3.])[0], -0.1, delta=0.025)
    def test_invalid_shapes(self):
        with self.assertRaises(ValueError):
            quantize_rows([[1.], [1., 2.]])
        with self.assertRaises(ValueError):
            Int8Matrix(1, 2, b'\x00', (1.,))
    def test_invalid_finite(self):
        with self.assertRaises(ValueError):
            quantize_rows([[float('nan')]])
        with self.assertRaises(ValueError):
            quantize_rows([[float('inf')]])
    def test_invalid_vector(self):
        q = quantize_rows([[1., 2.]])
        with self.assertRaises(ValueError):
            q.matvec([1.])
