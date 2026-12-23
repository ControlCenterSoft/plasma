import math
import unittest
from plasma.cpu_reference import matvec, softmax, silu, feedforward, routed_experts


class CpuReferenceTests(unittest.TestCase):
    def test_matvec(self):
        self.assertEqual(matvec([[1, 2], [3, 4]], [5, 6]), [17, 39])

    def test_softmax_stable(self):
        a = softmax([1000, 1000, 999])
        self.assertAlmostEqual(sum(a), 1.0)
        self.assertAlmostEqual(a[0], a[1])

    def test_silu(self):
        self.assertEqual(silu(0), 0)
        self.assertAlmostEqual(silu(-1000), 0)

    def test_feedforward(self):
        self.assertAlmostEqual(feedforward([1], [[1]], [[2]], [[3]])[0],
                               6 * silu(1))

    def test_topk_routes_all_selected(self):
        e1 = ([[1]], [[1]], [[1]])
        e2 = ([[2]], [[1]], [[1]])
        out = routed_experts([1], [0, 0], [e1, e2], 2)
        self.assertAlmostEqual(out[0], (silu(1) + silu(2)) / 2)
        out1 = routed_experts([1], [0, 0], [e1, e2], 1)
        self.assertAlmostEqual(out1[0], silu(1))

    def test_invalid_shapes(self):
        with self.assertRaises(ValueError):
            matvec([[1]], [1, 2])
        with self.assertRaises(ValueError):
            softmax([float('nan')])
        with self.assertRaises(ValueError):
            routed_experts([1], [0], [], 1)


if __name__ == '__main__':
    unittest.main()
