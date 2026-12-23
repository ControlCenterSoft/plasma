import unittest
from plasma.placement import Weight, Limits, plan

class PlacementTests(unittest.TestCase):
    def test_large_model_small_gpu(self):
        weights = [Weight('core', 6, 100, True), Weight('hot', 4, 90),
                   Weight('warm', 8, 30), Weight('cold', 30, 1)]
        p = plan(weights, Limits(12, 16, gpu_reserved_bytes=2))
        self.assertEqual(p.gpu, ('core', 'hot'))
        self.assertEqual(p.ram, ('warm',))
        self.assertEqual(p.nvme, ('cold',))
        self.assertEqual((p.gpu_used, p.ram_used, p.total_weight_bytes), (10, 8, 48))

    def test_determinism(self):
        w = [Weight('b', 4, 2), Weight('a', 4, 2)]
        self.assertEqual(plan(w, Limits(4, 4)), plan(list(reversed(w)), Limits(4, 4)))

    def test_no_memory(self):
        p = plan([Weight('a', 8, 1)], Limits(0, 0))
        self.assertEqual(p.nvme, ('a',))

    def test_mandatory_fails(self):
        with self.assertRaises(ValueError):
            plan([Weight('core', 11, 1, True)], Limits(10, 100))

    def test_reservations(self):
        p = plan([Weight('x', 6, 1)], Limits(10, 10, 5, 0))
        self.assertEqual(p.ram, ('x',))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            plan([Weight('a', 1, 1), Weight('a', 2, 1)], Limits(10, 10))
        with self.assertRaises(ValueError):
            plan([], Limits(10, 10, 11, 0))
        with self.assertRaises(ValueError):
            plan([Weight('a', 1, float('nan'))], Limits(10, 10))

if __name__ == '__main__':
    unittest.main()
