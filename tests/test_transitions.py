import unittest
from plasma.transitions import Stage, simulate


class TransitionTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(simulate([], 100, 100, 10, 10).total_ms, 0)

    def test_cold_switch(self):
        seq = [Stage("reason", 10, 20), Stage("code", 2, 20)]
        cold = simulate(seq, 40, 20, 10, 10, ahead=False)
        warm = simulate(seq, 40, 20, 10, 10, ahead=True)
        self.assertEqual(cold.total_ms, 20)
        self.assertEqual(warm.total_ms, 18)
        self.assertLess(warm.total_ms, cold.total_ms)

    def test_no_host_room(self):
        seq = [Stage("a", 10, 20), Stage("b", 2, 20)]
        cold = simulate(seq, 20, 20, 10, 10, ahead=False)
        warm = simulate(seq, 20, 20, 10, 10, ahead=True)
        self.assertEqual(cold.total_ms, warm.total_ms)

    def test_same_model_no_reload(self):
        seq = [Stage("a", 3, 10), Stage("a", 4, 10)]
        self.assertEqual(simulate(seq, 20, 10, 10, 10).total_ms, 9)

    def test_reject_oversized(self):
        with self.assertRaises(ValueError):
            simulate([Stage("a", 1, 21)], 20, 30, 10, 10)

    def test_reject_inconsistent(self):
        with self.assertRaises(ValueError):
            simulate([Stage("a", 1, 10), Stage("a", 1, 11)], 30, 30, 10, 10)


if __name__ == "__main__":
    unittest.main()
