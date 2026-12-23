import unittest

from plasma.simulator import Event, generate_trace, simulate


class SimulatorTests(unittest.TestCase):
    def test_repeatable(self):
        self.assertEqual(generate_trace(seed=42), generate_trace(seed=42))

    def test_all_hits_after_first(self):
        r = simulate([Event(1)] * 4, capacity=1, load_ms=3)
        self.assertEqual((r.hits, r.misses, r.elapsed_ms), (3, 1, 7))

    def test_no_cache(self):
        r = simulate([Event(1)] * 3, capacity=0, load_ms=2)
        self.assertEqual((r.hits, r.misses, r.elapsed_ms), (0, 3, 9))

    def test_eviction(self):
        r = simulate([Event(1), Event(2), Event(1), Event(3), Event(2)], 2)
        self.assertEqual((r.hits, r.misses), (1, 4))

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            simulate([], -1)
        with self.assertRaises(ValueError):
            simulate([Event(1, -1)], 2)
        with self.assertRaises(ValueError):
            generate_trace(active=3, experts_per_layer=2)


if __name__ == "__main__":
    unittest.main()
