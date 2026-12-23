import random
import unittest
from plasma.residency import ResidencyLedger


class ResidencyTests(unittest.TestCase):
    def test_reserve_complete_evict(self):
        l = ResidencyLedger(20, 40, gpu_reserved=5)
        self.assertTrue(l.reserve("w", "gpu", 15))
        self.assertFalse(l.reserve("x", "gpu", 1))
        l.complete("w")
        self.assertEqual(l.available("gpu"), 0)
        l.evict("w")
        self.assertEqual(l.available("gpu"), 15)

    def test_cancel_pending(self):
        l = ResidencyLedger(10, 10)
        l.reserve("x", "ram", 10)
        l.cancel("x")
        self.assertEqual(l.available("ram"), 10)

    def test_reject_unsafe_eviction(self):
        l = ResidencyLedger(10, 10)
        l.reserve("x", "gpu", 10)
        with self.assertRaises(ValueError):
            l.evict("x")
        l.complete("x")
        with self.assertRaises(ValueError):
            l.cancel("x")

    def test_atomic_move(self):
        l = ResidencyLedger(10, 10)
        l.reserve("a", "ram", 8)
        l.complete("a")
        l.reserve("b", "gpu", 5)
        l.complete("b")
        self.assertFalse(l.move("a", "gpu"))
        self.assertEqual(l.snapshot()[0].tier, "ram")
        l.evict("b")
        self.assertTrue(l.move("a", "gpu"))
        self.assertEqual(l.used("ram"), 0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            ResidencyLedger(10, 10, gpu_reserved=11)
        l = ResidencyLedger(10, 10)
        with self.assertRaises(ValueError):
            l.reserve("x", "nvme", 1)
        with self.assertRaises(ValueError):
            l.reserve("x", "gpu", 0)
        l.reserve("x", "gpu", 1)
        with self.assertRaises(ValueError):
            l.reserve("x", "ram", 1)

    def test_randomized_invariants(self):
        rng = random.Random(12)
        l = ResidencyLedger(40, 60)
        for i in range(1500):
            items = l.snapshot()
            op = rng.choice(["reserve", "complete", "cancel", "evict", "move"])
            if op == "reserve":
                l.reserve("k" + str(i), rng.choice(["gpu", "ram"]), rng.randint(1, 25))
            elif items:
                item = rng.choice(items)
                if op == "complete" and item.state == "reserved":
                    l.complete(item.key)
                elif op == "cancel" and item.state == "reserved":
                    l.cancel(item.key)
                elif op == "evict" and item.state == "resident":
                    l.evict(item.key)
                elif op == "move" and item.state == "resident":
                    l.move(item.key, "ram" if item.tier == "gpu" else "gpu")
            l.check()


if __name__ == "__main__":
    unittest.main()
