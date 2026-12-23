"""Regression tests for transactional pinned cache admission."""
import unittest
from plasma.pinned_cache import PinnedCache


class AdmissionRollbackTests(unittest.TestCase):
    def test_failed_load_keeps_previous_expert(self):
        cache = PinnedCache[str](5)
        with cache.acquire("healthy", 5, lambda: "safe"):
            pass
        def fail():
            raise OSError("corrupted weight file")
        with self.assertRaises(OSError):
            with cache.acquire("new", 5, fail):
                pass
        self.assertEqual(cache.snapshot(), (("healthy", 5, 0),))
        self.assertEqual(cache.evictions, 0)
        with cache.acquire("healthy", 5, lambda: "wrong") as value:
            self.assertEqual(value, "safe")

    def test_pinned_pressure_does_not_run_factory(self):
        cache = PinnedCache[str](5)
        called = []
        with cache.acquire("active", 5, lambda: "active"):
            with self.assertRaises(MemoryError):
                with cache.acquire("other", 5, lambda: called.append(1)):
                    pass
        self.assertEqual(called, [])
        self.assertEqual(cache.used_bytes, 5)

    def test_successful_admission_evicts_old(self):
        cache = PinnedCache[str](5)
        with cache.acquire("old", 5, lambda: "old"):
            pass
        with cache.acquire("new", 5, lambda: "new"):
            pass
        self.assertEqual(cache.snapshot(), (("new", 5, 0),))
        self.assertEqual(cache.evictions, 1)


if __name__ == "__main__":
    unittest.main()
