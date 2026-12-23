import threading
import unittest
from plasma.pinned_cache import PinnedCache


class PinnedCacheTests(unittest.TestCase):
    def test_reuse(self):
        cache = PinnedCache[str](10)
        with cache.acquire("a", 5, lambda: "first") as first:
            self.assertEqual(first, "first")
        with cache.acquire("a", 5, lambda: "second") as second:
            self.assertEqual(second, "first")
        self.assertEqual((cache.hits, cache.misses), (1, 1))

    def test_pin_blocks_eviction(self):
        cache = PinnedCache[str](5)
        with cache.acquire("a", 5, lambda: "a"):
            with self.assertRaises(MemoryError):
                with cache.acquire("b", 5, lambda: "b"):
                    pass
            self.assertEqual(cache.snapshot(), (("a", 5, 1),))
        with cache.acquire("b", 5, lambda: "b"):
            pass
        self.assertEqual(cache.evictions, 1)

    def test_nested_pin(self):
        cache = PinnedCache[str](5)
        with cache.acquire("a", 5, lambda: "a"):
            with cache.acquire("a", 5, lambda: "x"):
                self.assertEqual(cache.snapshot()[0][2], 2)
        self.assertEqual(cache.snapshot()[0][2], 0)

    def test_factory_error_no_allocation(self):
        cache = PinnedCache[str](5)
        def fail():
            raise OSError("read failed")
        with self.assertRaises(OSError):
            with cache.acquire("a", 5, fail):
                pass
        self.assertEqual(cache.used_bytes, 0)

    def test_exception_releases_pin(self):
        cache = PinnedCache[str](5)
        with self.assertRaises(RuntimeError):
            with cache.acquire("a", 5, lambda: "a"):
                raise RuntimeError()
        self.assertEqual(cache.snapshot()[0][2], 0)

    def test_threads_share_one_load(self):
        cache = PinnedCache[str](5)
        count = [0]
        barrier = threading.Barrier(8)
        errors = []
        def factory():
            count[0] += 1
            return "shared"
        def worker():
            try:
                barrier.wait(timeout=5)
                with cache.acquire("a", 5, factory) as value:
                    self.assertEqual(value, "shared")
            except Exception as error:
                errors.append(error)
        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        self.assertFalse(errors)
        self.assertEqual(count[0], 1)
        self.assertEqual(cache.used_bytes, 5)

    def test_reject_mismatched_size(self):
        cache = PinnedCache[str](10)
        with cache.acquire("a", 5, lambda: "a"):
            pass
        with self.assertRaises(ValueError):
            with cache.acquire("a", 6, lambda: "b"):
                pass


if __name__ == "__main__":
    unittest.main()
