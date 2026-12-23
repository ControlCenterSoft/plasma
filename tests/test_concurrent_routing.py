import hashlib
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from plasma.concurrent_routing import ExpertAsset, execute
from plasma.cpu_reference import routed_experts
from plasma.pinned_cache import PinnedCache
from plasma.streamed import ExpertSpans, MatrixSpan


class ConcurrentRoutingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.spans = ExpertSpans(MatrixSpan(0,1,1), MatrixSpan(4,1,1),
                                 MatrixSpan(8,1,1))
        self.assets = []
        self.weights = []
        for i, gate in enumerate((1., 2.)):
            path = Path(self.temp.name) / f"expert{i}.bin"
            data = struct.pack("<fff", gate, 1., 1.)
            path.write_bytes(data)
            self.assets.append(ExpertAsset(str(path), hashlib.sha256(data).hexdigest(),
                                           len(data), self.spans))
            self.weights.append(([[gate]], [[1.]], [[1.]]))

    def tearDown(self):
        self.temp.cleanup()

    def test_reference_parity(self):
        cache = PinnedCache(24)
        actual = execute([1.], [1.,0.], self.assets, 2, cache)
        expected = routed_experts([1.], [1.,0.], self.weights, 2)
        self.assertAlmostEqual(actual[0], expected[0])
        self.assertEqual(cache.used_bytes, 24)

    def test_concurrent_reuse(self):
        cache = PinnedCache(12)
        barrier = threading.Barrier(6)
        results = []
        errors = []
        def worker():
            try:
                barrier.wait(timeout=5)
                results.append(execute([1.], [1.], self.assets[:1], 1, cache))
            except Exception as error:
                errors.append(error)
        threads = [threading.Thread(target=worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        self.assertFalse(errors)
        self.assertEqual(len(results), 6)
        self.assertEqual(cache.misses, 1)
        self.assertEqual(cache.hits, 5)

    def test_tampered_miss_fails(self):
        cache = PinnedCache(12)
        Path(self.assets[0].path).write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            execute([1.], [1.], self.assets[:1], 1, cache)
        self.assertEqual(cache.used_bytes, 0)

    def test_cached_hit_does_not_read_source(self):
        cache = PinnedCache(12)
        first = execute([1.], [1.], self.assets[:1], 1, cache)
        Path(self.assets[0].path).unlink()
        self.assertEqual(execute([1.], [1.], self.assets[:1], 1, cache), first)

    def test_insufficient_budget(self):
        cache = PinnedCache(8)
        with self.assertRaises(ValueError):
            execute([1.], [1.], self.assets[:1], 1, cache)

    def test_unselected_missing_ignored(self):
        absent = ExpertAsset(str(Path(self.temp.name)/"missing"), "0"*64,
                             12, self.spans)
        cache = PinnedCache(12)
        execute([1.], [10.,0.], [self.assets[0], absent], 1, cache)
        self.assertEqual(cache.misses, 1)


if __name__ == "__main__":
    unittest.main()
