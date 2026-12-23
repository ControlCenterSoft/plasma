import hashlib
import struct
import tempfile
import unittest
from pathlib import Path
from plasma.compact_cache import CompactCache
from plasma.cpu_reference import routed_experts
from plasma.streamed import ExpertSpans, MatrixSpan
from plasma.verified_compact import TrustedExpert, execute


class VerifiedCompactTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.spans = ExpertSpans(MatrixSpan(0, 1, 1),
                                 MatrixSpan(4, 1, 1), MatrixSpan(8, 1, 1))
        self.sources = []
        self.weights = []
        for i, gate in enumerate((1., 2., 3.)):
            path = Path(self.temp.name) / f"expert{i}.bin"
            data = struct.pack("<fff", gate, 1., 1.)
            path.write_bytes(data)
            self.sources.append(TrustedExpert(str(path), hashlib.sha256(data).hexdigest(),
                                              len(data), self.spans))
            self.weights.append(([[gate]], [[1.]], [[1.]]))

    def tearDown(self):
        self.temp.cleanup()

    def test_reference_parity(self):
        cache = CompactCache(24)
        actual = execute([1.], [2., 1., 0.], self.sources, 2, cache)
        expected = routed_experts([1.], [2., 1., 0.], self.weights, 2)
        self.assertAlmostEqual(actual[0], expected[0])
        self.assertEqual(cache.used_bytes, 24)

    def test_verified_hit_survives_source_change(self):
        cache = CompactCache(12)
        first = execute([1.], [1.], self.sources[:1], 1, cache)
        Path(self.sources[0].path).write_bytes(b"tampered")
        second = execute([1.], [1.], self.sources[:1], 1, cache)
        self.assertEqual(first, second)
        self.assertEqual((cache.hits, cache.misses), (1, 1))

    def test_tampered_miss_fails(self):
        cache = CompactCache(12)
        Path(self.sources[0].path).write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            execute([1.], [1.], self.sources[:1], 1, cache)
        self.assertEqual(cache.used_bytes, 0)

    def test_evicted_expert_requires_reverification(self):
        cache = CompactCache(12)
        execute([1.], [2., 0.], self.sources[:2], 1, cache)
        execute([1.], [0., 2.], self.sources[:2], 1, cache)
        Path(self.sources[0].path).write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            execute([1.], [2., 0.], self.sources[:2], 1, cache)

    def test_unselected_missing_ignored(self):
        missing = TrustedExpert(str(Path(self.temp.name) / "missing"),
                                "0" * 64, 12, self.spans)
        cache = CompactCache(12)
        execute([1.], [10., 0.], [self.sources[0], missing], 1, cache)
        self.assertEqual(cache.misses, 1)

    def test_zero_budget(self):
        cache = CompactCache(0)
        execute([1.], [1.], self.sources[:1], 1, cache)
        execute([1.], [1.], self.sources[:1], 1, cache)
        self.assertEqual((cache.hits, cache.misses), (0, 2))


if __name__ == "__main__":
    unittest.main()
