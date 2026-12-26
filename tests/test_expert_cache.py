import struct
import tempfile
import unittest
from pathlib import Path
from plasma.expert_cache import ExpertCache
from plasma.streamed import ExpertSpans, MatrixSpan


class ExpertCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "expert.bin"
        self.path.write_bytes(struct.pack("<fff", 1., 2., 3.))
        self.spans = ExpertSpans(MatrixSpan(0, 1, 1), MatrixSpan(4, 1, 1),
                                 MatrixSpan(8, 1, 1))

    def tearDown(self):
        self.temp.cleanup()

    def test_hit_after_file_removed(self):
        cache = ExpertCache(12)
        first = cache.execute("a", self.path, self.spans, [1.])
        self.path.unlink()
        self.assertEqual(cache.execute("a", self.path, self.spans, [1.]), first)
        self.assertEqual((cache.hits, cache.misses), (1, 1))

    def test_zero_budget_reloads(self):
        cache = ExpertCache(0)
        cache.get("a", self.path, self.spans)
        self.assertEqual(cache.used_bytes, 0)
        cache.get("a", self.path, self.spans)
        self.assertEqual((cache.hits, cache.misses), (0, 2))

    def test_eviction(self):
        cache = ExpertCache(12)
        cache.get("a", self.path, self.spans)
        cache.get("b", self.path, self.spans)
        self.assertEqual((cache.evictions, cache.used_bytes), (1, 12))

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            ExpertCache(-1)

    def test_short_read(self):
        self.path.write_bytes(b"short")
        with self.assertRaises(EOFError):
            ExpertCache(12).get("a", self.path, self.spans)

    def test_digest_mismatch_does_not_cache_changed_expert(self):
        cache = ExpertCache(12)
        with self.assertRaisesRegex(RuntimeError, "changed"):
            cache.get("a", self.path, self.spans, expected_digest="0" * 64)
        self.assertEqual(cache.used_bytes, 0)
        self.assertEqual(cache.hits, 0)

    def test_clear(self):
        cache = ExpertCache(12)
        cache.get("a", self.path, self.spans)
        cache.clear()
        self.assertEqual(cache.used_bytes, 0)


if __name__ == "__main__":
    unittest.main()
