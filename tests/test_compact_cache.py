import struct
import tempfile
import unittest
from pathlib import Path
from plasma.compact_cache import CompactCache, load_compact
from plasma.cpu_reference import feedforward
from plasma.streamed import ExpertSpans, MatrixSpan


class CompactTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "e.bin"
        self.path.write_bytes(struct.pack("<fff", 1., 2., 3.))
        self.spans = ExpertSpans(MatrixSpan(0,1,1), MatrixSpan(4,1,1), MatrixSpan(8,1,1))

    def tearDown(self):
        self.temp.cleanup()

    def test_exact_payload_and_math(self):
        item = load_compact(self.path, self.spans)
        self.assertEqual(item.nbytes, 12)
        self.assertAlmostEqual(item.execute([1.])[0], feedforward([1.], [[1.]], [[2.]], [[3.]])[0])

    def test_cache_hit_and_eviction(self):
        cache = CompactCache(12)
        cache.get("sha:a", self.path, self.spans)
        cache.get("sha:a", self.path, self.spans)
        cache.get("sha:b", self.path, self.spans)
        self.assertEqual((cache.hits,cache.misses,cache.evictions,cache.used_bytes),(1,2,1,12))

    def test_zero_capacity(self):
        cache = CompactCache(0)
        cache.get("sha:a", self.path, self.spans)
        self.assertEqual(cache.used_bytes, 0)

    def test_reject_short_file(self):
        self.path.write_bytes(b"short")
        with self.assertRaises(EOFError):
            load_compact(self.path, self.spans)

    def test_reject_nan(self):
        self.path.write_bytes(struct.pack("<fff", float("nan"), 2., 3.))
        with self.assertRaises(ValueError):
            load_compact(self.path, self.spans)

    def test_reject_bad_shape(self):
        spans = ExpertSpans(MatrixSpan(0,1,2),MatrixSpan(8,1,1),MatrixSpan(12,1,1))
        with self.assertRaises(ValueError):
            load_compact(self.path, spans)


if __name__ == "__main__":
    unittest.main()
