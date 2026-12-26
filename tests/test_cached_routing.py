import struct
import tempfile
import unittest
import os
from pathlib import Path
from plasma.cached_routing import ExpertSource, execute
from plasma.expert_cache import ExpertCache
from plasma.streamed import ExpertSpans, MatrixSpan


class CachedRoutingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "e.bin"
        self.path.write_bytes(struct.pack("<fff", 1., 2., 3.))
        spans = ExpertSpans(MatrixSpan(0, 1, 1),
                            MatrixSpan(4, 1, 1), MatrixSpan(8, 1, 1))
        self.source = ExpertSource(str(self.path), spans)

    def tearDown(self):
        self.temp.cleanup()

    def test_reuses_expert(self):
        cache = ExpertCache(12)
        first = execute([1.], [1.], [self.source], 1, cache)
        second = execute([1.], [1.], [self.source], 1, cache)
        self.assertEqual(first, second)
        self.assertEqual((cache.hits, cache.misses), (1, 1))

    def test_modified_file_invalidates(self):
        cache = ExpertCache(24)
        first = execute([1.], [1.], [self.source], 1, cache)
        original = self.path.stat()
        self.path.write_bytes(struct.pack("<fff", 2., 2., 3.))
        # A same-size edit with an unchanged timestamp must still miss.
        os.utime(self.path, ns=(original.st_atime_ns, original.st_mtime_ns))
        second = execute([1.], [1.], [self.source], 1, cache)
        self.assertNotEqual(first, second)
        self.assertEqual(cache.misses, 2)

    def test_unselected_missing_is_ignored(self):
        cache = ExpertCache(12)
        absent = ExpertSource(str(self.path) + ".missing", self.source.spans)
        execute([1.], [10., 0.], [self.source, absent], 1, cache)
        self.assertEqual(cache.misses, 1)

    def test_selected_missing_fails(self):
        cache = ExpertCache(12)
        absent = ExpertSource(str(self.path) + ".missing", self.source.spans)
        with self.assertRaises(FileNotFoundError):
            execute([1.], [0., 10.], [self.source, absent], 1, cache)

    def test_no_cache_budget(self):
        cache = ExpertCache(0)
        execute([1.], [0.], [self.source], 1, cache)
        execute([1.], [0.], [self.source], 1, cache)
        self.assertEqual((cache.hits, cache.misses), (0, 2))
