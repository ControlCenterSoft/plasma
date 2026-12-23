import os
import tempfile
import unittest
from plasma.storage import Block, StorageLoader


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, 'weights.bin')
        with open(self.path, 'wb') as f:
            f.write(bytes(range(128)))

    def tearDown(self):
        self.tmp.cleanup()

    def test_exact_range(self):
        with StorageLoader() as loader:
            self.assertEqual(loader.submit(Block(self.path, 10, 4)).result(), bytes([10, 11, 12, 13]))

    def test_multiple_reads(self):
        with StorageLoader(max_workers=2) as loader:
            futures = [loader.submit(Block(self.path, i * 8, 8)) for i in range(8)]
            self.assertEqual(b''.join(f.result() for f in futures), bytes(range(64)))
        self.assertEqual(loader.pending_bytes, 0)

    def test_short_read(self):
        with StorageLoader() as loader:
            with self.assertRaises(EOFError):
                loader.submit(Block(self.path, 120, 16)).result()
        self.assertEqual(loader.pending_bytes, 0)

    def test_missing_file(self):
        with StorageLoader() as loader:
            with self.assertRaises(FileNotFoundError):
                loader.submit(Block(self.path + '.missing', 0, 4)).result()
        self.assertEqual(loader.pending_bytes, 0)

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            StorageLoader(max_workers=0)
        with StorageLoader(max_inflight_bytes=8) as loader:
            with self.assertRaises(ValueError):
                loader.submit(Block(self.path, 0, 9))
            with self.assertRaises(ValueError):
                loader.submit(Block(self.path, -1, 1))

    def test_close_rejects_submission(self):
        loader = StorageLoader()
        loader.close()
        with self.assertRaises(RuntimeError):
            loader.submit(Block(self.path, 0, 4))


if __name__ == '__main__':
    unittest.main()
