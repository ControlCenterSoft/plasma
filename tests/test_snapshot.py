import hashlib
import tempfile
import unittest
from pathlib import Path
from plasma.snapshot import verified_snapshot


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.source = Path(self.temp.name) / "source.bin"
        self.source.write_bytes(b"plasma weights")
        self.digest = hashlib.sha256(b"plasma weights").hexdigest()

    def tearDown(self):
        self.temp.cleanup()

    def test_private_copy_survives_source_change(self):
        with verified_snapshot(str(self.source), self.digest, 14, chunk_bytes=3) as copy:
            self.source.write_bytes(b"modified")
            self.assertEqual(copy.read_bytes(), b"plasma weights")
            location = copy
        self.assertFalse(location.exists())

    def test_bad_digest(self):
        with self.assertRaises(ValueError):
            with verified_snapshot(str(self.source), "0"*64, 14):
                pass

    def test_bad_size(self):
        with self.assertRaises(ValueError):
            with verified_snapshot(str(self.source), self.digest, 1):
                pass

    def test_missing_source(self):
        with self.assertRaises(FileNotFoundError):
            with verified_snapshot(str(self.source) + ".missing", self.digest, 14):
                pass

    def test_invalid_digest(self):
        with self.assertRaises(ValueError):
            with verified_snapshot(str(self.source), "wrong", 14):
                pass


if __name__ == "__main__":
    unittest.main()
