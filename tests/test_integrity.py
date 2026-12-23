import hashlib
import tempfile
import unittest
from pathlib import Path
from plasma.integrity import verify_file

class IntegrityTests(unittest.TestCase):
    def test_valid(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "asset.bin"
            path.write_bytes(b"plasma")
            digest = hashlib.sha256(b"plasma").hexdigest()
            result = verify_file(str(path), digest, 6, chunk_size=2)
            self.assertEqual(result.size, 6)
    def test_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "asset.bin"
            path.write_bytes(b"one")
            digest = hashlib.sha256(b"one").hexdigest()
            path.write_bytes(b"two")
            with self.assertRaises(ValueError):
                verify_file(str(path), digest, 3)
    def test_wrong_size(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "asset.bin"
            path.write_bytes(b"abc")
            with self.assertRaises(ValueError):
                verify_file(str(path), hashlib.sha256(b"abc").hexdigest(), 2)
    def test_invalid_digest(self):
        with self.assertRaises(ValueError):
            verify_file("unused", "bad", 1)
    def test_missing(self):
        with self.assertRaises(FileNotFoundError):
            verify_file("/nonexistent/plasma-asset.bin", "0"*64, 0)
