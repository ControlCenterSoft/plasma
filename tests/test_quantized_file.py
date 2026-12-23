import tempfile
import unittest
from pathlib import Path
from plasma.quantized import quantize_rows
from plasma.quantized_file import execute_expert, load_expert, write_expert

class QuantizedFileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "expert.plq"
        self.gate = quantize_rows([[1., 0.], [0., 1.]])
        self.up = quantize_rows([[2., 0.], [0., 3.]])
        self.down = quantize_rows([[1., 1.], [1., -1.]])
    def tearDown(self):
        self.temp.cleanup()
    def test_roundtrip(self):
        write_expert(self.path, self.gate, self.up, self.down)
        loaded = load_expert(self.path)
        for original, decoded in zip((self.gate, self.up, self.down), loaded):
            self.assertEqual(decoded.payload, original.payload)
            for a, b in zip(original.scales, decoded.scales):
                self.assertAlmostEqual(a, b, places=7)
    def test_compute(self):
        write_expert(self.path, self.gate, self.up, self.down)
        result = execute_expert(self.path, [1., 2.])
        self.assertEqual(len(result), 2)
        self.assertGreater(result[0], result[1])
    def test_corrupt_magic(self):
        write_expert(self.path, self.gate, self.up, self.down)
        data = self.path.read_bytes()
        self.path.write_bytes(b"BAD!" + data[4:])
        with self.assertRaises(ValueError):
            load_expert(self.path)
    def test_truncation(self):
        write_expert(self.path, self.gate, self.up, self.down)
        self.path.write_bytes(self.path.read_bytes()[:-2])
        with self.assertRaises(EOFError):
            load_expert(self.path)
    def test_trailing_bytes(self):
        write_expert(self.path, self.gate, self.up, self.down)
        with self.path.open("ab") as stream:
            stream.write(b"x")
        with self.assertRaises(ValueError):
            load_expert(self.path)
    def test_bad_shape(self):
        with self.assertRaises(ValueError):
            write_expert(self.path, self.gate, self.up, quantize_rows([[1.]]))

if __name__ == "__main__":
    unittest.main()
