import struct
import tempfile
import unittest
from pathlib import Path
from plasma.cpu_reference import feedforward
from plasma.streamed import ExpertSpans, MatrixSpan, execute_expert

class StreamedTests(unittest.TestCase):
    def test_exact_streamed_expert(self):
        gate = [[1., 0.], [0., 1.]]
        up = [[2., 0.], [0., 3.]]
        down = [[1., 1.], [1., -1.]]
        payload = b"".join(struct.pack("<f", v) for m in (gate, up, down)
                           for row in m for v in row)
        spans = ExpertSpans(MatrixSpan(0, 2, 2), MatrixSpan(16, 2, 2),
                            MatrixSpan(32, 2, 2))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "weights.bin"
            path.write_bytes(payload)
            actual = execute_expert(path, spans, [1., 2.])
        expected = feedforward([1., 2.], gate, up, down)
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(a, b)

    def test_reject_overlap(self):
        spans = ExpertSpans(MatrixSpan(0, 1, 1), MatrixSpan(0, 1, 1),
                            MatrixSpan(4, 1, 1))
        with self.assertRaises(ValueError):
            execute_expert("unused", spans, [1.])

    def test_reject_budget(self):
        spans = ExpertSpans(MatrixSpan(0, 1, 1), MatrixSpan(4, 1, 1),
                            MatrixSpan(8, 1, 1))
        with self.assertRaises(ValueError):
            execute_expert("unused", spans, [1.], max_inflight_bytes=3)

    def test_reject_short_file(self):
        spans = ExpertSpans(MatrixSpan(0, 1, 1), MatrixSpan(4, 1, 1),
                            MatrixSpan(8, 1, 1))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "short.bin"
            path.write_bytes(struct.pack("<f", 1.))
            with self.assertRaises(EOFError):
                execute_expert(path, spans, [1.])
