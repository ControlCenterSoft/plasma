import hashlib
import struct
import tempfile
import unittest
from pathlib import Path
from plasma.cpu_reference import routed_experts
from plasma.streamed import ExpertSpans, MatrixSpan
from plasma.verified_routing import VerifiedExpert, execute_verified


class VerifiedRoutingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.spans = ExpertSpans(MatrixSpan(0, 1, 1), MatrixSpan(4, 1, 1),
                                 MatrixSpan(8, 1, 1))
        self.sources = []
        self.weights = []
        for i, gate in enumerate((1., 2., 3.)):
            path = Path(self.temp.name) / f"expert{i}.bin"
            data = struct.pack("<fff", gate, 1., 1.)
            path.write_bytes(data)
            self.sources.append(VerifiedExpert(str(path), hashlib.sha256(data).hexdigest(),
                                               len(data), self.spans))
            self.weights.append(([[gate]], [[1.]], [[1.]]))

    def tearDown(self):
        self.temp.cleanup()

    def test_matches_reference(self):
        logits = [2., 1., 0.]
        expected = routed_experts([1.], logits, self.weights, 2)
        actual = execute_verified([1.], logits, self.sources, 2)
        self.assertAlmostEqual(actual[0], expected[0])

    def test_tampered_selected_fails(self):
        path = Path(self.sources[0].path)
        path.write_bytes(struct.pack("<fff", 8., 1., 1.))
        with self.assertRaises(ValueError):
            execute_verified([1.], [10., 0., 0.], self.sources, 1)

    def test_unselected_tamper_not_loaded(self):
        Path(self.sources[2].path).write_bytes(b"corrupt")
        result = execute_verified([1.], [10., 0., 0.], self.sources, 1)
        self.assertGreater(result[0], 0.)

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            execute_verified([1.], [1., 0., 0.], self.sources, 1, 0)

    def test_invalid_topk(self):
        with self.assertRaises(ValueError):
            execute_verified([1.], [1., 0., 0.], self.sources, 4)
