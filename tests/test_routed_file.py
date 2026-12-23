import struct
import tempfile
import unittest
from pathlib import Path
from plasma.cpu_reference import routed_experts
from plasma.streamed import ExpertSpans, MatrixSpan
from plasma.routed_file import FileExpert, routed_file_experts


class RoutedFileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.spans = ExpertSpans(MatrixSpan(0, 1, 1), MatrixSpan(4, 1, 1),
                                 MatrixSpan(8, 1, 1))
        self.files = []
        self.weights = []
        for i, gate in enumerate((1., 2., 3.)):
            path = Path(self.temp.name) / f"expert{i}.bin"
            path.write_bytes(struct.pack("<fff", gate, 1., 1.))
            self.files.append(FileExpert(str(path), self.spans))
            self.weights.append(([[gate]], [[1.]], [[1.]]))

    def tearDown(self):
        self.temp.cleanup()

    def test_exact_top_two(self):
        logits = [2., 1., 0.]
        expected = routed_experts([1.], logits, self.weights, 2)
        actual = routed_file_experts([1.], logits, self.files, 2)
        self.assertAlmostEqual(actual[0], expected[0])

    def test_single_expert(self):
        expected = routed_experts([1.], [0., 0., 5.], self.weights, 1)
        actual = routed_file_experts([1.], [0., 0., 5.], self.files, 1)
        self.assertAlmostEqual(actual[0], expected[0])

    def test_unused_expert_is_not_loaded(self):
        missing = FileExpert(str(Path(self.temp.name) / "missing.bin"), self.spans)
        actual = routed_file_experts([1.], [10., 0.], [self.files[0], missing], 1)
        self.assertGreater(actual[0], 0)

    def test_selected_missing_fails(self):
        missing = FileExpert(str(Path(self.temp.name) / "missing.bin"), self.spans)
        with self.assertRaises(FileNotFoundError):
            routed_file_experts([1.], [0., 10.], [self.files[0], missing], 1)

    def test_invalid_topk(self):
        with self.assertRaises(ValueError):
            routed_file_experts([1.], [0.], self.files, 1)
        with self.assertRaises(ValueError):
            routed_file_experts([1.], [0., 0., 0.], self.files, 0)
