"""Independent numerical checks of the bounded GGUF CPU reference."""

import tempfile
import unittest
from pathlib import Path
from struct import pack, pack_into

from plasma.gguf_index import read_gguf_index
from plasma.gguf_matrix import (matrix_expert_rows_from_index, matrix_from_index,
                                matrix_rows_from_index)
from plasma.multimodel import ModelPool, Resident
from plasma.task_placement import Demand, Task, use_tasks


def _text(value):
    raw = value.encode("utf-8")
    return pack("<Q", len(raw)) + raw


def _gguf(tensors, architecture="test"):
    metadata = (_text("general.architecture") + pack("<I", 8) + _text(architecture)
                + _text("general.alignment") + pack("<II", 4, 32))
    directory = bytearray()
    data = bytearray()
    for name, dimensions, type_code, payload in tensors:
        directory += _text(name) + pack("<I", len(dimensions))
        directory += pack("<" + "Q" * len(dimensions), *dimensions)
        directory += pack("<IQ", type_code, len(data))
        data += payload
        data += bytes(-len(data) % 32)
    header = pack("<4sIQQ", b"GGUF", 3, len(tensors), 2)
    prefix = header + metadata + directory
    return prefix + bytes(-len(prefix) % 32) + data


class GGUFMatrixTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)

    def write(self, name, tensors):
        path = self.path / name
        path.write_bytes(_gguf(tensors))
        return path

    def test_selected_expert_rows_from_two_3d_quantized_files(self):
        q8_rows = [pack("<e", scale) + bytes([first] + [0] * 31)
                   for scale, first in ((1, 0), (2, 0), (3, 2), (4, 0))]
        q8 = read_gguf_index(self.write("expert-q8.gguf", [
            ("blk.0.ffn_gate_exps.weight", (32, 2, 2), 8, b"".join(q8_rows))]))
        one = bytearray(136)
        pack_into("<eH", one, 0, 1.0, 2)
        one[4], one[8] = 1, 8  # first column: (33 - 32) * grid[8] = 1
        iq4 = read_gguf_index(self.write("expert-iq4.gguf", [
            ("blk.0.ffn_gate_exps.weight", (256, 2, 2), 23,
             bytes(136) + bytes(one) + bytes(272))]))
        first = matrix_expert_rows_from_index(
            q8, "model-a", "blk.0.ffn_gate_exps.weight", 1, 0, 1)
        second = matrix_expert_rows_from_index(
            iq4, "model-b", "blk.0.ffn_gate_exps.weight", 0, 1, 1)
        self.assertEqual((first.block.offset, first.block.size),
                         (q8.tensors[0].offset + 2 * 34, 34))
        self.assertEqual((second.block.offset, second.block.size),
                         (iq4.tensors[0].offset + 136, 136))
        tasks = [Task(matrix.block.model, matrix.block.model,
                      (Demand(matrix.block, 1.0),)) for matrix in (first, second)]
        with ModelPool(170, 0) as pool, use_tasks(pool, tasks) as session:
            values = tuple(matrix.matvec(session.blocks[
                (matrix.block.model, matrix.block.name)],
                (1.0,) + (0.0,) * (matrix.cols - 1))
                for matrix in (first, second))
            self.assertEqual(values, ((6.0,), (1.0,)))
            pool.ledger.check()

    def test_expert_rows_reject_wrong_expert_shape_and_opaque_quantization(self):
        index = read_gguf_index(self.write("expert-bad.gguf", [
            ("expert", (32, 2, 2), 8, bytes(4 * 34))]))
        for expert, start, count in ((-1, 0, 1), (2, 0, 1),
                                     (0, -1, 1), (0, 2, 1),
                                     (0, 0, 0), (0, 1, 2),
                                     (True, 0, 1)):
            with self.subTest(expert=expert, start=start, count=count):
                with self.assertRaisesRegex(ValueError, "outside tensor"):
                    matrix_expert_rows_from_index(index, "model", "expert",
                                                  expert, start, count)
        with self.assertRaisesRegex(ValueError, "exact 3D"):
            matrix_expert_rows_from_index(read_gguf_index(self.write(
                "two-d.gguf", [("dense", (32, 2), 8, bytes(2 * 34))])),
                "model", "dense", 0, 0, 1)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            matrix_expert_rows_from_index(read_gguf_index(self.write(
                "opaque-expert.gguf", [("expert", (256, 1, 1), 3, bytes(176))])),
                "model", "expert", 0, 0, 1)

    def test_q5_k_and_q6_k_independent_basis_coefficients(self):
        q5 = bytearray(176)
        pack_into("<ee", q5, 0, 0.5, 0.25)
        q5[4], q5[8], q5[12] = 0x82, 0x43, 0xA3
        q5[5], q5[9] = 5, 1
        q5[7], q5[11], q5[15] = 0xC0, 0x80, 0x21
        q5[16], q5[47] = 0x13, 0x80
        q5[48], q5[112], q5[175] = 0x71, 0x04, 0xF0
        q6 = bytearray(210)
        pack_into("<e", q6, 208, 0.25)
        q6[192], q6[193], q6[196], q6[207] = 2, 253, 5, 252
        q6[0], q6[127] = 0x71, 0xF0
        q6[128], q6[191] = 0x23, 0x40
        cases = (("q5", 13, q5, {0: 16.25, 32: 57.25,
                                   128: 343.5, 255: 751.0}),
                 ("q6", 14, q6, {0: 8.5, 16: 24.0,
                                   64: 8.75, 255: 1.0}))
        for name, kind, payload, expected in cases:
            with self.subTest(kind=name):
                index = read_gguf_index(self.write(name + ".gguf", [
                    ("quant.weight", (256, 1), kind, bytes(payload))]))
                matrix = matrix_from_index(index, name, "quant.weight")
                with ModelPool(len(payload), 0) as pool:
                    pool.stage(matrix.block).result()
                    with pool.lease(name, "quant.weight") as resident:
                        for column, want in expected.items():
                            basis = (0.0,) * column + (1.0,) + (
                                (0.0,) * (255 - column))
                            self.assertAlmostEqual(matrix.matvec(resident, basis)[0],
                                                   want, places=5)
                    pool.ledger.check()

    def test_q5_k_and_q6_k_expert_row_slice(self):
        for name, kind, stride in (("q5", 13, 176), ("q6", 14, 210)):
            with self.subTest(kind=name):
                index = read_gguf_index(self.write(name + "-expert.gguf", [
                    ("experts", (256, 2, 2), kind, bytes(4 * stride))]))
                matrix = matrix_expert_rows_from_index(index, name, "experts",
                                                        1, 1, 1)
                self.assertEqual(matrix.block.offset,
                                 index.tensors[0].offset + 3 * stride)
                self.assertEqual(matrix.block.size, stride)
                with ModelPool(stride, 0) as pool:
                    pool.stage(matrix.block).result()
                    with pool.lease(name, matrix.block.name) as resident:
                        self.assertEqual(matrix.matvec(resident, (1.0,) +
                                                       (0.0,) * 255), (0.0,))

    def test_two_quantized_files_compute_independent_results_in_one_lease(self):
        # Low nibbles address columns 0..15; high nibbles address 16..31.
        # Expected values below come from explicit columns, not this decoder.
        files = (("chat", 2.0, 9, 10, 10.0),
                 ("code", 0.5, 7, 8, -0.5))
        matrices = []
        for model, scale, low, high, _ in files:
            payload = pack("<e", scale) + bytes([(high << 4) | low] * 16)
            index = read_gguf_index(self.write(model + ".gguf", [
                ("dense.weight", (32, 1), 2, payload)]))
            tensor = index.tensors[0]
            self.assertEqual((tensor.size, tensor.exact_payload_size), (18, True))
            matrices.append(matrix_from_index(index, model, "dense.weight"))
        tasks = [Task(model, model, (Demand(matrix.block, 1.0),))
                 for (model, *_), matrix in zip(files, matrices)]
        vector = (1.0,) + (0.0,) * 15 + (2.0,) + (0.0,) * 15
        with ModelPool(36, 0) as pool:
            with use_tasks(pool, tasks) as session:
                outputs = tuple(matrix.matvec(session.blocks[(matrix.block.model,
                                                                matrix.block.name)], vector)
                                for matrix in matrices)
                self.assertEqual(outputs, ((10.0,), (-0.5,)))
                self.assertEqual(pool.ledger.used("ram"), 36)
            pool.ledger.check()

    def test_f32_and_f16_matrices_have_independent_expected_values(self):
        path = self.write("float.gguf", [
            ("f32", (2, 2), 0, pack("<4f", 1, 2, 3, 4)),
            ("f16", (2, 2), 1, pack("<4e", -1, 0, 0.5, 2))])
        index = read_gguf_index(path)
        matrices = [matrix_from_index(index, "float", name)
                    for name in ("f32", "f16")]
        with ModelPool(sum(matrix.block.size for matrix in matrices), 0) as pool:
            for matrix in matrices:
                pool.stage(matrix.block, prefer_gpu=False).result()
            results = []
            for matrix in matrices:
                with pool.lease(matrix.block.model, matrix.block.name) as resident:
                    results.append(matrix.matvec(resident, (2.0, 3.0)))
            self.assertEqual(results, [(8.0, 18.0), (-2.0, 7.0)])

    def test_multiple_quantization_blocks_keep_row_boundaries(self):
        payload = b"".join(pack("<e", scale) + b"\x99" * 16
                           for scale in (1, 2, 3, 4))
        index = read_gguf_index(self.write("rows.gguf", [
            ("q", (64, 2), 2, payload)]))
        matrix = matrix_from_index(index, "rows", "q")
        vector = (0.0,) * 48 + (1.0,) + (0.0,) * 15
        with ModelPool(72, 0) as pool:
            pool.stage(matrix.block, prefer_gpu=False).result()
            with pool.lease("rows", "q") as resident:
                self.assertEqual(matrix.matvec(resident, vector), (2.0, 4.0))
        with self.assertRaisesRegex(RuntimeError, "host copy"):
            matrix.matvec(Resident(None, object()), vector)

    def test_rejects_bad_quantization_geometry_and_nonfinite_scale(self):
        short = self.write("short.gguf", [("q", (32, 1), 2, b"x" * 17)])
        short.write_bytes(short.read_bytes()[:-15])
        with self.assertRaisesRegex(ValueError, "truncated"):
            read_gguf_index(short)
        partial = self.write("partial.gguf", [("q", (31, 1), 2, b"x" * 18)])
        with self.assertRaisesRegex(ValueError, "block aligned"):
            read_gguf_index(partial)
        row = read_gguf_index(self.write("row.gguf", [
            ("q", (16, 2), 2, b"x" * 18)]))
        with self.assertRaisesRegex(ValueError, "row is not block aligned"):
            matrix_from_index(row, "bad", "q")
        nan = read_gguf_index(self.write("nan.gguf", [
            ("q", (32, 1), 2, pack("<e", float("nan")) + b"\x88" * 16)]))
        matrix = matrix_from_index(nan, "bad", "q")
        with ModelPool(18, 0) as pool:
            pool.stage(matrix.block, prefer_gpu=False).result()
            with pool.lease("bad", "q") as resident:
                with self.assertRaisesRegex(ValueError, "nonfinite"):
                    matrix.matvec(resident, (1.0,) * 32)

    def test_unrecognized_tensor_remains_opaque(self):
        index = read_gguf_index(self.write("opaque.gguf", [
            ("q", (256, 1), 63, b"unknown-quantization")]))
        self.assertFalse(index.tensors[0].exact_payload_size)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            matrix_from_index(index, "unknown", "q")

    def test_selected_real_size_rows_from_two_formats_share_one_pool(self):
        # A large Q8_0 tensor need not be hashed or staged in its entirety.
        q8_rows = [pack("<e", 1.0) + bytes(32) for _ in range(129)]
        q8_rows[-1] = pack("<e", 0.5) + bytes([255, 2] + [0] * 30)
        q8 = read_gguf_index(self.write("q8.gguf", [
            ("weights", (32, 129), 8, b"".join(q8_rows))]))
        f32 = read_gguf_index(self.write("float-rows.gguf", [
            ("weights", (32, 2), 0,
             pack("<" + "f" * 64, *([0.0] * 32 + [1.0, -1.0] + [0.0] * 30)))]))
        with self.assertRaisesRegex(ValueError, "exceeds bound"):
            matrix_from_index(q8, "chat", "weights")
        matrices = (matrix_rows_from_index(q8, "chat", "weights", 128, 1),
                    matrix_rows_from_index(f32, "code", "weights", 1, 1))
        self.assertEqual([matrix.block.size for matrix in matrices], [34, 128])
        self.assertEqual(matrices[0].block.offset,
                         q8.tensors[0].offset + 128 * 34)
        tasks = [Task(matrix.block.model, matrix.block.model,
                      (Demand(matrix.block, 1.0),)) for matrix in matrices]
        vector = (2.0, 3.0) + (0.0,) * 30
        with ModelPool(162, 0) as pool, use_tasks(pool, tasks) as session:
            results = tuple(matrix.matvec(session.blocks[
                (matrix.block.model, matrix.block.name)], vector)
                for matrix in matrices)
            self.assertEqual(results, ((2.0,), (-1.0,)))
            self.assertEqual(pool.ledger.used("ram"), 162)

    def test_q8_rows_reject_incomplete_blocks_out_of_range_and_bad_scale(self):
        invalid = self.write("short-q8.gguf", [
            ("q", (32, 1), 8, b"x" * 33)])
        invalid.write_bytes(invalid.read_bytes()[:-31])
        with self.assertRaisesRegex(ValueError, "truncated"):
            read_gguf_index(invalid)
        index = read_gguf_index(self.write("nan-q8.gguf", [
            ("q", (32, 1), 8, pack("<e", float("nan")) + bytes(32))]))
        for start, count in ((-1, 1), (0, 0), (1, 1), (0, 2)):
            with self.subTest(start=start, count=count), self.assertRaisesRegex(
                    ValueError, "outside tensor"):
                matrix_rows_from_index(index, "model", "q", start, count)
        matrix = matrix_rows_from_index(index, "model", "q", 0, 1)
        with ModelPool(34, 0) as pool:
            pool.stage(matrix.block, prefer_gpu=False).result()
            with pool.lease("model", matrix.block.name) as resident:
                with self.assertRaisesRegex(ValueError, "nonfinite"):
                    matrix.matvec(resident, (1.0,) * 32)
        unknown = read_gguf_index(self.write("unknown-row.gguf", [
            ("q", (32, 1), 63, b"opaque")]))
        with self.assertRaisesRegex(ValueError, "unsupported"):
            matrix_rows_from_index(unknown, "model", "q", 0, 1)

    def test_iq4_xs_nonuniform_values_and_signed_subscales(self):
        first = bytearray(136)
        # Groups 0, 1 and 7 have independently chosen 6-bit scales
        # 33, 31 and 63. Their signed multipliers are 1, -1 and 31.
        pack_into("<eH", first, 0, 0.25, 2 | (1 << 2) | (3 << 14))
        first[4], first[7] = 0xF1, 0xF0
        first[8] = 0xF0        # group 0: grid indices 0 and 15
        first[24] = 0x78       # group 1: grid indices 8 and 7
        first[8 + 7 * 16 + 15] = 0x87
        second = bytearray(136)
        pack_into("<eH", second, 0, 1.0, 2)
        second[4], second[8] = 1, 8
        index = read_gguf_index(self.write("iq4-xs.gguf", [
            ("quant", (512, 1), 23, bytes(first + second))]))
        self.assertEqual((index.tensors[0].size, index.tensors[0].exact_payload_size),
                         (272, True))
        matrix = matrix_from_index(index, "target", "quant")
        vector = [0.0] * 512
        for column, value in ((0, 1), (16, 2), (32, 3), (48, 4),
                              (239, 5), (255, 6), (256, 4)):
            vector[column] = value
        with ModelPool(272, 0) as pool:
            pool.stage(matrix.block, prefer_gpu=False).result()
            with pool.lease("target", "quant") as resident:
                # 0.25*(-127 + 226) - 0.25*(3 - 40)
                # + 7.75*(-50 + 6) + 4 = -303.
                self.assertEqual(matrix.matvec(resident, tuple(vector)), (-303.0,))
                basis = (0.0,) * 16 + (1.0,) + (0.0,) * 495
                self.assertEqual(matrix.matvec(resident, basis), (28.25,))

    def test_iq4_xs_row_selection_geometry_and_nonfinite_scale(self):
        one = bytearray(136)
        pack_into("<eH", one, 0, 1.0, 2)
        one[4], one[8] = 1, 8
        index = read_gguf_index(self.write("iq4-rows.gguf", [
            ("q", (256, 2), 23, bytes(136) + bytes(one))]))
        matrix = matrix_rows_from_index(index, "model", "q", 1, 1)
        self.assertEqual((matrix.block.offset, matrix.block.size),
                         (index.tensors[0].offset + 136, 136))
        with ModelPool(136, 0) as pool:
            pool.stage(matrix.block, prefer_gpu=False).result()
            with pool.lease("model", matrix.block.name) as resident:
                self.assertEqual(matrix.matvec(resident,
                                               (1.0,) + (0.0,) * 255), (1.0,))
        invalid = self.write("iq4-short.gguf", [
            ("q", (256, 1), 23, bytes(135))])
        invalid.write_bytes(invalid.read_bytes()[:-25])
        with self.assertRaisesRegex(ValueError, "truncated"):
            read_gguf_index(invalid)
        partial = self.write("iq4-partial.gguf", [
            ("q", (255, 1), 23, bytes(136))])
        with self.assertRaisesRegex(ValueError, "block aligned"):
            read_gguf_index(partial)
        odd_rows = read_gguf_index(self.write("iq4-odd.gguf", [
            ("q", (32, 8), 23, bytes(136))]))
        with self.assertRaisesRegex(ValueError, "row is not block aligned"):
            matrix_from_index(odd_rows, "model", "q")
        nan = read_gguf_index(self.write("iq4-nan.gguf", [
            ("q", (256, 1), 23,
             pack("<e", float("nan")) + bytes(134))]))
        matrix = matrix_rows_from_index(nan, "model", "q", 0, 1)
        with ModelPool(136, 0) as pool:
            pool.stage(matrix.block, prefer_gpu=False).result()
            with pool.lease("model", matrix.block.name) as resident:
                with self.assertRaisesRegex(ValueError, "nonfinite"):
                    matrix.matvec(resident, (1.0,) + (0.0,) * 255)


if __name__ == "__main__":
    unittest.main()
