"""Independent fixture checks for two-model expert row orchestration."""

import tempfile
import unittest
from pathlib import Path
from struct import pack, pack_into, unpack_from
from threading import Lock

from plasma.gguf_index import read_gguf_index
from plasma.gpu_expert_window import execute_gate_window
from plasma.gpu_expert_priority import execute_task_gate_windows
from tests.test_gguf_matrix import _gguf


class _BasisDevice:
    def __init__(self, wrong_result=False):
        self.live = {}
        self.next_handle = 1
        self.uploads = 0
        self.calls = 0
        self.wrong_result = wrong_result
        self.lock = Lock()

    def memory_info(self):
        return (1 << 30, 2 << 30)

    @property
    def allocated_bytes(self):
        return sum(len(payload) for payload in self.live.values())

    def upload(self, payload):
        with self.lock:
            handle = self.next_handle
            self.next_handle += 1
            self.live[handle] = payload
            self.uploads += 1
            return handle

    def free(self, handle):
        del self.live[handle]

    def dots(self, handles, kinds, vectors):
        self.calls += 1
        values = []
        for handle, kind, vector in zip(handles, kinds, vectors):
            if vector[0] != 1 or any(vector[1:]):
                raise AssertionError("fixture expects first-column basis")
            row = self.live[handle]
            if kind == 8:
                value = unpack_from("<e", row)[0] * row[2]
            else:
                base, high = unpack_from("<eH", row)
                scale = ((high & 3) << 4 | (row[4] & 15)) - 32
                # The IQ4_XS grid entry for nibble 8 is 1.
                if row[8] & 15 != 8:
                    raise AssertionError("fixture IQ4 nibble changed")
                value = base * scale
            values.append(value + int(self.wrong_result))
        return tuple(values)


class GpuExpertWindowTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        q8 = []
        iq4 = []
        for value in (1, 2, 3, 4):
            q8.append(pack("<e", 1) + bytes([value] + [0] * 31)
                        + (pack("<e", 0) + bytes(32)) * 7)
        for value in (5, 6, 7, 8):
            row = bytearray(136)
            pack_into("<eH", row, 0, value, 2)
            row[4] = 1
            row[8] = 8
            iq4.append(bytes(row))
        self.paths = (root / "a.gguf", root / "b.gguf")
        for path, kind, rows in zip(self.paths, (8, 23), (q8, iq4)):
            path.write_bytes(_gguf([("blk.0.ffn_gate_exps.weight",
                                     (256, 4, 1), kind, b"".join(rows))]))
        self.indices = tuple(read_gguf_index(path) for path in self.paths)
        self.vectors = (((1.0,) + (0.0,) * 255),) * 2

    def test_two_models_four_rows_each_use_one_pinned_batch(self):
        device = _BasisDevice()
        result = execute_gate_window(self.indices, (0, 0), self.vectors, device)
        self.assertEqual(result["outputs"], [[1.0, 2.0, 3.0, 4.0],
                                             [5.0, 6.0, 7.0, 8.0]])
        self.assertEqual(result["verified_weight_bytes"], 4 * (272 + 136))
        self.assertEqual((device.uploads, device.calls, device.allocated_bytes),
                         (8, 2, 0))
        self.assertEqual(result["max_absolute_error"], 0)
        self.assertFalse(result["full_model_inference"])

    def test_bad_device_result_releases_all_pinned_rows(self):
        device = _BasisDevice(wrong_result=True)
        with self.assertRaisesRegex(AssertionError, "differs from CPU"):
            execute_gate_window(self.indices, (0, 0), self.vectors, device)
        self.assertEqual(device.allocated_bytes, 0)

    def test_selected_nonzero_row_offset_per_model(self):
        device = _BasisDevice()
        result = execute_gate_window(self.indices, (0, 0), self.vectors,
                                     device, first_row=2, rows=2)
        self.assertEqual(result["outputs"], [[3.0, 4.0], [7.0, 8.0]])
        self.assertEqual((device.uploads, device.calls, device.allocated_bytes),
                         (4, 2, 0))

    def test_priority_rebalances_four_rows_between_two_models(self):
        device = _BasisDevice()
        result = execute_task_gate_windows(
            self.indices, (0, 0), self.vectors, device,
            ((10.0, 1.0), (1.0, 10.0)), 952, rows=4)
        self.assertEqual([phase["gpu_rows_per_model"] for phase in result["phases"]],
                         [[3, 1], [1, 4]])
        for phase in result["phases"]:
            self.assertEqual(phase["outputs"], [[1.0, 2.0, 3.0, 4.0],
                                                 [5.0, 6.0, 7.0, 8.0]])
            self.assertEqual(phase["ram_weight_bytes"], 1632)
            self.assertLessEqual(phase["gpu_weight_bytes"], 952)
            self.assertEqual(phase["max_gpu_absolute_error"], 0)
        self.assertEqual(device.allocated_bytes, 0)

    def test_three_distinct_models_share_one_constrained_gpu_budget(self):
        third = self.paths[0].parent / "c.gguf"
        rows = [pack("<e", 1) + bytes([value] + [0] * 31)
                + (pack("<e", 0) + bytes(32)) * 7 for value in (9, 10, 11, 12)]
        third.write_bytes(_gguf([("blk.0.ffn_gate_exps.weight",
                                  (256, 4, 1), 8, b"".join(rows))]))
        indices = self.indices + (read_gguf_index(third),)
        vectors = self.vectors + (self.vectors[0],)
        device = _BasisDevice()
        result = execute_task_gate_windows(
            indices, (0, 0, 0), vectors, device,
            ((10, 1, 1), (1, 1, 10)), 952, rows=2)
        self.assertEqual(result["models"], 3)
        self.assertEqual([phase["gpu_rows_per_model"] for phase in result["phases"]],
                         [[2, 1, 1], [1, 1, 2]])
        for phase in result["phases"]:
            self.assertEqual(phase["outputs"], [[1.0, 2.0], [5.0, 6.0],
                                                 [9.0, 10.0]])
        self.assertEqual(device.allocated_bytes, 0)

    def test_priority_gpu_mismatch_releases_rows_and_rejects_bad_heat(self):
        device = _BasisDevice(wrong_result=True)
        with self.assertRaisesRegex(AssertionError, "differs from CPU"):
            execute_task_gate_windows(self.indices, (0, 0), self.vectors,
                                      device, ((10, 1),), 952, rows=4)
        self.assertEqual(device.allocated_bytes, 0)
        with self.assertRaisesRegex(ValueError, "heat"):
            execute_task_gate_windows(self.indices, (0, 0), self.vectors,
                                      _BasisDevice(), ((10, float("nan")),),
                                      952, rows=4)

    def test_rejects_duplicate_file_bad_window_and_nonfinite_vector(self):
        for indices, experts, vectors, rows in (
                ((self.indices[0], self.indices[0]), (0, 0), self.vectors, 4),
                (self.indices, (0, 0), self.vectors, 5),
                (self.indices, (0, 0), ((float("nan"),) + (0,) * 255,
                                         self.vectors[1]), 4),
                (self.indices, (1, 0), self.vectors, 4)):
            with self.subTest(rows=rows, experts=experts, indices=indices):
                with self.assertRaises((ValueError, OverflowError)):
                    execute_gate_window(indices, experts, vectors,
                                        _BasisDevice(), rows=rows)


if __name__ == "__main__":
    unittest.main()
