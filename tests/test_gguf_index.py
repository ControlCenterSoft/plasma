import tempfile
import unittest
from pathlib import Path
from struct import pack, pack_into

from plasma.gguf_index import read_gguf_index
from plasma.multimodel import ModelPool
from plasma.reference_batch import (ReferenceExpert, ReferenceRequest,
                                    execute_reference_batch)


def string(value):
    raw = value.encode("utf-8")
    return pack("<Q", len(raw)) + raw


def fixture(tensors, alignment=32, version=3, extra_metadata=b""):
    metadata = (string("general.architecture") + pack("<I", 8) + string("test")
                + string("general.alignment") + pack("<II", 4, alignment)
                + string("test.notes") + pack("<IIQ", 9, 8, 2)
                + string("first") + string("second") + extra_metadata)
    directory = bytearray()
    data = bytearray()
    for name, shape, code, payload in tensors:
        offset = len(data)
        directory += string(name) + pack("<I", len(shape))
        directory += pack("<" + "Q" * len(shape), *shape)
        directory += pack("<IQ", code, offset)
        data += payload
        data += bytes(-len(data) % alignment)
    header = pack("<4sIQQ", b"GGUF", version, len(tensors), 3 + bool(extra_metadata))
    content = header + metadata + directory
    content += bytes(-len(content) % alignment)
    return content + data


class GGUFIndexTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def write(self, name, data):
        path = self.directory / name
        path.write_bytes(data)
        return path

    @staticmethod
    def matrices(scale=1):
        return [(name, (2, 2), 0, pack("<4f", *values))
                for name, values in (("gate", (scale, 0, 0, scale)),
                                     ("up", (1, 0, 0, 1)),
                                     ("down", (1, 0, 0, 1)))]

    def test_two_gguf_files_index_then_stage_and_compute(self):
        indices = [read_gguf_index(self.write(f"{model}.gguf",
                                         fixture(self.matrices(scale))))
                   for model, scale in (("chat", 2), ("code", 3))]
        requests = []
        for model, index in zip(("chat", "code"), indices):
            self.assertEqual((index.architecture, index.alignment), ("test", 32))
            self.assertEqual(tuple(t.name for t in index.tensors),
                             ("gate", "up", "down"))
            self.assertTrue(all(t.exact_payload_size and t.size == 16
                                for t in index.tensors))
            expert = ReferenceExpert(index.block(model, "gate"),
                                     index.block(model, "up"),
                                     index.block(model, "down"), 2, 2)
            requests.append(ReferenceRequest(model, model, (1.0, 2.0),
                                             (0.0,), (expert,), 1))
        with ModelPool(96, 0) as pool:
            result = execute_reference_batch(pool, tuple(requests))
            self.assertEqual(tuple(name for name, _ in result.outputs),
                             ("chat", "code"))
            self.assertNotEqual(result.outputs[0][1], result.outputs[1][1])
            self.assertEqual(pool.ledger.used("ram"), 96)

    def test_unknown_quantization_is_opaque_and_can_be_staged(self):
        path = self.write("quant.gguf", fixture([
            ("quant", (256,), 23, b"quantized-payload")]))
        index = read_gguf_index(path)
        self.assertFalse(index.tensors[0].exact_payload_size)
        block = index.block("opaque", "quant")
        with ModelPool(block.size, 0) as pool:
            pool.stage(block).result()
            with pool.lease("opaque", "quant") as resident:
                self.assertTrue(resident.data.startswith(b"quantized-payload"))

    def test_mutated_file_is_rejected_by_index_and_pool(self):
        path = self.write("weights.gguf", fixture(self.matrices()))
        index = read_gguf_index(path)
        block = index.block("a", "gate")
        with open(path, "r+b") as stream:
            stream.seek(block.offset)
            stream.write(b"ABCD")
        with self.assertRaisesRegex(RuntimeError, "changed"):
            index.block("a", "up")
        with ModelPool(block.size, 0) as pool:
            with self.assertRaisesRegex(ValueError, "integrity"):
                pool.stage(block).result()

    def test_invalid_headers_and_tensor_offsets_are_rejected(self):
        valid = fixture(self.matrices())
        for label, payload in (("version", fixture(self.matrices(), version=2)),
                               ("truncated", valid[:50]),
                               ("alignment", fixture(self.matrices(), alignment=7)),
                               ("too_many", valid[:8] + pack("<Q", 1_000_001)
                                + valid[16:])):
            with self.subTest(label=label), self.assertRaises((ValueError, EOFError)):
                read_gguf_index(self.write(f"{label}.gguf", payload))
        duplicate = fixture([("x", (2, 2), 0, pack("<4f", 1, 2, 3, 4)),
                             ("x", (2, 2), 0, pack("<4f", 1, 2, 3, 4))])
        with self.assertRaisesRegex(ValueError, "name"):
            read_gguf_index(self.write("duplicate.gguf", duplicate))
        misaligned = bytearray(valid)
        first = misaligned.index(string("gate"))
        offset_position = first + len(string("gate")) + 4 + 16 + 4
        pack_into("<Q", misaligned, offset_position, 1)
        with self.assertRaisesRegex(ValueError, "misaligned"):
            read_gguf_index(self.write("offset.gguf", misaligned))


if __name__ == "__main__":
    unittest.main()
