import os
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


def metadata_item(key, kind, payload):
    return string(key) + pack("<I", kind) + payload


def string_array(items):
    return pack("<IQ", 8, len(items)) + b"".join(string(item) for item in items)


def fixture(tensors, alignment=32, version=3, metadata_items=()):
    metadata = (string("general.architecture") + pack("<I", 8) + string("test")
                + string("general.alignment") + pack("<II", 4, alignment)
                + string("test.notes") + pack("<IIQ", 9, 8, 2)
                + string("first") + string("second") + b"".join(metadata_items))
    directory = bytearray()
    data = bytearray()
    for name, shape, code, payload in tensors:
        offset = len(data)
        directory += string(name) + pack("<I", len(shape))
        directory += pack("<" + "Q" * len(shape), *shape)
        directory += pack("<IQ", code, offset)
        data += payload
        data += bytes(-len(data) % alignment)
    header = pack("<4sIQQ", b"GGUF", version, len(tensors), 3 + len(metadata_items))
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

    def test_two_distinct_embedded_tokenizer_inventories(self):
        def metadata(tokens, eos):
            return (metadata_item("tokenizer.ggml.model", 8, string("gpt2")),
                    metadata_item("tokenizer.ggml.pre", 8, string("default")),
                    metadata_item("tokenizer.ggml.tokens", 9, string_array(tokens)),
                    metadata_item("tokenizer.ggml.merges", 9,
                                  string_array(("h e", "he l"))),
                    metadata_item("tokenizer.ggml.scores", 9,
                                  pack("<IQ" + "f" * len(tokens), 6, len(tokens),
                                       *([1.0] * len(tokens)))),
                    metadata_item("tokenizer.ggml.token_type", 9,
                                  pack("<IQ" + "i" * len(tokens), 5, len(tokens),
                                       *([1] * (len(tokens) - 1) + [3]))),
                    metadata_item("tokenizer.ggml.eos_token_id", 4,
                                  pack("<I", eos)))

        files = [("chat", ("a", "\x00", "<eos>")),
                 ("code", ("b", "мир", "<eos>"))]
        vocabularies = []
        for name, tokens in files:
            path = self.write(f"{name}.gguf", fixture(
                self.matrices(), metadata_items=metadata(tokens, 2)))
            inventory = read_gguf_index(path).tokenizer_inventory()
            self.assertEqual(inventory.model, "gpt2")
            self.assertEqual(inventory.pre, "default")
            self.assertEqual(inventory.tokens, tokens)
            self.assertEqual(inventory.merges, ("h e", "he l"))
            self.assertEqual(inventory.scores, (1.0, 1.0, 1.0))
            self.assertEqual(inventory.token_types, (1, 1, 3))
            self.assertEqual(inventory.special_ids, (("eos_token_id", 2),))
            vocabularies.append(inventory.tokens)
        self.assertNotEqual(*vocabularies)

    def test_invalid_tokenizer_metadata_is_rejected(self):
        model = metadata_item("tokenizer.ggml.model", 8, string("gpt2"))
        tokens = metadata_item("tokenizer.ggml.tokens", 9,
                               string_array(("a", "b")))
        cases = (("missing", (tokens,), "missing"),
                 ("types", (model, tokens, metadata_item(
                     "tokenizer.ggml.token_type", 9, pack("<IQi", 5, 1, 1))),
                  "length mismatch"),
                 ("range", (model, tokens, metadata_item(
                     "tokenizer.ggml.eos_token_id", 4, pack("<I", 2))),
                  "outside vocabulary"),
                 ("wrong_kind", (model, metadata_item(
                     "tokenizer.ggml.tokens", 9, pack("<IQii", 5, 2, 1, 2))),
                  "array items"))
        for name, items, reason in cases:
            path = self.write(f"bad-{name}.gguf", fixture(
                self.matrices(), metadata_items=items))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, reason):
                read_gguf_index(path).tokenizer_inventory()

    def test_optional_token_flags_and_added_tokens_are_visible(self):
        path = self.write("flags.gguf", fixture(self.matrices(), metadata_items=(
            metadata_item("tokenizer.ggml.model", 8, string("gpt2")),
            metadata_item("tokenizer.ggml.tokens", 9, string_array(("a", "b"))),
            metadata_item("tokenizer.ggml.added_tokens", 9,
                          string_array(("<extra>",))),
            metadata_item("tokenizer.ggml.add_bos_token", 7, b"\x00"),
            metadata_item("tokenizer.ggml.add_eos_token", 7, b"\x01"))))
        value = read_gguf_index(path).tokenizer_inventory()
        self.assertEqual(value.added_tokens, ("<extra>",))
        self.assertFalse(value.add_bos)
        self.assertTrue(value.add_eos)
        bad = self.write("bad-flag.gguf", fixture(self.matrices(), metadata_items=(
            metadata_item("tokenizer.ggml.model", 8, string("gpt2")),
            metadata_item("tokenizer.ggml.tokens", 9, string_array(("a",))),
            metadata_item("tokenizer.ggml.add_eos_token", 7, b"\x02"))))
        with self.assertRaisesRegex(ValueError, "flag value"):
            read_gguf_index(bad).tokenizer_inventory()

    def test_tokenizer_metadata_change_after_index_is_rejected(self):
        path = self.write("changed-tokenizer.gguf", fixture(
            self.matrices(), metadata_items=(
                metadata_item("tokenizer.ggml.model", 8, string("gpt2")),
                metadata_item("tokenizer.ggml.tokens", 9,
                              string_array(("a", "b"))))))
        index = read_gguf_index(path)
        with open(path, "r+b") as stream:
            stream.seek(0, 2)
            stream.write(b"X")
        with self.assertRaisesRegex(RuntimeError, "changed"):
            index.tokenizer_inventory()

    def test_unknown_quantization_is_opaque_and_can_be_staged(self):
        path = self.write("quant.gguf", fixture([
            ("quant", (256,), 63, b"quantized-payload")]))
        index = read_gguf_index(path)
        self.assertFalse(index.tensors[0].exact_payload_size)
        block = index.block("opaque", "quant")
        with ModelPool(block.size, 0) as pool:
            pool.stage(block).result()
            with pool.lease("opaque", "quant") as resident:
                self.assertTrue(resident.data.startswith(b"quantized-payload"))

    def test_q5_k_and_q6_k_exact_geometry_without_cpu_arithmetic(self):
        q5 = bytes(range(176))
        q6 = bytes(range(210))
        path = self.write("k-blocks.gguf", fixture([
            ("q5", (256, 2), 13, q5 + q5),
            ("q6", (256, 1), 14, q6)]))
        index = read_gguf_index(path)
        self.assertEqual([(t.type_code, t.size, t.exact_payload_size)
                          for t in index.tensors],
                         [(13, 352, True), (14, 210, True)])
        a = index.block_rows("model-a", "q5", 1, 1)
        b = index.block_rows("model-b", "q6", 0, 1)
        self.assertEqual((a.offset, a.size, b.size),
                         (index.tensors[0].offset + 176, 176, 210))
        with ModelPool(386, 0) as pool:
            pool.stage(a, prefer_gpu=False).result()
            pool.stage(b, prefer_gpu=False).result()
            with pool.lease("model-a", a.name) as resident:
                self.assertEqual(resident.data, q5)
            with pool.lease("model-b", b.name) as resident:
                self.assertEqual(resident.data, q6)
        malformed = self.write("bad-k.gguf", fixture([
            ("q5", (255, 1), 13, q5)]))
        with self.assertRaisesRegex(ValueError, "block aligned"):
            read_gguf_index(malformed)

    def test_mutated_file_is_rejected_by_index_and_pool(self):
        path = self.write("weights.gguf", fixture(self.matrices()))
        index = read_gguf_index(path)
        block = index.block("a", "gate")
        before = path.stat()
        with open(path, "r+b") as stream:
            stream.seek(block.offset)
            stream.write(b"ABCD")
        # Some filesystems keep the same timestamp for two close writes.
        # Force a distinct timestamp to test metadata-based invalidation.
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
        with self.assertRaisesRegex(RuntimeError, "changed"):
            index.block("a", "up")
        with ModelPool(block.size, 0) as pool:
            with self.assertRaisesRegex(ValueError, "integrity"):
                pool.stage(block).result()

    def test_selected_block_digest_rejects_tamper_with_original_timestamp(self):
        path = self.write("same-time.gguf", fixture(self.matrices()))
        block = read_gguf_index(path).block("a", "gate")
        before = path.stat()
        with open(path, "r+b") as stream:
            stream.seek(block.offset)
            stream.write(b"ABCD")
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        with ModelPool(block.size, 0) as pool:
            with self.assertRaisesRegex(ValueError, "integrity"):
                pool.stage(block).result()

    def test_selected_row_digest_rejects_tamper_with_original_timestamp(self):
        path = self.write("same-time-row.gguf", fixture(self.matrices()))
        index = read_gguf_index(path)
        block = index.block_rows("a", "gate", 1, 1)
        self.assertEqual((block.offset, block.size),
                         (index.tensors[0].offset + 8, 8))
        before = path.stat()
        with open(path, "r+b") as stream:
            stream.seek(block.offset)
            stream.write(b"ABCD")
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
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
