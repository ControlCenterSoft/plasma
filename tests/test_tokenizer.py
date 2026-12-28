import tempfile
import unittest
import itertools
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from struct import pack

from plasma.gguf_index import TokenizerInventory, read_gguf_index
from plasma.tokenizer import ByteBPETokenizer, MAX_PIECE_BYTES, _qwen2_pieces
from tests.test_gguf_index import fixture, metadata_item, string, string_array


def byte_symbols():
    # Independent fixture construction: byte IDs are their numeric values.
    safe = tuple(range(33, 127)) + tuple(range(161, 173)) + tuple(range(174, 256))
    remaining = (value for value in range(256) if value not in safe)
    mapping = {value: chr(value) for value in safe}
    mapping.update({value: chr(256 + offset)
                    for offset, value in enumerate(remaining)})
    return tuple(mapping[value] for value in range(256))


def inventory(*, merges=("h e", "he l", "hel l", "hell o", "1 2", "! a"),
              pre="qwen2", words=("he", "hel", "hell", "hello", "12", "!a")):
    tokens = byte_symbols() + words + ("<eos>",)
    return TokenizerInventory("gpt2", pre, tokens, merges, None,
                              (1,) * (len(tokens) - 1) + (3,),
                              (("eos_token_id", len(tokens) - 1),))


class TokenizerTests(unittest.TestCase):
    def test_ascii_split_matches_independent_pattern_oracle(self):
        # Standard-library regex is used only as a test oracle for an ASCII
        # slice of the published split rules; production uses an own scanner.
        oracle = re.compile(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-z0-9]?[A-Za-z]+|"
            r"[0-9]| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
        alphabet = "a1! \n\r\t's"
        for length in range(1, 5):
            for characters in itertools.product(alphabet, repeat=length):
                text = "".join(characters)
                self.assertEqual(list(_qwen2_pieces(text)), oracle.findall(text),
                                 repr(text))

    def test_explicit_qwen2_word_digit_punctuation_and_unicode(self):
        codec = ByteBPETokenizer(inventory())
        self.assertEqual(codec.encode("hello"), (259,))
        self.assertEqual(codec.encode(" hello"), (32, 259))
        self.assertEqual(codec.encode("  hello"), (32, 32, 259))
        self.assertEqual(codec.encode("12"), (49, 50))
        self.assertEqual(codec.encode("!a"), (261,))
        text = "Привет, мир!\n🙂"
        ids = codec.encode(text)
        self.assertEqual(codec.decode(ids), text)
        self.assertEqual(codec.decode(codec.encode("e\u0301")), "é")
        self.assertEqual(codec.encode(""), ())
        self.assertEqual(codec.decode(()), "")

    def test_explicit_qwen35_keeps_marks_and_decomposed_unicode(self):
        codec = ByteBPETokenizer(inventory(pre="qwen35"))
        self.assertEqual(list(_qwen2_pieces("a\u0301b !c", include_marks=True)),
                         ["a\u0301b", " !", "c"])
        self.assertEqual(list(_qwen2_pieces("a\u0301b")), ["a", "\u0301b"])
        for value in ("a\u0301b", "e\u0301", "́abc", "Привет", "👨‍💻"):
            self.assertEqual(codec.decode(codec.encode(value)), value)
        self.assertNotEqual(codec.encode("e\u0301"), codec.encode("é"))
        self.assertEqual(codec.encode("hello 123 !a"),
                         ByteBPETokenizer(inventory()).encode("hello 123 !a"))

    def test_special_tokens_require_explicit_permission(self):
        codec = ByteBPETokenizer(inventory())
        eos = len(inventory().tokens) - 1
        self.assertEqual(codec.encode("<eos>", allowed_special=frozenset({"<eos>"})),
                         (eos,))
        self.assertNotEqual(codec.encode("<eos>"), (eos,))
        self.assertEqual(codec.decode((eos,)), "<eos>")
        self.assertEqual(codec.decode((eos,), skip_special=True), "")
        with self.assertRaisesRegex(ValueError, "unapproved"):
            codec.encode("hello", allowed_special=frozenset({"<unknown>"}))
        with self.assertRaisesRegex(ValueError, "outside vocabulary"):
            codec.decode((999,))
        with self.assertRaisesRegex(ValueError, "supported bound"):
            codec.decode((ord("a"),) * (1024 * 1024 + 1))

    def test_overlapping_merges_and_bounded_input(self):
        codec = ByteBPETokenizer(inventory(
            merges=("a a", "aa a", "aa aa"),
            words=("aa", "aaa", "aaaa")))
        self.assertEqual(codec.encode("aaa"), (257,))
        self.assertEqual(codec.encode("aaaa"), (258,))
        with self.assertRaisesRegex(ValueError, "piece exceeds"):
            codec.encode("a" * (MAX_PIECE_BYTES + 1))

    def test_unsupported_or_malformed_vocabulary_fails_closed(self):
        with self.assertRaises(NotImplementedError):
            ByteBPETokenizer(inventory(pre="other"))
        with self.assertRaisesRegex(ValueError, "byte fallback"):
            ByteBPETokenizer(TokenizerInventory("gpt2", "qwen2", ("x",), (),
                                                None, None, ()))
        with self.assertRaisesRegex(ValueError, "duplicate BPE merge"):
            ByteBPETokenizer(inventory(merges=("h e", "h e")))
        with self.assertRaisesRegex(ValueError, "merge result missing"):
            ByteBPETokenizer(inventory(merges=("x y",)))
        with self.assertRaisesRegex(ValueError, "token types"):
            bad = inventory()
            ByteBPETokenizer(TokenizerInventory(
                bad.model, bad.pre, bad.tokens, bad.merges, bad.scores,
                (1,), bad.special_ids))
        supported = inventory()
        with self.assertRaisesRegex(NotImplementedError, "added GGUF tokens"):
            ByteBPETokenizer(TokenizerInventory(
                supported.model, supported.pre, supported.tokens,
                supported.merges, supported.scores, supported.token_types,
                supported.special_ids, added_tokens=("<extra>",)))
        with self.assertRaisesRegex(ValueError, "ID is missing"):
            ByteBPETokenizer(TokenizerInventory(
                supported.model, supported.pre, supported.tokens,
                supported.merges, supported.scores, supported.token_types,
                (), add_eos=True))

    def test_explicit_automatic_eos_flag(self):
        base = inventory()
        codec = ByteBPETokenizer(TokenizerInventory(
            base.model, base.pre, base.tokens, base.merges, base.scores,
            base.token_types, base.special_ids, add_eos=True))
        self.assertEqual(codec.encode("hello"), (259, len(base.tokens) - 1))
        self.assertEqual(codec.decode(codec.encode("hello"), skip_special=True),
                         "hello")

    def test_two_gguf_models_encode_concurrently_with_separate_vocabularies(self):
        with tempfile.TemporaryDirectory() as folder:
            codecs = []
            for name, merges in (("chat", ("h e", "he l", "hel l", "hell o")),
                                 ("code", ())):
                vocab = inventory(merges=merges)
                metadata = (metadata_item("tokenizer.ggml.model", 8, string("gpt2")),
                            metadata_item("tokenizer.ggml.pre", 8, string("qwen2")),
                            metadata_item("tokenizer.ggml.tokens", 9,
                                          string_array(vocab.tokens)),
                            metadata_item("tokenizer.ggml.merges", 9,
                                          string_array(merges)),
                            metadata_item("tokenizer.ggml.token_type", 9,
                                          pack("<IQ" + "i" * len(vocab.tokens),
                                               5, len(vocab.tokens),
                                               *vocab.token_types)),
                            metadata_item("tokenizer.ggml.eos_token_id", 4,
                                          pack("<I", len(vocab.tokens) - 1)))
                path = Path(folder) / f"{name}.gguf"
                path.write_bytes(fixture([], metadata_items=metadata))
                codecs.append(ByteBPETokenizer(
                    read_gguf_index(path).tokenizer_inventory()))
            with ThreadPoolExecutor(max_workers=2) as workers:
                results = list(workers.map(lambda codec: codec.encode("hello"), codecs))
            self.assertEqual(results, [(259,), (104, 101, 108, 108, 111)])
            self.assertEqual([codec.decode(ids) for codec, ids in zip(codecs, results)],
                             ["hello", "hello"])


if __name__ == "__main__":
    unittest.main()
