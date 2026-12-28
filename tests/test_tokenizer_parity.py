import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.tokenizer_parity import run
from tests.test_gguf_index import fixture, metadata_item, string, string_array
from tests.test_tokenizer import byte_symbols


class TokenizerParityTests(unittest.TestCase):
    def test_external_case_format_reports_match_and_mismatch_without_text(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            vocabulary = byte_symbols() + ("<eos>",)
            model = root / "model.gguf"
            model.write_bytes(fixture([], metadata_items=(
                metadata_item("tokenizer.ggml.model", 8, string("gpt2")),
                metadata_item("tokenizer.ggml.pre", 8, string("qwen2")),
                metadata_item("tokenizer.ggml.tokens", 9,
                              string_array(vocabulary)),
                metadata_item("tokenizer.ggml.eos_token_id", 4,
                              (256).to_bytes(4, "little")))))
            cases = root / "cases.jsonl"
            samples = [{"text": "hi", "ids": [104, 105]},
                       {"text": "<eos>", "ids": [256],
                        "allowed_special": ["<eos>"]}]
            cases.write_text("\n".join(json.dumps(case) for case in samples),
                             encoding="utf-8")
            self.assertEqual(run(model, cases),
                             {"verified": True, "cases": 2, "matched": 2,
                              "mismatch_numbers": []})
            samples[0]["ids"] = [105, 104]
            cases.write_text("\n".join(json.dumps(case) for case in samples),
                             encoding="utf-8")
            self.assertEqual(run(model, cases),
                             {"verified": False, "cases": 2, "matched": 1,
                              "mismatch_numbers": [1]})


if __name__ == "__main__":
    unittest.main()
