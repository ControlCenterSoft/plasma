# Limited byte-level BPE text path

`plasma.tokenizer.ByteBPETokenizer` accepts a validated GGUF
`TokenizerInventory` only when `model=gpt2` and `pre=qwen2` or `pre=qwen35`.
It implements Unicode-category pre-token splitting, reversible byte mapping,
ranked adjacent merges and text encoding/decoding in original Plasma code.
The `qwen2` variant retains NFC normalization. The `qwen35` variant keeps
combining marks as supplied and groups them with letter runs: the installed
GGUF tokenizer returns different IDs for `e` plus combining acute and `é`.
Other pre-tokenizer names raise `NotImplementedError` so an
unknown model cannot silently use incompatible token IDs.

Call `read_gguf_index(path).tokenizer_inventory()` first, then construct the
codec. `encode(text)` returns a tuple of token IDs. Control tokens are parsed
only when named in `allowed_special`; ordinary user text does not receive
special-token privileges. `decode(ids, skip_special=False)` reconstructs
UTF-8 text or includes visible special markers. Encoding limits input to
1 MiB and each pre-tokenized piece to 8 KiB. Decoding also has a 1 MiB
output bound. Recognized automatic BOS/EOS flags are applied only when their
IDs exist. GGUF `added_tokens` and unknown pre-tokenizer variants fail closed.
No model-specific chat template is applied.

Local tests use hand-constructed GGUF v3 vocabularies for two distinct models,
round-trip Cyrillic and emoji text, check merge order, fail closed for bad
metadata and compare an ASCII subset of the scanner against an independent
regular-expression oracle. For real GGUF files, the committed
`benchmarks/cases/qwen35_oracle_v1.jsonl` contains 26 text/token-ID examples
recorded independently from an installed tokenizer library with both model
files. They include raw combining marks, Cyrillic, emoji, whitespace and
special-token permission. A separate deterministic 200-string probe matched
on one model; the 26 cases matched on both. These bounded results earn the
separate five-point tokenizer gate only when both real files are supplied.
They do not establish exhaustive parity or generate a real model response.

For an authorized local model file and independently recorded token IDs,
create a UTF-8 JSONL file with rows such as
`{"text":"hello","ids":[123,456]}`. If a row intentionally includes a
control marker, include `"allowed_special":["<marker>"]`. Then run:

```bash
python -m benchmarks.tokenizer_parity --gguf /trusted/model.gguf --cases /trusted/oracle.jsonl
```

The command reports matched and mismatched row numbers, without printing
the input text. It checks encoding and decoding back to the same input; a
mismatch exits nonzero. Use the committed case file for the two installed
models, or pass both paths to `python -m benchmarks.progress` with
`--tokenizer-model-a` and `--tokenizer-model-b`. The latter checks two distinct
files, explicit `qwen35moe` architecture, `gpt2/qwen35` metadata and a full
vocabulary before awarding the five-point gate.
