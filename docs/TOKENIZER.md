# Limited byte-level BPE text path

`plasma.tokenizer.ByteBPETokenizer` accepts a validated GGUF
`TokenizerInventory` only when `model=gpt2` and `pre=qwen2`. It implements
Unicode-category pre-token splitting, reversible byte mapping, ranked
adjacent merges, NFC normalization and text encoding/decoding in original
Plasma code. Other pre-tokenizer names raise `NotImplementedError` so an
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
regular-expression oracle. These tests do **not** establish exact token IDs
for a real Qwen model. The actual GGUF file, tokenizer variant, normalization,
special-token policy and model output need independent parity checks before
the 15-point full reader and tokenizer milestone can pass.

For an authorized local model file and independently recorded token IDs,
create a UTF-8 JSONL file with rows such as
`{"text":"hello","ids":[123,456]}`. If a row intentionally includes a
control marker, include `"allowed_special":["<marker>"]`. Then run:

```bash
python -m benchmarks.tokenizer_parity --gguf /trusted/model.gguf --cases /trusted/oracle.jsonl
```

The command reports matched and mismatched row numbers, without printing
the input text. A mismatch exits nonzero. Its local synthetic test checks
both success and failure; the command has not yet been run against the
target model or a real independent oracle.
