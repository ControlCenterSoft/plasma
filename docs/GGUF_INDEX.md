# Bounded GGUF tensor index

`plasma.gguf_index.read_gguf_index` independently implements a limited,
read-only directory parser based on the public
[GGUF v3 format specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md).
It accepts little-endian v3 files, bounds the directory scan to 128 MiB,
checks metadata and tensor counts, string lengths, alignment, shapes,
duplicate names, and file extents. It skips unrelated metadata without
copying large arrays into memory.

`index.block(model, tensor_name)` hashes only the selected tensor span in
1 MiB chunks and returns a `ModelBlock`. The shared pool checks that digest
again after it reads the file. The index also checks file identity, size and
modification time when hashing. A same-size edit can retain the same timestamp
on some filesystems, so this metadata check cannot prove the whole file stayed
unchanged. The selected block's saved SHA-256 digest still detects changed
bytes at staging. Keep model files on trusted immutable storage and rebuild
the index after a source change.

`index.tokenizer_inventory()` now reads selected embedded vocabulary metadata
on demand: tokenizer model and pre-tokenizer name, token strings in ID order,
merges, optional scores and token types, recognized special token IDs,
added-token metadata and automatic BOS/EOS flags.
It checks array types and lengths, special ID bounds, the indexed file's
identity, a 512,000-item limit per array and a 64 MiB combined value limit.
The directory pass stores only offsets for these fields, not the vocabulary.
The inventory can feed the narrowly supported original
[`gpt2`/`qwen2` and `gpt2`/`qwen35` byte-level BPE path](TOKENIZER.md); other tokenizer variants
remain unsupported.

F32, F16, Q4_0, Q8_0, Q5_K, Q6_K and IQ4_XS tensor payload sizes are exact.
Q5_K and Q6_K use 256-value blocks of 176 and 210 bytes respectively. Their
geometry follows the public ggml type-size specification. For these encodings,
`index.block_rows(model, tensor_name, first_row, row_count)` hashes only the
selected whole 2D rows, up to 64 MiB per selection; it rejects unaligned
quantized rows. This avoids reading an entire large weight tensor just to
evaluate one row. The bounded CPU reference can evaluate only F32, F16, Q4_0,
Q8_0 and IQ4_XS rows from verified host bytes; Q5_K and Q6_K remain staging
formats without arithmetic support. See [GGUF numerical reference](GGUF_MATRIX.md).
Other tensor encodings are indexed as opaque spans up to the next aligned
tensor or file end.
An opaque span may include alignment padding. Plasma can stage these bytes,
but it cannot interpret their quantization, execute model kernels, or generate
model tokens from them yet. Big-endian v3 and older versions
are explicitly rejected.

`tests/test_gguf_index.py` constructs independent small v3 files, checks
directory bounds and mutation detection, inspects separate vocabulary
inventories in two files, and connects two indexed FP32 files to the shared
pool and the small CPU reference. These tests are not a
substitute for acceptance against a real model file and an independent
expected output. The GGUF directory and bounded numerical checks are visible as
unscored lines in `python -m benchmarks.progress`. A two-real-model tokenizer
gate now carries five points when it passes independently recorded cases; the
ten-point complete model reader and execution gate remains open. See the
[capacity preflight](MODEL_CAPACITY.md) for a separate, unscored check of all
indexed tensor sizes without loading their payloads.
