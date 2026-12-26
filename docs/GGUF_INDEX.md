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
modification time when hashing; keep model files on trusted immutable storage.

F32 and F16 tensor payload sizes are exact. Other tensor encodings, including
IQ4_XS, are indexed as opaque spans up to the next aligned tensor or file end.
An opaque span may include alignment padding. Plasma can stage these bytes,
but it cannot interpret their quantization, execute model kernels, read a
tokenizer, or generate tokens from them yet. Big-endian v3 and older versions
are explicitly rejected.

`tests/test_gguf_index.py` constructs independent small v3 files, checks
directory bounds and mutation detection, and connects two indexed FP32
files to the shared pool and the small CPU reference. These tests are not a
substitute for acceptance against a real model file and an independent
expected output. The GGUF directory check is visible as an unscored line in
`python -m benchmarks.progress`; the 15-point full reader and tokenizer
milestone remains open.
