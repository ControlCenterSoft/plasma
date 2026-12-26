# Bounded GGUF numerical reference

`plasma.gguf_matrix.matrix_from_index` selects one verified, two-dimensional
F32, F16 or Q4_0 tensor from the independent GGUF v3 index. The shape uses
GGUF's first dimension as columns and second as rows. At most 4096 elements
are accepted. For Q4_0 each row must contain whole groups of 32 values; each
18-byte group holds a two-byte half-precision scale and 16 bytes of packed
nibbles. The lower nibble addresses the first 16 columns of its group and the
upper nibble addresses the next 16. The reference checks finite input,
scales, weights and output.
The public [GGUF format specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
defines the type code; the implementation and test values here are original.

The caller stages `matrix.block` through `ModelPool` and holds a host lease
through `matrix.matvec(resident, vector)`. The calculation reads the selected
verified bytes directly; it does not allocate a fully expanded weight matrix.
A GPU-only handle cannot be evaluated by this CPU reference. A transfer to
VRAM is not a GPU calculation.

`tests/test_gguf_matrix.py` uses two independent synthetic GGUF files and
manually determined numerical results, plus malformed data and row-boundary
cases. This validates only a small numerical format path. It does not read
the target IQ4_XS encoding, implement attention or KV state, tokenize a real
checkpoint, or generate a language-model token. The full model-reader gate
remains open until a real checkpoint matches an independent oracle.
