# Bounded GGUF numerical reference

`plasma.gguf_matrix.matrix_from_index` selects one verified, two-dimensional
F32, F16, Q4_0, Q8_0 or IQ4_XS tensor from the independent GGUF v3 index.
`matrix_rows_from_index` selects whole rows of a larger tensor without hashing
or staging the other rows. The shape uses GGUF's first dimension as columns
and second as rows. At most 4096 evaluated elements are accepted.
`matrix_expert_rows_from_index` selects bounded rows of one expert in an exact
3D tensor with dimensions (columns, rows per expert, experts). Neither the
other experts nor the remaining rows are hashed or staged. The same 4096
evaluated-element bound applies to each selection. See
[selected expert execution](GGUF_EXPERT.md) for a two-checkpoint CPU subgraph.

Quantized rows must contain whole groups of 32 values. Each Q4_0 group has an F16 scale
and 16 bytes of packed nibbles; the lower and upper nibbles address successive
16-column halves. Each Q8_0 group has an F16 scale and 32 signed bytes. The
reference checks finite input, scales, weights and output.
An IQ4_XS block represents 256 values in 136 bytes: a half-precision base
scale, eight signed 6-bit subscales split across low and high fields, and
128 bytes of packed 4-bit indices into a fixed nonlinear 16-value grid.
Each group of 32 values uses one subscale. The CPU reference reads the packed
bytes directly and never expands a whole large checkpoint tensor.
The public [GGUF format specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
defines the type code; the implementation and test values here are original.

The caller stages `matrix.block` through `ModelPool` and holds a host lease
through `matrix.matvec(resident, vector)`. The calculation reads the selected
verified bytes directly; it does not allocate a fully expanded weight matrix.
A GPU-only handle cannot be evaluated by this CPU reference. A transfer to
VRAM is not a GPU calculation.

`tests/test_gguf_matrix.py` uses two independent synthetic GGUF files and
manually determined numerical results, plus malformed data, row selection
and row-boundary cases. For available checkpoints, run a read-only probe with
two distinct local files and supported 2D tensor names:

```sh
python -m benchmarks.real_gguf_rows /path/first.gguf first.weight /path/second.gguf second.weight --hardware
```

The probe stages one selected row from each file, compares each CPU result
with an independent first-coefficient calculation, and optionally checks both
VRAM copies byte for byte. It does not implement attention or KV state,
tokenize a real checkpoint, or generate a language-model token. The full
model-reader gate remains open until complete checkpoint execution matches
an independent full-model oracle.
