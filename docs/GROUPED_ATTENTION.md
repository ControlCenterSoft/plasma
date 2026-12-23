# Grouped-query attention and rotary reference

Plasma includes a standalone CPU reference for grouped-query attention (GQA)
and pairwise rotary position embeddings (RoPE). Query heads are grouped by
integer ratio onto KV heads; each incremental step appends one token of KV
state, then attends only to tokens already present.

## Correctness properties
- Rotary transform preserves pairwise vector norms within FP rounding.
- Multiple query heads may share one KV head.
- Invalid input shapes do not mutate cache state.
- KV cache has an explicit token capacity.

## Tests
Run `python -m unittest discover -s tests -v`.

## Limitations
This is a small FP64-style Python reference. Real architectures may use
different rotary layouts, frequency scaling, partial rotary dimensions and
head dimensions. No model-specific compatibility is claimed. No GPU backend,
quantized KV, paged allocation or real token generation is implemented.

## Next
Define model metadata contracts, independent weight readers, paged KV
accounting and streaming expert execution on a real CPU reference path.
