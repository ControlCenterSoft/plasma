# Causal attention CPU reference

Plasma now includes a deterministic CPU implementation of scaled dot-product
causal attention and an append-only key/value cache with a token budget.

The reference uses Python float arithmetic and a numerically stabilized
softmax. It is suitable for small correctness tests, not fast inference.

## Run

`python -m unittest discover -s tests -v`

## Limits

- Single attention head, no batching or rotary position embeddings.
- No grouped-query attention, paged KV cache or quantized tensors.
- No tokenizer, real model weights or text generation.
- KV-cache accounting uses token count, not actual allocated GPU bytes.
- The attention reference must be validated against independent fixtures
  before using it as a GPU conformance oracle.

## Next milestones

Implement multi-head and grouped-query attention, rotary embeddings,
tensor-format contracts, bounded KV-cache allocation and GPU parity tests.
