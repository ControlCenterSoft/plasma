# CPU mathematical reference

Plasma includes a simple independently authored CPU reference for dense
matrix-vector multiplication, stable softmax, SiLU, SwiGLU and exact top-k
mixture-of-experts routing. The implementation uses Python floating-point
numbers and prioritizes clarity over speed.

## Verification

`python -m unittest discover -s tests -v`

## Scope

This is not a complete language model. It has no tokenizer, attention,
KV cache, model loader, GPU execution, quantized decoding or text generation.

## Correctness rules

- Every selected expert must be evaluated.
- Routing ties are deterministic.
- Invalid shapes and nonfinite inputs are rejected.
- Top-k routing probabilities are normalized over the selected experts.
- GPU backends must be compared against independent numerical reference
  outputs with documented tolerances.

## Next engineering gates

Add tensor metadata and dtype contracts, streamed expert execution, attention
with causal masking, quantized block decoders, and model-format readers.
