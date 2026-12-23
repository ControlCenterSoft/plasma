# On-demand routed file-backed experts

Plasma now supports CPU reference execution of selected MoE experts from
separate binary files. The routing decision uses stable top-k softmax,
then reads and evaluates only the selected experts sequentially.

The output is compared with the in-memory CPU reference in unit tests.
Unselected experts are not opened. A missing selected file causes an error
rather than silently skipping the expert.

Run: `python -m unittest discover -s tests -v`

## Limits

- File format: raw little-endian FP32 matrices with explicit spans.
- No quantization, tokenizer, full model graph or GPU execution.
- Each selected expert is loaded and released sequentially; this reduces
  simultaneous weight residency but does not bound all Python allocations.
- No reusable expert cache, asynchronous overlap or multi-request sharing.
- No numerical tolerance certification beyond the included small fixtures.

## Next milestones

Add integrity-checked manifests, bounded reusable expert cache, shared
multi-request residency, quantized decoding and GPU parity tests.
