# Concurrent verified CPU expert routing

This path integrates trusted SHA-256 metadata, verified private snapshots,
compact immutable FP32 buffers and a thread-safe pinned cache.

Each selected expert is leased while its CPU calculation executes. A cache
miss verifies the full asset before admitting the compact payload. Concurrent
requests for the same key share one verified load. Active entries cannot be
evicted. A later cache hit reuses already verified immutable bytes.

Run: `python -m unittest discover -s tests -v`

## Limits

- Global cache lock serializes misses for different keys.
- Retained payload budget is not total process RSS.
- A factory may temporarily allocate additional bytes before admission.
- Hash metadata must come from an authenticated manifest.
- The model path is CPU-only; no CUDA, tokenizer or full LLM execution.
- A file snapshot requires free disk space and may be slow for large assets.
- No multi-model scheduling, fairness or cancellation policy yet.

Next: per-key futures, admission reservation before I/O, bounded transient
buffers, real CUDA transfer events and end-to-end inference parity tests.
