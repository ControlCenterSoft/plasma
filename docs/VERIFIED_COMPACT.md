# Verified compact CPU MoE execution

Plasma now connects trusted SHA-256 asset metadata, verified private
snapshots, compact immutable FP32 weight buffers, LRU caching and selected
top-k MoE execution.

On a cache miss the selected source is copied, hashed and checked against
its trusted expected size/digest before its FP32 payload is admitted to
the compact cache. On a hit, the previously verified immutable bytes are
reused without reopening the source. If an item is evicted, a later miss
must verify the source again. Unselected experts are not read.

Cache identity includes SHA-256, full file size and all matrix spans.
It must be derived from a trusted manifest; this module does not authenticate
the manifest itself.

## Test

`python -m unittest discover -s tests -v`

## Remaining limitations

- CPU-only single-threaded correctness reference.
- Full-file snapshot copies cause additional temporary disk and I/O costs.
- The budget covers retained weight bytes, not Python heap, temporary
  allocations or live activation tensors.
- No physical GPU residency, concurrent cache synchronization, quantized
  decoding, tokenizer or complete language model.
- A malicious local process with sufficient privileges can interfere with
  the temporary snapshot; use hardened immutable storage in production.
