# Plasma cached CPU expert routing

This module connects file-backed expert routing to the decoded-weight LRU
cache. It loads only selected experts, and repeated calls reuse decoded
matrices after re-reading and hashing the selected file spans.

The development cache identity includes the resolved path, inode, device,
size, modification timestamp, matrix spans and SHA-256 of their current bytes.
A same-size change with an unchanged timestamp therefore misses the old
cache entry. On a miss, the decoder verifies that the bytes it loaded still
match the fingerprint. This costs a selected-span disk read on every lookup
and a second read on misses. It cannot authenticate an untrusted source or
eliminate a concurrent mutation after the check. For larger production
models, use trusted immutable content-addressed snapshots rather than
re-hashing model weights for every request.

The cache budget counts decoded FP32 payload, not actual Python heap memory.
No concurrent safety, GPU memory management, real tokenizer, or full language
model is implemented.

Run `python -m unittest discover -s tests -v`.
