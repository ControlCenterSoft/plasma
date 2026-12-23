# Plasma cached CPU expert routing

This module connects file-backed expert routing to the decoded-weight LRU
cache. It loads only selected experts, and repeated calls may reuse matrices
without reopening the file.

The development cache identity includes the resolved path, inode, device,
size, nanosecond modification timestamp and matrix spans. It detects ordinary
file changes, but is NOT a cryptographic content identity and is vulnerable
to time-of-check/time-of-use changes. Production model loading must use
immutable content-addressed snapshots and verify digests.

The cache budget counts decoded FP32 payload, not actual Python heap memory.
No concurrent safety, GPU memory management, real tokenizer, or full language
model is implemented.

Run `python -m unittest discover -s tests -v`.
