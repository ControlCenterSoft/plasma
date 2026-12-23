# Compact FP32 CPU expert cache

Stores selected expert weights as immutable contiguous Python bytes rather
than nested Python float lists. The persistent payload count equals
`len(payload)`, allowing deterministic limits on stored weight bytes.

This is NOT a hard bound on total RAM: interpreter overhead, temporary file
reads, concatenation, activations and returned references are additional.
Cached values returned to callers can outlive eviction.

Cache keys must be immutable content identifiers, ideally SHA-256 plus matrix
layout. This module does not authenticate or verify caller-supplied keys.
Use verified snapshots or trusted immutable assets for secure loading.

Run `python -m unittest discover -s tests -v`.

Next: integrate verified snapshots and compact cache; use file-descriptor
based loading, pin counts and concurrency-safe eviction, then CUDA transfers.
