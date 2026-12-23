# Pinned concurrent CPU expert cache

The pinned cache serializes loads for a given cache instance, preventing
duplicate concurrent admission. A context-managed lease increments a pin
count; pinned entries cannot be evicted. If all reclaimable space is pinned,
admission fails explicitly instead of overcommitting the payload budget.

The factory runs under the cache lock. This prioritizes correctness and
single-flight semantics over throughput; production should use per-key
futures and load outside the global lock.

## Verify

`python -m unittest discover -s tests -v`

## Limits and safety

- Capacity is the declared payload byte count, not total Python process RAM.
- The caller must provide a trustworthy immutable content identity and exact
  size. A factory must return an object matching that declared size.
- An evicted object may remain live if callers retain references after a lease.
- Factory errors may evict other unpinned entries before failing.
- This module does not perform GPU transfers, model decoding or I/O itself.
- No waiting admission queue, cancellation or fairness guarantee.

Next: bind pinned leases to verified compact expert buffers, enforce
content-derived size, and add per-key asynchronous loading.
