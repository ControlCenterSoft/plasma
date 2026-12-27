# Bounded weight windows for multiple models

`plasma.streaming.stream_model_windows` accepts two or more model sequences.
Each sequence supplies the same number of nonempty windows. At each step,
the scheduler plans blocks from **every** model together, then keeps that
window leased until the caller advances. The previous window releases its
leases before the next one is admitted. A request can therefore work through
more verified bytes in total than fit in RAM plus VRAM at one instant.

The scheduler checks all window plans before starting any I/O. A statically
impossible later window fails before earlier windows are exposed. A failed
digest, device upload or early exit releases active leases. The pool may
retain verified idle copies for reuse and evicts them when capacity is needed.
Use the outer context manager to close an unfinished iterator safely.

For ordinary GPU blocks, host-only reads and GPU-bound reads can now overlap
when the sum of host bytes and the largest temporary GPU block fits the
currently free RAM budget. GPU blocks are split into smaller sequential
groups when the host lease occupies part of RAM. Oversized streamed device
blocks retain their existing bounded chunk path. The file reads may overlap;
CUDA uploads remain synchronous and can serialize inside the adapter.

With `prefetch_next=True` (the default), a window starts verified host reads
for **both models' next blocks** while the current window remains leased.
Speculation may reclaim idle host-only cache entries when there is too little
free logical RAM; it never evicts a leased block or an idle GPU copy. The reads are
pinned and handed to the next window under one admission lock. A failed
digest prevents that next window from being exposed; exiting early drains
pending reads and releases their pins. A caller can disable lookahead with
`prefetch_next=False`. When free RAM plus reclaimable host-only cache cannot
hold the next blocks, the scheduler skips lookahead and continues with bounded
sequential admission. Reclaiming cache can require another read later. Other
requests are not blocked by the wait for speculative I/O, but a pinned
prefetch temporarily consumes RAM and may delay their admission. This is
host-file prefetch, not asynchronous GPU upload.

The optional `python -m benchmarks.real_stream_windows first.gguf tensor-a
second.gguf tensor-b` probe selects three distinct rows per real model. It
checks three successive windows, digest integrity, CPU coefficient arithmetic,
two-model host prefetch and task-dependent RAM/VRAM placement. The selected
six rows together exceed the probe's combined simultaneous memory budget.
It neither stages entire models nor executes an LLM forward pass. There is
no KV-cache, GPU inference kernel or token generation. This implementation
is an unscored step toward bounded streaming.
