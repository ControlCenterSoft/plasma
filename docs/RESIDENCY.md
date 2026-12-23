# Transactional memory residency

Plasma tracks weight allocations as reserved or resident across GPU and host
memory. Reservations count against capacity before transfer completion.

Operations:
- reserve: claim bytes before a transfer is scheduled.
- complete: mark a finished transfer resident.
- cancel: release a pending reservation.
- evict: release a completed resident allocation.
- move: atomically change the accounting tier when capacity permits.

The ledger refuses overcommit and unsafe eviction of pending transfers.
A deterministic randomized test executes 1,500 operations and checks capacity
invariants after every step.

This module is a planning primitive, not a physical allocator. Its atomic
operations are single-threaded only; a real asynchronous runtime must add
synchronization, transfer completion events, pinned buffers and error recovery.
NVMe is a backing store and is not included in the memory ledger.

Run tests with:
`python -m unittest discover -s tests -v`

Next: integrate the ledger into the placement and model-transition planners,
then implement asynchronous storage-to-host and host-to-device transfers.
