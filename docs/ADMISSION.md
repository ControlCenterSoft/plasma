# Integrated placement and residency admission

The `admit` function combines Plasma's capacity-aware placement plan
with a reservation ledger. Every selected GPU/RAM block is reserved against
the same budget used by the placement algorithm.

Blocks assigned to NVMe do not reserve host or device memory.

The operation returns an isolated ledger. If planning fails, no partially
reserved ledger escapes. Reservations are *not* proof of completed transfers.

`complete_reservations` is a test-oriented helper and must only be invoked
after external transfer completion has been verified. Production code must
complete or cancel individual reservations based on actual I/O events.

## Verify

`python -m unittest discover -s tests -v`

## Remaining gaps

No real I/O, allocation, GPU kernels, model decoding, KV-cache, multi-model
residency, or streaming expert executor is implemented. Before production,
add an asynchronous loader, transfer event IDs, cancellation and rollback,
buffer lifetime checks, and resource admission under concurrency.
