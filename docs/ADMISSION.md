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

The separate `ModelPool` module now performs bounded, verified file reads
and keeps independent blocks from multiple models in RAM, with an optional
device adapter. This admission helper still only plans logical allocations.
Real CUDA allocation and kernels, model decoding, KV-cache, and streaming
expert execution remain pending. Before production, add actual transfer
event IDs, cancellation, pinned buffer lifetime checks, and real hardware
admission under concurrency.
