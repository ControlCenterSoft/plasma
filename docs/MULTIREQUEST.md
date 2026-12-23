# Multi-request scheduling experiment

Plasma includes a deterministic multi-request research simulator.

## Policies

- `round_robin`: rotates across currently ready request heads.
- `affinity`: prefers a head whose expert is already resident, while
  enforcing a maximum of three skipped scheduling decisions per ready request.

## Model

One serialized compute lane and synchronous demand transfers. Experts have
byte sizes, and the shared LRU cache obeys a byte budget. Request arrivals
are respected. A task may execute only after its request arrives.

## Verification

`python -m unittest discover -s tests -v`

## Limits

This is not actual concurrent GPU inference. No overlapping transfers,
parallel GPU kernels, KV-cache paging, preemption, cancellation, or
end-to-end token generation are implemented. The affinity heuristic is
experimental and is not guaranteed to outperform round-robin.

## Next gates

Property-based memory invariants, randomized fairness checks, p95/p99
latency distributions, trace replay, independent CPU reference executor,
and measured hardware performance.
