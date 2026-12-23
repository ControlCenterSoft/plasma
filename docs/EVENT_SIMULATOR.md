# Event-driven placement prototype

This experimental module simulates one compute lane and one serialized transfer
lane, byte-sized expert residency, optional prediction hints and demand loading.

## Usage

```python
from plasma.events import Task, run
tasks = [Task(1, 10, 5, predicted_next=2), Task(2, 10, 1)]
print(run(tasks, capacity_bytes=20, bandwidth_bytes_ms=10, prefetch=True))
```

The example is intentionally synthetic: it uses abstract bytes and milliseconds,
not measured GPU characteristics.

## Validation

Six unit tests cover empty workloads, residency, byte-budget eviction,
oversized streaming, invalid input and transfer/compute overlap.

## Known limitations

- Single request; multi-request fairness is not implemented.
- Predictions are supplied externally; no predictor is trained.
- Expert size metadata is known before execution.
- One compute and one transfer lane; no PCIe contention model.
- The simulator reserves transfers on a timeline, not actual asynchronous I/O.
- Cancelling an in-flight speculative reservation does not reclaim transfer
  time already scheduled; this is conservative.
- No tensors, tokenizer, model loading or real inference.

## Research gates

Add invariant/property tests, randomized trace verification, p95/p99 latency,
a multi-request scheduler and a measured hardware profile before drawing any
production-performance conclusions.
