# Plasma experimental architecture

## Scope

The current codebase is a deterministic expert-residency simulator, not an
LLM inference runtime. It does not execute tensor kernels or load model files.

## Contracts

- Expert identity: nonnegative integer assigned by the workload producer.
- Cache capacity: count of equally sized expert slots.
- Durations: nonnegative milliseconds.
- Policies: online LRU and cumulative-frequency eviction.
- Workloads: synthetic, seeded and repeatable.

## Model limitations

The first implementation serializes transfers and compute for each demand
miss. It tracks separate channel clocks but does not yet overlap useful
prefetch with compute. It assumes equal expert sizes, zero cache-lookup cost,
and no contention from concurrent requests.

## Next milestones

1. Event queue with independent transfer and compute completion events.
2. Size-aware VRAM/RAM budgets and pinned transfer buffers.
3. Online predictions derived only from past events.
4. Fair multi-request scheduling and latency percentiles.
5. Validation against measured traces from independently built executors.

## Verification

Run `python -m unittest discover -s tests -v`.
Run `python -m benchmarks.run` to print machine-readable synthetic results.

Performance improvements must be demonstrated against identical workloads
and a fixed baseline, including correctness and confidence intervals.
