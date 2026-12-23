# Plasma memory placement baseline

The independent planner assigns immutable weight blocks to three logical
tiers: GPU, host RAM, and NVMe. It is not a loader or inference executor.

Mandatory blocks must fit the usable GPU budget. Other blocks are ordered
by expected demand per byte and placed greedily. Reserved GPU and host
memory are excluded from the available budgets.

The planner supports a model whose total weight size exceeds GPU capacity.
It does not guarantee that the model is executable: real inference also
requires transfer buffers, kernels, KV-cache management, format support and
validated latency.

## Tests

Run `python -m unittest discover -s tests -v`.

## Next implementation gates

- Transactional residency ledger with reservations and eviction safety.
- Separate active, staging and KV-cache budgets.
- Demand-triggered transfer executor with asynchronous I/O.
- Per-expert access statistics and online prediction.
- Quantized weight decoding and a CPU reference implementation.
- CUDA integration and real hardware benchmarks.

## Design constraints

No silently dropped mandatory weights. No overcommit of memory budgets.
Never use future trace information as an online scheduling input.
