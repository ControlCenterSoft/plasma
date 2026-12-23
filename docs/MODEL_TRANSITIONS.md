# Plasma: staged model transitions

## Purpose

This module explores overlapping host-memory preparation of the next model
with execution of the current stage. It is an independently authored,
deterministic simulation and not a production inference implementation.

## Model

- Each stage names a model, its weight size and simulated execution time.
- The active model exclusively occupies device memory.
- Disk-to-host and host-to-device transfers use separate serialized lanes.
- Host preparation may overlap current execution if the two weight sets fit.
- Device activation waits for current execution to finish.
- Consecutive stages using the same model do not reload it.
- Repeated nonconsecutive stages may require another transfer.

## Run

```bash
python -m unittest discover -s tests -v
```

## Limitations

This initial simulation does not implement a real host-memory allocator,
persistent multi-model residency, device-side double buffering, KV-cache
transfer, request cancellation, PCIe contention, or measured hardware timings.
The reported peak memory fields are lower bounds rather than actual tracked
allocator high-water marks. Prediction is a one-stage-ahead hint supplied by
the test workload. A future release must model prediction errors and compare
against an online policy without future knowledge.

## Next steps

1. Explicit host and device residency ledgers with capacity invariants.
2. Event queue and transfer cancellation.
3. Predictor based only on previously observed task phases.
4. Transition latency percentiles and interference-aware admission control.
5. Validation against hardware traces and numerical inference correctness.
