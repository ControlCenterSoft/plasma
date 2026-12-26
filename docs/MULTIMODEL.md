# Concurrent model staging

`ModelPool` stages weight blocks from different models in parallel. Each
block is named by `(model, name)` and checked against a caller-supplied SHA-256
digest after an exact file-range read. Digest values must come from a trusted
manifest. The executor reserves RAM before scheduling work, and device bytes
before asking a supplied adapter to upload. A completed transfer retains its
RAM copy. When device capacity is full, staging falls back to RAM; `promote`
can try again later. An unused least-recently-used block may be evicted to
make room. A `lease` pins it while code uses its bytes or device handle.
The optional `stage_device_only_many` and `use_tiered_tasks` path deliberately
releases host copies after verified upload; those leases expose `data=None`
and a device handle. See [tiered tasks](TIERED_TASKS.md).

```python
from plasma.multimodel import ModelBlock, ModelPool

# Block digests and sizes come from a trusted manifest.
with ModelPool(ram_bytes=8_000_000, gpu_bytes=0, workers=2) as pool:
    a = pool.stage(ModelBlock("chat", "layer0", "/trusted/chat.bin", 0,
                              4_000_000, "<64 lowercase hex digits>"))
    b = pool.stage(ModelBlock("code", "layer0", "/trusted/code.bin", 0,
                              4_000_000, "<64 lowercase hex digits>"))
    a.result()
    b.result()
    with pool.lease("chat", "layer0") as resident:
        use_bytes(resident.data)
```

This example shows the interface; replace placeholder digests and `use_bytes`
with real values and a caller implementation. A device adapter must implement
`upload(data) -> handle` and `free(handle)`. `upload` must return only after
the device transfer has completed and must clean up any partially created
handle if it fails. `free` must release a handle without raising. Access
handles only within a lease.

The host reads and an injected device adapter perform real operations. The
unit tests use a fake adapter, so GPU allocation, DMA, CUDA kernels, tensor
decoding, two-model inference, KV-cache placement and production workloads
remain unverified. Device uploads currently run in the loading workers; a
future backend needs asynchronous transfer events and separate lanes.

Next: verify the available CUDA adapter on hardware and measure actual memory
limits; add per-model KV-cache admission, complete model and tokenizer
decoding, then compare concurrent decode on two real models.

For concurrent task-specific GPU preferences, see [task placement](TASK_PLACEMENT.md).
For request-lifetime protection of multiple models, use `use_tasks` there.
