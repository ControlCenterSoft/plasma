# CUDA transfer adapter: bounded hardware validation

`CudaDeviceAdapter` loads the installed NVIDIA driver library and retains a
primary context on the selected device. Its `upload(bytes)` method allocates
device memory, completes a synchronous host-to-device copy, and returns a
handle owned by this adapter. `free(handle)` releases it. The adapter rejects
foreign or already freed handles and releases a failed upload's allocation.
It restores the previous CUDA context after each operation.

The adapter exposes `memory_info()` for the driver's current free/total
estimate. That estimate may change before allocation; a successful logical
memory plan cannot guarantee a successful driver allocation. Reserve device
headroom and handle allocation failure. `download` has a 1 MiB default limit
and exists only for diagnostic byte-for-byte readback.
`ModelPool(..., gpu_headroom_bytes=N)` now checks that estimate before each new
GPU reservation when the adapter supports `memory_info()`. It subtracts
pending Plasma reservations, can evict idle GPU copies to make room, and keeps
active leases pinned. A positive headroom requires telemetry. The default
headroom is zero; callers must choose a budget appropriate to their host.
The probe is deliberately conservative and may count an in-flight allocation
twice. Other processes can change free memory immediately after the probe,
so allocation errors still need handling. Changing external pressure and idle
eviction are tested with a simulated device; the real GPU checks cover only
small transfers under the available memory at test time.
The adapter also exposes `allocate(size)` and synchronous
`write_chunk(handle, offset, bytes)` with ownership and bounds checks for
the [chunked pool path](CHUNKED_DEVICE.md). These calls have simulated-driver
coverage and a bounded two-block hardware smoke check. They do not prove
simultaneous DMA or inference.

An opt-in `CudaDeviceAdapter(async_upload=True, pinned_budget_bytes=N)` path
uses CUDA page-locked host memory and a separate nonblocking stream for each
concurrent upload. The shared pinned allocation never exceeds `N` bytes;
when it is full, an upload falls back to the synchronous path. The stream
is synchronized before a device handle is exposed to the pool. Ordinary
two-worker `ModelPool.stage` calls can submit two transfers before either
completes. This path does not change the default adapter behavior, does not
make oversized chunk writes asynchronous and does not guarantee simultaneous
DMA on a device with a single copy engine. If a failed stream cannot be
drained, its allocations are quarantined instead of freeing memory that a
DMA might still read; the adapter refuses to close in that state.

`python -m benchmarks.cuda_async_smoke` tests two independent 256 KiB
file-backed blocks on an NVIDIA GPU and checks byte-for-byte readback and
cleanup. The unit test forces both uploads to enqueue before either stream
finishes. A successful smoke test proves the CUDA calls work on the device;
it does not measure overlap, speedup, inference correctness or external
VRAM pressure. The 15-point measured device backend gate remains open.

The manual `python -m benchmarks.cuda_smoke` command uses two locally
generated 256 KiB blocks. It verifies both transfers, compares downloaded
bytes, checks residency accounting and releases allocations. It requires a
machine with the NVIDIA driver and accessible GPU. Run it from a trusted
Plasma checkout on the target machine. Do not send model assets or secrets
to the smoke test; it creates its own files.
`python -m benchmarks.chunked_cuda_smoke` separately tests two 2 MiB blocks
with one 256 KiB RAM transfer buffer. It too requires a real NVIDIA GPU and
passed once on the target machine; see [recorded evidence](HARDWARE_VALIDATION.md).

The unit tests inject a simulated driver and prove the call and cleanup
contract only. They are **not** evidence that the hardware adapter works.
The 5-point round-trip gate passed on the real GPU in the recorded run.
`python -m benchmarks.progress --hardware` runs it before counting the gate;
without that option, the report does not count historical evidence. The remaining
15-point device backend gate requires measured GPU memory limits, actual
async overlap and inference parity. CUDA kernels and simultaneous LLM
inference are separate work.

API contracts were checked against NVIDIA's public CUDA Driver API
documentation for [primary contexts](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__PRIMARY__CTX.html),
[thread contexts](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__CTX.html)
and [memory transfers](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MEM.html).
