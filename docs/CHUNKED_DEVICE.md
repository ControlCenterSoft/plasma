# Verified chunk upload below the block's RAM footprint

`ModelPool.stage_streamed_device_only_many` reads selected file ranges with
up to `workers` concurrent workers. Each worker hashes its bytes and copies
bounded chunks into a separate device allocation. The pool divides its
logical RAM transfer budget across the new workers and reserves those buffers
before starting the group. No device handle is exposed until **every** new
block passes its final SHA-256 check. A short read, bad digest or copy error
drains all workers, frees the group's new device allocations and releases its
reservations. Ready device-only blocks can be reused without another upload.
The one-block `stage_streamed_device_only` API uses the same protocol.

For `use_tiered_tasks`, pass `chunk_bytes` only when the device adapter
supports `allocate(size)`, `write_chunk(handle, offset, bytes)` and `free`.
Blocks larger than total RAM are placed on the GPU first. Normal blocks
still use grouped parallel file reads. Oversized blocks now stream in groups
of up to the configured worker count, also capped by the available RAM bytes
so that each concurrent worker has at least one byte of transfer budget.
Each complete block must still fit device memory. The group does not retain
full host copies or provide GPU inference kernels.
If the plan also has host-only blocks and enough RAM is currently free for concurrent
transfer chunks, their file reads can overlap the oversized GPU streams.
Without that headroom, the pool streams to GPU before starting host reads.

`CudaDeviceAdapter` implements the synchronous chunk methods using the
public [NVIDIA CUDA Driver API memory functions](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MEM.html).
Local unit tests use a simulated device and verify concurrent activity,
overlap with a separate host read when feasible, sequential fallback,
logical RAM bounds, bytes, digest failure, truncated input, copy failure and
group rollback. They do not prove physical RAM usage or simultaneous CUDA
transfers: the current CUDA adapter uses synchronous driver calls and can
serialize writes.
The pool's optional [device-memory probe](CUDA_DEVICE.md) also checks free
VRAM and pending transfers before admitting a stream. The simulated-device
tests cover this early rejection and idle eviction. A bounded two-block stream
also passed on a real GPU, without external-pressure or eviction measurement.

On an authorized GPU host,
`python -m benchmarks.chunked_cuda_smoke` creates two independent 2 MiB
test blocks, uploads them with a 256 KiB RAM budget, reads both back and
checks cleanup. It passed once on the target GPU; see
[hardware validation](HARDWARE_VALIDATION.md).

The original `python -m benchmarks.progress --hardware` still runs its
separate two-model CUDA smoke check. Chunked upload is visible as an
**unscored** check until an inference backend and broader device measurements
are available. Actual RSS measurements, async DMA and real LLM decode remain
future work.
