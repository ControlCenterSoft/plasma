# Verified chunk upload below the block's RAM footprint

`ModelPool.stage_streamed_device_only` reads one selected file range in
bounded chunks, hashes every byte and synchronously copies each chunk into
one device allocation. It exposes the device handle only after the final
SHA-256 matches trusted `ModelBlock` metadata. The pool reserves logical RAM
for each chunk before the read and releases it after the copy. A short read,
bad digest or copy error releases the device handle and its reservations.

For `use_tiered_tasks`, pass `chunk_bytes` only when the device adapter
supports `allocate(size)`, `write_chunk(handle, offset, bytes)` and `free`.
Blocks larger than total RAM are placed on the GPU first. Normal blocks
still use grouped parallel file reads. Oversized streamed blocks currently
upload **one at a time** and require the complete block to fit device memory.
They do not allocate a full RAM copy or support GPU inference kernels.

`CudaDeviceAdapter` implements the synchronous chunk methods using the
public [NVIDIA CUDA Driver API memory functions](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MEM.html).
Local unit tests use a simulated device and verify bytes, bounds, digest
failure, truncated input and cleanup. They do not prove physical RAM usage
or hardware operation. On an authorized GPU host,
`python -m benchmarks.chunked_cuda_smoke` creates two independent 2 MiB
test blocks, uploads them with a 256 KiB RAM budget, reads both back and
checks cleanup. The command has **not** been run on the target GPU.

The original `python -m benchmarks.progress --hardware` still runs its
separate two-model CUDA smoke check. Chunked upload is visible as an
**unscored** check until a real device result and inference backend are
available. An implementation with concurrent oversized transfers, actual
RSS measurements, async DMA and real LLM decode remains future work.
