"""Manual two-model, chunked CUDA round-trip; no model assets required."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from plasma.cuda_device import CudaDeviceAdapter
from plasma.multimodel import ModelBlock, ModelPool
from plasma.task_placement import Demand, Task, use_tiered_tasks


BLOCK_BYTES = 2 * 1024 * 1024
CHUNK_BYTES = 256 * 1024


def run() -> dict:
    payloads = {"chat": bytes(range(256)) * (BLOCK_BYTES // 256),
                "code": bytes(reversed(range(256))) * (BLOCK_BYTES // 256)}
    tasks = []
    with TemporaryDirectory(prefix="plasma-chunked-cuda-") as folder:
        for model, payload in payloads.items():
            path = Path(folder) / f"{model}.bin"
            path.write_bytes(payload)
            block = ModelBlock(model, "weights", str(path), 0, len(payload),
                               sha256(payload).hexdigest())
            tasks.append(Task(model, model, (Demand(block, 1.0),)))
        with CudaDeviceAdapter() as device:
            free, total = device.memory_info()
            required = 2 * BLOCK_BYTES
            if free < required + 16 * 1024 * 1024:
                raise BufferError("insufficient GPU headroom for chunked smoke test")
            start = perf_counter()
            with ModelPool(CHUNK_BYTES, required, device) as pool:
                with use_tiered_tasks(pool, tasks, chunk_bytes=CHUNK_BYTES) as session:
                    if len(session.placement.actual_gpu) != 2 or pool.ledger.used("ram"):
                        raise AssertionError("two GPU-only models were not staged")
                    for model, payload in payloads.items():
                        resident = session.blocks[(model, "weights")]
                        if resident.data is not None or resident.device_handle is None:
                            raise AssertionError("device-only residency is missing")
                        if device.download(resident.device_handle,
                                           max_bytes=BLOCK_BYTES) != payload:
                            raise AssertionError("chunked GPU round-trip mismatch")
                pool.ledger.check()
            elapsed_ms = round((perf_counter() - start) * 1000, 3)
            if device.allocated_bytes:
                raise AssertionError("device allocation leaked")
    return {"hardware_verified": True, "models": 2,
            "bytes_each": BLOCK_BYTES, "chunk_bytes": CHUNK_BYTES,
            "elapsed_ms": elapsed_ms, "gpu_free_before_bytes": free,
            "gpu_total_bytes": total}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
