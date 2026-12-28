"""Manual, bounded two-model CUDA transfer check; requires a NVIDIA GPU."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from plasma.cuda_device import CudaDeviceAdapter
from plasma.multimodel import ModelBlock, ModelPool


def run() -> dict:
    payloads = {"chat": bytes(range(256)) * 1024,
                "code": bytes(reversed(range(256))) * 1024}
    total_bytes = sum(len(data) for data in payloads.values())
    with TemporaryDirectory(prefix="plasma-cuda-smoke-") as folder:
        blocks = []
        for model, data in payloads.items():
            path = Path(folder) / f"{model}.bin"
            path.write_bytes(data)
            blocks.append(ModelBlock(model, "weights", str(path), 0, len(data),
                                     sha256(data).hexdigest()))
        with CudaDeviceAdapter() as device:
            free, total = device.memory_info()
            # Keep some device headroom for other processes and the driver.
            if free < total_bytes + 16 * 1024 * 1024:
                raise BufferError("insufficient free GPU memory for bounded smoke test")
            before = perf_counter()
            with ModelPool(total_bytes, total_bytes, device) as pool:
                futures = [pool.stage(block) for block in blocks]
                for future in futures:
                    future.result()
                for block in blocks:
                    with pool.lease(block.model, block.name) as resident:
                        if resident.device_handle is None:
                            raise AssertionError("GPU allocation missing")
                        if device.download(resident.device_handle) != payloads[block.model]:
                            raise AssertionError("device round-trip mismatch")
                pool.ledger.check()
            elapsed_ms = round((perf_counter() - before) * 1000, 3)
            if device.allocated_bytes:
                raise AssertionError("device allocation leaked")
    return {"hardware_verified": True, "models": 2, "bytes_each": 262144,
            "elapsed_ms": elapsed_ms, "gpu_free_before_bytes": free,
            "gpu_total_bytes": total}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
