"""Bounded two-model pinned-host CUDA stream smoke test; no inference."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from plasma.cuda_device import CudaDeviceAdapter
from plasma.multimodel import ModelBlock, ModelPool


def run() -> dict:
    payloads = {"model-a": bytes(range(256)) * 1024,
                "model-b": bytes(reversed(range(256))) * 1024}
    total_bytes = sum(map(len, payloads.values()))
    with TemporaryDirectory(prefix="plasma-stream-smoke-") as directory:
        blocks = []
        for model, data in payloads.items():
            path = Path(directory) / f"{model}.bin"
            path.write_bytes(data)
            blocks.append(ModelBlock(model, "weights", str(path), 0,
                                     len(data), sha256(data).hexdigest()))
        with CudaDeviceAdapter(async_upload=True,
                               pinned_budget_bytes=total_bytes) as device:
            free, _ = device.memory_info()
            if free < total_bytes + 16 * 1024 * 1024:
                raise BufferError("insufficient free VRAM for bounded stream probe")
            start = perf_counter()
            with ModelPool(total_bytes, total_bytes, device, workers=2,
                           gpu_headroom_bytes=16 * 1024 * 1024) as pool:
                futures = [pool.stage(block) for block in blocks]
                for future in futures:
                    future.result()
                for block in blocks:
                    with pool.lease(block.model, block.name) as resident:
                        if resident.device_handle is None:
                            raise AssertionError("device block did not upload")
                        if device.download(resident.device_handle) != payloads[block.model]:
                            raise AssertionError("device bytes differ from source")
                pool.ledger.check()
            elapsed_ms = round((perf_counter() - start) * 1000, 3)
            if device.allocated_bytes or device.pinned_bytes:
                raise AssertionError("CUDA stream probe leaked an allocation")
    return {"models": len(payloads), "bytes_each": 262144,
            "separate_nonblocking_streams": True,
            "physical_dma_overlap_measured": False,
            "full_model_inference": False, "elapsed_ms": elapsed_ms,
            "gpu_free_before_bytes": free}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
