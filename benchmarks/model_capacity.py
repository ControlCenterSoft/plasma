"""Measure current RAM/VRAM headroom against two or more GGUF directories."""

import argparse
import json

from plasma.model_capacity import model_capacity


def available_ram_bytes() -> int:
    with open("/proc/meminfo", "r", encoding="ascii") as source:
        for line in source:
            if line.startswith("MemAvailable:"):
                fields = line.split()
                if len(fields) != 3 or fields[2] != "kB":
                    raise ValueError("unsupported MemAvailable format")
                return int(fields[1]) * 1024
    raise ValueError("MemAvailable is missing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="distinct single-file GGUF models")
    parser.add_argument("--model-shards", action="append", default=[],
                        help="one model's complete ordered shard paths, comma separated; repeat")
    parser.add_argument("--hardware", action="store_true",
                        help="query the current CUDA device VRAM headroom")
    parser.add_argument("--ram-reserve-bytes", type=int, default=0)
    parser.add_argument("--gpu-reserve-bytes", type=int, default=0)
    args = parser.parse_args()
    if args.hardware:
        from plasma.cuda_device import CudaDeviceAdapter
        with CudaDeviceAdapter() as device:
            gpu_available, _ = device.memory_info()
    else:
        gpu_available = 0
    groups = tuple(args.models) + tuple(tuple(value.split(","))
                                      for value in args.model_shards)
    print(json.dumps(model_capacity(groups, available_ram_bytes(),
                                    gpu_available, args.ram_reserve_bytes,
                                    args.gpu_reserve_bytes), indent=2))
