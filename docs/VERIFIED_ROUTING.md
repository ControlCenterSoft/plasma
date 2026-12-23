# Integrity-verified MoE CPU reference

The verified routing path combines deterministic top-k selection, SHA-256
checked private snapshots, file-backed FP32 expert loading, and CPU SwiGLU
execution. Only selected experts are copied and verified.

This is a correctness-first reference path, not a production model runner.
Each selected file is copied into a private temporary directory and removed
after execution. This incurs disk-space and I/O overhead, and does not
implement GPU residency, quantization, tokenizer, or full transformer decode.

The expected hashes MUST originate from a trusted manifest. A local
privileged attacker can still modify temporary files. This module does
not share the unverified decoded expert cache.

Run: `python -m unittest discover -s tests -v`

Next: immutable content-addressed assets, hash-bound cache keys, verified
descriptor handles, compact tensors and physical GPU transfers.
