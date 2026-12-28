# Plasma progress criteria

The previous README status was static and said that only architecture existed.
That text did not track the code or tests. Run `python -m benchmarks.progress`
to recompute the published milestone percentage from test results in the
current checkout. The weights below total 100 and describe work needed for
a usable, measured multi-model inference runtime. A passing test confirms
only its named narrow gate; it does not prove the product works end to end.

| Gate | Weight | Acceptance evidence |
| --- | ---: | --- |
| Small tensor CPU reference | 3 | CPU and attention unit tests pass |
| Verified file blocks | 3 | Integrity and snapshot tests pass |
| Deterministic scheduling | 3 | Event and request scheduler tests pass |
| Bounded residency | 4 | Ledger and admission tests pass |
| Concurrent model staging | 7 | File-backed multi-model and adapter tests pass |
| Task-aware multi-model prefetch | 5 | Fair GPU preferences, dynamic task change and active leases pass |
| Request-lifetime multi-model pinning | 5 | Two models stay resident through staging and use; failures release pins |
| Two-model tokenizer parity | 5 | Two distinct real Qwen35 GGUF files match 26 independently recorded text/token-ID cases and decode back to the same text |
| Full model reader | 10 | Whole-model graph, weights and generation validated against a separate oracle |
| Two-model CUDA round-trip on hardware | 5 | Run `python -m benchmarks.progress --hardware` on a real NVIDIA GPU |
| Measured device backend | 15 | GPU memory limits, async overlap and inference parity pass on hardware |
| Concurrent model inference | 15 | Two distinct real LLMs decode under a shared budget |
| KV cache and serving API | 10 | Concurrent requests retain independent contexts and stream safely |
| Hardware parity and regression | 10 | Repeatable accuracy, throughput and failure benchmarks pass |

The first seven gates are test driven. The narrow hardware round-trip gate
counts only in a live GPU run. The tokenizer gate requires both local GGUF
assets, supported metadata and exact encode/decode parity. Other gates remain
unmet until implementations and acceptance tests are added to the report.
The new task-aware gate is a distinct 5-point part of the previously unmet
concurrent-inference milestone; earlier completed weights remain unchanged.
The request-lifetime gate is a distinct 5-point part of the previously unmet
KV-cache and serving milestone; earlier completed weights remain unchanged.
Thus a healthy checkout reports **30% without a live GPU check**. A recorded
run on the target GPU passed the two-block round-trip and reported **35%**.
With both installed Qwen35 GGUF files and the committed independent oracle
fixture, the tokenizer gate adds five points: **40%** if that run passes too.
It is a split of the previously open 15-point reader/tokenizer gate; no
points were awarded for selecting a smaller denominator or unverified work.
The report also shows an unscored two-model CPU reference execution check:
it covers verified file blocks, shared placement and routed tensor arithmetic
in one run, but does not pass the full model reader or real-model inference
gate. A second unscored check indexes a bounded GGUF v3 tensor directory,
inspects two independent synthetic vocabulary inventories and stages selected
tensors from test files. A third unscored check exercises exclusive RAM/GPU
placement for multiple models using a simulated device, including grouped
parallel reads and failure cleanup. A fourth check verifies that two blocks
larger than the RAM transfer buffer upload concurrently in bounded chunks;
a failed block rolls back the new group. It also checks overlap with a host
read when RAM allows, sequential fallback, and conservative VRAM telemetry
admission against a simulated device. A fifth check exercises the original
byte-level BPE text path with two synthetic `gpt2`/`qwen2` vocabularies and
an ASCII split oracle. A sixth check evaluates bounded F32, F16, Q4_0,
Q8_0, Q5_K, Q6_K and IQ4_XS GGUF rows, including independent synthetic files with numerical
results, selective integrity checks and malformed-format cases. A seventh
check inspects two or more whole GGUF tensor directories to find a lower
bound on RAM/VRAM shortfall without loading the complete weights. An eighth
check traverses multiple bounded windows of verified blocks for two models;
their total exceeds the combined RAM/VRAM budget. It also checks that the
next two-model window starts verified host reads under spare or reclaimable RAM while the
current window remains leased, with safe cleanup on a bad digest. The separate
real-row parity command and tokenizer gate cover only selected rows and text
cases; neither decodes a complete language model.
The ninth check validates a complete qwen35moe tensor-directory shape inventory
and paired per-layer size bounds for two models; it reads no weight payload and
does not run the recurrent, attention or expert graph. A tenth check executes
one complete selected expert's gate/up/down subgraph per checkpoint with
bounded verified 3D row windows, original CPU SwiGLU arithmetic and safe
two-model lookahead. An eleventh check ranks raw expert-router logits from
two or more files using verified bounded rows and deterministic tie handling;
it does not apply model-specific routing weights or execute a complete layer.
The twelfth check evaluates normalized top-k selected experts and a
sigmoid-gated shared expert for two or more GGUF files through bounded,
independently verified CPU windows. A synthetic numerical oracle validates
the arithmetic, but there is no independent full real-model MoE oracle yet.
None of these checks runs attention, the recurrent path or token generation. All
checks are visible without changing the default 30% score. The
thirteenth check scans a selected expert's complete gate/up/down payload in
verified, bounded windows for provably zero dequantization scales. It is a
read-only diagnostic, not numerical parity or a viable model. See
[expert payload health](GGUF_HEALTH.md). The fourteenth check treats complete
GGUF shard groups as one model in the RAM/VRAM capacity lower bound. It rejects
missing, mismatched and duplicate shards rather than counting two parts of one
checkpoint as two models. See [shard-aware preflight](GGUF_SHARDS.md). A separate
fifteenth check reads verified normalization weights for multiple model files,
normalizes externally supplied vectors, executes the bounded MoE and adds
the original residual. It does not execute the preceding attention/recurrent
branch. See [post-MoE residual limits](QWEN35_RESIDUAL.md). A separate
sixteenth check reads verified token-embedding rows from multiple model
files in bounded parallel waves and returns independent CPU vectors. It
connects token IDs to weight data but executes no layer or token generation.
See [embedding limits](QWEN35_EMBEDDING.md). A separate
seventeenth check normalizes externally supplied final hidden states for
multiple real or fixture models and reads only selected output rows. Those
partial logits cannot determine the next token without the complete graph
and vocabulary. See [final head limits](QWEN35_HEAD.md). A separate
manual chunked CUDA smoke command also passed on the target GPU; see
[hardware validation](HARDWARE_VALIDATION.md).
An opt-in bounded pinned-host CUDA stream path can now submit two model
uploads concurrently. Its separate smoke test and simulated-driver ordering
test are unscored; no physical DMA overlap or inference parity is inferred.
The eighteenth unscored check validates the bounded CUDA F32 ABI inputs and
distinct model results with a fake kernel. The separate real-device command
compiles the source locally and compares two verified, CPU-dequantized router
rows against an independent CPU sum. It is not a GPU quantization kernel or
an inference-ready layer; see [CUDA arithmetic limits](GPU_F32_PROBE.md).
The nineteenth unscored check validates a separate raw Q8_0/IQ4_XS CUDA ABI,
including mixed row sizes and independent model buffers. The optional
hardware probe checks six synthetic basis values and two verified real rows.
It does not establish a full-model device backend or concurrent decoding;
see [quantized row limits](GPU_QUANTIZED_PROBE.md).
The twentieth unscored check covers two retained GPU row handles through
the shared ModelPool ledger and two separate calculations, plus a bounded
task-priority switch between one GPU row and one RAM row. Actual device
results require separate hardware runs and do not award the measured
device-backend gate; see [resident-row limits](GPU_RESIDENT_ROWS.md).
The twenty-first unscored check holds up to four selected expert gate rows
per model in one shared RAM/VRAM batch. It tests independent row outputs,
two calls on retained handles and failure cleanup. A separate GPU run is
required for real-checkpoint arithmetic; a partial gate window cannot award
the measured backend or concurrent full-model inference gates.
The same check now includes task-aware expert row placement for two and
three distinct fixture models. Under a constrained VRAM weight budget,
two request phases choose different GPU subsets while all selected rows
stay verified in RAM. A real two-model command checks the priority switch
on hardware. These additions remain within the twenty-first unscored check
and do not change the published 40-point result.
For tokenizer evidence, run on the authorized host (replace both paths):

```bash
python -m benchmarks.progress --hardware \
  --tokenizer-model-a /trusted/first.gguf \
  --tokenizer-model-b /trusted/second.gguf
```

The committed 26-case fixture was recorded from an installed, independently
built tokenizer library with both real model files and includes combining
marks, Cyrillic, emoji, whitespace and explicitly allowed control tokens.
We also tested 200 deterministic generated strings separately. This proves
the bounded text path for those inputs; it is not an exhaustive tokenizer
proof, a complete model reader or language-model decoding.
The optional real-file tier-switch probe keeps one selected row from each of
two models in RAM/VRAM, reverses their placement as task heat changes, and
checks byte integrity and bounded CPU arithmetic. It remains unscored:
switching two rows is not seamless whole-model inference.
The [model capacity preflight](MODEL_CAPACITY.md) can establish that current
RAM and GPU headroom is insufficient even for known exact tensor bytes. It
does not award points or claim a feasible execution plan when the shortfall is
zero.
The [bounded streaming window](STREAMING.md) probe can advance through three
windows of six selected rows from both real GGUF files. It prefetches the next
window's two model rows into spare RAM while the current window is leased.
This remains unscored until full model execution and numerical parity are
validated.
The [qwen35moe structural inventory](QWEN35_MANIFEST.md) validates all tensor
names and shape relations for two installed checkpoints without loading their
weights. Its per-layer bound is not an executable placement plan, so the
10-point full-model reader gate remains open.
The [selected expert CPU subgraph](GGUF_EXPERT.md) walks all gate/up/down
rows for two selected experts while retaining only bounded verified windows.
The [router-logit probe](GGUF_ROUTER.md) checks two real files against an
independent full-row arithmetic oracle and chooses raw top-k IDs. It has no
automatic expert weighting or GPU arithmetic. The separate
[bounded MoE subgraph](QWEN35_MOE.md) now applies an explicit Qwen35 top-k
weighting rule and evaluates shared plus routed experts; it remains a CPU
reference without a full model forward or a real-checkpoint numerical oracle.
The second installed checkpoint has all-zero layer-0 routed down bytes and
zero selected gate block scales in layers 0 and 5. The readiness score cannot
count these partial runs as two healthy concurrent model decodes.
The unscored check remains separate from the complete reader, two-model
inference and hardware parity gates. The percentage stays at 40% on the
measured host because none of those remaining gates have a passing full-model
acceptance test; the check does not change the denominator or award points.

The adapter in `plasma/cuda_device.py` passed a bounded round-trip with the
real driver. On a real GPU,
`python -m benchmarks.progress --hardware` runs the bounded round-trip
before it awards five points. A failed or unrun hardware test awards zero.
This is a research and implementation rubric, not a percent of production
readiness. Production readiness is **no** until the real-model gates pass.

For each new gate, add its implementation and relevant acceptance tests or
explicit model evidence to `benchmarks/progress.py` together. The CI workflow is
configured to run the report after the full test suite. GitHub reported an
account-level billing lock for an earlier run despite this public repository's
free standard-runner usage (see `CI_INCIDENT.md`). Later runs still failed
before any step. The reported 30% / hardware-conditional 35% /
hardware-and-two-model-conditional 40%
are verified outside CI but not yet CI verified.
