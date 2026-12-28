# Bounded GPU validation — 2026-12-26

Commit `60249ad6c3c76b179c7a2162061e4defe9c26484` was downloaded as a
source archive to the management host and transferred through its configured,
host-key-checked SSH profile to a temporary directory on the GPU host. The
checks ran as an unprivileged user. Four source-file SHA-256 values matched a
fresh local checkout before execution. No model weights were transferred or
modified. The device was an NVIDIA GeForce RTX 2080 Ti (22,528 MiB reported
by `nvidia-smi`); another workload occupied most VRAM during these tests.

| Check | Observed result | Scope |
| --- | --- | --- |
| `python3 -m benchmarks.progress --hardware` | 35%, two 256 KiB blocks copied to GPU and read back byte-for-byte; both handles freed | Validates only the five-point round-trip gate |
| `python3 -m benchmarks.chunked_cuda_smoke` | Two 2 MiB blocks uploaded with one 256 KiB logical RAM transfer budget, read back and freed | Bounded synchronous chunk path; still unscored |
| `python3 -m unittest discover -s tests -q` | Initially 1 intermittent GGUF test failure in 215 tests | Same-size modification sometimes preserved the file timestamp; the test's metadata assertion was nondeterministic |
| Isolated GGUF test and repeated hardware progress check | Isolated 8 tests passed; second hardware report: 35%, five unscored checks passed | Prompted a deterministic timestamp test and a separate digest test in the next commit |
| Full suite from the following commit | 1 intermittent cached-routing failure in 216 tests | The development cache also used a timestamp-only key; the next change fingerprints selected bytes |
| Full suite at `0b962e92a5ce47ec9c2abfea416b810b417d9d52` | **217/217 passed** on the GPU host | Selected expert spans now determine the CPU cache key; source-file checksums matched the fresh checkout |
| Hardware progress at `0b962e92a5ce47ec9c2abfea416b810b417d9d52` | **35%**, hardware round-trip passed, all five unscored checks passed | `production_ready=false`; no real-model decode |

The first hardware report had one **unscored** GGUF check fail. The repeated
hardware report passed all five unscored checks. The index's metadata signature
cannot detect every same-size edit with an unchanged timestamp; selected-block
SHA-256 verification is the integrity boundary when staging. See
[GGUF index limits](GGUF_INDEX.md).
The subsequent full-suite run exposed the same timestamp collision in the
development CPU expert cache. Commit `0b962e92a5ce47ec9c2abfea416b810b417d9d52`
hashes selected matrix spans for cache identity and verifies the digest again
on a cache miss. The full suite and the hardware report passed on that commit.
This does not replace immutable, trusted assets for a production LLM runner.

## Opt-in pinned-host stream probe — 2026-12-27

The async-upload candidate was copied via the management host into a temporary
directory on the GPU host. Its full suite passed **250/250** tests there.
`python3 -m benchmarks.cuda_async_smoke` transferred two independent 256 KiB
file-backed blocks using page-locked host buffers and distinct nonblocking
CUDA streams, read both back byte for byte, and released all device and pinned
allocations. The probe returned 14.011 ms for the complete pool staging and
readback sequence with about 1.29 GB free VRAM before it began. The unit test
forces both stream submissions before either synchronization returns. This
single hardware duration is not a speedup or a measurement of DMA overlap;
the result does not execute an LLM or prove behavior under competing loads.

These are synthetic byte transfers, not two running LLMs. The smoke commands
do not test CUDA kernel inference, asynchronous DMA overlap, quantized model
decoding, throughput, power draw or behavior under external VRAM exhaustion.
The free-memory probe is a momentary estimate; the recorded successful
allocation does not prove that future allocations will succeed. Re-run
`python -m benchmarks.progress --hardware` on the intended device to count
the five points for a new checkout. Without `--hardware`, the report remains
at 30% by design. GitHub Actions did not execute any steps for this commit.
An earlier run reported an account-level billing lock; public standard-runner
minutes are free (see [CI incident](CI_INCIDENT.md)). The subsequent push and
PR runs
`51998404138` and `51998408133` also failed before any job step.

## Selected-expert development probe — 2026-12-27

In a temporary source candidate on the same host, the read-only
`benchmarks.real_expert_rows` probe verified two real GGUF expert rows,
their digests and CPU coefficient arithmetic. Task priority placed one
row in RAM and the other in VRAM, then reversed those tiers. The
`benchmarks.real_expert_forward` CPU probe traversed 512 two-model
verified windows with 511 scheduled next-window prefetches under a
26,112-byte logical RAM budget. One selected expert produced a nonzero
output; the other produced zero for the installed checkpoint and layer.
See [selected expert execution](GGUF_EXPERT.md) for precise limitations.
These are research probes, not a whole-model decode or a physical overlap
measurement. The target GPU was used for the row placement check, whereas
the complete selected-expert arithmetic ran on CPU.

## K-quant CPU parity candidate — 2026-12-27

With a temporary original Q5_K/Q6_K CPU decoder candidate, a separate
installed ggml decoder checked real rows in the second GGUF checkpoint.
The nonzero Q5_K shared-expert down row matched 113 sampled basis weights
and a dense dot product; the nonzero Q6_K output row matched 125 sampled
basis weights and a dense dot product. No mismatch was observed under
relative and absolute tolerances of 1e-5 for basis weights and 1e-4 for
dense products. Additional zero rows matched but provide weak evidence.
This compares bounded rows on CPU, not a complete inference result. The
layer-0 selected-expert probe also executed both files through 512 windows
and 5,177,344 verified bytes; the second file's final routed output was zero.
Later read-only inspection found its full 184,549,376-byte layer-0 down
tensor contains only zero bytes. Its selected gate's IQ4_XS base scales
were zero in all 4,096 blocks; the up tensor had nonzero scales in 1,960
of its selected expert's 4,096 blocks. The file's provenance and conversion
path remain unverified.
The complete installed file's SHA-256 matches the publisher's digest
`ba3134879af7f6c163fd23aa24e6b691c4a7f8bc7c2c7e4cdb6db76656aa0e80`;
this rules out a local transfer mismatch against that published revision,
but it does not explain the publisher's zeroed quantization scales.

## Bounded router candidate — 2026-12-27

A temporary source candidate on the LLM host evaluated all 256 F32 router
rows of each of two installed checkpoints. It traversed 128 shared windows,
scheduled 127 next-window host prefetches, verified 4,194,304 selected
weight bytes and used a 65,536-byte logical RAM budget. An independent
direct F32-row calculation reproduced all 512 logits and top-two rankings:
IDs 69, 205 for the first file and 102, 69 for the second. Maximum absolute
differences were below 5e-15. This arithmetic ran on CPU; the GPU host was
used for access to the model files, not for router computation. No complete
MoE layer or generated token was validated.
The optional top-one diagnostic passed those selected IDs to complete
expert gate/up/down CPU subgraphs. It verified another 5,177,344 selected
weight bytes over 512 windows; the first file produced 2048 nonzero output
values, while the second produced zero on that input. This neither proves
general checkpoint corruption nor validates full model routing semantics.

## Verified selected-expert payload screen — 2026-12-27

The exact published source archive at `9b2db85922c74e21f8e16848cb2c833684db6926`
passed **275/275** unit tests on the GPU host through MGM. The hardware
milestone report returned **40%**, `production_ready=false`, **13/13** unscored
checks, two 256 KiB blocks transferred to and from GPU, and two real
tokenizers each matching 26/26 committed cases. Available VRAM at that
instant was 1,292,304,384 bytes; no model inference was performed on GPU.

`benchmarks.real_model_health` inspected the complete selected expert 102
in layer 0 of the second installed checkpoint. Its IQ4_XS gate had **0/4096**
nonzero base-scale blocks despite **536,576 nonzero raw bytes**. The up
matrix had **1960/4096** nonzero-scale blocks. Its Q5_K down matrix had
**0/4096** nonzero-scale blocks and **0 nonzero raw bytes**. The gate/up/down
scan verified 1,835,008 selected bytes in **30 windows**, each at most
65,472 bytes. The two all-zero dequantization paths are therefore
independent of a chosen input vector. This is a narrow diagnosis of one
expert, not a conclusion about every layer or the model's origin.

For a control, expert 69 in layer 0 of the first installed checkpoint had
nonzero scales in gate **18,944/32,768**, up **18,944/32,768** and down
**32,768/32,768** Q8_0 blocks. This screen alone does not establish a
numerical oracle or full-model health. It is an unscored gate and does not
raise the 40% milestone. See [screening limits](GGUF_HEALTH.md).

## Two-model preflight with a split checkpoint — 2026-12-27

The exact published source at `24ac84dd3c133c676e86d659276041c750aef996`
passed **278/278** unit tests locally and on the target GPU host through MGM.
The read-only capacity command indexed the first Qwen35 checkpoint as one
733-tensor file and the Qwen4 checkpoint as **one model with two shards and
912 tensors**. The reader also accepts a later shard without a duplicate
architecture value, as exercised by the synthetic fixture.

With a 4 GiB RAM reserve and a 256 MiB VRAM reserve, the measured usable
headroom was **45,723,951,104 RAM bytes** and **1,023,868,928 VRAM bytes**.
The supported exact tensor payloads of both checkpoints totalled
**60,315,105,280 bytes**, proving a **13,567,285,248-byte shortfall** for
simultaneous full residency at that instant. Another **13,864,439,808 bytes**
belonged to opaque quantization spans of the split checkpoint and were not
used to claim this lower-bound shortfall. Free memory changes over time.
The result does not imply that concurrent inference with bounded streaming
is impossible; such an executor has not yet been validated. No Qwen4
arithmetic, tokenizer parity or language generation was performed by this
metadata-only preflight. See [shard-aware limits](GGUF_SHARDS.md).

## Two-model post-attention residual CPU probe — 2026-12-27

The exact published source at `5c8768fd21524d67fddc6ef730c40e4c7d49a575`
passed **282/282** tests locally and on the GPU host through MGM. With
deterministic synthetic input vectors and an explicit epsilon of 1e-6,
`benchmarks.real_post_moe` evaluated one post-attention norm, top-one routed
and shared MoE phase, and residual add for each of the two installed Qwen35
files. It traversed **1,154** verified row windows, scheduled **1,150**
lookahead windows, verified **14,581,760** selected weight bytes and reported
**65,536 bytes** of peak logical staged weight RAM.

The first file's selected expert 69 produced 2,048 nonzero routed output
values. The second file's selected expert 120 produced zero routed values;
its normalized input and final residual output both contained 2,048 nonzero
values. A nonzero final vector therefore does not establish a healthy routed
expert. The probe did not compute the preceding attention/recurrent branch,
read token embeddings, generate tokens, use GPU inference kernels, or compare
the real residuals with an independent full-model oracle. Scheduled lookahead
is not a measured physical transfer speedup. See [phase limits](QWEN35_RESIDUAL.md).

## Two-model text-to-embedding CPU probe — 2026-12-27

The exact published source at `1dc500d93ad596d3fa3ff3397df657505e1c0bb8`
passed **286/286** tests locally and on the GPU host through MGM. The
hardware and both tokenizer gates still reported **40%**,
`production_ready=false`, with **16/16** unscored checks passed. The
read-only `benchmarks.real_embeddings` probe tokenized `Hello world` and
`Some code` separately with the two installed Qwen35 GGUF inventories,
obtaining two token IDs per file. It verified **6,528** selected row bytes
over two shared loading windows, each with rows from both files, under a
**3,264-byte logical staged-weight RAM budget**. Both files had 2,048-wide
embeddings. The first file's selected row reports included nonzero values;
the second file's two selected text-token rows decoded to all zeros.
No input text or full embedding vectors are reported by the CLI.

A separate read-only sample of token IDs 0, 1, 255, 10,000, 50,000, 100,000
and 200,000 verified another **22,848 selected bytes** under the same
3,264-byte bound. All seven sampled rows of the second file decoded to
2,048 zeros, whereas the first file's sampled rows each contained between
2,005 and 2,035 nonzero values. This is strong evidence that the sampled
embedding rows of the second installed checkpoint are unusable as model
inputs. It does **not** prove that every embedding row or every layer is zero.
The path uses CPU row decoding and has no independent full real-checkpoint
embedding oracle, attention/recurrent phase or generated tokens. See
[embedding limits](QWEN35_EMBEDDING.md).

## Two-model selected final logits CPU probe — 2026-12-27

The exact published source at `34c9ce7b4f676f813c09d52ed27eb68d0e0d9b9a`
passed **290/290** tests locally and on the GPU host through MGM. With
both real tokenizers and the hardware transfer, the published milestone
report stayed at **40%**, `production_ready=false`, with **17/17**
additional unscored checks passed. Using independent deterministic
synthetic final hidden vectors and an explicit
epsilon of 1e-6, `benchmarks.real_head` verified final RMSNorm weights and
three selected output rows per file (token IDs 0, 1, 1000). It traversed
**four** loading windows, including one normalization phase and three
two-model candidate windows. It verified **27,952 selected weight bytes**
under a **16,384-byte peak logical staged-weight RAM budget**.

The first installed file gave sampled logits approximately 1.439694,
5.014876 and 1.468661. All three sampled logits from the second file were
zero. This is a second narrow warning about that installed checkpoint,
alongside the separately observed zero embedding and selected expert paths.
It does not prove that every output row is zero. Only CPU arithmetic ran;
the probe has no genuine final hidden state, full-vocabulary scores,
independent real-checkpoint oracle or generated token. See
[final-head limits](QWEN35_HEAD.md).

## Two-model CUDA F32 arithmetic probe — 2026-12-28

The exact published source at `cd351c389ca21808b8b898500c45b0586696e2b3`
passed **293/293** tests locally and on the authorized RTX 2080 Ti host via
MGM. On the host, `nvcc` compiled the original F32 kernel from this archive.
The separate real-router probe held two verified layer-0 router rows (69
from the first file, 102 from the second) together in a **16,384-byte shared
logical RAM pool**. It CPU-decoded and converted each row to F32, then
submitted one row and a synthetic vector per independent CUDA stream.

The independent CPU sums were approximately **1.6253987700** and
**-0.2304277556**; the GPU results were **1.6253988743** and
**-0.2304278314**, absolute differences **1.04e-7** and **7.58e-8**.
Both selected router rows are nonzero. This does not overturn earlier zero
observations in other sampled tensors of the second checkpoint. No physical
stream overlap was measured. It is not a quantized GPU layer, a whole-model
RAM/VRAM migration, full inference, or token generation. See
[CUDA arithmetic limits](GPU_F32_PROBE.md).
The recomputed hardware plus two-tokenizer report stayed at **40/100**,
`production_ready=false`, with **18/18** narrow unscored checks passing.

## Direct Q8_0 and IQ4_XS GPU row arithmetic — 2026-12-28

The original CUDA source at implementation commit
`a8fa18571f55ffff09d46fed671151c4cf4b56d7` compiled locally on the
authorized RTX 2080 Ti host. **297/297** unit tests passed locally and there.
An initial real-file probe rejected the selected router row because its GGUF
type is F32. Metadata inspection showed that token embedding row 0 is Q8_0
in the first installed file and IQ4_XS in the separately downloaded official
checkpoint. The corrected probe selected those two rows explicitly and
verified **3,264 original weight bytes** under a **3,264-byte shared logical
RAM limit** while both model leases were active.

The kernel read both raw quantized formats on GPU in separate streams, without
host dequantization of its input weights. Six one-hot checks exercised signed
Q8 values and both IQ4 nibble planes. On the real files the CPU/GPU pairs
were **0.1909885309 / 0.1909885705** and
**-0.1691365236 / -0.1691364944**, absolute differences **3.96e-8** and
**2.92e-8**. Both selected rows had nonzero decoded weights. The exact
alternative file SHA-256 matched
`1d45a7093b28d834ec54728eea0c7a3f231b204406f2d5ac13a90f2d17373a37`.
One sampled layer-0 expert (69) had nonzero scale units in all three
gate/up/down parts. This does not certify every tensor or a full model.
The separate bounded CPU post-attention probe selected expert 120 in the
alternative file and returned **2,048 nonzero routed values** from synthetic
input, versus zero routed values observed earlier at the same probe scope
with the old second file. It traversed 1,154 verified windows across both
files. This is a useful candidate check, not an independent full-model
numerical oracle.

With the first and alternative files, the real two-tokenizer fixture matched
**26/26 cases for each**, and the hardware report remained **40/100**,
`production_ready=false`, with **19/19** additional checks. GPU allocations
are still separate from the task placement ledger, no physical stream
overlap was measured, and the probe did not generate tokens. No active model
or service was switched. See [quantized probe limits](GPU_QUANTIZED_PROBE.md).

## Two model rows retained in the shared GPU ledger — 2026-12-28

The exact implementation source at
`9e22420c99e5e5bdff4b86e6c45381207e445046` passed **299/299** unit
tests locally and on the authorized RTX 2080 Ti host via MGM. The original
quantized CUDA library compiled on that host. Its previous one-call Q8_0 and
IQ4_XS hardware probe still passed six synthetic basis checks and the
two-real-row CPU comparison.

The new resident-row command verified embedding row 0 from two distinct
files. Both rows remained leased together in the shared `ModelPool` with
**3,264 bytes charged to RAM and 3,264 bytes charged to VRAM**. Exactly
**two uploads** created separate GPU handles. Two successive calculations
used those same handles without re-uploading the weights; every result
agreed with its CPU GGUF reference. Absolute differences across the four
model/call pairs were **3.96e-8**, **1.82e-9**, **7.18e-9** and
**3.84e-9**. The pool then freed both handles and the adapter reported
zero allocated row bytes.

This verifies selected-row GPU lifetime and logical budget accounting,
not whole-model placement or concurrent token generation. Temporary vectors
and outputs still allocate outside the row-weight ledger, physical overlap
was not measured and no model was made active. See
[resident-row limits](GPU_RESIDENT_ROWS.md).
The recomputed hardware plus two-tokenizer report stayed at **40/100**,
`production_ready=false`, with **20/20** additional unscored checks.

## Task-aware RAM/GPU selected-row switch — 2026-12-28

The exact source at `92bf293292000435b45fc7a96fe266deb1a6f14e`
passed **300/300** tests locally and on the RTX 2080 Ti host via MGM.
The freshly compiled CUDA library passed both the prior two-GPU-row
probe and a new priority switch with the same two verified GGUF files.
The new path accepts one GPU-resident row when the shared GPU budget cannot
hold both. With **3,264 selected bytes in RAM** and a **2,176-byte VRAM
row budget**, the first request put model A's 2,176-byte Q8_0 row in VRAM
and left model B's 1,088-byte IQ4_XS row RAM-only. After that lease ended,
the reversed demand put model B in VRAM and left model A RAM-only.

The hot model's CPU/GPU values were **0.1909885309 / 0.1909885705** in
the first phase and **0.1503827143 / 0.1503827125** in the second, with
absolute differences **3.96e-8** and **1.82e-9**. Each cold row remained
CPU-readable and finite. The device reported **two uploads**, one per hot
row, and no retained row allocations after the pool closed. This shows a
task-driven row placement change between request leases. It does not
move an actively pinned model, stream full weights, measure transfer
latency/overlap, run a whole LLM or generate tokens.
The recomputed hardware plus two-tokenizer report stayed at **40/100**,
`production_ready=false`, with **20/20** unscored checks.

## Two-model selected expert gate windows — 2026-12-28

The exact source at `fc4012c1e47ef1934b0f235208f79bc18eb9f450`
passed **304/304** tests locally and on the authorized RTX 2080 Ti host
through MGM. The original CUDA source compiled on that host. A read-only
probe selected layer-0 expert 69 from the Q8_0 file and expert 120 from a
distinct IQ4_XS file. Both supplied hidden vectors were deterministic F32
data. Rows 41–44 for each model were verified and leased together. The
shared pool charged **13,056 bytes of weights to RAM and 13,056 to VRAM**;
the device made eight uploads to eight independent retained handles. Two
calculations used the same handles. Model A's four partial gate outputs
were approximately `[-0.1987, -0.1121, 0.3848, 0.0000]`, model B's
`[-0.2234, -0.3193, -0.3317, 0.0766]`. The largest absolute difference
against the CPU GGUF reference was **2.81e-8**. All handles were freed.

The initial rows 0–3 of expert 120 gave zero gate outputs, despite nonzero
base scales, because their encoded subscales cancelled them. The selected
later window establishes nonzero output for both files in this bounded
operator; it does not qualify every expert or the complete checkpoint.
The hardware and two-file tokenizer report remains **40/100**,
`production_ready=false`, with **21/21** additional unscored checks and
**26/26** tokenizer cases per file. No tokens were generated, no physical
stream overlap was measured, and the active model was not switched.
