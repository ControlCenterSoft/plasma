# Exclusive RAM and GPU placement for several models

The ordinary `use_tasks` path keeps a RAM copy of every block, even when it
also uploads one to the device. `use_tiered_tasks` offers a separate mode:
task heat and per-model fairness select device blocks, while the remaining
blocks stay in RAM. After integrity verification and upload, it releases the
RAM copy of each device block. A device-only lease exposes a handle and
`data=None`. The device handle stays pinned for the whole request.

`plan_tiered_tasks` rejects plans when the RAM-only blocks do not fit RAM or
the device blocks do not fit the GPU budget. Without `chunk_bytes`, each
device block must fit the RAM transfer buffer. With `chunk_bytes`, oversized
device blocks use [bounded streaming](CHUNKED_DEVICE.md), and blocks that
cannot fit RAM are selected for the GPU before task heat is considered.
When RAM pressure requires moving additional blocks, the planner first tries
the inexpensive largest-first choice. If it gets stuck, it searches reachable
GPU byte totals for a feasible subset. For example, blocks of 7, 5 and 5
bytes fit RAM=7 and GPU=10 only by moving both 5-byte blocks; largest-first
alone incorrectly rejects them. The fallback considers at most 65,536
distinct totals and 2,000,000 state visits; if it reaches either bound
before finding a placement it
reports a search-limit error, which is not proof the batch cannot fit.
Planning happens before staging, so this fallback holds no device memory.
Mandatory RAM relief now considers the task's preferred GPU blocks before
breaking ties by block size. With one GPU slot for two equal-sized model
blocks, a change in task heat can exchange which model occupies GPU, while
the other remains in RAM. The exact subset fallback still handles cases
where choosing the preferred block first would not fit the required bytes.
Normal upload groups use as many
parallel reads as fit that RAM buffer; groups proceed in sequence when RAM is
smaller. On a failed transfer or digest check, the pool releases reservations
and no corrupted block is exposed. Device-only entries are removed entirely
if their GPU allocation is evicted; no entry is left without either tier.
Successfully loaded blocks may remain cached after a different block fails;
the failed block's reservations are released.

When every selected GPU block exceeds RAM and the planned host blocks leave
at least one transfer byte per device worker in currently free RAM, the
host-only reads begin while GPU blocks stream. The host allocations stay
pinned, so their bytes cannot be evicted for device transfer. If no headroom
remains, GPU streaming finishes
first and host reads start afterward. A simulated-device test synchronizes
the first host read with the first GPU write; another verifies that the
sequential path is used when RAM is full or held by another lease. A failing
host digest never reaches the caller, even if a device block finished loading.

For ordinary GPU blocks, host-only reads now begin alongside device-bound
reads when the host allocation plus at least one full temporary GPU block
fits currently free RAM. Device groups then use the remaining RAM budget;
when it does not fit, the sequential path remains in use. A barrier test
checks that ordinary host and device file reads actually overlap. This is
parallel host I/O, not asynchronous CUDA transfer.

The tests cover two models with two 4-byte blocks and only 4 bytes of RAM:
both handles remain on an 8-byte simulated device and RAM is free for other
work. A second test synchronizes two file reads to confirm they overlap when
RAM can hold both transfer buffers. A third tests a three-model hybrid with
two blocks on the simulated device and one in RAM. An independent exhaustive
subset oracle covers 3-block layouts across small RAM and GPU budgets.

New admissions now wait while a tiered request completes its staging phases
and pins all required blocks. The admission lock is released before model
use, so unrelated requests can continue with free RAM or GPU capacity.
The lock does not cancel earlier in-flight reservations. Set
`wait_timeout` on `use_tiered_tasks` to wait for active leases to release
capacity, then retry the verified placement. The default `0.0` retains
immediate failure. A positive timeout expires with `TimeoutError`; corrupted
files and device failures are never retried as capacity problems. Waiting
does not guarantee FIFO fairness or promise that a released device will fit
the next request.

These planner tests use **logical budget accounting with a simulated adapter**.
Separate bounded transfer and readback tests have run on the target GPU; see
[hardware validation](HARDWARE_VALIDATION.md). They do not prove large-model
residency or actual GPU inference. The CUDA adapter is synchronous, and no
GPU inference kernel exists to
consume device-only weights. FIFO scheduling, cancellation and true
asynchronous CUDA copies are open work. The CPU
reference requires RAM bytes and therefore uses the original `use_tasks`
mode. A 15-point measured device
backend milestone and the 15-point real two-model inference milestone remain
unpassed.

On an authorized GPU host with two different GGUF checkpoints, the optional
`python -m benchmarks.real_gguf_rows first.gguf tensor-a second.gguf tensor-b
--hardware --tier-switch` probe selects one bounded row from each model. It
keeps both rows resident under a RAM budget of one larger row and a GPU budget
of one larger row, then reverses the hot task. GPU bytes are downloaded and
checked against the selected span's digest and a one-coefficient CPU oracle.
This is a row-level placement check; the full checkpoints are never loaded
into VRAM by this probe.
