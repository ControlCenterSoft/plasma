# Task-specific staging across models

`plan_tasks` takes independent, nonnegative demand estimates for each block
used by a task. It combines repeated demand for the same block across tasks,
counts its RAM bytes once, and rejects a batch that cannot hold all required
blocks in RAM. The GPU plan first gives each model its hottest block if all
models' first blocks fit together. Remaining capacity goes to blocks with
the highest estimated heat per byte. If even one block per model cannot fit,
the highest benefit per byte wins. Ties are deterministic.

`prepare_tasks` submits file reads in interleaved model order without waiting
for one model to finish before starting another. `Preparation.wait()` waits
for verified copies and tries to promote the preferred blocks to the device.
It returns both the desired and the actual GPU placement. Existing leases can
prevent eviction; the task then stays in RAM and the result says so.

```python
from plasma.task_placement import Demand, Task, prepare_tasks

# The model blocks are verified metadata from a trusted manifest; pool is a
# configured ModelPool with a device adapter or a RAM-only budget.
preparation = prepare_tasks(pool, [
    Task("chat-request", "chat", (Demand(chat_block, 10.0),)),
    Task("code-request", "code", (Demand(code_block, 8.0),)),
])
result = preparation.wait()
with pool.lease("chat", chat_block.name) as resident:
    use_bytes(resident.data)
```

The code above illustrates the interface: `chat_block`, `code_block` and
`use_bytes` come from the caller. A heat estimate is a relative planning
input, not a validated prediction of runtime speed. The result is a momentary
snapshot; clients must acquire leases before using any device handle. This
stage does not guarantee atomic admission when other callers concurrently
change the pool. It does not execute CUDA kernels or any model's forward pass.

Next acceptance work: a genuine model reader and tokenizer; pinned admission
for complete request lifetimes; measured CUDA uploads and decode parity of
two distinct real LLMs under a shared RAM and VRAM budget.
