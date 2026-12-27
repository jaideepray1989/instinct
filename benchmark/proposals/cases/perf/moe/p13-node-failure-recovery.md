# How can a 256-GPU training job resume sooner after a node fails?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Mixture of experts (MoE)](README.md) · Original archive · `p13-node-failure-recovery`

## Problem

A 256-GPU MoE pretraining job loses a node. From the moment the failure is fenced off until the first completed training step takes well over ten minutes. Today a replacement pod is started from scratch (image, Python, device runtime, communicators), the job reads its last distributed checkpoint back from shared storage, and graphs and JIT kernels are rebuilt as the first steps run. You may reserve 16 spare GPUs and use host memory freely.

**Objective** · Shorten the time from failure to the first training step.

### Constraints

- Exact continuation of training.

## Measured results

Without shared caches of compiled graphs and kernels, recovery to the first completed training step took 715 seconds, 459 seconds longer than the full system’s 256 seconds.

- **Metric** · seconds to first step
- **Comparison** · Leave-one-out ablation
- **Effect** · seconds added when the mechanism is removed from the full system

| ID | Intervention | Effect |
|---|---|---:|
| A | **Persist compiled graphs and kernels across restarts** · Winner | **+459** |
| B | Warm spare nodes | +121 |
| C | Restore from in-memory peer snapshots | +66 |

**Limits** · The full system needs 256 s.

## Interventions

### A. Persist compiled graphs and kernels across restarts

Keep a compiler or JIT-kernel cache on shared storage and reuse it after a restart.

### B. Warm spare nodes

Hold prewarmed standby nodes with runtime and communicators ready to swap in.

### C. Restore from in-memory peer snapshots

Snapshot state to host memory and peers and restore from there instead of from disk.

<details>
<summary>Evidence excerpts from the archive</summary>

- `715 s (+459 s)`
- `377 s (+121 s)`
- `322 s (+66 s)`

</details>

## Sources

- [DModel: Scheduling Communication-Computation Overlap for Hybrid-Parallel Foundation Model Training](https://arxiv.org/abs/2612.15224) · 2026-12-09
  - Table 4, fail-stop ablations
- [Case prompt](../../../archive/original/data/cases.jsonl#L67) · [Answer key](../../../archive/original/data/answers.jsonl#L67)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← p09-moe-offload-one-gpu](p09-moe-offload-one-gpu.md) · [All cases](../../README.md) · [p15-all-reduce-suspect →](p15-all-reduce-suspect.md)
