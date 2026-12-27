# What speeds up PyTorch compilation for a recommender with a cold cache?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Recommender systems](README.md) · Original archive · `p17-compile-time`

## Problem

A large recommendation model spends 2,050 s in PyTorch 2 compilation before its first productive step on 32 H100s with a cold cache. Sparse features give many tensors sizes that change from batch to batch, and the team keeps adding hand-written Triton kernels, each with a set of candidate configurations. Compiled steady-state speed is good and must stay that way.

**Objective** · Cut compile time on a cold cache.

### Constraints

- No loss of steady-state training throughput.
- The model itself does not change.

## Measured results

Pruning the Triton tuning search cut cold compilation by 1,021 seconds on the scaled-down model, from 1,721 to 700 seconds after earlier changes to shape handling and tracing.

- **Metric** · compile time (s)
- **Comparison** · Successive changes in a pipeline
- **Effect** · seconds saved over the previous rung

| ID | Intervention | Effect |
|---|---|---:|
| A | Make cache keys deterministic | +158 |
| B | Portable compile-cache bundle | +288 |
| C | Declare dynamic shapes | +106 |
| D | Skip tracing selected modules | +223 |
| E | **Prune kernel autotuning** · Winner | **+1,021** |

**Limits** · Cumulative order; a scaled-down model with controlled cache state.

## Interventions

### A. Make cache keys deterministic

Fix non-deterministic hashes or symbols that cause cache misses.

### B. Portable compile-cache bundle

Package compile, kernel and autotuning caches into an archive that later attempts restore.

### C. Declare dynamic shapes

Mark varying dimensions as dynamic, or pad/bucket them, so that new sizes do not trigger recompilation.

### D. Skip tracing selected modules

Stop Dynamo from tracing into modules that cause graph breaks or guard overhead.

### E. Prune kernel autotuning

Commit known-good Triton configurations or shrink the autotuning search instead of benchmarking every candidate at start-up.

<details>
<summary>Evidence excerpts from the archive</summary>

- `+ Dynamic-shape marking 1,944`
- `+ Skip selected built-in module tracing 1,721`
- `+ Autotune configuration pruning 700`
- `+ Mega-Cache 254`

</details>

## Sources

- [Optimizing Effective Training Time for Large-Scale Recommendation Systems](https://arxiv.org/abs/2610.02057) · 2026-10-01
  - Table III
- [Case prompt](../../../archive/original/data/cases.jsonl#L71) · [Answer key](../../../archive/original/data/answers.jsonl#L71)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← p02-rec-training-sparse-path](p02-rec-training-sparse-path.md) · [All cases](../../README.md) · [oss-p001 →](../runtime/oss-p001.md)
