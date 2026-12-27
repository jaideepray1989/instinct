# How can a video ranker cut training time with embeddings on parameter servers?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Recommender systems](README.md) · Original archive · `p02-rec-training-sparse-path`

## Problem

A video platform's ranking model has 1B dense and 100B sparse parameters, with embeddings on dedicated parameter servers. On eight GPUs at batch size 2,048 a step takes 451 ms: sparse forward 44 ms, other forward 114 ms, sparse backward 28 ms, other backward 223 ms, everything else 43 ms. The dense path is already hand-tuned and compiled. The sparse path is a long list of per-table lookups, exchanges and post-processing operators that run in program order.

**Objective** · Cut step time.

### Constraints

- No change to the model, the data or the parameter servers.
- Results must stay equivalent.

## Measured results

Removing the overlap of embedding lookups and communication with dense computation increased step time by 12.7% versus the full plan, to 426 ms.

- **Metric** · step time (ms)
- **Comparison** · Leave-one-out ablation
- **Effect** · % step-time increase when the strategy is removed from the full plan

| ID | Intervention | Effect |
|---|---|---:|
| A | Generate fused code for per-table operators | +2.9 |
| B | Aggregate the per-table exchanges | +1.3 |
| C | Run independent sparse subgraphs in parallel | +1.1 |
| D | **Start sparse work early and hide it behind dense compute** · Winner | **+12.7** |

**Limits** · Three to four step observations per configuration.

## Interventions

### A. Generate fused code for per-table operators

Merge the per-table sparse operators into generated, batched or fused kernels.

### B. Aggregate the per-table exchanges

Combine many small embedding exchanges or RPCs into fewer large ones.

### C. Run independent sparse subgraphs in parallel

Execute independent per-table work concurrently on threads or streams.

### D. Start sparse work early and hide it behind dense compute

Schedule embedding lookups and communication asynchronously, as early as dependencies allow, so they overlap with dense computation.

<details>
<summary>Evidence excerpts from the archive</summary>

- `Without latency hiding 3 426 12.7%`
- `Without code generation 4 389 2.9%`
- `Without aggregation 4 383 1.3%`

</details>

## Sources

- [SparseLift: Automatically Optimizing Opaque Sparse Paths in Industrial-Scale Recommendation Model Training](https://arxiv.org/abs/2611.01702) · 2026-11-01
  - Table 9 and the stage breakdown
- [Case prompt](../../../archive/original/data/cases.jsonl#L56) · [Answer key](../../../archive/original/data/answers.jsonl#L56)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← p01-rec-training-sparse-frontend](p01-rec-training-sparse-frontend.md) · [All cases](../../README.md) · [p17-compile-time →](p17-compile-time.md)
