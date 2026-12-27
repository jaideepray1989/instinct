# What speeds up ad model training with 519 embedding tables on eight GPUs?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Recommender systems](README.md) · Original archive · `p01-rec-training-sparse-frontend`

## Problem

An ads ranking model with 879 input features and 519 embedding tables trains on one server with eight H20 GPUs. Throughput is 385 instances/s per GPU and a step takes 3.1 s. The embedding tables are spread over the GPUs, and in every step each GPU sends its own lookup requests to the others. Each step also runs about 1,350 small feature-preprocessing operator calls, and data preparation, embedding lookup and dense compute run one after another. The dense network is ordinary. Nothing in the sparse path has been optimised yet.

**Objective** · Raise training throughput.

### Constraints

- Same model, features, batch size and hardware.
- No change in training quality.

## Measured results

Combining duplicate embedding requests and distributing rows by hash raised throughput by 85.9% in the first step, from 385.19 to 716.26 examples per second per GPU.

- **Metric** · instances/s per GPU
- **Comparison** · Successive changes in a pipeline
- **Effect** · % throughput over the previous rung

| ID | Intervention | Effect |
|---|---|---:|
| A | Overlap the pipeline stages | +7.1 |
| B | **Deduplicate embedding requests and balance shards** · Winner | **+85.9** |
| C | Fuse preprocessing operators and vectorise lookups | +18.4 |

**Limits** · The source groups request merging with hash sharding, and fusion with vectorised access. Gains depend on the order in which they were added.

## Interventions

### A. Overlap the pipeline stages

Prefetch and pipeline data preparation and embedding lookup so they overlap with dense compute.

### B. Deduplicate embedding requests and balance shards

Merge or deduplicate repeated ids across GPUs before lookup and/or re-shard embedding rows (e.g. by hash) so request traffic and load shrink.

### C. Fuse preprocessing operators and vectorise lookups

Batch or fuse the many per-feature preprocessing calls and vectorise embedding access.

<details>
<summary>Evidence excerpts from the archive</summary>

- `raise throughput from 385.19 to 716.26 IPS`
- `further increase throughput to 848.37 IPS`
- `raises throughput by 7.1%, reaching 908.76 IPS`

</details>

## Sources

- [RecIS: Unifying Sparse and Dense Computation for Efficient Recommendation Training](https://arxiv.org/abs/2610.41457) · 2026-10-30
  - Section 4.4, Figure 7
- [Case prompt](../../../archive/original/data/cases.jsonl#L55) · [Answer key](../../../archive/original/data/answers.jsonl#L55)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← p18-agent-serving-disaggregated](../moe/p18-agent-serving-disaggregated.md) · [All cases](../../README.md) · [p02-rec-training-sparse-path →](p02-rec-training-sparse-path.md)
