# Where can a generative recommender save time in a GRPO step?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Generative retrieval and recommendation (GR)](README.md) · Original archive · `p08-recommender-grpo-step`

## Problem

A 0.6B generative recommender is trained with GRPO using veRL and vLLM on one node with eight H100s. Each prompt is about 800 tokens of viewing history. For each prompt the model generates 32 candidate ids of three tokens by a three-round beam search, and GRPO compares the 32. A step takes 53.4 s: 20.4 s generating and 29.5 s scoring and updating with a micro-batch of 32 sequences. The 128 prompts of a step turn into 8,320 small generation requests. Ray manages the cluster, which has GPU worker nodes and an eight-CPU head pod. Profiling shows the GPUs are not limited by compute.

**Objective** · Cut the time per RL step.

### Constraints

- Same GPUs.
- Same training objective and candidates.

## Measured results

Sharing each prompt across 32 candidates during scoring and updates, together with an eightfold larger micro-batch, cut that phase from 29.5 to 5.8 seconds, saving 23.7 seconds per step.

- **Metric** · seconds per step
- **Comparison** · Head-to-head comparison
- **Effect** · seconds saved per step

| ID | Intervention | Effect |
|---|---|---:|
| A | **Compute the shared prompt once per group in training** · Winner | **+23.7** |
| B | Separate GPU pools for generation and training | Worsened, size unavailable |
| C | Keep generation workers off the CPU-starved head node | +9.3 |

**Limits** · The training fix was measured together with an eight-times larger micro-batch.

## Interventions

### A. Compute the shared prompt once per group in training

Encode the prompt once and share it across the 32 candidates in the scoring/update phase (prefix grouping or shared-prefix attention), optionally with a larger micro-batch.

### B. Separate GPU pools for generation and training

Disaggregate rollout and training onto different GPUs and run them asynchronously.

Early single-node tests showed lower per-GPU efficiency.

### C. Keep generation workers off the CPU-starved head node

Fix worker or load-balancer placement or CPU allocation in Ray so rollout is not limited by the head pod's CPUs.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Prefix caching in the generation engine only.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `they reduced the training phase by 5.1x (29.5s to 5.8s) and generation by nearly half (20.4s to 11.1s)`
- `separate rollout and training pools`

</details>

## Sources

- [Same GPUs, 2.7x faster: How Snap accelerated recommendation RL with GKE](https://cloud.google.com/blog/products/media-entertainment/same-gpus-27x-faster-how-snap-accelerated-recommendation-rl-with-gke) · 2026-12-15
  - Same-day paired results
- [Case prompt](../../../archive/original/data/cases.jsonl#L62) · [Answer key](../../../archive/original/data/answers.jsonl#L62)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← slm-p13](../slm/slm-p13.md) · [All cases](../../README.md) · [p14-constrained-beam-serving →](p14-constrained-beam-serving.md)
