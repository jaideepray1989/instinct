# How can long reinforcement learning rollouts stay fast as the KV cache fills?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Small language models (SLM)](README.md) · Original archive · `p10-rollout-kv-pressure`

## Problem

Rollouts for RL on a 1.7B model run with up to 256 concurrent sequences per GPU and long responses. A sparse-attention self-drafting scheme already speeds up decoding to 5,895 tokens/s per GPU, but verification needs the complete KV cache of every sequence. As responses grow, the KV cache no longer fits in GPU memory; the engine then evicts sequences and later recomputes their KV. Host memory is plentiful.

**Objective** · Raise rollout tokens/s.

### Constraints

- The sampled distribution must not change.
- Same GPU.

## Measured results

Adjusting concurrency to cache pressure and moving overflow to host memory raised throughput by 7.9% over recomputing evicted entries at a fixed limit of 256 sequences.

- **Metric** · tokens/s/GPU
- **Comparison** · Head-to-head comparison
- **Effect** · % throughput against recompute at concurrency 256

| ID | Intervention | Effect |
|---|---|---:|
| A | Lower the fixed concurrency limit | -3.3 |
| B | **Adapt concurrency to KV pressure** · Winner | **+7.9** |
| C | Offload evicted KV to host memory | +2 |

**Limits** · Read from version 2 (3 Nov 2026).

## Interventions

### A. Lower the fixed concurrency limit

Set a smaller static batch or concurrency cap so the cache always fits.

-3.3% at 160 sequences, -8.2% at 128.

### B. Adapt concurrency to KV pressure

Adjust the number of admitted sequences on the fly from observed KV-cache pressure (AIMD, admission control), offloading any overflow.

### C. Offload evicted KV to host memory

Swap the KV of evicted sequences to CPU memory and bring it back instead of recomputing it, at the same concurrency.

<details>
<summary>Evidence excerpts from the archive</summary>

- `AIMD scheduler 6,362.1`
- `Offload-256 6,014.9`
- `Offload-128 5,411.8`
- `Recompute-256 5,894.9`

</details>

## Sources

- [S3R: Fast and Faithful RL Rollouts via Self-Sparse Speculative Decoding](https://arxiv.org/abs/2610.13202) · 2026-10
  - Table 2(a)
- [Case prompt](../../../archive/original/data/cases.jsonl#L64) · [Answer key](../../../archive/original/data/answers.jsonl#L64)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← p07-nanogpt-speedrun](p07-nanogpt-speedrun.md) · [All cases](../../README.md) · [p11-activation-swapping →](p11-activation-swapping.md)
