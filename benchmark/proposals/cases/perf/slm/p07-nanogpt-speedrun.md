# How can NanoGPT reach its target validation loss faster on eight H100 GPUs?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Small language models (SLM)](README.md) · Original archive · `p07-nanogpt-speedrun`

## Problem

The NanoGPT speedrun rules: train a GPT-2-small-class model on FineWeb on eight H100s until validation cross-entropy, over the full 50,304-token vocabulary, averages at most 3.28. The current record takes 73.9 s. It already uses a Muon-family optimizer, FlashAttention-3 and custom compiled kernels, with an ordinary full-vocabulary softmax in training. Validation must not change, but the training loss, architecture, precision, optimizer and kernels may.

**Objective** · Pick the single change that removes the most wall-clock time to the target loss.

### Constraints

- Same hardware and dataset.
- Both faster steps and fewer steps count.

## Measured results

By removing one change at a time and adjusting for loss differences, the team attributed 8.4 of the 34 seconds saved to the combination of sampled softmax, prefix cross-entropy and a fused kernel.

- **Metric** · seconds to target
- **Comparison** · Leave-one-out ablation
- **Effect** · seconds of the 34.0 s improvement attributed to the change

| ID | Intervention | Effect |
|---|---|---:|
| A | Large n-gram embedding table | +7.05 |
| B | New optimizer update rule | +0.33 |
| C | Capture the training step in CUDA graphs | +2.99 |
| D | Cheaper attention layers | +3.82 |
| E | Learned dense residual connections | +0.48 |
| F | Weight averaging and end-of-run annealing | +3.82 |
| G | Sparse gradient exchange for embeddings | +1.13 |
| H | Faster data loader | +0.07 |
| I | **Sampled softmax for the training loss** · Winner | **+8.4** |
| J | FP8 across the network | +4.96 |

**Limits** · Time and loss are combined at the source's implied exchange rate of 164 ms per millinat. Most rows are two runs.

## Interventions

### A. Large n-gram embedding table

Add a hashed bigram or n-gram embedding table that gives cheap statistics to the model.

### B. New optimizer update rule

Replace the Muon-family update with a different or higher-order rule.

### C. Capture the training step in CUDA graphs

Record forward/backward in CUDA graphs to remove launch overhead.

### D. Cheaper attention layers

Reduce attention cost: narrower or mixed-width heads, windowing, packed kernels.

### E. Learned dense residual connections

Add dynamic or learned skip connections between layers.

### F. Weight averaging and end-of-run annealing

Average weights (EMA or tail averaging) or change the final annealing phase to reach the target with fewer steps.

### G. Sparse gradient exchange for embeddings

Exchange only touched embedding rows between GPUs.

### H. Faster data loader

Load and tokenise shards faster or in parallel.

### I. Sampled softmax for the training loss

Compute the training loss on a sampled or reduced set of vocabulary entries instead of the full softmax.

### J. FP8 across the network

Use FP8 for MLP and output-head matrix multiplies.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **I** · Changing the validation loss, or only fusing the full-softmax kernel.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `CE stack (sampled softmax + prefix-CE + fused kernel) +8.80 -2.4 2 +8.40`
- `n-gram table (84.6M hashed, sparse) +1.19 +35.8 2 +7.05`
- `fp8 extension (MLP+lm_head cache) +5.02 -0.4 2 +4.96`
- `openpack loader +0.07 +0.0 2 +0.07`

</details>

## Sources

- [modded-nanogpt record: ANVIL2 (2026-08-30)](https://github.com/KellerJordan/modded-nanogpt/tree/master/records/track_1_short/2026-08-30_ANVIL2) · 2026-08-31
  - Per-mechanism ablation table
- [Case prompt](../../../archive/original/data/cases.jsonl#L61) · [Answer key](../../../archive/original/data/answers.jsonl#L61)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← p03-cpu-speculative-decoding](p03-cpu-speculative-decoding.md) · [All cases](../../README.md) · [p10-rollout-kv-pressure →](p10-rollout-kv-pressure.md)
