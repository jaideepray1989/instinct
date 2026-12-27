# How can GPT-2 XL train faster with half the memory needed for activations?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Small language models (SLM)](README.md) · Original archive · `p11-activation-swapping`

## Problem

GPT-2 XL trains on an A100 where only half of the activation memory it needs is available. The current policy copies saved activations to host memory during the forward pass, brings them back in the backward pass, and synchronises copies and compute at every layer boundary. Training runs at 62% of the speed of a GPU with unlimited memory. The host link is PCIe 4.0, and cheap elementwise outputs and expensive matrix-multiply outputs are treated alike.

**Objective** · Recover as much of the lost throughput as possible.

### Constraints

- Same model, batch size and memory budget.

## Measured results

In simulation, restoring per-layer waits for activation transfers cut throughput from 97.6% with the full system to 62.2% of the unlimited-memory rate, a loss of 35.4 percentage points.

- **Metric** · % of unlimited-memory throughput
- **Comparison** · Leave-one-out ablation
- **Effect** · points of ideal throughput lost when the idea is removed

| ID | Intervention | Effect |
|---|---|---:|
| A | **Remove per-layer synchronisation from the copies** · Winner | **+35.4** |
| B | Combine swapping with recomputation | +4.1 |
| C | Choose tensors by recompute cost | +1 |

**Limits** · Simulation study: a discrete-event simulator, not a hardware measurement.

## Interventions

### A. Remove per-layer synchronisation from the copies

Run copies on separate streams, asynchronously and with early prefetch, waiting only where a tensor is actually needed.

### B. Combine swapping with recomputation

Swap only what the link can absorb without stalling and recompute the rest.

### C. Choose tensors by recompute cost

Swap the tensors that are expensive to recompute per byte and recompute the cheap ones, instead of ranking by age or reuse distance.

<details>
<summary>Evidence excerpts from the archive</summary>

- `GPT-2 XL 50% 97.6 96.6 93.5 62.2`
- `loses 32–37 points`

</details>

## Sources

- [SlackSwap: Bandwidth-Aware Activation Swapping and Recomputation for Memory-Efficient DNN Training](https://arxiv.org/abs/2610.13003) · 2026-10-09
  - Table 3, GPT-2 XL at 50%
- [Case prompt](../../../archive/original/data/cases.jsonl#L65) · [Answer key](../../../archive/original/data/answers.jsonl#L65)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← p10-rollout-kv-pressure](p10-rollout-kv-pressure.md) · [All cases](../../README.md) · [slm-p01 →](slm-p01.md)
