# How should a router choose four of 32 experts to lower next-token loss?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-q08`

## Problem

You are training a roughly 140M-weight decoder with one dense opening block and 32 small feed-forward experts in each later block. Each token selects four experts. The current router ranks sigmoid scores with a per-expert load correction, then normalizes the four selected scores before combining their outputs.

**Objective** · Lower the held-out next-token loss on web text at the end of the short pretraining run.

### Constraints

- Keep four routed experts active per token, with the same expert bank and no always-on expert in the routed blocks.
- Keep the backbone, training corpus and number of optimizer steps unchanged. Make one change to the router rather than widening the model or changing the optimizer.

## Measured results

Using the four selected experts’ raw sigmoid weights instead of rescaling them to sum to one reduced FineWeb validation loss from 3.6688 to 3.6542 nats after 3,000 steps.

- **Metric** · FineWeb next-token validation loss at 3,000 steps (nats)
- **Comparison** · Head-to-head comparison
- **Effect** · nats of validation loss reduced from the top-4 control

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | Top-4 sigmoid routing over 32 experts, with selection bias and selected-score renormalization | 3.6688 | — |
| A | Softmax instead of sigmoid expert scores | 3.6677 | +0.0011 |
| B | Replace the selection-bias balancing mechanism with classic auxiliary balancing | 3.7048 | -0.036 |
| C | **Keep the raw selected sigmoid weights** · Winner | 3.6542 | **+0.0146** |

**Limits** · The active estimate assumes the preset dimensions and counting convention, not a published ablation-row count. The study also found a lower loss at top-8, which increases active computation and is outside this fixed-top-4 decision. No repeated seeds are reported for these selected arms, and the authors treat the softmax/sigmoid difference as negligible; the winner is the lowest reported loss within this constraint.

## Interventions

### A. Softmax instead of sigmoid expert scores

Change the MoE gate that produces expert scores from sigmoid to softmax, retaining the four-of-32 selection budget and otherwise the baseline routing setup.

*Source row* · Table 3, softmax, Val loss.

### B. Replace the selection-bias balancing mechanism with classic auxiliary balancing

Remove the load-driven per-expert bias from top-4 selection and use a conventional differentiable MoE load-balancing loss in its place.

*Source row* · Table 3, aux_loss, Val loss.

### C. Keep the raw selected sigmoid weights

Retain sigmoid top-4 selection with its load bias, but weight the four chosen expert outputs with their raw unbiased sigmoid scores rather than dividing by their sum.

*Source row* · Table 3, no_renorm, Val loss.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Apply softmax to the language-model output or attention scores, or merely stop renormalizing the retained sigmoid scores.
- **B** · Retain the selection bias and merely add or retune a loss, or remove only the router z-loss.
- **C** · Switch the gate nonlinearity, remove the load-driven selection bias, apply bias to the output weights, or increase the number of experts invoked.

</details>

## Study details

- Table 3 reports validation loss 3.6688 for the top-4 control, 3.6677 for a softmax gate, 3.7048 for classic auxiliary balancing in place of the selection bias, and 3.6542 for omitting selected-score renormalization. These are separate one-change runs, not a cumulative recipe.
- The paper compares runs on FineWeb after 3,000 steps, with one H100 per run. Only rows that retain 32 experts, four selections and no always-on branch are keyed here.
- The later 130M preset has 140.0M total and 62.1M active weights with top-8. For the keyed top-4 arms the total is about 140M, and the active count is about 49.1M, estimated by subtracting four experts' weights per routed block across 11 blocks, at three 512-by-192 projections per expert, from the preset's published active count.

## Sources

- [HobbyLM: A Sparse Mixture-of-Experts Model Family on a Hobby Budget](https://arxiv.org/pdf/2610.34582) · 2026-10-25
  - ArXiv v1 cover; §§3.2, 3.4–3.5; Table 2, 130M preset/layout; Table 3, baseline, softmax, aux_loss and no_renorm rows, Val loss column.
- [Publication record](https://arxiv.org/abs/2610.34582v1)
- [Case prompt](../../../archive/slm/data/cases.jsonl#L9) · [Answer key](../../../archive/slm/data/answers.jsonl#L9)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-q07](slm-q07.md) · [All cases](../../README.md) · [slm-q09 →](slm-q09.md)
