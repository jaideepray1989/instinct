# How should four item prediction slots learn to rank the next product?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-q14`

## Problem

A 600M decoder predicts candidate items from a sequence of product titles. Each item is represented by a fixed multi-position identifier. Four trainable readout slots score complete codes in one forward pass. The reference training loss averages per-slot code cross-entropies uniformly, even when slots disagree on the next item's code.

**Objective** · Improve held-out full-catalog NDCG@10 without changing the number of readout slots or inference computation.

### Constraints

- Keep the history representation, 32-position codebook, four-slot layout, inference pooling and language supervision fixed.
- Change only how the four readouts receive next-item supervision.

## Measured results

Giving each of four slots more training credit when it assigned higher probability to the full item code raised Toys NDCG@10 from 5.703 with equal weighting to 6.535 on the 100-point scale.

- **Metric** · Toys test NDCG@10 ×100
- **Comparison** · Matched head-to-head comparison
- **Effect** · NDCG@10 points on the 100× scale

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | Four readout slots trained with mean slot cross-entropy | 5.703 | — |
| A | Supervise only the final slot | 5.823 | +0.12 |
| B | **Soft credit routing using whole-code likelihood** · Winner | 6.535 | **+0.832** |

**Limits** · Absolute differences use the printed values. This is a fixed-four-slot, single-seed loss comparison, not the original broader benchmark's contrast for adding slots or changing identifier resolution.

## Interventions

### A. Supervise only the final slot

Apply the recommendation code cross-entropy only to the last of the existing four readout slots.

### B. Soft credit routing using whole-code likelihood

Train the four slots with a finite-temperature log-sum-exp mixture of complete target-code scores so better slots get a larger share of the target's next-item gradient.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Reducing the architecture to one slot or changing how scores pool at inference.
- **B** · Uniformly averaged slot losses, hard argmax assignment, mixture over individual code positions, or pooling only at inference.

</details>

## Study details

- Table 2(b) compares the three four-slot configurations on the same OPQ32 identifier index in Toys; §4.3 describes the unchanged inference rule.

## Sources

- [LAMP: Language-Aligned Multi-Intent Parallel Decoding of Semantic IDs for Generative Recommendation](https://arxiv.org/pdf/2611.41409) · 2026-11-30
  - §4.3 and Table 2(b), Toys, 100× NDCG@10, seed 42.
- [Case prompt](../../../archive/slm/data/cases.jsonl#L15) · [Answer key](../../../archive/slm/data/answers.jsonl#L15)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-q13](slm-q13.md) · [All cases](../../README.md) · [oss-q004 →](oss-q004.md)
