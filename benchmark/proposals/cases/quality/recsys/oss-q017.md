# How should a shopping feed weigh views, saves and purchases?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Recommender systems](README.md) · OSS experiments · `oss-q017`

## Problem

A commerce feed sums item vectors from 40 past interactions per shopper and ranks unseen stock by dot product. Most interactions are views, with some saves and a few purchases.

**Objective** · Maximize NDCG@10 for the ten products most aligned with each shopper’s underlying preferences.

### Constraints

- Use only past action type and the existing vectors.
- Apply one fixed nonnegative scalar per action type. Do not change candidate scoring.

## Measured results

With **Graded feedback**, mean NDCG@10 rose from 0.55348 to 0.69358. This intervention ranked first or tied for first in 5 of 5 paired observations.

**Metric** · NDCG@10 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | All events receive unit weight | 0.553481474 | — |
| A | Purchase filter | 0.478658681 | -0.074822793 |
| B | **Graded feedback** · Winner | 0.693582673 | **+0.140101199** |

**Limits** · Event strength is part of the simulator. A zero purchase profile produces an index-order tie.

## Interventions

### A. Purchase filter

Sum the item vectors only for purchases.

### B. Graded feedback

Use weights 1, 4 and 8 for views, saves and purchases.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Include views or saves at any positive weight.
- **B** · A purchase-only filter or learned action weights.

</details>

## Paired observations

Synthetic simulation with paired NumPy seeds (38, 430, 1957, 2004, 6619). 360 users with 80/15/5 percent action probabilities. Gaussian history vectors have preference multipliers 0.1/0.7/1 plus unit noise. Score latent top ten of 180 items. All alternatives see the same draw. Rank ties use ascending candidate index.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 38 | 0.560641968 | 0.484395858 | 0.696371306 |
| 430 | 0.542364215 | 0.460063616 | 0.697484873 |
| 1957 | 0.541062159 | 0.481921128 | 0.685110083 |
| 2004 | 0.55137476 | 0.476621342 | 0.686588112 |
| 6619 | 0.571964267 | 0.490291461 | 0.70235899 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L989-L1020) · `ranking.py` · `signals` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L17)
- [Case prompt](../../../oss/data/cases.jsonl#L17) · [Answer key](../../../oss/data/answers.jsonl#L17)

---

[← oss-q016](oss-q016.md) · [All cases](../../README.md) · [oss-q019 →](oss-q019.md)
