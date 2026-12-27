# How should a feed weigh past events when a user’s interests change?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Recommender systems](README.md) · OSS experiments · `oss-q016`

## Problem

A feed ranks candidates by dot product with the average of 20 chronological event vectors. Each event is noisy and users sometimes switch interests near the end of the session.

**Objective** · Maximize NDCG@10 for the ten items most aligned with each user’s current interest.

### Constraints

- Do not retrain the item embeddings or change dot-product scoring.
- Use a fixed history weighting rule without switch annotations.

## Measured results

With **Geometric history**, mean NDCG@10 rose from 0.10828 to 0.39235. This intervention ranked first or tied for first in 5 of 5 paired observations.

**Metric** · NDCG@10 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Uniform mean over 20 events | 0.108280913 | — |
| A | **Geometric history** · Winner | 0.392347637 | **+0.284066724** |
| B | Last action | 0.269758865 | +0.161477952 |

**Limits** · A fixed late change and Gaussian noise define this workload. The event weights are not transferable estimates.

## Interventions

### A. Geometric history

Average the vectors with weight 0.6 raised to event age.

### B. Last action

Use only the final event vector as the profile.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · An unweighted short window or a learned gate.
- **B** · Blend it with a longer summary.

</details>

## Paired observations

Synthetic simulation with paired NumPy seeds (38, 430, 1957, 2004, 6619). 400 users, 160 items, 12 dimensions. Gaussian preference changes after 17 events with additive noise SD 1.8. Positives are the latent current top ten. All alternatives see the same draw. Rank ties use ascending candidate index.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 38 | 0.121787635 | 0.385678874 | 0.259720975 |
| 430 | 0.105160211 | 0.398816537 | 0.289084312 |
| 1957 | 0.105963278 | 0.402619397 | 0.272910006 |
| 2004 | 0.120108417 | 0.393350772 | 0.266878892 |
| 6619 | 0.088385026 | 0.381272606 | 0.260200143 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L956-L987) · `ranking.py` · `profile` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L16)
- [Case prompt](../../../oss/data/cases.jsonl#L16) · [Answer key](../../../oss/data/answers.jsonl#L16)

---

[← oss-q015](oss-q015.md) · [All cases](../../README.md) · [oss-q017 →](oss-q017.md)
