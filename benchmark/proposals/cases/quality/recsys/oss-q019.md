# How should a movie recommender account for differences in how viewers rate films?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Recommender systems](README.md) · OSS experiments · `oss-q019`

## Problem

A film recommender selects 30 users by positive cosine on observed stars with missing ratings filled by zero. It ranks unseen films by a similarity-weighted average among neighbors who rated each film. Some viewers use a narrow range near five stars.

**Objective** · Maximize NDCG@10 for each viewer’s ten highest-rated unseen films.

### Constraints

- Keep 30 neighbors, cosine and the per-film denominator.
- Change the observed rating representation before similarity and aggregation. Leave missing entries zero.

## Measured results

With **User residual**, mean NDCG@10 rose from 0.35236 to 0.67646. This intervention ranked first or tied for first in 5 of 5 paired observations.

**Metric** · NDCG@10 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Raw one-to-five ratings | 0.352359653 | — |
| A | **User residual** · Winner | 0.676460298 | **+0.324100645** |
| B | Item residual | 0.567973436 | +0.215613783 |

**Limits** · Missingness is random and the simulation contains explicit user offsets. This scores ranking rather than star prediction error.

## Interventions

### A. User residual

Subtract each user's observed mean before similarity and score with those residuals.

### B. Item residual

Subtract each film's observed mean before similarity and score residuals without adding it back.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Change only the final prediction or subtract movie means.
- **B** · Center by viewer or restore movie popularity at scoring.

</details>

## Paired observations

Synthetic simulation with paired NumPy seeds (38, 430, 1957, 2004, 6619). 450 users, 110 films, five latent dimensions, Gaussian user offsets and clipped noisy ratings. Reveal 40% independently. Positives are each user's ten highest hidden ratings. All alternatives see the same draw. Rank ties use ascending candidate index.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 38 | 0.335967924 | 0.663742054 | 0.553703459 |
| 430 | 0.354603817 | 0.684250325 | 0.567988994 |
| 1957 | 0.358507671 | 0.680160872 | 0.584375856 |
| 2004 | 0.34491745 | 0.681839648 | 0.565905468 |
| 6619 | 0.3678014 | 0.672308589 | 0.567893401 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L1055-L1087) · `ranking.py` · `ratings` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L19)
- [Case prompt](../../../oss/data/cases.jsonl#L19) · [Answer key](../../../oss/data/answers.jsonl#L19)

---

[← oss-q017](oss-q017.md) · [All cases](../../README.md) · [oss-q020 →](oss-q020.md)
