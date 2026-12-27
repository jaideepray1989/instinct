# Which signals from past ratings improve a movie decoder’s ranking at inference?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Generative retrieval and recommendation (GR)](README.md) · OSS experiments · `oss-q005`

## Problem

A two-token movie decoder predicts a group and slot from the last five ratings. You can adjust its joint log scores using training histories and counts before unseen movies are ranked.

**Objective** · Maximize validation NDCG@10 averaged over three training seeds.

### Constraints

- Use the same MovieLens 1M decoder recipe trained at learning rate 0.01.
- Keep the five-item history and the full candidate set. No metadata.

## Measured results

With **Balanced pair votes**, mean NDCG@10 rose from 0.03732 to 0.1412. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · NDCG@10 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Unadjusted joint log scores | 0.037319721 | — |
| A | Global log frequency | 0.038214686 | +0.000894965 |
| B | Directed pair votes | 0.124608048 | +0.087288327 |
| C | **Balanced pair votes** · Winner | 0.141203947 | **+0.103884226** |

**Limits** · This is a retrospective screen on validation users. The scale factor changes along with normalization.

## Interventions

### A. Global log frequency

Add 0.6 times log one plus the training count for each movie.

### B. Directed pair votes

Add twice log1p of the summed raw prefix-to-target counts from the last five items.

### C. Balanced pair votes

Divide each directed count by the geometric mean of one-plus endpoint frequencies and add twice log1p of 100 times the normalized sum.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Subtract popularity or use frequency only for sampling.
- **B** · Symmetric co-view counts or marginal normalization.
- **C** · Sum raw counts first or use only the last three prefix items.

</details>

## Paired observations

Real logged validation, no retraining. modelgrove/assets/memory-pilot.jsonl.gz, dataset ml1m, (model, recipe or edit) in baseline then label order (('gr', 'lr'), ('gr', 'pop'), ('gr', 'pairs'), ('gr', 'balanced')), seeds (4217, 6761, 8243). Five training epochs. Rank unseen items across the catalog for each user's penultimate timestamp group. Final group reserved for test.

| Seed | Baseline | A | B | C |
|---|---:|---:|---:|---:|
| 4217 | 0.036405728 | 0.038831778 | 0.123157367 | 0.137941661 |
| 6761 | 0.037639003 | 0.036746564 | 0.124786239 | 0.141550193 |
| 8243 | 0.037914431 | 0.039065714 | 0.125880538 | 0.144119987 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L211-L244) · `ranking.py` · `movie-prior` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L5)
- [Case prompt](../../../oss/data/cases.jsonl#L5) · [Answer key](../../../oss/data/answers.jsonl#L5)

---

[← oss-q003](oss-q003.md) · [All cases](../../README.md) · [oss-q001 →](../dnn/oss-q001.md)
