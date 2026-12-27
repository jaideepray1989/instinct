# Which catalog field improves garden product rankings without retraining?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Deep neural network rankers (DNN)](README.md) · OSS experiments · `oss-q006`

## Problem

A garden merchandise ranker adds normalized directed pair counts, title cosine and log popularity to a collaborative MLP. The last five products form the visible profile. Many catalog fields are incomplete and the model cannot be retrained.

**Objective** · Maximize validation NDCG@10 averaged over three training seeds.

### Constraints

- Add one score from catalog metadata without using reviews as text.
- Keep the trained network, current score terms and candidate mask fixed.

## Measured results

With **Description centroid**, mean NDCG@10 rose from 0.074378 to 0.077218. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · NDCG@10 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Mixed DNN score with titles, pairs and popularity | 0.074378257 | — |
| A | Category path | 0.074683811 | +0.000305554 |
| B | **Description centroid** · Winner | 0.077217747 | **+0.00283949** |
| C | Brand | 0.074391683 | +0.000013426 |

**Limits** · Amazon Patio. Historical availability of these metadata snapshots is unknown. These are validation scores for the DNN only.

## Interventions

### A. Category path

Add twice the share of recent items matching the full category path.

### B. Description centroid

Add three times cosine to the recent centroid of centered, normalized MiniLM descriptions, using zeros for missing text.

### C. Brand

Add twice the fraction of recent products with the same nonempty normalized brand.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Match only the root department or individual words.
- **B** · Replace the title channel or use lexical overlap.
- **C** · Count missing brands as matches or train brand embeddings.

</details>

## Paired observations

Real logged validation, no retraining. modelgrove/assets/memory-patio.jsonl.gz, dataset patio, (model, recipe or edit) in baseline then label order (('dnn', 'mixed'), ('dnn', 'leaf'), ('dnn', 'description'), ('dnn', 'brand')), seeds (4217, 6761, 8243). Five training epochs. Rank unseen items across the catalog for each user's penultimate timestamp group. Final group reserved for test.

| Seed | Baseline | A | B | C |
|---|---:|---:|---:|---:|
| 4217 | 0.07552084 | 0.075943715 | 0.07781684 | 0.074799351 |
| 6761 | 0.07325467 | 0.07396794 | 0.077076322 | 0.073856508 |
| 8243 | 0.074359261 | 0.074139777 | 0.076760077 | 0.074519191 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L246-L282) · `ranking.py` · `catalog` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L6)
- [Case prompt](../../../oss/data/cases.jsonl#L6) · [Answer key](../../../oss/data/answers.jsonl#L6)

---

[← oss-q002](oss-q002.md) · [All cases](../../README.md) · [q06-continued-pretraining-flat →](../llm/q06-continued-pretraining-flat.md)
