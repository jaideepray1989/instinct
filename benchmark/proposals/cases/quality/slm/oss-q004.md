# How should a movie ranker combine title embeddings with viewing history?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Small language models (SLM)](README.md) · OSS experiments · `oss-q004`

## Problem

A movie retrieval model adds projected frozen title vectors to ID embeddings. The projection is linear. Candidate and mean history vectors share this table and are scored by inner product.

**Objective** · Maximize validation NDCG@10 averaged over three training seeds.

### Constraints

- Keep frozen title features, ID lookup and the last five films.
- Keep width 32, AdamW at 0.003 and the training budget fixed.

## Measured results

With **Normalized softmax**, mean NDCG@10 rose from 0.065016 to 0.067277. This intervention ranked first or tied for first in 2 of 3 paired observations.

**Metric** · NDCG@10 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Single linear projection and dot product | 0.065016355 | — |
| A | Nonlinear projection | 0.06257196 | -0.002444395 |
| B | **Normalized softmax** · Winner | 0.067277225 | **+0.00226087** |

**Limits** · MovieLens 100K. Normalizing vectors also changes training logit scale. This shares the text starter with the family comparison.

## Interventions

### A. Nonlinear projection

Use two linear layers separated by GELU to project the title.

### B. Normalized softmax

Use cosine of pooled history and candidate with temperature 0.1 at train and evaluation time.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Apply the nonlinear transform only after pooling history.
- **B** · Normalize the title term alone or rescale logits only at serving.

</details>

## Paired observations

Real logged validation, no retraining. modelgrove/assets/memory-grid.jsonl.gz, dataset ml100k, (model, recipe or edit) in baseline then label order (('slm', 0), ('slm', 16), ('slm', 8)), seeds (209, 331, 547). Five training epochs. Rank unseen items across the catalog for each user's penultimate timestamp group. Final group reserved for test.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 209 | 0.061015531 | 0.063429035 | 0.066911374 |
| 331 | 0.068979048 | 0.064624108 | 0.065731416 |
| 547 | 0.065054488 | 0.059662736 | 0.069188886 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L182-L209) · `ranking.py` · `text-head` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L4)
- [Case prompt](../../../oss/data/cases.jsonl#L4) · [Answer key](../../../oss/data/answers.jsonl#L4)

---

[← slm-q14](slm-q14.md) · [All cases](../../README.md) · [q03-generative-retrieval-tail →](../gr/q03-generative-retrieval-tail.md)
