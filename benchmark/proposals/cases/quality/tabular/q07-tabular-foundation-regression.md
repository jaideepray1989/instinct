# How can synthetic pretraining improve regression on real tables?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · Original archive · `q07-tabular-foundation-regression`

## Problem

You maintain a tabular foundation model that predicts in context: it is pretrained only on synthetic datasets sampled from a structural-causal-model generator and then applied to real tables without fine-tuning. The architecture encodes columns, then rows, then runs in-context layers whose cost is quadratic in rows. On the 13 regression datasets of a public benchmark its Elo is 1,688, while the leaders are above 2,000.

**Objective** · Raise regression Elo with one new pretraining run (roughly 3,000 GPU-hours).

### Constraints

- No fine-tuning on the evaluation datasets.
- Keep inference cost in the same class.

## Measured results

Improving the variety and realism of synthetic training tables added 228 regression Elo points to the 1,688 baseline. Architecture changes added a further 108 points.

- **Metric** · regression Elo
- **Comparison** · Successive changes in a pipeline
- **Effect** · Elo points gained

| ID | Intervention | Effect |
|---|---|---:|
| A | **Improve the synthetic data generator** · Winner | **+228** |
| B | Architecture changes to encoding | +108 |

**Limits** · Architecture gain is measured on top of the new prior. On classification the order is reversed: +12 for the prior, +64 for the architecture.

## Interventions

### A. Improve the synthetic data generator

Change the synthetic pretraining prior: richer and more diverse generating functions, more realistic columns, targets and noise, and filtering of unlearnable tasks.

### B. Architecture changes to encoding

Change the network, for example richer scalar encodings (Fourier features) or extra column-row passes.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Mixing in real tables, or simply generating more of the same synthetic data.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `+228 over the TabICLv2 official default baseline (1,688)`
- `the remaining +108 come from the architectural changes`

</details>

## Sources

- [TabAbax: A Tabular Foundation Model Technical Report](https://arxiv.org/abs/2611.00562) · 2026-10-31
  - Section 4.2, Table 4
- [Case prompt](../../../archive/original/data/cases.jsonl#L7) · [Answer key](../../../archive/original/data/answers.jsonl#L7)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← oss-q026](../search/oss-q026.md) · [All cases](../../README.md) · [q37-taxi-fare →](q37-taxi-fare.md)
