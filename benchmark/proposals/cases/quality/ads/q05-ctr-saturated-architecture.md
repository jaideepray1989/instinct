# What can raise ad click prediction AUC once deeper interaction blocks stop helping?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Ads and click prediction](README.md) · Original archive · `q05-ctr-saturated-architecture`

## Problem

Your CTR model on a public ads benchmark applies the same feature-interaction block recursively and reaches 81.59% AUC. Making it deeper or wider now gives diminishing returns. In this field a gain of 0.1 AUC points counts as meaningful. The training data is fixed.

**Objective** · Get more AUC out of this model family.

### Constraints

- Serving cost must stay at about one model.
- Extra offline training compute is acceptable.

## Measured results

Training one model to reproduce the average predictions of several independent runs raised AUC from 81.59% to 81.68%, a gain of 0.09 percentage points.

- **Metric** · AUC (%)
- **Comparison** · Each change compared with its control
- **Effect** · AUC points gained when added alone

| ID | Intervention | Effect |
|---|---|---:|
| A | **Distil an ensemble of independently trained models** · Winner | **+0.09** |
| B | Weight averaging along training | +0.06 |
| C | Average predictions over internal routes | +0.02 |

**Limits** · All three together reach 81.76.

## Interventions

### A. Distil an ensemble of independently trained models

Train several models independently (seeds or variants) and distil their averaged predictions into the single served model.

### B. Weight averaging along training

EMA, SWA or checkpoint averaging of the model's weights.

### C. Average predictions over internal routes

At inference, average predictions from several recursion depths, routes or adapters of the same model.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Serving the ensemble directly.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `+ cross-run scaling - ✓ - 81.68`
- `+ trajectory scaling ✓ - - 81.65`
- `+ route scaling - - ✓ 81.61`

</details>

## Sources

- [Beyond Interaction Capacity: Estimator Scaling with Recursive Models for CTR Prediction](https://arxiv.org/abs/2609.37905) · 2026-09-29
  - Table 2
- [Case prompt](../../../archive/original/data/cases.jsonl#L5) · [Answer key](../../../archive/original/data/answers.jsonl#L5)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q02-sponsored-search-history](q02-sponsored-search-history.md) · [All cases](../../README.md) · [q08-delayed-conversions →](q08-delayed-conversions.md)
