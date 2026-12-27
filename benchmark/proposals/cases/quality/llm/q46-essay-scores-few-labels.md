# How can 100 graded essays help a language model agree with human raters?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Large language models (LLM)](README.md) · Original archive · `q46-essay-scores-few-labels`

## Problem

Language models score student essays from 1 to 6 with nothing but the grading rubric in the prompt. On 1,000 essays the best open model agrees with human raters at a quadratic weighted kappa (QWK) of 0.58; 0.70 is needed for operational use, and human raters agree with each other at 0.745. The models bunch their scores in the middle of the scale, and their scores follow essay length much less than human scores do. You are now given 100 essays with human scores.

**Objective** · Raise QWK on the remaining essays with the help of those 100.

### Constraints

- The language models are not fine-tuned.
- No more than 100 human-scored essays.

## Measured results

Fitting a regression on three model scores and essay length raised quadratic weighted kappa by 0.183 over the best uncalibrated model, from 0.575 to 0.758 across 40 splits.

- **Metric** · quadratic weighted kappa
- **Comparison** · Head-to-head comparison
- **Effect** · QWK over the best single model without calibration

| ID | Intervention | Effect |
|---|---|---:|
| A | Average several models, then refit the cut-points | +0.046 |
| B | Refit the cut-points of the best single model | -0.037 |
| C | Essay length alone | +0.113 |
| D | **Fit a small model on language-model scores plus essay length** · Winner | **+0.183** |

**Limits** · Means over 40 random splits. Showing scored essays in the prompt was not part of this comparison.

## Interventions

### A. Average several models, then refit the cut-points

Ensemble several language models and learn new score thresholds on the 100 essays.

### B. Refit the cut-points of the best single model

Learn new thresholds or a monotone mapping for one model's scores on the 100 essays.

### C. Essay length alone

Predict the score from length only, with cut-points fitted on the 100 essays.

### D. Fit a small model on language-model scores plus essay length

Combine one or more language-model scores with essay length (or similar surface features) in a small regression fitted on the 100 essays and map the result to the 1-6 scale.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **D** · Recalibrating the language-model scores alone.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `ZS Length Best+cuts Top-3+cuts 0.575 0.688 0.538 0.621`
- `Top-3+length 0.758`
- `essay length alone (QWK 0.688) outperforms every LLM`

</details>

## Sources

- [Close in Order, Off in Scale: Calibrating Zero-Shot LLM Essay Scores with Human Ratings](https://arxiv.org/abs/2611.39949) · 2026-11
  - Table 3
- [Case prompt](../../../archive/original/data/cases.jsonl#L46) · [Answer key](../../../archive/original/data/answers.jsonl#L46)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q26-llm-ranker-item-vectors](q26-llm-ranker-item-vectors.md) · [All cases](../../README.md) · [q52-entity-tagging-with-search →](q52-entity-tagging-with-search.md)
