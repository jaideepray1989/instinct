# How should an SVM turn its margin into the probability of a benign finding?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q032`

## Problem

An offline diagnostic benchmark uses a linear support vector classifier on standardized measurements. Its interface turns the signed margin into a probability with the logistic function and no fitted scale or intercept.

**Objective** · Minimize Brier score for the probability of a benign specimen.

### Constraints

- Keep one full-training linear SVM at inference.
- Fit calibration maps using five-fold cross-validation within training.

## Measured results

With **Isotonic calibration**, mean Brier score fell from 0.031758 to 0.025906. This intervention ranked first or tied for first in 4 of 5 paired observations.

**Metric** · Brier score (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Unit sigmoid of raw margin | 0.031757556 | — |
| A | Platt scaling | 0.026929792 | +0.004827764 |
| B | **Isotonic calibration** · Winner | 0.025905588 | **+0.005851968** |

**Limits** · This assesses calibration and resolution jointly. It does not validate a clinical decision threshold.

## Interventions

### A. Platt scaling

Fit a two-parameter sigmoid on out-of-fold margins.

### B. Isotonic calibration

Fit a nondecreasing piecewise calibration map by isotonic regression.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · A fixed sigmoid or temperature only.
- **B** · A sigmoid with positive slope.

</details>

## Paired observations

scikit-learn Wisconsin diagnostic breast cancer, stratified 70/30 split. The calibration data consist of one out-of-fold margin per training row from stratified five-fold splits. Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 0.021838962 | 0.021632822 | 0.023603855 |
| 41 | 0.028820477 | 0.027532119 | 0.027394931 |
| 73 | 0.035170171 | 0.023688078 | 0.021125986 |
| 101 | 0.041042975 | 0.033009754 | 0.029093831 |
| 137 | 0.031915194 | 0.028786187 | 0.028309339 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L487-L521) · `tabular.py` · `margin-calibration` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L32)
- [Case prompt](../../../oss/data/cases.jsonl#L32) · [Answer key](../../../oss/data/answers.jsonl#L32)

---

[← oss-q031](oss-q031.md) · [All cases](../../README.md) · [oss-q033 →](oss-q033.md)
