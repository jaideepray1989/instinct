# How can a classifier balance recall with only twelve malignant training examples?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q033`

## Problem

A training archive contains hundreds of benign specimens but only twelve malignant specimens. Standardized logistic regression assigns the more probable class. The validation population contains a larger share of malignant specimens.

**Objective** · Maximize mean recall across the two classes on the held-out population.

### Constraints

- Keep the feature standardization fitted to the original archive.
- Retain logistic regression and its 0.5 cutoff.

## Measured results

With **Balanced class weights**, mean balanced accuracy rose from 0.91094 to 0.93814. This intervention ranked first or tied for first in 4 of 5 paired observations.

**Metric** · balanced accuracy (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Unweighted skewed archive | 0.9109375 | — |
| A | **Balanced class weights** · Winner | 0.938142523 | **+0.027205023** |
| B | Majority thinning | 0.927248832 | +0.016311332 |
| C | Minority duplication | 0.934389603 | +0.023452103 |

**Limits** · Only the training prevalence is manipulated. Twelve malignant samples give a noisy estimate of a separating boundary.

## Interventions

### A. Balanced class weights

Weight each class inversely to its training frequency.

### B. Majority thinning

Randomly retain only twelve benign training rows without replacement.

### C. Minority duplication

Uniformly duplicate minority training rows until both counts agree.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Sampling training rows.
- **B** · Discarding the easiest benign rows.
- **C** · Synthetic interpolation.

</details>

## Paired observations

scikit-learn Wisconsin diagnostic breast cancer, stratified 70/30 split. Subsample the malignant training class without replacement to twelve rows. Evaluation rows are untouched. Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B | C |
|---|---:|---:|---:|---:|
| 17 | 0.90625 | 0.9296875 | 0.925014603 | 0.9296875 |
| 41 | 0.8984375 | 0.921875 | 0.928154206 | 0.921875 |
| 73 | 0.8828125 | 0.909389603 | 0.882885514 | 0.893764603 |
| 101 | 0.9453125 | 0.978168808 | 0.968823014 | 0.978168808 |
| 137 | 0.921875 | 0.951591706 | 0.931366822 | 0.948452103 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L545-L586) · `tabular.py` · `rare-diagnoses` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L33)
- [Case prompt](../../../oss/data/cases.jsonl#L33) · [Answer key](../../../oss/data/answers.jsonl#L33)

---

[← oss-q032](oss-q032.md) · [All cases](../../README.md) · [oss-q034 →](oss-q034.md)
