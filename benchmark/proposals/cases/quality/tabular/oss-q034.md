# How should predicted probabilities change when benign findings rise to 90%?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q034`

## Problem

A logistic model trained on four standardized specimen measurements estimates the probability of a benign finding. In a second population 90% are benign, versus about 63% during development. The class-conditional feature distributions are assumed unchanged. Currently probabilities are copied unchanged.

**Objective** · Minimize Brier score in the second population.

### Constraints

- The population prevalence is supplied independently. No individual target labels are available.
- Retain a single linear logit on radius, texture, perimeter and area.

## Measured results

With **Prior odds**, mean Brier score fell from 0.065217 to 0.043049. This intervention ranked first or tied for first in 3 of 5 paired observations.

**Metric** · Brier score (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Unadjusted logistic probabilities | 0.065216852 | — |
| A | **Prior odds** · Winner | 0.043048919 | **+0.022167933** |
| B | Importance-weighted training | 0.043427216 | +0.021789636 |

**Limits** · The target mix is imposed by design. No independent transfer dataset or covariate shift is modeled.

## Interventions

### A. Prior odds

Shift the fitted intercept by log target odds minus log training odds.

### B. Importance-weighted training

Refit with per-class target-to-source frequency ratios as weights.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Adding the prevalence difference to probabilities.
- **B** · Equal class weights.

</details>

## Paired observations

scikit-learn Wisconsin diagnostic breast cancer, stratified 70/30 split. Sample the test partition within each class to construct a fixed 90 benign / 10 malignant cohort. Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 0.038935289 | 0.027167157 | 0.026855811 |
| 41 | 0.068026156 | 0.03651489 | 0.038121019 |
| 73 | 0.070589149 | 0.036021913 | 0.036470976 |
| 101 | 0.07430299 | 0.051221219 | 0.051414058 |
| 137 | 0.074230675 | 0.064319417 | 0.064274216 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L610-L644) · `tabular.py` · `population-prior` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L34)
- [Case prompt](../../../oss/data/cases.jsonl#L34) · [Answer key](../../../oss/data/answers.jsonl#L34)

---

[← oss-q033](oss-q033.md) · [All cases](../../README.md) · [oss-q035 →](oss-q035.md)
