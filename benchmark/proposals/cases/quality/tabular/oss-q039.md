# How can an inspection model capture interactions among process signals?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q039`

## Problem

A binary inspection model sees five standardized process signals. Engineers suspect that increasing a signal can either help or hurt depending on the values of other signals. An additive logistic model currently predicts acceptance.

**Objective** · Maximize held-out ROC AUC for acceptance.

### Constraints

- Use only the five continuous signals.
- Train a single prediction pipeline on the same observations.

## Measured results

With **Cross-products**, mean ROC AUC rose from 0.51791 to 0.89974. This intervention ranked first or tied for first in 5 of 5 paired observations.

**Metric** · ROC AUC (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Additive logistic regression | 0.517914054 | — |
| A | **Cross-products** · Winner | 0.899739343 | **+0.381825289** |
| B | Radial kernel | 0.872271942 | +0.354357888 |

**Limits** · The simulated interactions lie exactly in a second-order feature space. This is a controlled model specification test.

## Interventions

### A. Cross-products

Add all pairwise products of distinct inputs to logistic regression.

### B. Radial kernel

Fit a Gaussian RBF support vector classifier and rank by the margin.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Only squares or marginal transformations.
- **B** · A polynomial kernel or a linear support vector model.

</details>

## Paired observations

Simulate 1,000 independent five-dimensional standard normal inputs. Acceptance log odds are 3 x1 x2 − 2 x3 x4. Random 70/30 split. Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 0.491502743 | 0.876845533 | 0.844997547 |
| 41 | 0.512272972 | 0.890532278 | 0.847194749 |
| 73 | 0.525026671 | 0.905672119 | 0.888557966 |
| 101 | 0.516980797 | 0.913940256 | 0.897315078 |
| 137 | 0.543787089 | 0.911706528 | 0.883294372 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L895-L935) · `tabular.py` · `joint-tolerances` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L39)
- [Case prompt](../../../oss/data/cases.jsonl#L39) · [Answer key](../../../oss/data/answers.jsonl#L39)

---

[← oss-q038](oss-q038.md) · [All cases](../../README.md) · [oss-q040 →](oss-q040.md)
