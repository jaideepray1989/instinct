# How should a digit classifier account for variation in nearby pixels?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · OSS experiments · `oss-q054`

## Problem

A classifier stores one mean image per digit and picks the closest mean by squared error. Some pixels have almost no variance and several neighboring strokes move together.

**Objective** · Maximize held-out top-one digit accuracy.

### Constraints

- Keep all 64 raw intensity features and a single statistical component per class.
- Estimate statistics only on training samples. No augmentation or ensembles.

## Measured results

With **Regularized pooled discriminant**, mean accuracy rose from 0.89928 to 0.94825. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · accuracy (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Euclidean nearest class mean | 0.899276572 | — |
| A | Class-specific diagonal model | 0.827490262 | -0.07178631 |
| B | **Regularized pooled discriminant** · Winner | 0.948247078 | **+0.048970506** |

**Limits** · Priors and covariance assumptions both change from the nearest mean rule.

## Interventions

### A. Class-specific diagonal model

Fit a Gaussian naive Bayes model with class-wise pixel variances.

### B. Regularized pooled discriminant

Use linear discriminant analysis with automatic covariance shrinkage and shared within-class covariance.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude a full covariance matrix or pooling all variances across classes.
- **B** · Exclude quadratic discriminants and unregularized covariance inversion.

</details>

## Paired observations

scikit-learn load_digits, intensities divided by 16. StratifiedKFold(3, shuffle=True, random_state=1978), with perturbation or sampling seeds 17, 53 and 101 in fold order. Fit GaussianNB or least-squares LDA with empirical class priors.

| Fold | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 0.898163606 | 0.856427379 | 0.946577629 |
| 2 | 0.908180301 | 0.839732888 | 0.954924875 |
| 3 | 0.89148581 | 0.786310518 | 0.943238731 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L603-L637) · `vision.py` · `pixel-model` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L54)
- [Case prompt](../../../oss/data/cases.jsonl#L54) · [Answer key](../../../oss/data/answers.jsonl#L54)

---

[← oss-q053](oss-q053.md) · [All cases](../../README.md) · [oss-q055 →](oss-q055.md)
