# How can three mixed sensor channels reveal three independent image layers?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · OSS experiments · `oss-q071`

## Problem

Three sensor channels are unknown linear mixtures of three statistically independent, non-Gaussian source layers with small additive noise. The current decoder treats each channel as one source.

**Objective** · Maximize mean absolute correlation with the true sources after one-to-one assignment.

### Constraints

- Use three linear outputs without any pure-source training examples.
- Reserve the true layers for scoring. Their order, sign and scale are arbitrary.

## Measured results

With **Independent components**, mean matched absolute correlation rose from 0.70166 to 0.99237. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · matched absolute correlation (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Unprocessed channels | 0.701662302 | — |
| A | Whitened components | 0.890998558 | +0.189336256 |
| B | **Independent components** · Winner | 0.992373924 | **+0.290711622** |

**Limits** · An in-sample separation experiment with independent pixels does not test spatially correlated real sensors.

## Interventions

### A. Whitened components

Return the three whitened principal component scores.

### B. Independent components

Apply FastICA with three sources.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude any subsequent rotation by a non-Gaussianity criterion.
- **B** · Exclude PCA alone and supervised regression using the clean layers.

</details>

## Paired observations

Independent simulations with NumPy default_rng seeds 17, 53 and 101. Mix 4,096 independent pixel triples from Laplace, uniform and Bernoulli(0.25) sources through a fixed 3 by 3 matrix. Add Gaussian noise of SD 0.1. Maximize total absolute Pearson correlation by linear assignment on the same scene.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 0.706532922 | 0.887821323 | 0.992697347 |
| 53 | 0.700477669 | 0.89108051 | 0.991746673 |
| 101 | 0.697976315 | 0.894093843 | 0.992677751 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L1189-L1223) · `vision.py` · `unmix` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L71)
- [Case prompt](../../../oss/data/cases.jsonl#L71) · [Answer key](../../../oss/data/answers.jsonl#L71)

---

[← oss-q070](oss-q070.md) · [All cases](../../README.md) · [oss-q072 →](../embeddings/oss-q072.md)
