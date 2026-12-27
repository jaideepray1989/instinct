# Which model separates overlapping clusters with different shapes?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Embeddings and clustering](README.md) · OSS experiments · `oss-q073`

## Problem

An embedding contains three partly overlapping populations. Some are elongated in different directions while another is approximately round. The existing partition uses Euclidean K-means.

**Objective** · Maximize adjusted Rand index against hidden source membership.

### Constraints

- Use three components and five random starts for each estimator.
- Fit from the two observed coordinates alone. Do not inspect labels during clustering.

## Measured results

With **Component covariance mixture**, mean adjusted Rand index rose from 0.44713 to 0.87212. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · adjusted Rand index (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Three Euclidean centroids | 0.447131425 | — |
| A | Shared covariance mixture | 0.335199319 | -0.111932106 |
| B | **Component covariance mixture** · Winner | 0.872123851 | **+0.424992426** |

**Limits** · The generator is itself a Gaussian mixture. In-sample agreement does not test out-of-distribution density.

## Interventions

### A. Shared covariance mixture

Fit a Gaussian mixture with a single tied covariance for all clusters.

### B. Component covariance mixture

Fit a Gaussian mixture with a separate full covariance per component.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude separate covariance estimates for different components.
- **B** · Exclude diagonal-only, spherical and shared covariance constraints.

</details>

## Paired observations

Independent simulations with NumPy default_rng seeds 17, 53 and 101. Draw 200 points each from axis-aligned Gaussians centered at (0,0), (2,1.6), (-1,3) with standard deviations (1.8,0.25), (0.25,1.8), (1,1). Score in-sample assignments.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 0.541995235 | 0.329532398 | 0.851332896 |
| 53 | 0.428186022 | 0.364563434 | 0.861723429 |
| 101 | 0.371213019 | 0.311502124 | 0.903315229 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L1263-L1296) · `vision.py` · `covariances` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L73)
- [Case prompt](../../../oss/data/cases.jsonl#L73) · [Answer key](../../../oss/data/answers.jsonl#L73)

---

[← oss-q072](oss-q072.md) · [All cases](../../README.md) · [oss-q074 →](oss-q074.md)
