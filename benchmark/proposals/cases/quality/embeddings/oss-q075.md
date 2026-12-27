# How should a model estimate the number of elongated clusters in a point cloud?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Embeddings and clustering](README.md) · OSS experiments · `oss-q075`

## Problem

A pipeline chooses the number of clusters in two-dimensional point clouds by maximizing the Calinski-Harabasz score over K-means fits. Populations are separated but vertically narrow.

**Objective** · Minimize mean absolute error in the selected number of groups.

### Constraints

- Choose an integer from two through seven without using source counts or labels.
- Fit independently per cloud. Do not pool coordinates across clouds.

## Measured results

With **Mean silhouette**, mean absolute cluster count error fell from 1.3889 to 0. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · absolute cluster count error (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Maximize Calinski-Harabasz for K-means | 1.388888889 | — |
| A | **Mean silhouette** · Winner | 0 | **+1.388888889** |
| B | Mixture BIC | 0.222222222 | +1.166666667 |

**Limits** · The BIC arm changes both the estimator and criterion. All true counts are inside the search range.

## Interventions

### A. Mean silhouette

Choose the K-means partition maximizing mean Euclidean silhouette.

### B. Mixture BIC

Minimize BIC over fitted Gaussian mixtures with component-specific full covariances.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude selecting the best individual silhouette or scoring a mixture fit.
- **B** · Exclude AIC or applying a penalty to K-means inertia.

</details>

## Paired observations

Independent simulations with NumPy default_rng seeds 17, 53 and 101. Per seed simulate 12 clouds with 3 to 6 equally spaced means on a radius-five circle. Draw 40 Gaussian points per mean with axis SDs 1.6 and 0.45. Use five K-means starts or two full-covariance mixture starts. Select the smallest count on ties.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 1.25 | 0 | 0.083333333 |
| 53 | 2.083333333 | 0 | 0.25 |
| 101 | 0.833333333 | 0 | 0.333333333 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L1332-L1366) · `vision.py` · `cardinality` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L75)
- [Case prompt](../../../oss/data/cases.jsonl#L75) · [Answer key](../../../oss/data/answers.jsonl#L75)

---

[← oss-q074](oss-q074.md) · [All cases](../../README.md) · [oss-q076 →](oss-q076.md)
