# How can clustering separate two interlocking crescents in an embedding?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Embeddings and clustering](README.md) · OSS experiments · `oss-q072`

## Problem

Two interlocking crescent-shaped groups occupy a two-dimensional embedding. A Euclidean K-means partition cuts through the curved neighborhoods.

**Objective** · Maximize adjusted Rand agreement with the two latent groups.

### Constraints

- Return exactly two clusters of the given points.
- Do not use generating labels, additional dimensions from the generator or manually drawn boundaries.

## Measured results

With **Graph partition**, mean adjusted Rand index rose from 0.23985 to 0.90727. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · adjusted Rand index (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | K-means with five initializations | 0.239854773 | — |
| A | Average linkage | 0.377498461 | +0.137643688 |
| B | **Graph partition** · Winner | 0.90727283 | **+0.667418057** |

**Limits** · This measures recovery on a single two-moon geometry. Noise can reconnect the two manifolds.

## Interventions

### A. Average linkage

Merge clusters by average pairwise Euclidean distance down to two groups.

### B. Graph partition

Apply spectral clustering with a 20-nearest-neighbor affinity.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude single linkage and centroid distance.
- **B** · Exclude a dense Gaussian affinity and direct voting among neighbors.

</details>

## Paired observations

Independent simulations with NumPy default_rng seeds 17, 53 and 101. Use scikit-learn make_moons with 400 points and noise 0.07. Fit and assess each partition on the same unlabeled cloud using hidden labels for scoring only.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 0.243130407 | 0.376894811 | 0.72181849 |
| 53 | 0.243130407 | 0.340857527 | 1 |
| 101 | 0.233303503 | 0.414743045 | 1 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L1229-L1262) · `vision.py` · `manifolds` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L72)
- [Case prompt](../../../oss/data/cases.jsonl#L72) · [Answer key](../../../oss/data/answers.jsonl#L72)

---

[← oss-q071](../vision/oss-q071.md) · [All cases](../../README.md) · [oss-q073 →](oss-q073.md)
