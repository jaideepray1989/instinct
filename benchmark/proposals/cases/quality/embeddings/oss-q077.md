# Which 2D map preserves neighborhoods among handwritten digits?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Embeddings and clustering](README.md) · OSS experiments · `oss-q077`

## Problem

A dashboard displays each handwritten digit as a point in a fixed two-dimensional map. Its Gaussian random projection sometimes places unrelated images next to each other.

**Objective** · Maximize held-out trustworthiness at ten neighbors relative to original pixel distances.

### Constraints

- Fit only on training images and map new points without refitting.
- Use no classes or augmented views. Produce exactly two coordinates per image.

## Measured results

With **Geodesic chart**, mean trustworthiness at 10 rose from 0.6695 to 0.87506. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · trustworthiness at 10 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Gaussian random projection to two dimensions | 0.669500963 | — |
| A | Principal plane | 0.827259848 | +0.157758885 |
| B | **Geodesic chart** · Winner | 0.875063218 | **+0.205562255** |

**Limits** · Trustworthiness penalizes false neighbors in the display. It does not measure class separation or recall.

## Interventions

### A. Principal plane

Project onto the first two principal components of centered training images.

### B. Geodesic chart

Fit two-dimensional Isomap with ten nearest neighbors.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude kernel or neighborhood methods.
- **B** · Exclude ordinary metric multidimensional scaling or Laplacian eigenmaps.

</details>

## Paired observations

scikit-learn load_digits, intensities divided by 16. StratifiedKFold(3, shuffle=True, random_state=1978), with perturbation or sampling seeds 17, 53 and 101 in fold order. Fit each projection on training images. Use scikit-learn trustworthiness on each test fold alone with Euclidean input distances.

| Fold | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 0.68809627 | 0.822797207 | 0.861201975 |
| 2 | 0.632003639 | 0.834431851 | 0.897984215 |
| 3 | 0.68840298 | 0.824550486 | 0.866003465 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L1402-L1435) · `vision.py` · `map` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L77)
- [Case prompt](../../../oss/data/cases.jsonl#L77) · [Answer key](../../../oss/data/answers.jsonl#L77)

---

[← oss-q076](oss-q076.md) · [All cases](../../README.md) · [q41-wetland-soundscapes →](../audio/q41-wetland-soundscapes.md)
