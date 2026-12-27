# Which edge detector best locates circular boundaries in noisy images?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · OSS experiments · `oss-q066`

## Problem

A detector ranks pixels by finite-difference gradient magnitude. Circular parts appear with mild optical blur and independent high-frequency noise, producing false edges in the background.

**Objective** · Maximize average precision of the edge ranking against the true two-sided boundary.

### Constraints

- Use one local gradient magnitude map at native resolution.
- Do not fit a parametric circle or use the known center or radius.

## Measured results

With **Derivative of Gaussian**, mean boundary average precision rose from 0.19093 to 0.88539. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · boundary average precision (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Magnitude of NumPy gradient | 0.190926929 | — |
| A | Sobel derivatives | 0.602030269 | +0.41110334 |
| B | **Derivative of Gaussian** · Winner | 0.885392826 | **+0.694465897** |

**Limits** · The two-sided mask rewards responses on either side. No final threshold or contour linking is tested.

## Interventions

### A. Sobel derivatives

Compute gradient magnitude from orthogonal 3 by 3 Sobel responses.

### B. Derivative of Gaussian

Take the gradient magnitude at Gaussian scale 1.5 pixels.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude a second derivative or an explicit Gaussian derivative.
- **B** · Exclude raw Sobel responses and a Laplacian of Gaussian.

</details>

## Paired observations

Independent simulations with NumPy default_rng seeds 17, 53 and 101. Average over 48 independently drawn 48 by 48 fields per seed. A binary disk of radius uniform from 6 to 14 pixels receives Gaussian blur (sigma 1.2) and noise (SD 0.2). Rank against the XOR of cross-shaped dilation and erosion of the clean disk.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 0.187485014 | 0.594152329 | 0.881154478 |
| 53 | 0.188841697 | 0.60391577 | 0.889266369 |
| 101 | 0.196454075 | 0.608022707 | 0.885757632 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L1018-L1051) · `vision.py` · `edges` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L66)
- [Case prompt](../../../oss/data/cases.jsonl#L66) · [Answer key](../../../oss/data/answers.jsonl#L66)

---

[← oss-q065](oss-q065.md) · [All cases](../../README.md) · [oss-q067 →](oss-q067.md)
