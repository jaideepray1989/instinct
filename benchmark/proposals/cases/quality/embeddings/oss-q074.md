# How can a sensor group materials by spectrum despite changes in brightness?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Embeddings and clustering](README.md) · OSS experiments · `oss-q074`

## Problem

A sensor measures ten bands for each of five materials. A changing illumination gain multiplies all bands in an observation by the same factor. Raw K-means groups observations by brightness.

**Objective** · Maximize adjusted Rand agreement with the material labels.

### Constraints

- Change only preprocessing. Keep five-cluster Euclidean K-means with five starts.
- Use neither material labels nor the true brightness factors for fitting.

## Measured results

With **Normalize observations**, mean adjusted Rand index rose from 0.046835 to 0.95394. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · adjusted Rand index (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Unscaled spectral vectors | 0.046834536 | — |
| A | **Normalize observations** · Winner | 0.953941761 | **+0.907107225** |
| B | Scale channels | 0.022036191 | -0.024798345 |

**Limits** · Gain has no wavelength dependence. Normalization can magnify noise in dim pixels.

## Interventions

### A. Normalize observations

Divide each pixel's feature vector by its Euclidean length.

### B. Scale channels

Divide each band by its empirical standard deviation across observations.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude normalization across pixels independently per band.
- **B** · Exclude within-observation normalizations.

</details>

## Paired observations

Independent simulations with NumPy default_rng seeds 17, 53 and 101. Generate five independent signatures uniform on [0.1,1] with 100 pixels per material. Multiply each by a lognormal gain with log SD 0.7 and add Gaussian noise of SD 0.1 per band. Evaluate on the clustered pixels.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 0.004493035 | 0.956125284 | 0.008786639 |
| 53 | 0.063417085 | 0.960207825 | 0.034265049 |
| 101 | 0.072593488 | 0.945492173 | 0.023056885 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L1297-L1331) · `vision.py` · `spectra` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L74)
- [Case prompt](../../../oss/data/cases.jsonl#L74) · [Answer key](../../../oss/data/answers.jsonl#L74)

---

[← oss-q073](oss-q073.md) · [All cases](../../README.md) · [oss-q075 →](oss-q075.md)
