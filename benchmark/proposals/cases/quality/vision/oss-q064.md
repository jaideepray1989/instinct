# How should a scanner separate ink from background as exposure changes?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · OSS experiments · `oss-q064`

## Problem

A binarizer labels pixels at or above half scale as ink. Exposure gain and background offset now vary across scans but remain constant within each crop, with light read noise.

**Objective** · Maximize pooled held-out foreground F1 relative to clean half-scale masks.

### Constraints

- Choose one global threshold per scan without labels or an external reference chart.
- Keep all pixels and do not process neighboring scans jointly.

## Measured results

With **Midrange threshold**, mean pixel F1 rose from 0.85056 to 0.97049. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · pixel F1 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Fixed threshold 0.5 | 0.850560254 | — |
| A | Mean threshold | 0.912201234 | +0.06164098 |
| B | **Midrange threshold** · Winner | 0.970492231 | **+0.119931977** |

**Limits** · The target is a thresholded clean image. Outliers or mostly empty crops could distort the extrema.

## Interventions

### A. Mean threshold

Use the arithmetic mean of the scan as its threshold.

### B. Midrange threshold

Use the halfway point between the darkest and brightest observed pixels.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude a midrange computed from two extrema.
- **B** · Exclude the mean over all pixels and percentile trimming.

</details>

## Paired observations

scikit-learn load_digits, intensities divided by 16. StratifiedKFold(3, shuffle=True, random_state=1978), with perturbation or sampling seeds 17, 53 and 101 in fold order. Multiply each patch by a uniform gain in [0.35,0.9], add a uniform offset in [0,0.3] and independent Gaussian noise of SD 0.03. Threshold without clipping.

| Fold | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 0.854494986 | 0.912318331 | 0.97126977 |
| 2 | 0.843266323 | 0.915261676 | 0.969934218 |
| 3 | 0.853919453 | 0.909023696 | 0.970272705 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L942-L975) · `vision.py` · `binarize` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L64)
- [Case prompt](../../../oss/data/cases.jsonl#L64) · [Answer key](../../../oss/data/answers.jsonl#L64)

---

[← oss-q063](oss-q063.md) · [All cases](../../README.md) · [oss-q065 →](oss-q065.md)
