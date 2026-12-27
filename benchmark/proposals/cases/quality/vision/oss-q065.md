# How can an image counter distinguish overlapping bright spots?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · OSS experiments · `oss-q065`

## Problem

A counter labels connected components above intensity 0.45. Each object produces a unit-height Gaussian spot with a two-pixel standard deviation. Nearby spots frequently overlap.

**Objective** · Minimize mean absolute error in the number of objects per frame.

### Constraints

- Use a single intensity field without access to object coordinates or a training set.
- Count distinct detections without assuming a fixed number per frame.

## Measured results

With **Interior distance peaks**, mean absolute count error fell from 3.3125 to 1.6389. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · absolute count error (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Four-connected components above 0.45 | 3.3125 | — |
| A | Intensity peaks | 2.319444444 | +0.993055556 |
| B | **Interior distance peaks** · Winner | 1.638888889 | **+1.673611111** |

**Limits** · Nearly coincident objects can be invisible as separate peaks. Count error allows false positives to cancel misses.

## Interventions

### A. Intensity peaks

Count local maxima above 0.45 after Gaussian smoothing with sigma one.

### B. Interior distance peaks

Threshold at 0.45, then count maxima above 1.5 of the Euclidean distance to the nearest background pixel.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude counting components of the full foreground or peaks of distance to the background.
- **B** · Exclude maxima in the grayscale image or distance from the frame center.

</details>

## Paired observations

Independent simulations with NumPy default_rng seeds 17, 53 and 101. Average over 48 independently drawn 48 by 48 fields per seed. Place 7 to 14 spots uniformly at least five pixels inside the field. Add Gaussian noise of SD 0.08. Group adjacent maxima by four-connectivity using a 5 by 5 peak window.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 3.125 | 2.25 | 1.583333333 |
| 53 | 3.0625 | 1.958333333 | 1.479166667 |
| 101 | 3.75 | 2.75 | 1.854166667 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L981-L1017) · `vision.py` · `spots` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L65)
- [Case prompt](../../../oss/data/cases.jsonl#L65) · [Answer key](../../../oss/data/answers.jsonl#L65)

---

[← oss-q064](oss-q064.md) · [All cases](../../README.md) · [oss-q066 →](oss-q066.md)
