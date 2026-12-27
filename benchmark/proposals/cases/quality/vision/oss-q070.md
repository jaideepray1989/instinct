# How can a sensor remove horizontal bands that repeat every four rows?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · OSS experiments · `oss-q070`

## Problem

A sensor adds horizontal brightness bands of known period four rows to grayscale images of smooth disks. The phase varies from frame to frame. Images currently pass through unchanged.

**Objective** · Minimize squared pixel error relative to the clean image.

### Constraints

- Preserve the spatial grid and average brightness.
- Process one frame at a time without access to the actual phase or clean image.

## Measured results

With **Frequency notch**, mean pixel MSE fell from 0.02 to 0.000000405. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · pixel MSE (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Unfiltered frame | 0.02 | — |
| A | Period average | 0.000928165 | +0.019071835 |
| B | **Frequency notch** · Winner | 0.000000405 | **+0.019999595** |

**Limits** · The interference lies exactly on the discrete frequency grid. The clean signal can also occupy those bins.

## Interventions

### A. Period average

Average four consecutive rows along each column using circular boundaries.

### B. Frequency notch

Zero just the conjugate pair at ±1/4 cycles per row and zero horizontal frequency.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude a 2D box blur or differencing rows.
- **B** · Exclude removing whole frequency rows or broader low-pass filtering.

</details>

## Paired observations

Independent simulations with NumPy default_rng seeds 17, 53 and 101. Average over 48 independently drawn 48 by 48 fields per seed. Add a row sinusoid of amplitude 0.2 with random phase to a sigma-1.2 blurred unit disk. No other noise.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 0.02 | 0.000914899 | 0.000000411 |
| 53 | 0.02 | 0.000923622 | 0.000000351 |
| 101 | 0.02 | 0.000945974 | 0.000000452 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L1156-L1188) · `vision.py` · `banding` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L70)
- [Case prompt](../../../oss/data/cases.jsonl#L70) · [Answer key](../../../oss/data/answers.jsonl#L70)

---

[← oss-q069](oss-q069.md) · [All cases](../../README.md) · [oss-q071 →](oss-q071.md)
