# How can a camera estimate the orientation of a noisy fabric pattern?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · OSS experiments · `oss-q067`

## Problem

A fabric inspection camera sees a roughly sinusoidal grating with a period of five to ten pixels. A global structure tensor calculated from raw finite differences estimates its wave-vector axis, but additive noise has the same scale as the signal.

**Objective** · Minimize mean absolute angular error in degrees, modulo 180 degrees.

### Constraints

- Return one continuous or discretized direction per field without a training set.
- Do not use the actual frequency, phase or direction supplied by the simulator.

## Measured results

With **Smooth before gradients**, mean angular error (degrees) fell from 2.4728 to 1.1383. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · angular error (degrees) (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Principal orientation of the unsmoothed gradient tensor | 2.472788845 | — |
| A | **Smooth before gradients** · Winner | 1.138303078 | **+1.334485767** |
| B | Dominant Fourier bin | 2.400392776 | +0.072396069 |

**Limits** · The Fourier grid discretizes orientation. Synthetic gratings have no curvature or competing directions.

## Interventions

### A. Smooth before gradients

Apply a sigma-one Gaussian before computing the global gradient tensor.

### B. Dominant Fourier bin

Remove the mean and return the angle to a strongest non-DC Fourier bin.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude smoothing only the final tensor entries.
- **B** · Exclude fitting a spectral ridge or interpolating sub-bin peak positions.

</details>

## Paired observations

Independent simulations with NumPy default_rng seeds 17, 53 and 101. Average over 48 independently drawn 48 by 48 fields per seed. Draw a unit cosine with uniform orientation, phase and period and add white Gaussian noise of SD 1. Compare the normal to the stripes, identifying opposite directions.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 2.831697795 | 1.089880589 | 2.240554761 |
| 53 | 2.185961443 | 1.046912786 | 2.588837917 |
| 101 | 2.400707298 | 1.27811586 | 2.37178565 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L1052-L1086) · `vision.py` · `orientation` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L67)
- [Case prompt](../../../oss/data/cases.jsonl#L67) · [Answer key](../../../oss/data/answers.jsonl#L67)

---

[← oss-q066](oss-q066.md) · [All cases](../../README.md) · [oss-q068 →](oss-q068.md)
