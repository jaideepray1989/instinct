# How can a decoder reconstruct an 8×8 digit from a 4×4 thumbnail?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · OSS experiments · `oss-q061`

## Problem

A low-bandwidth scanner sends a 4 by 4 thumbnail created by averaging non-overlapping 2 by 2 blocks. The decoder repeats each received intensity in a 2 by 2 square.

**Objective** · Minimize MSE against held-out 8 by 8 originals.

### Constraints

- Use exactly one thumbnail at inference and no digit labels.
- Paired examples may be made by applying the same downsampler to training originals only.

## Measured results

With **Learned linear upsampling**, mean squared intensity error fell from 0.049744 to 0.021185. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · mean squared intensity error (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Nearest replication | 0.049743805 | — |
| A | Cubic resampling | 0.04704958 | +0.002694225 |
| B | **Learned linear upsampling** · Winner | 0.021185413 | **+0.028558392** |

**Limits** · The forward model is exact block averaging without sensor noise or JPEG artifacts.

## Interventions

### A. Cubic resampling

Upscale by a factor of two using cubic B-spline interpolation on pixel extents.

### B. Learned linear upsampling

Fit a ridge map with alpha 0.1 from all 16 thumbnail values to 64 output values.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude linear interpolation or fitting an upsampler to digit pairs.
- **B** · Exclude independent patch lookup and nonlinear neural upsampling.

</details>

## Paired observations

scikit-learn load_digits, intensities divided by 16. StratifiedKFold(3, shuffle=True, random_state=1978), with perturbation or sampling seeds 17, 53 and 101 in fold order. Clip estimates to [0, 1] before measuring error on held-out pixels. Downsample by area averaging. Score all 64 reconstructed pixels.

| Fold | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 0.049418836 | 0.04678426 | 0.021330143 |
| 2 | 0.050851889 | 0.047821465 | 0.021226014 |
| 3 | 0.048960691 | 0.046543014 | 0.021000083 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L846-L877) · `vision.py` · `upscale` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L61)
- [Case prompt](../../../oss/data/cases.jsonl#L61) · [Answer key](../../../oss/data/answers.jsonl#L61)

---

[← oss-q060](oss-q060.md) · [All cases](../../README.md) · [oss-q062 →](oss-q062.md)
