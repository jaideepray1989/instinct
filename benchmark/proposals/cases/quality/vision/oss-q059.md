# How can a scanner reconstruct a failed column in an 8×8 digit image?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · OSS experiments · `oss-q059`

## Problem

One fixed sensor column, the fifth of eight, has failed. A fallback fills each missing entry with its average at that location in a clean digit archive.

**Objective** · Minimize held-out squared error on the eight missing pixels alone.

### Constraints

- Leave the other seven columns unchanged.
- Use only complete training images and observed query pixels, without class labels.

## Measured results

With **Global conditional prediction**, mean missing-column MSE fell from 0.11916 to 0.053348. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · missing-column MSE (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Training mean at each missing coordinate | 0.119156488 | — |
| A | Horizontal interpolation | 0.123175467 | -0.004018979 |
| B | **Global conditional prediction** · Winner | 0.05334784 | **+0.065808648** |

**Limits** · The defect location is fixed and the training archive is complete. Other masks require new fits.

## Interventions

### A. Horizontal interpolation

Fill each missing entry with the average of the adjoining columns in its row.

### B. Global conditional prediction

Fit multi-output ridge regression with alpha 1 from all 56 visible pixels to the eight missing entries.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude vertically averaging the missing column or fitting a predictor.
- **B** · Exclude independent local fits based only on adjacent pixels.

</details>

## Paired observations

scikit-learn load_digits, intensities divided by 16. StratifiedKFold(3, shuffle=True, random_state=1978), with perturbation or sampling seeds 17, 53 and 101 in fold order. Clip estimates to [0, 1] before measuring error on held-out pixels. Hide zero-based column 4 of every test image.

| Fold | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 0.120466358 | 0.12541186 | 0.054541367 |
| 2 | 0.118930516 | 0.122609745 | 0.05121888 |
| 3 | 0.118072591 | 0.121504795 | 0.054283272 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L778-L812) · `vision.py` · `dead-column` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L59)
- [Case prompt](../../../oss/data/cases.jsonl#L59) · [Answer key](../../../oss/data/answers.jsonl#L59)

---

[← oss-q058](oss-q058.md) · [All cases](../../README.md) · [oss-q060 →](oss-q060.md)
