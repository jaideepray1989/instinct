# How can a scanner reduce Gaussian noise in low-resolution glyphs?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · OSS experiments · `oss-q058`

## Problem

A sensor adds approximately independent Gaussian noise to low-resolution glyph images. An archive of clean, unpaired glyphs from the same alphabet is available.

**Objective** · Minimize pixel MSE between restored and clean held-out glyphs.

### Constraints

- Use one noisy 8 by 8 measurement per query and no class labels.
- Do not include the clean evaluation glyphs in the reference archive.

## Measured results

With **Reference averaging**, mean squared intensity error fell from 0.037405 to 0.015852. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · mean squared intensity error (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Clip the noisy input | 0.037405179 | — |
| A | **Reference averaging** · Winner | 0.015851782 | **+0.021553397** |
| B | Gaussian smoothing | 0.030889954 | +0.006515225 |

**Limits** · Retrieval has access to clean examples and a larger memory budget. Pixel error does not measure legibility.

## Interventions

### A. Reference averaging

Average the five clean training images nearest the noisy query in Euclidean distance.

### B. Gaussian smoothing

Convolve the noisy crop with a Gaussian of sigma 0.6 pixels.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude matching within-image patches or weighting neighbors by distance.
- **B** · Exclude matching against other scans or using a nonlinear median filter.

</details>

## Paired observations

scikit-learn load_digits, intensities divided by 16. StratifiedKFold(3, shuffle=True, random_state=1978), with perturbation or sampling seeds 17, 53 and 101 in fold order. Clip estimates to [0, 1] before measuring error on held-out pixels. Add zero-mean Gaussian noise with standard deviation 0.25 before restoration.

| Fold | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 0.037243316 | 0.015913335 | 0.030840454 |
| 2 | 0.03754469 | 0.015724662 | 0.031102111 |
| 3 | 0.03742753 | 0.015917349 | 0.030727296 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L746-L777) · `vision.py` · `read-noise` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L58)
- [Case prompt](../../../oss/data/cases.jsonl#L58) · [Answer key](../../../oss/data/answers.jsonl#L58)

---

[← oss-q057](oss-q057.md) · [All cases](../../README.md) · [oss-q059 →](oss-q059.md)
