# How can a decoder undo known optical blur in noisy glyph images?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · OSS experiments · `oss-q060`

## Problem

An optical simulator attenuates high frequencies of tiny grayscale glyphs with a known Gaussian transfer function of width 0.9 pixels. Additive white noise follows the blur.

**Objective** · Minimize reconstruction MSE against the clean image.

### Constraints

- Use one observation, no learned prior and no class information.
- Preserve resolution and account for the simulator's circular convolution.

## Measured results

With **Damped inverse**, mean squared intensity error fell from 0.042948 to 0.020412. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · mean squared intensity error (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Return the observed image | 0.04294756 | — |
| A | Unsharp mask | 0.025142198 | +0.017805362 |
| B | **Damped inverse** · Winner | 0.020411806 | **+0.022535754** |

**Limits** · The damping assumes this noise regime. The unsharp mask uses reflected boundaries.

## Interventions

### A. Unsharp mask

Add 1.5 times the residual from a sigma-one Gaussian smoothing of the observation.

### B. Damped inverse

Use the Fourier filter H/(H²+0.02) for the specified real transfer H.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude direct inversion of the optical transfer function.
- **B** · Exclude dividing directly by H or applying only a high-pass boost.

</details>

## Paired observations

scikit-learn load_digits, intensities divided by 16. StratifiedKFold(3, shuffle=True, random_state=1978), with perturbation or sampling seeds 17, 53 and 101 in fold order. Clip estimates to [0, 1] before measuring error on held-out pixels. Multiply Fourier coefficients by exp(-2π²·0.9²·squared frequency), then add Gaussian noise of SD 0.03.

| Fold | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 0.043010947 | 0.025159823 | 0.020343701 |
| 2 | 0.043194307 | 0.02530115 | 0.020559085 |
| 3 | 0.042637426 | 0.024965621 | 0.020332632 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L813-L845) · `vision.py` · `optics` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L60)
- [Case prompt](../../../oss/data/cases.jsonl#L60) · [Answer key](../../../oss/data/answers.jsonl#L60)

---

[← oss-q059](oss-q059.md) · [All cases](../../README.md) · [oss-q061 →](oss-q061.md)
