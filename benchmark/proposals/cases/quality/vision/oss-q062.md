# Which ten coefficients best preserve a handwritten digit image?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · OSS experiments · `oss-q062`

## Problem

A digit archive keeps ten real coefficients per 8 by 8 glyph. Its orthonormal 2D cosine coder retains a low-frequency rectangle with five vertical and two horizontal frequency indices.

**Objective** · Minimize held-out pixel MSE after decoding.

### Constraints

- Use exactly ten real coordinates per image, with no adaptive coefficient positions.
- A fixed shared transform and mean may be estimated from training images. No quantization.

## Measured results

With **Learned principal axes**, mean squared intensity error fell from 0.12378 to 0.018518. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · mean squared intensity error (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Top-left 5 by 2 DCT block | 0.123784849 | — |
| A | Triangular frequencies | 0.056389112 | +0.067395737 |
| B | **Learned principal axes** · Winner | 0.018517871 | **+0.105266978** |

**Limits** · This controls coordinate count only. The shared PCA basis and mean incur extra storage.

## Interventions

### A. Triangular frequencies

Keep all cosine coefficients for which the two zero-based indices sum to at most three.

### B. Learned principal axes

Encode centered crops with their first ten training principal components.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude choosing by coefficient magnitude or rectangular truncation.
- **B** · Exclude fixed cosine masks and nonlinear autoencoders.

</details>

## Paired observations

scikit-learn load_digits, intensities divided by 16. StratifiedKFold(3, shuffle=True, random_state=1978), with perturbation or sampling seeds 17, 53 and 101 in fold order. Clip estimates to [0, 1] before measuring error on held-out pixels. Compare fixed DCT-II masks with full-SVD PCA fitted on clean training crops.

| Fold | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 0.124329036 | 0.056403418 | 0.018543987 |
| 2 | 0.124200061 | 0.056730865 | 0.018709044 |
| 3 | 0.122825452 | 0.056033054 | 0.018300581 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L878-L909) · `vision.py` · `transform` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L62)
- [Case prompt](../../../oss/data/cases.jsonl#L62) · [Answer key](../../../oss/data/answers.jsonl#L62)

---

[← oss-q061](oss-q061.md) · [All cases](../../README.md) · [oss-q063 →](oss-q063.md)
