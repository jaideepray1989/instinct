# How can a scanner remove salt-and-pepper noise without losing thin strokes?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · OSS experiments · `oss-q057`

## Problem

The scanner occasionally replaces a pixel with either extreme of the grayscale range. Thin strokes in 8 by 8 digit patches can look like isolated dark or bright defects.

**Objective** · Minimize mean squared error against the clean held-out images.

### Constraints

- Use a single pass with a 3 by 3 neighborhood and reflected edges.
- Process each patch independently without labels, training data or a corruption mask.

## Measured results

With **Selective median**, mean squared intensity error fell from 0.069165 to 0.044224. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · mean squared intensity error (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Pass the corrupted scan through | 0.069164788 | — |
| A | Median everywhere | 0.063073466 | +0.006091322 |
| B | **Selective median** · Winner | 0.044224403 | **+0.024940385** |

**Limits** · Only isolated independent corruptions are simulated. No missing blocks or optical blur are included.

## Interventions

### A. Median everywhere

Replace every pixel by its 3 by 3 median.

### B. Selective median

Use the neighborhood median only if the absolute residual exceeds 0.70 of full scale.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude switching between the input and median according to residual size.
- **B** · Exclude absolute brightness thresholds and unconditional filtering.

</details>

## Paired observations

scikit-learn load_digits, intensities divided by 16. StratifiedKFold(3, shuffle=True, random_state=1978), with perturbation or sampling seeds 17, 53 and 101 in fold order. Clip estimates to [0, 1] before measuring error on held-out pixels. With independent probability 0.08 each, set a pixel to black or white.

| Fold | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 0.069056745 | 0.06351355 | 0.045177632 |
| 2 | 0.068640096 | 0.062975544 | 0.044087049 |
| 3 | 0.069797522 | 0.062731302 | 0.043408529 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L714-L745) · `vision.py` · `impulses` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L57)
- [Case prompt](../../../oss/data/cases.jsonl#L57) · [Answer key](../../../oss/data/answers.jsonl#L57)

---

[← oss-q056](oss-q056.md) · [All cases](../../README.md) · [oss-q058 →](oss-q058.md)
