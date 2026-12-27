# Which four gray levels minimize pixel error in digit images?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · OSS experiments · `oss-q063`

## Problem

A display controller maps each digit pixel independently to one of four shared gray levels. The current palette spaces levels evenly from pure black through pure white.

**Objective** · Minimize held-out squared quantization error.

### Constraints

- Preserve exactly four real reconstruction levels shared across all images.
- Assign each pixel to its nearest level, without dithering or test-time fitting.

## Measured results

With **Distribution-adapted palette**, mean squared intensity error fell from 0.0042643 to 0.0036561. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · mean squared intensity error (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Palette 0, 1/3, 2/3, 1 | 0.004264332 | — |
| A | Bin centers | 0.011350977 | -0.007086645 |
| B | **Distribution-adapted palette** · Winner | 0.003656121 | **+0.000608211** |

**Limits** · Frequent black background pixels receive full weight. The objective omits subjective contrast.

## Interventions

### A. Bin centers

Use the four midpoints of equal-width intervals across [0,1].

### B. Distribution-adapted palette

Cluster all training intensities with scalar K-means at k=4.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude equally spaced levels including both endpoints.
- **B** · Exclude clustering whole images or computing four quantiles.

</details>

## Paired observations

scikit-learn load_digits, intensities divided by 16. StratifiedKFold(3, shuffle=True, random_state=1978), with perturbation or sampling seeds 17, 53 and 101 in fold order. Clip estimates to [0, 1] before measuring error on held-out pixels. Training and test intensities lie on the 17-point optical digits scale.

| Fold | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 0.004203229 | 0.011351418 | 0.003526725 |
| 2 | 0.004312823 | 0.011344897 | 0.003623794 |
| 3 | 0.004276944 | 0.011356615 | 0.003817844 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L910-L941) · `vision.py` · `palette` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L63)
- [Case prompt](../../../oss/data/cases.jsonl#L63) · [Answer key](../../../oss/data/answers.jsonl#L63)

---

[← oss-q062](oss-q062.md) · [All cases](../../README.md) · [oss-q064 →](oss-q064.md)
