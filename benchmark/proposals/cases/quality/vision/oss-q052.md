# Which training views help a digit reader recognize tilted handwriting?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · OSS experiments · `oss-q052`

## Problem

Training images show upright handwritten digits. Query crops can be rotated in either direction by up to 30 degrees. The reader finds the closest stored grayscale example in Euclidean distance.

**Objective** · Maximize accuracy on rotated queries.

### Constraints

- Use at most two extra views per training crop and preserve the original.
- Keep queries untouched, the canvas at 8 by 8 and prediction at one nearest neighbor.

## Measured results

With **Rotated views**, mean accuracy rose from 0.82081 to 0.95326. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · accuracy (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Store originals only | 0.820812465 | — |
| A | **Rotated views** · Winner | 0.953255426 | **+0.132442961** |
| B | Sheared views | 0.844741235 | +0.02392877 |

**Limits** · The nuisance distribution is specified in advance and may favor transformations of that kind.

## Interventions

### A. Rotated views

Add two copies rotated by plus and minus 20 degrees.

### B. Sheared views

Add opposite horizontal shears with slope magnitude 0.35 about mid-height.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude reflections and slant changes without rigid rotation.
- **B** · Exclude rigid rotation and vertical shears.

</details>

## Paired observations

scikit-learn load_digits, intensities divided by 16. StratifiedKFold(3, shuffle=True, random_state=1978), with perturbation or sampling seeds 17, 53 and 101 in fold order. Rotate queries by angles uniform on [-30, 30] degrees. All transforms use first-order interpolation about the patch center with zero padding.

| Fold | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 0.816360601 | 0.953255426 | 0.83639399 |
| 2 | 0.829716194 | 0.951585977 | 0.864774624 |
| 3 | 0.816360601 | 0.954924875 | 0.833055092 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L534-L567) · `vision.py` · `tilt` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L52)
- [Case prompt](../../../oss/data/cases.jsonl#L52) · [Answer key](../../../oss/data/answers.jsonl#L52)

---

[← oss-q051](oss-q051.md) · [All cases](../../README.md) · [oss-q053 →](oss-q053.md)
