# How can a digit reader handle one-pixel shifts in scanned handwriting?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · OSS experiments · `oss-q051`

## Problem

A nearest-neighbor digit reader uses Euclidean distance between 8 by 8 grayscale patches. The training crops are centered, but a new scanner displaces each axis by up to one pixel.

**Objective** · Maximize held-out digit accuracy under the scanner shift.

### Constraints

- Apply the same deterministic preprocessing to stored and query crops.
- Keep one stored crop per example, the input size and the 1-NN rule.

## Measured results

With **Center on intensity mass**, mean accuracy rose from 0.56594 to 0.88703. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · accuracy (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | No alignment | 0.565943239 | — |
| A | **Center on intensity mass** · Winner | 0.887033945 | **+0.321090706** |
| B | Center on a tight box | 0.793544797 | +0.227601558 |

**Limits** · Resampling may discard strokes at the boundary. Real crop errors may include rotation.

## Interventions

### A. Center on intensity mass

Translate the intensity-weighted centroid to the crop center.

### B. Center on a tight box

Center the box enclosing pixels brighter than 25% of full scale.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude centering by the outermost active pixels.
- **B** · Exclude weighted means of coordinates and cropping followed by resizing.

</details>

## Paired observations

scikit-learn load_digits, intensities divided by 16. StratifiedKFold(3, shuffle=True, random_state=1978), with perturbation or sampling seeds 17, 53 and 101 in fold order. Translate each test axis independently by a uniform integer in {-1, 0, 1}. Use zero-filled bilinear shifts to align centers to (3.5, 3.5).

| Fold | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 0.559265442 | 0.879799666 | 0.789649416 |
| 2 | 0.592654424 | 0.903171953 | 0.804674457 |
| 3 | 0.54590985 | 0.878130217 | 0.786310518 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L501-L533) · `vision.py` · `registration` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L51)
- [Case prompt](../../../oss/data/cases.jsonl#L51) · [Answer key](../../../oss/data/answers.jsonl#L51)

---

[← q50-drone-small-objects](q50-drone-small-objects.md) · [All cases](../../README.md) · [oss-q052 →](oss-q052.md)
