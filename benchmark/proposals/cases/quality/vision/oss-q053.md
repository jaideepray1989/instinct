# How should a handwriting reader choose just six templates per digit?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · OSS experiments · `oss-q053`

## Problem

An embedded handwriting reader has room for exactly six grayscale templates per digit. It currently draws them uniformly without replacement within each class.

**Objective** · Maximize held-out recognition accuracy with the fixed template budget.

### Constraints

- Use only labeled training images to build the 60 templates.
- Do not change the Euclidean nearest-template decision or add a feature extractor.

## Measured results

With **Cluster representatives**, mean accuracy rose from 0.87813 to 0.97718. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · accuracy (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Six random templates per class | 0.878130217 | — |
| A | **Cluster representatives** · Winner | 0.977184196 | **+0.099053979** |
| B | Greedy coverage | 0.890929327 | +0.01279911 |

**Limits** · K-means uses five initializations. Equal numbers of templates need not imply equal storage precision.

## Interventions

### A. Cluster representatives

Use the six K-means centroids of each class as templates.

### B. Greedy coverage

Start with the sample nearest the class mean, then repeatedly pick the sample farthest from its closest selected exemplar.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude replacing each center with an observed image.
- **B** · Exclude picking all six farthest from the global mean in one step.

</details>

## Paired observations

scikit-learn load_digits, intensities divided by 16. StratifiedKFold(3, shuffle=True, random_state=1978), with perturbation or sampling seeds 17, 53 and 101 in fold order. All template construction is independent per class.

| Fold | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 0.889816361 | 0.969949917 | 0.886477462 |
| 2 | 0.889816361 | 0.986644407 | 0.879799666 |
| 3 | 0.85475793 | 0.974958264 | 0.906510851 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L568-L602) · `vision.py` · `exemplars` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L53)
- [Case prompt](../../../oss/data/cases.jsonl#L53) · [Answer key](../../../oss/data/answers.jsonl#L53)

---

[← oss-q052](oss-q052.md) · [All cases](../../README.md) · [oss-q054 →](oss-q054.md)
