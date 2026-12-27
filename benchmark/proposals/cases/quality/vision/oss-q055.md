# How can unlabeled scans help a reader with three labeled samples per digit?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · OSS experiments · `oss-q055`

## Problem

A digit reader has three labeled scans per digit and a larger pool of unlabeled scans from the same training collection. It currently copies the label of the closest labeled image.

**Objective** · Maximize accuracy on future scans excluded from the unlabeled pool.

### Constraints

- Keep the label budget at 30, with no queries for additional labels.
- Use Euclidean pixel geometry. Do not use any test images to fit the model.

## Measured results

With **Neighborhood diffusion**, mean accuracy rose from 0.77574 to 0.89037. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · accuracy (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | 1-NN on the labeled subset alone | 0.77573734 | — |
| A | **Neighborhood diffusion** · Winner | 0.890372844 | **+0.114635504** |
| B | Dense diffusion | 0.804117974 | +0.028380634 |

**Limits** · Stratified seed selection assumes balanced labeling is possible. There are no unrelated classes in the pool.

## Interventions

### A. Neighborhood diffusion

Apply soft-clamped label spreading on a 16-nearest-neighbor graph.

### B. Dense diffusion

Apply soft-clamped label spreading using an RBF affinity with gamma 0.5.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude direct voting over labeled neighbors and fully connected Gaussian graphs.
- **B** · Exclude sparsifying the similarities to a nearest-neighbor graph.

</details>

## Paired observations

scikit-learn load_digits, intensities divided by 16. StratifiedKFold(3, shuffle=True, random_state=1978), with perturbation or sampling seeds 17, 53 and 101 in fold order. Sample three training labels per class without replacement. Hide all other training labels. LabelSpreading uses alpha=0.2 and up to 100 iterations.

| Fold | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 0.756260434 | 0.884808013 | 0.769616027 |
| 2 | 0.76293823 | 0.90984975 | 0.823038397 |
| 3 | 0.808013356 | 0.876460768 | 0.819699499 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L638-L671) · `vision.py` · `few-labels` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L55)
- [Case prompt](../../../oss/data/cases.jsonl#L55) · [Answer key](../../../oss/data/answers.jsonl#L55)

---

[← oss-q054](oss-q054.md) · [All cases](../../README.md) · [oss-q056 →](oss-q056.md)
