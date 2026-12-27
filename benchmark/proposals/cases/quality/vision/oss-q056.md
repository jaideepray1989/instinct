# How can a scanner detect a digit missing from its training set?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · OSS experiments · `oss-q056`

## Problem

A scanning line accepts nine familiar digit classes. A new digit may appear along with normal traffic. The current novelty score is distance to the overall mean of accepted crops.

**Objective** · Maximize held-out AUROC for identifying the unfamiliar digit.

### Constraints

- Fit one unsupervised detector using only unlabeled accepted training crops.
- Use the raw 64 intensities and return one continuous anomaly score per new crop.

## Measured results

With **Local density ratio**, mean novelty AUROC rose from 0.17215 to 0.95556. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · novelty AUROC (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Distance from the training mean | 0.172148214 | — |
| A | Isolation trees | 0.445418234 | +0.27327002 |
| B | **Local density ratio** · Winner | 0.955563346 | **+0.783415132** |

**Limits** · Only digit eight is withheld. A centrally located new class can invert the global distance ranking.

## Interventions

### A. Isolation trees

Use an isolation forest with 100 trees to score each query by isolation depth.

### B. Local density ratio

Fit local outlier factor in novelty mode with 15 neighbors.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude a supervised random forest or density estimated from nearest neighbors.
- **B** · Exclude plain nearest distance or fitting LOF on the combined train and query set.

</details>

## Paired observations

scikit-learn load_digits, intensities divided by 16. StratifiedKFold(3, shuffle=True, random_state=1978), with perturbation or sampling seeds 17, 53 and 101 in fold order. Remove every eight from training. Score all held-out crops with eights as positives, using Euclidean mean distance or negated detector score_samples.

| Fold | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 0.150583211 | 0.389126139 | 0.958920263 |
| 2 | 0.160877048 | 0.477149595 | 0.943495443 |
| 3 | 0.204984384 | 0.469978966 | 0.964274332 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L672-L705) · `vision.py` · `novelty` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L56)
- [Case prompt](../../../oss/data/cases.jsonl#L56) · [Answer key](../../../oss/data/answers.jsonl#L56)

---

[← oss-q055](oss-q055.md) · [All cases](../../README.md) · [oss-q057 →](oss-q057.md)
