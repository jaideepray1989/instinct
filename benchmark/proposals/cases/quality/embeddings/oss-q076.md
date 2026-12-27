# How can 48 paired examples align the features of two image encoders?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Embeddings and clustering](README.md) · OSS experiments · `oss-q076`

## Problem

Two frozen image encoders produce 32-dimensional features in different bases. Their pairwise geometry is nearly preserved but corresponding coordinates disagree. Only 48 paired examples are available for learning a map from the old basis to the new one.

**Objective** · Minimize per-coordinate squared error on unseen feature pairs.

### Constraints

- Fit a linear map through the origin without tuning on evaluation pairs.
- Use only source features at inference and keep both encoders fixed.

## Measured results

With **Orthogonal fit**, mean coordinate MSE fell from 2.329 to 0.14053. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · coordinate MSE (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Reuse the source coordinates unchanged | 2.329002193 | — |
| A | **Orthogonal fit** · Winner | 0.140534448 | **+2.188467745** |
| B | Penalized regression | 0.236137115 | +2.092865078 |

**Limits** · These simulated embeddings follow a nearly isometric map. Real encoder changes can alter distances.

## Interventions

### A. Orthogonal fit

Solve the orthogonal Procrustes problem without translation or rescaling.

### B. Penalized regression

Fit multi-output ridge regression with alpha 1 and no intercept.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude generic least squares or adding an independently fitted scale.
- **B** · Exclude imposing an orthogonal weight matrix or learning a nonlinear mapping.

</details>

## Paired observations

Independent simulations with NumPy default_rng seeds 17, 53 and 101. Draw independent standard normal inputs for 48 training and 400 test pairs. Rotate by an orthogonal matrix from QR factorization of Gaussian noise and add Gaussian noise of SD 0.3.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 2.242765415 | 0.14352147 | 0.224097723 |
| 53 | 2.383696856 | 0.144888095 | 0.251662748 |
| 101 | 2.360544308 | 0.13319378 | 0.232650874 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L1367-L1401) · `vision.py` · `basis-transfer` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L76)
- [Case prompt](../../../oss/data/cases.jsonl#L76) · [Answer key](../../../oss/data/answers.jsonl#L76)

---

[← oss-q075](oss-q075.md) · [All cases](../../README.md) · [oss-q077 →](oss-q077.md)
