# How can a camera measure the shift between two noisy views of a disk?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · OSS experiments · `oss-q069`

## Problem

A camera records two noisy views of a blurred disk. One is circularly shifted by whole pixels. The current offset is the difference between intensity centroids after clipping negatives to zero.

**Objective** · Minimize Euclidean displacement error in pixels.

### Constraints

- Estimate a single two-axis translation using only the pair of frames.
- Treat boundaries as periodic. No rotation, rescaling or template training.

## Measured results

With **Cross-correlation**, mean displacement error (pixels) fell from 1.4699 to 0.0069444. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · displacement error (pixels) (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Difference of nonnegative centroids | 1.469854905 | — |
| A | **Cross-correlation** · Winner | 0.006944444 | **+1.462910461** |
| B | Phase correlation | 1.32375043 | +0.146104475 |

**Limits** · The simulation has periodic motion and a shared shape. Untextured regions can amplify phase noise.

## Interventions

### A. Cross-correlation

Choose the peak of circular cross-correlation preserving frequency magnitudes.

### B. Phase correlation

Normalize the cross-spectrum to unit magnitude per bin and maximize its inverse transform.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude normalization to unit magnitude per frequency.
- **B** · Exclude raw correlation and global scalar normalization.

</details>

## Paired observations

Independent simulations with NumPy default_rng seeds 17, 53 and 101. Average over 48 independently drawn 48 by 48 fields per seed. Blur a disk with a sigma-1.2 Gaussian. Roll each axis by a uniform integer from -6 to 6. Add independent Gaussian noise of SD 0.12 to both frames.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 1.529304807 | 0.020833333 | 1.528573651 |
| 53 | 1.369953362 | 0 | 1.251646915 |
| 101 | 1.510306546 | 0 | 1.191030724 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L1122-L1155) · `vision.py` · `translation` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L69)
- [Case prompt](../../../oss/data/cases.jsonl#L69) · [Answer key](../../../oss/data/answers.jsonl#L69)

---

[← oss-q068](oss-q068.md) · [All cases](../../README.md) · [oss-q070 →](oss-q070.md)
