# How can a 9×9 averaging filter run faster with reflected image borders?

[Research Proposals](../../README.md) › [Performance](../README.md) › [CPU kernels and inference](README.md) · OSS experiments · `oss-p010`

## Problem

A vision pipeline builds overlapping views to average each 9 by 9 neighborhood in a 180 by 180 intensity image. It requires half-sample symmetric reflection at the border.

**Objective** · Reduce mean process CPU time in microseconds per invocation on the stated input.

### Constraints

- Return the entire image with identical border semantics and double precision.
- Use one CPU thread. Preserve outputs to floating-point tolerance.

## Measured results

With **Separable uniform filters**, mean CPU time per call fell from 7,210.3 µs to 186.98 µs. This intervention ranked first or tied for first in 9 of 9 paired observations.

**Metric** · CPU microseconds per call (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Pad and average windows | 7,210.323 | — |
| A | Direct stencil | 2,004.627 | +5,205.696 |
| B | **Separable uniform filters** · Winner | 186.981 | **+7,023.341** |

**Limits** · The benchmark uses simulated floating-point images. Integer rounding after each pass would change the comparison.

## Interventions

### A. Direct stencil

Convolve with an explicit 9 by 9 constant kernel using ndimage.

### B. Separable uniform filters

Apply width-nine uniform_filter1d along each axis in turn.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · A pair of one-dimensional filters.
- **B** · A single dense two-dimensional convolution.

</details>

## Paired observations

Warm up and compare outputs first. Rotate order over 9 rounds and average within each timed batch. Calls per batch in baseline and label order [1, 1, 19]. Repeat identical prebuilt inputs after warm-up. Synthetic arrays use NumPy generator seed 942.

Times are in microseconds per call, rounded to three decimal places. Hardware and software details are in the [release record](../../../oss/data/release.json).

| Round | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 7,220.241 | 1,961.594 | 185.106 |
| 2 | 7,169.175 | 1,964.648 | 185.865 |
| 3 | 7,186.24 | 1,983.707 | 188.348 |
| 4 | 7,147.503 | 1,990.877 | 188.481 |
| 5 | 7,217.988 | 2,028.684 | 186.184 |
| 6 | 7,189.404 | 2,044.657 | 186.729 |
| 7 | 7,226.5 | 1,989.825 | 187.093 |
| 8 | 7,299.98 | 2,087.982 | 186.812 |
| 9 | 7,235.874 | 1,989.665 | 188.215 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/runtime.py#L381-L410) · `runtime.py` · `blur` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L97)
- [Case prompt](../../../oss/data/cases.jsonl#L97) · [Answer key](../../../oss/data/answers.jsonl#L97)

---

[← oss-p009](oss-p009.md) · [All cases](../../README.md) · [oss-p011 →](oss-p011.md)
