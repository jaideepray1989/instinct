# How can a pipeline compute every 256-sample moving average faster?

[Research Proposals](../../README.md) › [Performance](../README.md) › [CPU kernels and inference](README.md) · OSS experiments · `oss-p004`

## Problem

A time-series pipeline averages every complete 256-sample window over a 42,000-value float64 trace. It currently takes the mean of an overlapping NumPy sliding-window view.

**Objective** · Reduce mean process CPU time in microseconds per invocation on the stated input.

### Constraints

- Produce every valid mean in order, with stride one and no padding.
- Use one CPU thread. Preserve outputs to floating-point tolerance.

## Measured results

With **Running prefix differences**, mean CPU time per call fell from 3,017.2 µs to 223.39 µs. This intervention ranked first or tied for first in 9 of 9 paired observations.

**Metric** · CPU microseconds per call (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Mean over sliding windows | 3,017.17 | — |
| A | **Running prefix differences** · Winner | 223.391 | **+2,793.779** |
| B | Direct convolution | 1,674.706 | +1,342.464 |

**Limits** · The synthetic trace has moderate dynamic range. Long or poorly scaled traces can suffer cancellation.

## Interventions

### A. Running prefix differences

Subtract prefix sums 256 positions apart and scale.

### B. Direct convolution

Run NumPy valid convolution with a fixed uniform kernel.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · A weighted filter with a nonuniform kernel.
- **B** · Using FFT convolution.

</details>

## Paired observations

Warm up and compare outputs first. Rotate order over 9 rounds and average within each timed batch. Calls per batch in baseline and label order [1, 17, 2]. Repeat identical prebuilt inputs after warm-up. Synthetic arrays use NumPy generator seed 942.

Times are in microseconds per call, rounded to three decimal places. Hardware and software details are in the [release record](../../../oss/data/release.json).

| Round | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 3,000.922 | 221.594 | 1,665.006 |
| 2 | 3,031.618 | 219.648 | 1,671.852 |
| 3 | 2,982.625 | 228.889 | 1,669.954 |
| 4 | 3,058.538 | 223.417 | 1,696.674 |
| 5 | 2,983.216 | 221.039 | 1,677.334 |
| 6 | 3,000.782 | 221.111 | 1,670.239 |
| 7 | 3,051.398 | 232.854 | 1,674.095 |
| 8 | 3,039.14 | 220.428 | 1,670.194 |
| 9 | 3,006.291 | 221.54 | 1,677.004 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/runtime.py#L178-L205) · `runtime.py` · `rolling` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L91)
- [Case prompt](../../../oss/data/cases.jsonl#L91) · [Answer key](../../../oss/data/answers.jsonl#L91)

---

[← oss-p003](oss-p003.md) · [All cases](../../README.md) · [oss-p005 →](oss-p005.md)
