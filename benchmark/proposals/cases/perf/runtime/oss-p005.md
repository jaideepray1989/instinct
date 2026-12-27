# How can a decision tree classify 256 digit images faster?

[Research Proposals](../../README.md) › [Performance](../README.md) › [CPU kernels and inference](README.md) · OSS experiments · `oss-p005`

## Problem

A digit recognition worker has 256 feature vectors ready and currently calls a fitted scikit-learn decision tree once per image.

**Objective** · Reduce mean process CPU time in microseconds per invocation on the stated input.

### Constraints

- Keep the depth-ten tree, float64 input and original output order. All requests arrive together.
- Use one CPU thread. Preserve outputs to floating-point tolerance.

## Measured results

With **Full batch**, mean CPU time per call fell from 9,795.7 µs to 57.848 µs. This intervention ranked first or tied for first in 9 of 9 paired observations.

**Metric** · CPU microseconds per call (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Single-row calls | 9,795.716 | — |
| A | Microbatch 16 | 665.162 | +9,130.554 |
| B | **Full batch** · Winner | 57.848 | **+9,737.868** |

**Limits** · The first 1,000 UCI digits fit the tree. The benchmark excludes queueing and tree training.

## Interventions

### A. Microbatch 16

Call predict on contiguous batches of 16 and concatenate.

### B. Full batch

Use a single predict call for all 256 images.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · A batch size other than 16.
- **B** · Chunking the inputs.

</details>

## Paired observations

Warm up and compare outputs first. Rotate order over 9 rounds and average within each timed batch. Calls per batch in baseline and label order [1, 5, 71]. Repeat identical prebuilt inputs after warm-up. Synthetic arrays use NumPy generator seed 942.

Times are in microseconds per call, rounded to three decimal places. Hardware and software details are in the [release record](../../../oss/data/release.json).

| Round | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 9,703.702 | 708.145 | 55.261 |
| 2 | 9,634.318 | 654.097 | 53.445 |
| 3 | 9,910.4 | 641.941 | 61.457 |
| 4 | 9,564.805 | 714.986 | 56.807 |
| 5 | 10,161.705 | 638.337 | 59.661 |
| 6 | 9,670.303 | 651.086 | 60.61 |
| 7 | 9,694.108 | 673.346 | 57.439 |
| 8 | 9,870.841 | 652.819 | 53.843 |
| 9 | 9,951.262 | 651.705 | 62.111 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/runtime.py#L214-L238) · `runtime.py` · `dispatch` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L92)
- [Case prompt](../../../oss/data/cases.jsonl#L92) · [Answer key](../../../oss/data/answers.jsonl#L92)

---

[← oss-p004](oss-p004.md) · [All cases](../../README.md) · [oss-p006 →](oss-p006.md)
