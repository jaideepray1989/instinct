# How can a reranker return the top 20 of 60,000 scores faster?

[Research Proposals](../../README.md) › [Performance](../README.md) › [CPU kernels and inference](README.md) · OSS experiments · `oss-p002`

## Problem

A reranker sorts 60,000 distinct floating-point scores in NumPy to return only the best 20 IDs.

**Objective** · Reduce mean process CPU time in microseconds per invocation on the stated input.

### Constraints

- Return indices sorted by descending score without modifying the input.
- Use one CPU thread. Preserve outputs to floating-point tolerance.

## Measured results

With **Partial selection**, mean CPU time per call fell from 1,391.1 µs to 104.36 µs. This intervention ranked first or tied for first in 9 of 9 paired observations.

**Metric** · CPU microseconds per call (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Full argsort | 1,391.109 | — |
| A | **Partial selection** · Winner | 104.356 | **+1,286.753** |
| B | Streaming heap | 7,268.438 | -5,877.33 |

**Limits** · The scores are simulated. Ties would require an explicit secondary rule.

## Interventions

### A. Partial selection

Partition at the cutoff and sort the selected slice.

### B. Streaming heap

Use Python heapq.nlargest on indices keyed by scores.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Returning the unsorted partition.
- **B** · Partitioning the score array.

</details>

## Paired observations

Warm up and compare outputs first. Rotate order over 9 rounds and average within each timed batch. Calls per batch in baseline and label order [2, 37, 1]. Repeat identical prebuilt inputs after warm-up. Synthetic arrays use NumPy generator seed 942.

Times are in microseconds per call, rounded to three decimal places. Hardware and software details are in the [release record](../../../oss/data/release.json).

| Round | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 1,429.045 | 103.545 | 7,287.902 |
| 2 | 1,412.426 | 101.191 | 7,337.015 |
| 3 | 1,428.088 | 106.553 | 7,383.644 |
| 4 | 1,397.532 | 106.838 | 7,369.574 |
| 5 | 1,363.712 | 104.254 | 7,243.466 |
| 6 | 1,306.682 | 102.977 | 7,177.597 |
| 7 | 1,425.114 | 109.376 | 7,217.857 |
| 8 | 1,368.644 | 103.514 | 7,201.533 |
| 9 | 1,388.734 | 100.953 | 7,197.357 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/runtime.py#L101-L125) · `runtime.py` · `selection` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L89)
- [Case prompt](../../../oss/data/cases.jsonl#L89) · [Answer key](../../../oss/data/answers.jsonl#L89)

---

[← oss-p001](oss-p001.md) · [All cases](../../README.md) · [oss-p003 →](oss-p003.md)
