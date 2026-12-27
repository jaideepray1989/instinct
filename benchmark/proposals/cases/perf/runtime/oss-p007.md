# How can a worker count scores at or above 512 cutoffs faster?

[Research Proposals](../../README.md) › [Performance](../README.md) › [CPU kernels and inference](README.md) · OSS experiments · `oss-p007`

## Problem

An evaluation worker needs the number of scores at or above each of 512 cutoffs for 60,000 new scores. It creates and counts a Boolean array once per cutoff.

**Objective** · Reduce mean process CPU time in microseconds per invocation on the stated input.

### Constraints

- Include preprocessing on each new score vector. Return exact counts for the supplied ordered cutoffs.
- Use one CPU thread. Preserve outputs to floating-point tolerance.

## Measured results

With **Sorted lookup**, mean CPU time per call fell from 5,815 µs to 591.88 µs. This intervention ranked first or tied for first in 9 of 9 paired observations.

**Metric** · CPU microseconds per call (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Loop over cutoffs | 5,815.047 | — |
| A | **Sorted lookup** · Winner | 591.88 | **+5,223.167** |
| B | Broadcast comparison | 30,788.688 | -24,973.642 |

**Limits** · The scores are simulated. The broadcast alternative needs a large temporary mask.

## Interventions

### A. Sorted lookup

Sort the scores and use left insertion points for all cutoffs.

### B. Broadcast comparison

Build all score-by-threshold comparisons and reduce by column.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Searching the unsorted input.
- **B** · Searching a sorted vector.

</details>

## Paired observations

Warm up and compare outputs first. Rotate order over 9 rounds and average within each timed batch. Calls per batch in baseline and label order [1, 6, 1]. Repeat identical prebuilt inputs after warm-up. Synthetic arrays use NumPy generator seed 942.

Times are in microseconds per call, rounded to three decimal places. Hardware and software details are in the [release record](../../../oss/data/release.json).

| Round | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 5,562.089 | 576.441 | 28,606.915 |
| 2 | 5,523.302 | 538.028 | 28,578.854 |
| 3 | 5,652.764 | 594.822 | 28,651.752 |
| 4 | 5,790.07 | 544.69 | 28,960.913 |
| 5 | 5,509.691 | 570.979 | 28,615.068 |
| 6 | 7,119.631 | 777.707 | 28,508.178 |
| 7 | 6,115.365 | 618.976 | 48,832.049 |
| 8 | 5,563.642 | 577.644 | 28,181.791 |
| 9 | 5,498.865 | 527.63 | 28,162.673 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/runtime.py#L276-L300) · `runtime.py` · `thresholds` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L94)
- [Case prompt](../../../oss/data/cases.jsonl#L94) · [Answer key](../../../oss/data/answers.jsonl#L94)

---

[← oss-p006](oss-p006.md) · [All cases](../../README.md) · [oss-p008 →](oss-p008.md)
