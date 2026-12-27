# How can a migration tool restore missing underscores in Python names?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Code models and tooling](README.md) · OSS experiments · `oss-q082`

## Problem

A code migration strips underscores from lower-case snake case identifiers. The recovery model votes on each gap using the adjacent two letters. Training files still have the original spellings.

**Objective** · Improve per-gap accuracy of underscore restoration.

### Constraints

- Only lower-case alphabetic components are in scope. Keep the letters intact.
- Predict each internal gap with a count table and fall back to the majority label.

## Measured results

With **Four-letter window**, mean accuracy rose from 0.94796 to 0.97113. This intervention ranked first or tied for first in 2 of 3 paired observations.

**Metric** · accuracy (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | One letter per side | 0.947964182 | — |
| A | **Four-letter window** · Winner | 0.971128466 | **+0.023164284** |
| B | Whole split | 0.969434697 | +0.021470515 |
| C | Prefix only | 0.963581109 | +0.015616927 |

**Limits** · Repeated names can occur across files. Accuracy counts non-boundaries and the leading methods are close.

## Interventions

### A. Four-letter window

Take up to two letters on each side.

### B. Whole split

Key by the complete prefix and suffix at the gap.

### C. Prefix only

Use every letter before the gap, with no suffix.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Two letters total.
- **B** · A truncated window.
- **C** · Fixed-length left context.

</details>

## Paired observations

Use 30 Python modules in scikit-learn 1.8.0. Within each of five packages, hold out file positions f and f+3 (zero based) for f=0,1,2. Train on the other 20 files. Extract non-keyword names matching [a-z]+(_[a-z]+)*. Score every internal letter boundary, including negatives.

| Fold (f) | Baseline | A | B | C |
|---|---:|---:|---:|---:|
| 0 | 0.948534887 | 0.973019141 | 0.969668433 | 0.963010819 |
| 1 | 0.945900865 | 0.971585038 | 0.969105187 | 0.964352139 |
| 2 | 0.949456793 | 0.968781219 | 0.96953047 | 0.96338037 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/code.py#L456-L489) · `code.py` · `split` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L82)
- [Case prompt](../../../oss/data/cases.jsonl#L82) · [Answer key](../../../oss/data/answers.jsonl#L82)

---

[← oss-q081](oss-q081.md) · [All cases](../../README.md) · [oss-q083 →](oss-q083.md)
