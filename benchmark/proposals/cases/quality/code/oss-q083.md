# How can a formatter infer indentation changes between two Python lines?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Code models and tooling](README.md) · OSS experiments · `oss-q083`

## Problem

A formatter estimates the change in indentation between consecutive Python code lines. The old model applies the most frequent training delta to every line. Both stripped lines are available.

**Objective** · Maximize the fraction of indentation deltas predicted exactly.

### Constraints

- Use signed space counts and a single frequency table with a global fallback.
- Predict each transition separately without a parser or access to the target whitespace.

## Measured results

With **Boundary characters**, mean accuracy rose from 0.54325 to 0.88882. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · accuracy (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Global mode of indentation changes | 0.543248767 | — |
| A | Line ending | 0.782553182 | +0.239304415 |
| B | **Boundary characters** · Winner | 0.888819102 | **+0.345570335** |
| C | First field | 0.790291171 | +0.247042404 |

**Limits** · An accurate delta on an isolated line pair need not yield a valid full program.

## Interventions

### A. Line ending

Use the last non-space character of the previous line.

### B. Boundary characters

Combine the last visible character above and the first visible character below.

### C. First field

Pair the previous final character with the current first whitespace-delimited field.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Including a feature from the next line.
- **B** · Using the first whole word below.
- **C** · Only one character on each side.

</details>

## Paired observations

Use 30 Python modules in scikit-learn 1.8.0. Within each of five packages, hold out file positions f and f+3 (zero based) for f=0,1,2. Train on the other 20 files. Keep lines containing names or operators. Count leading whitespace characters and score each adjacent pair within a file.

| Fold (f) | Baseline | A | B | C |
|---|---:|---:|---:|---:|
| 0 | 0.560643845 | 0.791203809 | 0.901836318 | 0.805259578 |
| 1 | 0.537439268 | 0.778793941 | 0.883966848 | 0.78308088 |
| 2 | 0.531663187 | 0.777661795 | 0.880654141 | 0.782533055 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/code.py#L490-L523) · `code.py` · `indent` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L83)
- [Case prompt](../../../oss/data/cases.jsonl#L83) · [Answer key](../../../oss/data/answers.jsonl#L83)

---

[← oss-q082](oss-q082.md) · [All cases](../../README.md) · [oss-q084 →](oss-q084.md)
