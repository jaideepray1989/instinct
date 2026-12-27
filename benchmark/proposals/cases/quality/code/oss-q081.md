# How can an editor predict whether a Python identifier starts a call?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Code models and tooling](README.md) · OSS experiments · `oss-q081`

## Problem

An editor predicts whether an identifier is immediately followed by an opening parenthesis in a stream of names and operators. It uses a majority vote keyed by the identifier itself.

**Objective** · Raise binary token accuracy for non-keyword identifiers.

### Constraints

- Use a single discrete lookup table with the global majority for unknown keys.
- Only the current identifier and past tokens are available.

## Measured results

With **Previous-token context**, mean accuracy rose from 0.94808 to 0.96124. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · accuracy (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Complete identifier | 0.948084887 | — |
| A | **Previous-token context** · Winner | 0.961244302 | **+0.013159415** |
| B | Attribute context | 0.950249356 | +0.002164469 |
| C | Name suffix | 0.911313105 | -0.036771782 |

**Limits** · Parentheses include declarations. Most identifiers have no following opening parenthesis.

## Interventions

### A. Previous-token context

Key by the previous token and full identifier.

### B. Attribute context

Add a flag for a preceding dot to the name.

### C. Name suffix

Keep only the last three characters of the name as the key.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Compressing the previous token to one flag.
- **B** · Using the exact previous token.
- **C** · Adding suffixes alongside full names.

</details>

## Paired observations

Use 30 Python modules in scikit-learn 1.8.0. Within each of five packages, hold out file positions f and f+3 (zero based) for f=0,1,2. Train on the other 20 files. Keep NAME and OP tokens in source order. Score interior positions only. Predict the most frequent training label per key and use the global mode for unseen keys.

| Fold (f) | Baseline | A | B | C |
|---|---:|---:|---:|---:|
| 0 | 0.949615047 | 0.966962284 | 0.952148913 | 0.917746808 |
| 1 | 0.94706282 | 0.957316697 | 0.949657175 | 0.908888752 |
| 2 | 0.947576792 | 0.959453925 | 0.94894198 | 0.907303754 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/code.py#L422-L455) · `code.py` · `calls` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L81)
- [Case prompt](../../../oss/data/cases.jsonl#L81) · [Answer key](../../../oss/data/answers.jsonl#L81)

---

[← oss-q080](oss-q080.md) · [All cases](../../README.md) · [oss-q082 →](oss-q082.md)
