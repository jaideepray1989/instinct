# How should an editor complete a Python name after just two characters?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Code models and tooling](README.md) · OSS experiments · `oss-q084`

## Problem

A Python editor offers one completion after two characters of a name. Its dictionary ranks matching names by frequency in the training files. A file can introduce new identifiers.

**Objective** · Raise top-one completion accuracy on future identifier occurrences.

### Constraints

- Consider non-keyword names with at least four characters. Match the two-character prefix exactly.
- The current file can contribute only fully observed earlier names. Fall back to the existing dictionary for unseen prefixes.

## Measured results

With **Recency cache**, mean accuracy rose from 0.43785 to 0.64968. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · accuracy (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Training frequency per prefix | 0.437852199 | — |
| A | **Recency cache** · Winner | 0.649676459 | **+0.21182426** |
| B | Local popularity | 0.604348367 | +0.166496168 |

**Limits** · Each completed name becomes available after its turn even following a wrong guess.

## Interventions

### A. Recency cache

Return the last eligible identifier seen with this prefix in the current file.

### B. Local popularity

Use the most frequent eligible completion so far in this file, with ties going to first occurrence.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · A fixed-size list ranked by frequency.
- **B** · Adding training counts to local counts.

</details>

## Paired observations

Use 30 Python modules in scikit-learn 1.8.0. Within each of five packages, hold out file positions f and f+3 (zero based) for f=0,1,2. Train on the other 20 files. Score eligible NAME tokens in order and reset the cache for every file. Unknown targets count in the denominator.

| Fold (f) | Baseline | A | B |
|---|---:|---:|---:|
| 0 | 0.444365108 | 0.649886945 | 0.605855052 |
| 1 | 0.432288351 | 0.651973265 | 0.597708466 |
| 2 | 0.436903138 | 0.647169168 | 0.609481583 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/code.py#L524-L551) · `code.py` · `completion` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L84)
- [Case prompt](../../../oss/data/cases.jsonl#L84) · [Answer key](../../../oss/data/answers.jsonl#L84)

---

[← oss-q083](oss-q083.md) · [All cases](../../README.md) · [oss-q085 →](oss-q085.md)
