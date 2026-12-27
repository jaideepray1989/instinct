# Which identifier best matches a typo when several names fit one deletion?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Code models and tooling](README.md) · OSS experiments · `oss-q085`

## Problem

A spell checker repairs an identifier missing one character. It finds dictionary names that could produce the typo by deleting one character and chooses the lexicographically first. Multiple candidates are common among the cases sent for reranking.

**Objective** · Increase exact top-one accuracy among ambiguous corruptions.

### Constraints

- Keep the candidate set fixed. Consider only known names with four or more characters.
- You can use counts from training and the clean prefix of this file. Break any final ties lexicographically.

## Measured results

With **Local preference**, mean accuracy rose from 0.41115 to 0.83989. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · accuracy (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Lexicographic order | 0.41114815 | — |
| A | Global counts | 0.725635265 | +0.314487115 |
| B | **Local preference** · Winner | 0.839891579 | **+0.428743429** |

**Limits** · Corruptions are simulated. Single-candidate and out-of-dictionary repairs are outside the score.

## Interventions

### A. Global counts

Rank by training frequency alone.

### B. Local preference

Rank by count in the clean file prefix, then by training count.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · File-local counts.
- **B** · Adding the two counts into one score.

</details>

## Paired observations

Use 30 Python modules in scikit-learn 1.8.0. Within each of five packages, hold out file positions f and f+3 (zero based) for f=0,1,2. Train on the other 20 files. Delete character i modulo name length, where i is the zero-based NAME/OP position. Score only in-vocabulary identifiers with multiple repairs.

| Fold (f) | Baseline | A | B |
|---|---:|---:|---:|
| 0 | 0.422764228 | 0.756097561 | 0.804878049 |
| 1 | 0.401041667 | 0.697916667 | 0.859375 |
| 2 | 0.409638554 | 0.722891566 | 0.855421687 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/code.py#L552-L579) · `code.py` · `spell` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L85)
- [Case prompt](../../../oss/data/cases.jsonl#L85) · [Answer key](../../../oss/data/answers.jsonl#L85)

---

[← oss-q084](oss-q084.md) · [All cases](../../README.md) · [oss-q086 →](oss-q086.md)
