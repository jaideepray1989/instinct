# Which feature helps distinguish Python comments from code without a tokenizer?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Code models and tooling](README.md) · OSS experiments · `oss-q087`

## Problem

A lightweight source indexer distinguishes stripped comments from lines of Python code without a tokenizer at inference. A depth-five decision tree uses string length. There is room for one more scalar.

**Objective** · Improve macro F1 over code and comment fragments.

### Constraints

- Keep the tree depth and use only the current stripped string.
- Leading comment markers have already been removed from comments. Keep the length feature.

## Measured results

With **Syntax density**, mean macro F1 rose from 0.46938 to 0.82879. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · macro F1 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Length only | 0.469378614 | — |
| A | Space fraction | 0.750572553 | +0.281193939 |
| B | **Syntax density** · Winner | 0.828793411 | **+0.359414797** |
| C | Capitalization | 0.517385778 | +0.048007164 |

**Limits** · Inline comments can also occur inside the code-line class. Both views stay in the same fold.

## Interventions

### A. Space fraction

Add the fraction of characters that are spaces.

### B. Syntax density

Add the share of characters in ()[]{}=_ as one feature.

### C. Capitalization

Add the share of uppercase characters.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Raw word counts.
- **B** · Counting all punctuation.
- **C** · A binary initial-capital flag.

</details>

## Paired observations

Use 30 Python modules in scikit-learn 1.8.0. Within each of five packages, hold out file positions f and f+3 (zero based) for f=0,1,2. Train on the other 20 files. Use COMMENT tokens and lines containing NAME or OP, keeping stripped strings of length at least 12. Train one depth-five CART model per feature set.

| Fold (f) | Baseline | A | B | C |
|---|---:|---:|---:|---:|
| 0 | 0.472894078 | 0.712389782 | 0.798631839 | 0.498552339 |
| 1 | 0.471783296 | 0.769705266 | 0.835624045 | 0.532907994 |
| 2 | 0.463458466 | 0.769622612 | 0.85212435 | 0.520697001 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/code.py#L615-L649) · `code.py` · `lines` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L87)
- [Case prompt](../../../oss/data/cases.jsonl#L87) · [Answer key](../../../oss/data/answers.jsonl#L87)

---

[← oss-q086](oss-q086.md) · [All cases](../../README.md) · [p03-cpu-speculative-decoding →](../../perf/slm/p03-cpu-speculative-decoding.md)
