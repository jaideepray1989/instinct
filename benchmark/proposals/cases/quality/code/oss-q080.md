# Which nearby tokens help restore a missing Python separator?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Code models and tooling](README.md) · OSS experiments · `oss-q080`

## Problem

A repair tool replaces a single missing Python separator. It currently looks at the token directly before the hole. The tokenizer retains only names and operators, including punctuation.

**Objective** · Increase exact recovery of the hidden separator on unseen modules.

### Constraints

- Choose from dot, comma, equals and colon.
- Use frequency tables with a global majority fallback. The hole position is known.

## Measured results

With **Joint context**, mean accuracy rose from 0.67159 to 0.71344. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · accuracy (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Left token | 0.671590844 | — |
| A | Right context | 0.637346654 | -0.03424419 |
| B | **Joint context** · Winner | 0.713440182 | **+0.041849338** |

**Limits** · The tokenizer hides literal values and newlines. The tool receives the exact gap position.

## Interventions

### A. Right context

Look up the separator by the following token alone.

### B. Joint context

Use an ordered pair of adjacent tokens around the hole.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Using both neighbors.
- **B** · Two independent votes.

</details>

## Paired observations

Use 30 Python modules in scikit-learn 1.8.0. Within each of five packages, hold out file positions f and f+3 (zero based) for f=0,1,2. Train on the other 20 files. Keep NAME and OP tokens in source order. Score interior positions only. Predict the most frequent training label per key and use the global mode for unseen keys. Mask each eligible separator separately.

| Fold (f) | Baseline | A | B |
|---|---:|---:|---:|
| 0 | 0.676597272 | 0.639148122 | 0.72995932 |
| 1 | 0.660345747 | 0.640012185 | 0.723935725 |
| 2 | 0.677829513 | 0.632879656 | 0.686425501 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/code.py#L394-L421) · `code.py` · `infill` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L80)
- [Case prompt](../../../oss/data/cases.jsonl#L80) · [Answer key](../../../oss/data/answers.jsonl#L80)

---

[← oss-q079](oss-q079.md) · [All cases](../../README.md) · [oss-q081 →](oss-q081.md)
