# How much byte history helps compress unfamiliar Python code?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Code models and tooling](README.md) · OSS experiments · `oss-q078`

## Problem

A small offline Python compressor counts successor bytes given the last byte. Its tables fit in memory, but it spends many bits on repeated syntax and indentation.

**Objective** · Reduce the average bits per byte assigned to unseen source files.

### Constraints

- Use a static count model with add-0.01 smoothing over 256 values.
- Condition on at most three preceding bytes and keep the byte alphabet.

## Measured results

With **Interpolated orders**, mean bits per byte fell from 3.6109 to 2.2612. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · bits per byte (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | One preceding byte | 3.61090915 | — |
| A | Order two | 2.717866393 | +0.893042757 |
| B | Order three | 2.330956526 | +1.279952624 |
| C | **Interpolated orders** · Winner | 2.261156058 | **+1.349753092** |

**Limits** · The mixture fixes the weights before scoring. Longer contexts need more table space.

## Interventions

### A. Order two

Condition counts on the previous pair of bytes only.

### B. Order three

Use an unblended three-byte history.

### C. Interpolated orders

Mix predictions for history lengths 0, 1, 2 and 3 with weights 5%, 15%, 30% and 50%.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Combining multiple orders.
- **B** · A mixture with shorter contexts.
- **C** · Choosing a single order by frequency.

</details>

## Paired observations

Use 30 Python modules in scikit-learn 1.8.0. Within each of five packages, hold out file positions f and f+3 (zero based) for f=0,1,2. Train on the other 20 files. Score bytes from offset 3 to the end of the first 16,000 UTF-8 bytes per file. Use add-0.01 smoothing over 256 bytes and average negative log2 probability.

| Fold (f) | Baseline | A | B | C |
|---|---:|---:|---:|---:|
| 0 | 3.576995301 | 2.670466938 | 2.272420171 | 2.22082531 |
| 1 | 3.591639623 | 2.667749135 | 2.288470166 | 2.228431484 |
| 2 | 3.664092525 | 2.815383106 | 2.431979242 | 2.33421138 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/code.py#L326-L360) · `code.py` · `history` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L78)
- [Case prompt](../../../oss/data/cases.jsonl#L78) · [Answer key](../../../oss/data/answers.jsonl#L78)

---

[← q53-emotion-text-rare-classes](../nlp/q53-emotion-text-rare-classes.md) · [All cases](../../README.md) · [oss-q079 →](oss-q079.md)
