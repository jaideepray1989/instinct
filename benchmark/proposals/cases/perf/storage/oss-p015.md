# Which compact pixel format preserves all 17 gray levels and direct access?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Storage and compression](README.md) · OSS experiments · `oss-p015`

## Problem

An optical digit loader exposes scalar intensities as float64. The dataset specification guarantees integers from zero through sixteen.

**Objective** · Minimize mean payload size in bytes across the three shards.

### Constraints

- Store uncompressed arrays supporting direct per-pixel lookup. Return the original intensities at the model boundary.
- Restore every input exactly. Count payload buffers only, excluding object headers.

## Measured results

With **Integer intensities**, mean payload size fell from 306,688 bytes to 38,336 bytes. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · payload bytes (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Raw float64 samples | 306,688 | — |
| A | Indexed palette | 38,472 | +268,216 |
| B | **Integer intensities** · Winner | 38,336 | **+268,352** |

**Limits** · Both changes use one byte per pixel. The palette itself accounts for the size gap.

## Interventions

### A. Indexed palette

Save a sorted float64 palette of distinct values and an eight-bit index per sample.

### B. Integer intensities

Cast every intensity directly to uint8 without scaling.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Converting the intensity directly.
- **B** · An auxiliary palette.

</details>

## Paired observations

Use all 1,797 optical digit rows from scikit-learn. Split rows by index modulo three. Check lossless reconstruction before counting bytes.

| Shard | Baseline | A | B |
|---|---:|---:|---:|
| 0 | 306,688 | 38,472 | 38,336 |
| 1 | 306,688 | 38,472 | 38,336 |
| 2 | 306,688 | 38,472 | 38,336 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/storage.py#L204-L228) · `storage.py` · `intensity` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L102)
- [Case prompt](../../../oss/data/cases.jsonl#L102) · [Answer key](../../../oss/data/answers.jsonl#L102)

---

[← oss-p014](oss-p014.md) · [All cases](../../README.md) · [oss-p016 →](oss-p016.md)
