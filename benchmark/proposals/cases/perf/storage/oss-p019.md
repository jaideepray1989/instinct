# How can retrieval batches use less space for variable-length documents?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Storage and compression](README.md) · OSS experiments · `oss-p019`

## Problem

A retrieval model pads every document in a shard to its longest sequence. Sequence lengths vary widely. Inputs contain positive 32-bit term IDs with zero reserved for padding.

**Objective** · Minimize mean payload size in bytes across the three shards.

### Constraints

- Use rectangular batches of up to eight documents after regrouping. Include a 16-bit source index per example if reordering.
- Restore every input exactly. Count payload buffers only, excluding object headers.

## Measured results

With **Sorted batches**, mean payload size fell from 6,777.3 bytes to 4,882.7 bytes. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · payload bytes (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | One padded matrix per shard | 6,777.333333333 | — |
| A | Contiguous batches | 5,870.666666667 | +906.666666666 |
| B | **Sorted batches** · Winner | 4,882.666666667 | **+1,894.666666666** |

**Limits** · This measures input buffer capacity. It excludes model activations and scheduling delay.

## Interventions

### A. Contiguous batches

Retain order and pad successive groups of eight to their local maximum length.

### B. Sorted batches

Sort stably by length, pad groups of eight locally and save source positions.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Sorting before batching.
- **B** · Batching without a length sort.

</details>

## Paired observations

Use ascending nonzero term IDs from the code bag count matrix, offset by one. Split rows by index modulo three. Check lossless reconstruction before counting bytes.

| Shard | Baseline | A | B |
|---|---:|---:|---:|
| 0 | 8,832 | 6,848 | 5,680 |
| 1 | 5,428 | 5,136 | 4,162 |
| 2 | 6,072 | 5,628 | 4,806 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/storage.py#L309-L333) · `storage.py` · `padding` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L106)
- [Case prompt](../../../oss/data/cases.jsonl#L106) · [Answer key](../../../oss/data/answers.jsonl#L106)

---

[← oss-p018](oss-p018.md) · [All cases](../../README.md)
