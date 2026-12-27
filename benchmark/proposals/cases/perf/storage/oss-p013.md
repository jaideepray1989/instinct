# Which layout stores sparse document term counts in the fewest bytes?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Storage and compression](README.md) · OSS experiments · `oss-p013`

## Problem

A search service holds a document by term matrix of mostly zero word counts as dense signed 32-bit integers. Each document covers only a small part of the vocabulary.

**Objective** · Minimize mean payload size in bytes across the three shards.

### Constraints

- Use standard uncompressed SciPy sparse or NumPy dense buffers with 32-bit indices and counts.
- Restore every input exactly. Count payload buffers only, excluding object headers.

## Measured results

With **Compressed rows**, mean payload size fell from 84,280 bytes to 8,142.7 bytes. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · payload bytes (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Dense count matrix | 84,280 | — |
| A | **Compressed rows** · Winner | 8,142.666666667 | **+76,137.333333333** |
| B | Coordinate format | 12,068 | +72,212 |

**Limits** · Each sparse payload includes all indexing arrays. Vocabulary storage is shared.

## Interventions

### A. Compressed rows

Use CSR with offsets, column indices and nonzero counts.

### B. Coordinate format

Use row, column and value arrays for the nonzeros.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · A row ID per entry.
- **B** · Compressed columns.

</details>

## Paired observations

Build a CountVectorizer matrix from all code bags in source-index.json.gz. Split rows by index modulo three. Check lossless reconstruction before counting bytes.

| Shard | Baseline | A | B |
|---|---:|---:|---:|
| 0 | 86,688 | 8,732 | 12,948 |
| 1 | 83,076 | 7,104 | 10,512 |
| 2 | 83,076 | 8,592 | 12,744 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/storage.py#L152-L176) · `storage.py` · `terms` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L100)
- [Case prompt](../../../oss/data/cases.jsonl#L100) · [Answer key](../../../oss/data/answers.jsonl#L100)

---

[← oss-p012](../runtime/oss-p012.md) · [All cases](../../README.md) · [oss-p014 →](oss-p014.md)
