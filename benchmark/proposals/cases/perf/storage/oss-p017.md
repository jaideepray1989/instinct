# How can training logs use less space while preserving exact JSON lines?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Storage and compression](README.md) · OSS experiments · `oss-p017`

## Problem

A training service archives compact JSON lines with many repeated keys and hyperparameters. Workers restore whole shards for replay.

**Objective** · Minimize mean payload size in bytes across the three shards.

### Constraints

- Use lossless zlib level 6 if compressing. Preserve canonical rows and order. The loader knows how to join separate frames with newlines.
- Restore every input exactly. Count payload buffers only, excluding object headers.

## Measured results

With **Whole-shard framing**, mean payload size fell from 660,185 bytes to 50,591 bytes. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · payload bytes (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Compact newline-delimited JSON | 660,184.666666667 | — |
| A | Per-row framing | 341,523 | +318,661.666666667 |
| B | **Whole-shard framing** · Winner | 50,591.333333333 | **+609,593.333333334** |

**Limits** · No offset index is included. Per-row framing allows independent decoding.

## Interventions

### A. Per-row framing

Compress each JSON row independently with its own zlib frame.

### B. Whole-shard framing

Compress all joined rows in a shard as one zlib stream.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Sharing an encoder across rows.
- **B** · Compressing each line independently.

</details>

## Paired observations

Read grid trial logs, sort JSON keys and remove formatting whitespace. Split rows by index modulo three. Check lossless reconstruction before counting bytes.

| Shard | Baseline | A | B |
|---|---:|---:|---:|
| 0 | 660,168 | 341,516 | 50,594 |
| 1 | 660,187 | 341,501 | 50,631 |
| 2 | 660,199 | 341,552 | 50,549 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/storage.py#L256-L280) · `storage.py` · `ledger` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L104)
- [Case prompt](../../../oss/data/cases.jsonl#L104) · [Answer key](../../../oss/data/answers.jsonl#L104)

---

[← oss-p016](oss-p016.md) · [All cases](../../README.md) · [oss-p018 →](oss-p018.md)
