# How can a digit archive shrink binary foreground masks without loss?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Storage and compression](README.md) · OSS experiments · `oss-p014`

## Problem

A batch of 8 by 8 handwritten digit images has a foreground mask stored as one Boolean byte per pixel. The foreground covers a substantial part of each image.

**Objective** · Minimize mean payload size in bytes across the three shards.

### Constraints

- Each shard contains fewer than 65,536 pixels. The shape is known to the reader.
- Restore every input exactly. Count payload buffers only, excluding object headers.

## Measured results

With **Bit array**, mean payload size fell from 38,336 bytes to 4,792 bytes. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · payload bytes (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Dense Boolean masks | 38,336 | — |
| A | Position list | 28,224.666666667 | +10,111.333333333 |
| B | **Bit array** · Winner | 4,792 | **+33,544** |

**Limits** · A very sparse mask could favor a coordinate list instead.

## Interventions

### A. Position list

Store all true flat offsets as unsigned 16-bit integers.

### B. Bit array

Pack eight consecutive mask entries into a single byte.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Row and column pairs.
- **B** · One byte per Boolean.

</details>

## Paired observations

Threshold UCI digit intensities at strictly greater than 5. Split rows by index modulo three. Check lossless reconstruction before counting bytes.

| Shard | Baseline | A | B |
|---|---:|---:|---:|
| 0 | 38,336 | 28,106 | 4,792 |
| 1 | 38,336 | 28,290 | 4,792 |
| 2 | 38,336 | 28,278 | 4,792 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/storage.py#L178-L202) · `storage.py` · `mask` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L101)
- [Case prompt](../../../oss/data/cases.jsonl#L101) · [Answer key](../../../oss/data/answers.jsonl#L101)

---

[← oss-p013](oss-p013.md) · [All cases](../../README.md) · [oss-p015 →](oss-p015.md)
