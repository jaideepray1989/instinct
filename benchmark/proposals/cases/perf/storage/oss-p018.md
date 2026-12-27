# How can a cache shrink sentence embeddings while preserving every float32 bit?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Storage and compression](README.md) · OSS experiments · `oss-p018`

## Problem

A vector cache writes dense 384-dimensional sentence embeddings as raw little-endian float32 rows. Values vary, but many coordinates have comparable magnitude.

**Objective** · Minimize mean payload size in bytes across the three shards.

### Constraints

- Preserve every bit in the float32 buffer. Use zlib level 6 for any entropy coding. Shapes are supplied separately.
- Restore every input exactly. Count payload buffers only, excluding object headers.

## Measured results

With **Byte shuffle**, mean payload size fell from 174,592 bytes to 149,377 bytes. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · payload bytes (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Raw row-major float32 | 174,592 | — |
| A | **Byte shuffle** · Winner | 149,376.666666667 | **+25,215.333333333** |
| B | Direct DEFLATE | 161,468.666666667 | +13,123.333333333 |

**Limits** · Savings depend on byte patterns and the compressor version. No quantization error is introduced.

## Interventions

### A. Byte shuffle

Group by byte position within each float before zlib compression.

### B. Direct DEFLATE

Compress the raw contiguous array with zlib.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Transposing the matrix of floats.
- **B** · Transforming bytes before compression.

</details>

## Paired observations

Read the ModelGrove MiniLM archive and materialize little-endian float32 arrays. Split rows by index modulo three. Check lossless reconstruction before counting bytes.

| Shard | Baseline | A | B |
|---|---:|---:|---:|
| 0 | 175,104 | 149,821 | 161,997 |
| 1 | 175,104 | 149,738 | 161,907 |
| 2 | 173,568 | 148,571 | 160,502 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/storage.py#L282-L306) · `storage.py` · `embeddings` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L105)
- [Case prompt](../../../oss/data/cases.jsonl#L105) · [Answer key](../../../oss/data/answers.jsonl#L105)

---

[← oss-p017](oss-p017.md) · [All cases](../../README.md) · [oss-p019 →](oss-p019.md)
