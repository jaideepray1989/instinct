# How can a tokenizer shrink a sorted vocabulary of variable-length names?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Storage and compression](README.md) · OSS experiments · `oss-p016`

## Problem

A tokenizer stores its sorted identifier vocabulary as fixed-width byte strings sized to the longest entry. Many terms share beginnings and vary substantially in length.

**Objective** · Minimize mean payload size in bytes across the three shards.

### Constraints

- Preserve order and all UTF-8 bytes. Null bytes do not occur inside tokens. Sequential decoding is acceptable.
- Restore every input exactly. Count payload buffers only, excluding object headers.

## Measured results

With **Front coding**, mean payload size fell from 4,571.3 bytes to 1,961.3 bytes. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · payload bytes (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Fixed-width byte strings | 4,571.333333333 | — |
| A | **Front coding** · Winner | 1,961.333333333 | **+2,610** |
| B | Null delimiters | 2,154.666666667 | +2,416.666666666 |

**Limits** · The front-coded format trades independent reads for sequential decoding.

## Interventions

### A. Front coding

Store a one-byte common prefix length capped at 255 and a zero-terminated suffix for each term relative to its predecessor.

### B. Null delimiters

Join full terms with a single zero byte between entries.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · A trie with node pointers.
- **B** · Encoding lengths before each entry.

</details>

## Paired observations

Sort the distinct whitespace-delimited terms in the source-index bags. Split rows by index modulo three. Check lossless reconstruction before counting bytes.

| Shard | Baseline | A | B |
|---|---:|---:|---:|
| 0 | 4,680 | 1,900 | 2,106 |
| 1 | 4,680 | 2,005 | 2,188 |
| 2 | 4,354 | 1,979 | 2,170 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/storage.py#L230-L254) · `storage.py` · `vocabulary` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L103)
- [Case prompt](../../../oss/data/cases.jsonl#L103) · [Answer key](../../../oss/data/answers.jsonl#L103)

---

[← oss-p015](oss-p015.md) · [All cases](../../README.md) · [oss-p017 →](oss-p017.md)
