# How should a streaming compressor adapt to naming patterns in each Python file?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Code models and tooling](README.md) · OSS experiments · `oss-q079`

## Problem

A streaming Python model estimates byte probabilities from static two-byte contexts. Local naming conventions vary across files. A decoder sees the same decoded prefix as the encoder.

**Objective** · Lower prequential log loss in bits per byte on incoming files.

### Constraints

- Keep two bytes of context and the pretrained table. Use only previously decoded data.
- Reset any online state at each file boundary. Give the offline distribution eight pseudo-observations per context.

## Measured results

With **File-level adaptation**, mean bits per byte fell from 2.7179 to 2.3951. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · bits per byte (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Fixed order-two counts | 2.717866393 | — |
| A | **File-level adaptation** · Winner | 2.395056031 | **+0.322810362** |
| B | Moving context counts | 2.450222029 | +0.267644364 |

**Limits** · This tests online updates under a fixed prior. The score omits compressor framing and table storage.

## Interventions

### A. File-level adaptation

Pool all earlier observations of the byte pair in this file with the fixed prior.

### B. Moving context counts

Add only observations from the last 512 scored positions to the prior.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · A finite rolling window.
- **B** · 512 occurrences per distinct context.

</details>

## Paired observations

Use 30 Python modules in scikit-learn 1.8.0. Within each of five packages, hold out file positions f and f+3 (zero based) for f=0,1,2. Train on the other 20 files. Score bytes from offset 3 to the end of the first 16,000 UTF-8 bytes per file. Use add-0.01 smoothing over 256 bytes and average negative log2 probability. Update counts only after scoring each byte.

| Fold (f) | Baseline | A | B |
|---|---:|---:|---:|
| 0 | 2.670466938 | 2.359131974 | 2.419817919 |
| 1 | 2.667749135 | 2.371631401 | 2.408113779 |
| 2 | 2.815383106 | 2.454404717 | 2.522734388 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/code.py#L361-L389) · `code.py` · `adaptation` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L79)
- [Case prompt](../../../oss/data/cases.jsonl#L79) · [Answer key](../../../oss/data/answers.jsonl#L79)

---

[← oss-q078](oss-q078.md) · [All cases](../../README.md) · [oss-q080 →](oss-q080.md)
