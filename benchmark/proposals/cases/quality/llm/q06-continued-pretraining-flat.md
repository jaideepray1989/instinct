# How should a multilingual model spend a billion tokens on Arabic pretraining?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Large language models (LLM)](README.md) · Original archive · `q06-continued-pretraining-flat`

## Problem

You are adapting a multilingual base LLM to Arabic by continued pretraining. This round's budget is 1B training tokens with a fixed recipe. You have 885B tokens of raw crawled Arabic web text: mixed dialects and Modern Standard Arabic, with a lot of boilerplate, spam and repeated pages. A first run on 1B raw tokens left the mean over four Arabic benchmarks flat, 66.8 against 66.9 for the base model. The benchmarks are mostly formal-Arabic knowledge, reasoning, trust and exam tests.

**Objective** · Make the same 1B-token budget raise the benchmark mean.

### Constraints

- Token budget and training recipe stay fixed.

## Measured results

At one billion tokens, cleaning, learned filtering, selection of Modern Standard Arabic and deduplication together beat raw text by 3.51 points. Cleaning and heuristic filtering alone accounted for 0.65 points.

- **Metric** · mean of four Arabic benchmarks
- **Comparison** · Successive changes in a pipeline
- **Effect** · points over continued pretraining on raw text at the same budget

| ID | Intervention | Effect |
|---|---|---:|
| A | **Model-based curation, register selection and deduplication** · Winner | **+3.51** |
| B | Structural cleaning and heuristic filters only | +0.65 |

**Limits** · The full pipeline includes the heuristic stages. The source does not separate register selection, model filtering and deduplication.

## Interventions

### A. Model-based curation, register selection and deduplication

Select training text with learned quality/safety classifiers, keep the register that matches the target (Modern Standard Arabic), and remove exact and near duplicates.

### B. Structural cleaning and heuristic filters only

Rule-based cleaning: strip markup and boilerplate, length, repetition and symbol-ratio filters.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Only rule-based cleaning such as HTML stripping or length filters.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `Structural cleaning and heuristic filtering (Stages 1–2) add 0.65 points`
- `the full pipeline adds a further 2.86`

</details>

## Sources

- [AQL-Lite: Enabling Efficient Knowledge Acquisition for Arabic LLMs via Data-Centric Continual Pretraining](https://arxiv.org/abs/2610.30344) · 2026-10-21
  - Section 4.1, Table 4
- [Case prompt](../../../archive/original/data/cases.jsonl#L6) · [Answer key](../../../archive/original/data/answers.jsonl#L6)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← oss-q006](../dnn/oss-q006.md) · [All cases](../../README.md) · [q12-text-to-sql-agent →](q12-text-to-sql-agent.md)
