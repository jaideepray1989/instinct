# How can cached résumé and job embeddings reproduce a language model’s grades?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Search and reranking](README.md) · Original archive · `q28-resume-vacancy-matching`

## Problem

A language model grades resume-vacancy pairs on eight dimensions such as skills and seniority, but it is too slow to call online. You distil its grades into a bi-encoder: resume and vacancy are embedded separately and cached, and small heads read the two vectors side by side and predict an ordered grade per dimension. Trained with cross-entropy on the hard grades, macro-F1 is 0.825. A cross-encoder that reads both texts together is more accurate but cannot be cached.

**Objective** · Raise macro-F1 against the language model's grades.

### Constraints

- Embeddings must be computable offline.
- Same 169,000 labelled pairs.

## Measured results

Teaching the bi-encoder to match the cross-encoder’s grade probabilities raised macro-F1 from 0.825 to 0.840 over hard grades alone. This 0.015 gain came before the later loss changes.

- **Metric** · macro-F1 over eight dimensions
- **Comparison** · Successive changes in a pipeline
- **Effect** · macro-F1 gain from the change

| ID | Intervention | Effect |
|---|---|---:|
| A | Respect the order of the grades | +0.005 |
| B | Give the heads the absolute difference of the two vectors | +0.009 |
| C | Margin loss | +0.004 |
| D | Give the heads the element-wise product | +0.005 |
| E | **Learn from the cross-encoder's soft predictions** · Winner | **+0.015** |

**Limits** · Input features and objectives were each varied with the other at its best setting; the ordinal and margin terms are on top of the soft predictions. The score measures agreement with the LLM's grades, not with recruiters.

## Interventions

### A. Respect the order of the grades

Add an ordinal loss or consistency term so that neighbouring grades count as near misses.

### B. Give the heads the absolute difference of the two vectors

Add the element-wise difference |u - v| as input to the heads.

### C. Margin loss

Add a margin or ranking term between better and worse matches.

### D. Give the heads the element-wise product

Add the element-wise product or a similar multiplicative interaction of the two vectors as input to the heads.

### E. Learn from the cross-encoder's soft predictions

Distil the cross-encoder's class probabilities into the bi-encoder instead of, or next to, the hard grades.

<details>
<summary>Evidence excerpts from the archive</summary>

- `[u; v] 0.837 Hard-label cross-entropy 0.825`
- `+ cross-encoder soft targets (KD) 0.840`
- `[u; v; |u - v|] 0.846 + KD + ordinal consistency 0.845`
- `+ KD + margin (without ordinal)Full objective 0.8440.849`

</details>

## Sources

- [Building Interpretable Feature Representations for Resume-Vacancy Matching by Distilling Production LLM Signals](https://arxiv.org/abs/2610.03112) · 2026-10-02
  - Table 3
- [Case prompt](../../../archive/original/data/cases.jsonl#L28) · [Answer key](../../../archive/original/data/answers.jsonl#L28)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q15-legal-reranker-negatives](q15-legal-reranker-negatives.md) · [All cases](../../README.md) · [q29-product-query-expansion →](q29-product-query-expansion.md)
