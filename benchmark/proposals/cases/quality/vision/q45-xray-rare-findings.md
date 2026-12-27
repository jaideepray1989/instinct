# How can a chest X-ray classifier detect rare findings more reliably?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · Original archive · `q45-xray-rare-findings`

## Problem

Multi-label chest X-ray classification with a very long tail: a few findings dominate the training images, and the rarest have very few examples. A ConvNeXtV2 classifier reaches 0.367 mAP, a mean AUC of 0.858 and an F1 of 0.32. Findings often occur together, and several rare ones show up only as small regions of the image.

**Objective** · Raise mAP over all findings.

### Constraints

- Same backbone, resolution and optimiser settings.
- No further labelled X-rays can be collected.

## Measured results

Adding synthetic X-rays of rare findings raised mean average precision by 0.069, from 0.3671 to 0.4361, before the team changed attention or modeled co-occurring labels.

- **Metric** · mAP
- **Comparison** · Successive changes in a pipeline
- **Effect** · mAP gained by each change, added in sequence

| ID | Intervention | Effect |
|---|---|---:|
| A | Class-aware attention | +0.002 |
| B | **Synthesise images of rare findings** · Winner | **+0.069** |
| C | Model which findings occur together | +0.0027 |

**Limits** · Order of addition: synthetic images, attention, label module. Loss re-weighting and resampling are not part of this table, so they count as untested.

## Interventions

### A. Class-aware attention

Channel reweighting or class-specific attention maps on top of the backbone.

### B. Synthesise images of rare findings

Generate additional training images for tail classes, for example with a text-guided diffusion model.

### C. Model which findings occur together

Graph network, transformer or other module over labels that captures co-occurrence.

<details>
<summary>Evidence excerpts from the archive</summary>

- `0.3671 0.8581 0.3227`
- `0.4361 0.8983 0.4192`
- `0.4381 0.9000 0.4053`
- `0.4408 0.8989 0.4369`

</details>

## Sources

- [TRCGL-Net: A Long-Tailed Multi-Label Chest X-Ray Classification Framework with Generative Data Augmentation and Label Co-Occurrence Modeling](https://arxiv.org/abs/2607.00975) · 2026-07-01
  - Table 3
- [Case prompt](../../../archive/original/data/cases.jsonl#L45) · [Answer key](../../../archive/original/data/answers.jsonl#L45)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q43-tree-species-from-bark](q43-tree-species-from-bark.md) · [All cases](../../README.md) · [q49-solar-filaments →](q49-solar-filaments.md)
