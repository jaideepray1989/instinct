# How can single-plant training photos help identify every species in a plot?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · Original archive · `q40-plants-in-plot-photos`

## Problem

Kaggle-hosted challenge: list every plant species in a photo of a small vegetation plot of about 3000 x 3000 pixels. The training photos show single plants with one label each. The current solution cuts a plot photo into a 5 x 5 grid, classifies every tile with a fine-tuned ViT-L and keeps the best tile score per species. Private macro-F1 is 0.385. Training photos carry coordinates and altitude. The test plots come from a few known regions, and many were photographed on several dates.

**Objective** · Raise macro-F1 on the private test plots.

### Constraints

- No labelled plot photos exist.
- The classifier backbone stays.

## Measured results

As components were removed in sequence, dropping the penalty for species unlikely at the plot’s location cost 0.041 in private macro-F1, from 0.445 to 0.404.

- **Metric** · private macro-F1
- **Comparison** · Successive changes in a pipeline
- **Effect** · macro-F1 lost when the component is removed, one after another

| ID | Intervention | Effect |
|---|---|---:|
| A | Adapt to plot photos without labels | 0 (coded null) |
| B | Cut out single plants first | 0 (coded null) |
| C | Blend in nearest-neighbour retrieval | +0.013 |
| D | Cut tiles at several scales | +0.016 |
| E | **Demote species that do not fit the place** · Winner | **+0.041** |
| F | Pool repeated visits to the same plot | +0.004 |

**Limits** · Third place in PlantCLEF 2026. The first effect also includes a regional species mask.

## Interventions

### A. Adapt to plot photos without labels

Self-training, noisy student or pseudo-labels on unlabelled plot or landscape photos, or training on synthetic plots.

Reported as null results without a number.

### B. Cut out single plants first

Classify crops from an instance segmentation model.

Reported as no improvement, without a number.

### C. Blend in nearest-neighbour retrieval

Mix the classifier's scores with a nearest-neighbour vote over embeddings of the training photos.

### D. Cut tiles at several scales

Combine predictions from several grid sizes instead of one.

### E. Demote species that do not fit the place

Use where and at which altitude or in which habitat each species was observed to down-weight or mask species that are implausible at the plot's site.

### F. Pool repeated visits to the same plot

Fuse predictions across photos of the same plot taken on different dates.

<details>
<summary>Evidence excerpts from the archive</summary>

- `0.44521 0.44096 -0.01256`
- `habitat-fit demotion 0.40446 0.40650 -0.04075`
- `temporal fusion 0.40079 0.39835 -0.00367`
- `0.38492 0.36886 -0.01587`
- `yielded null results`
- `An inference-time augmentation with instance-aware segmentation crops also did not improve performance`

</details>

## Sources

- [Multi-Scale ViT Inference with Habitat-Fit Priors and kNN Retrieval for Multi-Species Plant Identification](https://arxiv.org/abs/2607.14509) · 2026-07
  - Table 2 and abstract
- [Case prompt](../../../archive/original/data/cases.jsonl#L40) · [Answer key](../../../archive/original/data/answers.jsonl#L40)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q17-detector-few-labels](q17-detector-few-labels.md) · [All cases](../../README.md) · [q42-knee-mri-report-labels →](q42-knee-mri-report-labels.md)
