# How can a model identify tree species more accurately from bark photos?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · Original archive · `q43-tree-species-from-bark`

## Problem

Identify 20 tree species from smartphone photos of bark. Each photo is cut into about 180 patches of 224 pixels, a small ConvNeXt classifies every patch, and the photo gets the class most patches vote for. With all photos of a tree kept on the same side of the split, single-patch accuracy is 81.2% and photo accuracy 90.8%.

**Objective** · Raise photo-level accuracy.

### Constraints

- Same photos and the same tree-level split.
- One model, no ensemble.

## Measured results

Using larger bark patches raised photo accuracy from 90.8% with 224-pixel patches to 94.7%, a gain of 3.9 percentage points with the same voting rule.

- **Metric** · photo-level accuracy (%)
- **Comparison** · Head-to-head comparison
- **Effect** · accuracy points over the current pipeline

| ID | Intervention | Effect |
|---|---|---:|
| A | **Larger patches** · Winner | **+3.9** |
| B | More patches at test time | 0 |
| C | Bigger backbone | +0.3 |
| D | Learned attention pooling | +0.7 |
| E | Classify the whole photo at once | +1.1 |
| F | Train patch model and aggregation together | +1.3 |

**Limits** · Standard deviations across folds are 2 to 3 points, but accuracy rises with patch size at each of five sizes. The one-stage effect is measured with attention pooling.

## Interventions

### A. Larger patches

Cut bigger patches (for example 384 to 512 pixels), so that each one shows more of the bark structure.

### B. More patches at test time

Use more patches per photo at inference.

Accuracy saturates at about 64 patches; the pipeline already uses about 180.

### C. Bigger backbone

Use a larger network of the same family.

### D. Learned attention pooling

Replace the majority vote by attention-based multiple-instance pooling over patches.

### E. Classify the whole photo at once

Feed the complete photo to the network instead of patches.

### F. Train patch model and aggregation together

Train end to end in one stage instead of training the patch classifier first.

Not consistent across folds.

<details>
<summary>Evidence excerpts from the archive</summary>

- `Voting accuracy (%) 87.6±2.8 90.8±2.8 92.5±2.9 94.3±2.2 94.7±2.1`
- `Single-stage 92.8±2.2 92.7`
- `ConvNeXt-V2 tiny 28.6 81.6±4.8 91.1±2.9 91.3±2.8`
- `AMIL accuracy (%) 88.3±2.7 91.5±2.7 93.0±2.6 94.7±1.9 94.9±2.2`
- `Two-stage 91.5±2.7 91.7`

</details>

## Sources

- [Toward an Optimal Configuration for Tree Species Classification from Bark Images: A Leakage-Safe Ablation Study](https://arxiv.org/abs/2611.05680) · 2026-11-03
  - Tables 3 and 4, patch-size table, Sections 3.5 and 3.7
- [Case prompt](../../../archive/original/data/cases.jsonl#L43) · [Answer key](../../../archive/original/data/answers.jsonl#L43)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q42-knee-mri-report-labels](q42-knee-mri-report-labels.md) · [All cases](../../README.md) · [q45-xray-rare-findings →](q45-xray-rare-findings.md)
