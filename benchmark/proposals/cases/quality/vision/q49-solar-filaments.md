# What improves detection and segmentation of solar filaments in telescope images?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · Original archive · `q49-solar-filaments`

## Problem

Kaggle challenge: outline solar filaments in full-disk telescope images, scored by panoptic quality (PQ), which punishes missed and invented objects. The current solution averages the probability maps of one U-Net family (five folds, eight-way test-time augmentation) and cuts the average map into objects; PQ is 0.439. Most of the loss comes from missed or invented filaments; only 2 to 3% of filaments are split or merged. Models trained at another resolution make different mistakes. There are 707 labelled images.

**Objective** · Raise PQ.

### Constraints

- No external labels.
- Offline inference time is not a problem.

## Measured results

Across 707 images, a model that scored and merged filament candidates from several model families gained 0.019 in panoptic quality over averaging probability maps from one family.

- **Metric** · panoptic quality
- **Comparison** · Head-to-head comparison
- **Effect** · PQ change against the reference the source used

| ID | Intervention | Effect |
|---|---|---:|
| A | Add Mask R-CNN | -0.009 |
| B | More members of the same kind | -0.003 |
| C | Loss for thin, connected structures | -0.01 |
| D | Threshold adapted to each image | -0.001 |
| E | Reconnect broken pieces | +0.002 |
| F | Fine-tune at higher resolution | -0.005 |
| G | **Combine candidate objects of different model families with a learned quality score** · Winner | **+0.019** |

**Limits** · The winner and the threshold are measured on all 707 images, the others on parts of the data; some are measured against the final fusion. Several intervals touch zero. Two of the four model families were public models.

## Interventions

### A. Add Mask R-CNN

Add an instance segmentation model such as Mask R-CNN to the ensemble.

### B. More members of the same kind

Add another seed or a larger encoder of the same U-Net family to the ensemble.

### C. Loss for thin, connected structures

Use a topology-aware loss such as skeleton recall or clDice.

### D. Threshold adapted to each image

Choose the selection threshold per image.

### E. Reconnect broken pieces

Join neighbouring fragments by distance or direction in post-processing.

### F. Fine-tune at higher resolution

Continue training the same family on larger images.

### G. Combine candidate objects of different model families with a learned quality score

Extract candidate filaments from each model separately, score each candidate with a learned quality or IoU predictor, and select or merge them at object level across several model families.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **G** · Averaging probability maps.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `0.439 for our single-family baseline`
- `graph/collinear fragment reconnection +0.002 [+0.000, +0.007]`
- `skeleton-recall loss (Kirchhoff et al., 2024) $−$ 0.010`
- `2048-px fine-tune $−$ 0.005`
- `Mask R-CNN (He et al., 2017) as 5th fusion member $−$ 0.009`
- `ConvNeXt-Small U-Net as 5th member $−$ 0.004`
- `2nd seed of our ConvNeXt-T as 5th member $−$ 0.002`

</details>

## Sources

- [Filament-Level Fusion of Whole-Disk U-Nets with a Learned Candidate-Quality Head: A Solution to the Solar Filament Segmentation Challenge 2026](https://arxiv.org/abs/2612.18911) · 2026-12-14
  - Tables 1 and 2
- [Case prompt](../../../archive/original/data/cases.jsonl#L49) · [Answer key](../../../archive/original/data/answers.jsonl#L49)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q45-xray-rare-findings](q45-xray-rare-findings.md) · [All cases](../../README.md) · [q50-drone-small-objects →](q50-drone-small-objects.md)
