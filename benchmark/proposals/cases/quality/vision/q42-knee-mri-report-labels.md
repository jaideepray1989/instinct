# How should a knee MRI classifier learn with 58 expert reads reserved for validation?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · Original archive · `q42-knee-mri-report-labels`

## Problem

Kaggle challenge: detect 12 findings in knee MRI, scored by mean ROC AUC against what experts see in the images. Only 58 of 4,407 training studies have expert labels; the other 4,349 come with a free-text radiology report. Your training targets are the consensus of four public label sets extracted from the reports. Against the 58 expert-read studies these targets reach an AUC of 0.896, and a ConvNeXt trained on them about 0.91. Commercial language and vision models may be used for offline labelling. Test studies have no report.

**Objective** · Raise the image model's AUC.

### Constraints

- Only the image model runs at test time.
- The 58 expert-read studies are kept for validation.

## Measured results

Replacing report-based labels with labels from the MRI images raised mean out-of-fold AUC by 0.0162 against the new labels. AUC rose by 0.026 and 0.028 on the 58 expert-read studies.

- **Metric** · out-of-fold mean ROC AUC
- **Comparison** · Each change compared with its control
- **Effect** · AUC gain

| ID | Intervention | Effect |
|---|---|---:|
| A | Mix the model's own predictions into the targets | +0.0005 |
| B | Balance how views and series are sampled | +0.0002 |
| C | **Relabel the studies from the images** · Winner | **+0.0162** |
| D | More slices per study | +0.0001 |
| E | Brightness and contrast augmentation | 0 (scored as zero) |

**Limits** · Secondary source: one competitor's summary of another team's public write-up. Out-of-fold AUC is measured against the new labels, which favours the relabelled model; on the 58 expert-read studies the gain is +0.026 and +0.028 for two backbones.

## Interventions

### A. Mix the model's own predictions into the targets

Self-distillation or pseudo-labels: blend predictions of a trained model into the training targets and continue or repeat training.

### B. Balance how views and series are sampled

Quotas or stratified sampling over MRI series, planes and slice positions.

### C. Relabel the studies from the images

Have a vision-language model (or another reader) look at the MRI images themselves, with the report as context at most, and train on the resulting labels or probabilities.

### D. More slices per study

Raise the number of image windows used per study in training.

### E. Brightness and contrast augmentation

Add grey-level augmentation such as random gamma.

Measured at -0.00004, interval spans zero.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **C** · Extracting better labels from the report text alone.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `OOF 0.94109 → 0.95248; gold-58 0.90922 → 0.93528`
- `OOF 0.93862 → 0.95957; gold-58 0.91472 → 0.94282`
- `OOF +0.000477, 95 % CI [+0.000112, +0.000900]`
- `+0.000119 [−0.000492, +0.000727]`
- `+0.000169 [−0.000323, +0.000657]`
- `−0.000036 [−0.000144, +0.000081]`
- `it scored macro AUC 0.89576`

</details>

## Sources

- [RSNA Knee Abnormality Detection: details of the public top solutions](https://github.com/TaeyanG4/rsna-knee-abnormality-detection/blob/main/docs/reports/top-solutions-20261024-details.md) · 2026-10-24
  - Section on the rsna-knee-reader solution
- [Case prompt](../../../archive/original/data/cases.jsonl#L42) · [Answer key](../../../archive/original/data/answers.jsonl#L42)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q40-plants-in-plot-photos](q40-plants-in-plot-photos.md) · [All cases](../../README.md) · [q43-tree-species-from-bark →](q43-tree-species-from-bark.md)
