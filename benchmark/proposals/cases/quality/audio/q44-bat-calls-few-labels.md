# How can unlabeled calls improve recognition of 18 bat species?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Audio and speech](README.md) · Original archive · `q44-bat-calls-few-labels`

## Problem

Recognise 18 European bat species from ultrasonic call recordings. Experts labelled only 10% of the training data; the other 90% are unlabelled recordings of the same kind. A compact spectrogram transformer trained on the labelled part reaches a species macro-F1 of 62.5. With all labels it would reach 80.3.

**Objective** · Use the unlabelled recordings to close the gap.

### Constraints

- Same compact backbone.
- No new labels.

## Measured results

Training on the model’s own labels for the remaining bat calls raised species macro-F1 from 62.47% to 73.45%, up 10.98 percentage points over training on the labeled 10% alone.

- **Metric** · species macro-F1 (%)
- **Comparison** · Head-to-head comparison
- **Effect** · points over training on the labelled 10% only

| ID | Intervention | Effect |
|---|---|---:|
| A | **Plain pseudo-labelling** · Winner | **+10.98** |
| B | Contrastive or view-aligning pretraining | -4.78 |
| C | Noisy student | +5.02 |
| D | Consistency between weak and strong augmentation | +6.24 |
| E | Reconstruction pretraining | -8.86 |

**Limits** · Chaining pseudo-labels and FixMatch gives 69.80. On a second data set of South African field recordings plain pseudo-labelling also has the best species macro-F1.

## Interventions

### A. Plain pseudo-labelling

Let the model label the unlabelled calls and train on its predicted labels, without extra noise for a student and without a consistency loss.

### B. Contrastive or view-aligning pretraining

Pretrain on the unlabelled calls by aligning augmented views (BYOL, SimCLR and similar), then train the classifier.

### C. Noisy student

Teacher-student self-training in which the student is perturbed by strong augmentation, dropout or similar noise.

### D. Consistency between weak and strong augmentation

FixMatch-style: pseudo-labels from weakly augmented calls supervise strongly augmented versions.

### E. Reconstruction pretraining

Pretrain an autoencoder or masked autoencoder on the unlabelled spectrograms, then train the classifier.

<details>
<summary>Evidence excerpts from the archive</summary>

- `58.74 75.06 62.47`
- `65.12 80.48 73.45`
- `61.72 76.06 68.71`
- `59.71 75.22 67.49`
- `52.68 69.54 57.69`
- `44.74 68.53 53.61`
- `72.46 84.00 80.33`

</details>

## Sources

- [Unlabeled Echoes: Pseudo-Labels and Genus-Aware Smoothing for Bat Call Recognition](https://arxiv.org/abs/2609.11986) · 2026-09-08
  - Table 2
- [Case prompt](../../../archive/original/data/cases.jsonl#L44) · [Answer key](../../../archive/original/data/answers.jsonl#L44)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q41-wetland-soundscapes](q41-wetland-soundscapes.md) · [All cases](../../README.md) · [q48-who-said-what →](q48-who-said-what.md)
