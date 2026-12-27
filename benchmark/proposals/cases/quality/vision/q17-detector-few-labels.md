# How can a waste detector improve when only 5% of images have box labels?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · Original archive · `q17-detector-few-labels`

## Problem

You need a YOLO11n-class detector for waste sorting that runs on an edge device. The dataset has about 10,000 images from the site but only 5% have box labels. Trained on the labelled 5%, the detector reaches 32.5 mAP50-95; with every image labelled it would reach 53.0. An open-vocabulary foundation segmentation model, tried zero-shot on this site's images, scores 31.2 mAP. Offline GPU time for training is not a constraint.

**Objective** · Close the gap to full supervision.

### Constraints

- The deployed architecture stays YOLO11n.
- No further human labelling.

## Measured results

Fine-tuning SAM 3 on the labeled 5% and using it to label the rest raised the small detector’s mAP50–95 by 15.41 points over training on human labels alone.

- **Metric** · mAP50-95
- **Comparison** · Head-to-head comparison
- **Effect** · mAP points over training on the labelled 5% only

| ID | Intervention | Effect |
|---|---|---:|
| A | Pseudo-label with a larger conventional detector | +6.7 |
| B | Pseudo-label with the zero-shot foundation model | +0.2 |
| C | Online semi-supervised teacher-student | +2.22 |
| D | **Fine-tune a foundation model, then pseudo-label** · Winner | **+15.41** |
| E | Self-training with strong augmentation | +5.38 |
| F | Longer supervised training on the labelled set | +2.53 |

**Limits** · Method-level comparison: optimisation and teacher compute differ. The STAC and zero-shot rows come from the component table (37.92, 32.74) and are taken against 32.54.

## Interventions

### A. Pseudo-label with a larger conventional detector

Train a bigger closed-set detector (e.g. YOLO11x) on the labelled 5% and use it as the teacher.

### B. Pseudo-label with the zero-shot foundation model

Use the foundation model without adaptation to label the unlabelled images.

### C. Online semi-supervised teacher-student

EMA or mean-teacher semi-supervised detection with pseudo-labels updated during training.

### D. Fine-tune a foundation model, then pseudo-label

Adapt a large foundation detector/segmenter (e.g. SAM-class, Grounding DINO) on the labelled 5%, use it offline to label the remaining images, and train the small detector on those labels.

SAM 3 as teacher +15.41, Grounding DINO +10.68.

### E. Self-training with strong augmentation

STAC-style: the detector's own confident predictions become labels, with strong augmentation.

### F. Longer supervised training on the labelled set

Continue or extend training on the labelled 5%, including more augmentation or tuning on it.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **D** · Using the foundation model zero-shot.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `SAM3 [1] 58.81 47.95`
- `YOLOv11x [8] 35.13 39.24`
- `+ GT-only continuation 35.07 9.62`
- `+ ET online SSOD 34.76 10.81`
- `+ Zero-shot teacher 32.74`
- `STAC-style baseline 37.92`

</details>

## Sources

- [Adapt, Label, Distill: Foundation-Model Supervision for Efficient Object Detection](https://arxiv.org/abs/2611.31604) · 2026-11-23
  - Tables 2, 4, 5 and the component table
- [Case prompt](../../../archive/original/data/cases.jsonl#L17) · [Answer key](../../../archive/original/data/answers.jsonl#L17)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← oss-q050](../tabular/oss-q050.md) · [All cases](../../README.md) · [q40-plants-in-plot-photos →](q40-plants-in-plot-photos.md)
