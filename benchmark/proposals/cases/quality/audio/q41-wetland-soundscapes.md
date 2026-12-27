# What improves species detection in wetland recordings under a CPU time limit?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Audio and speech](README.md) · Original archive · `q41-wetland-soundscapes`

## Problem

BirdCLEF-style Kaggle task: detect 234 species (birds, frogs, mammals, insects) in one-minute wetland recordings, scored by macro ROC AUC, with CPU-only inference. The training clips are 98% birds, recorded close to the animal. Frogs, mammals and insects have very few clips. There are a few labelled soundscapes and many unlabelled ones. The current model is an EfficientNetV2-S sound event detector on 5-second windows with a private score of 0.944. Another seed moves the private score by about 0.0015 and the public one by 0.003.

**Objective** · Raise the private (final) score of a single model.

### Constraints

- Same backbone.
- Inference has to fit the CPU time limit.

## Measured results

Adding labeled recordings of underrepresented species raised private macro ROC AUC by 0.006 over the preceding setup. The comparison used the best seed for each setup.

- **Metric** · private macro ROC AUC
- **Comparison** · Successive changes in a pipeline
- **Effect** · gain in private score

| ID | Intervention | Effect |
|---|---|---:|
| A | Module that models or recalibrates classes jointly | +0.003 |
| B | Longer input window | +0.004 |
| C | Teacher-student rounds on unlabelled soundscapes | +0.0015 |
| D | **Add outside recordings for the rare groups** · Winner | **+0.006** |

**Limits** · Ninth place on the private board. Scores are the best seed per configuration. On the authors' unchanged validation set the outside recordings add 0.045.

## Interventions

### A. Module that models or recalibrates classes jointly

Add a class-interaction or per-class recalibration module to the network.

### B. Longer input window

Train and predict on 10-second instead of 5-second windows.

### C. Teacher-student rounds on unlabelled soundscapes

Pseudo-label the unlabelled soundscapes and retrain a (noisy) student, once or repeatedly.

First round +0.004 on one chain and -0.001 on the other; later rounds lower. The public score rose by 0.010.

### D. Add outside recordings for the rare groups

Collect extra labelled audio from public collections, above all for non-bird or under-represented classes.

<details>
<summary>Evidence excerpts from the archive</summary>

- `by a wide margin, the single most effective change we made`
- `0.939 0.939 0.946 0.952 0.944 0.947 0.948 0.949`
- `10s/2 yes 0.957 0.955`
- `0.957 0.962 0.955 0.954`
- `the chain was almost entirely a public-LB phenomenon`

</details>

## Sources

- [Class Interaction as Domain Recalibration: A Variance-Aware Sound-Event-Detection Pipeline for BirdCLEF+ 2026](https://ceur-ws.org/Vol-4283/paper330.pdf) · 2026-10-04
  - Tables 2 and 3, Section 4.4
- [Case prompt](../../../archive/original/data/cases.jsonl#L41) · [Answer key](../../../archive/original/data/answers.jsonl#L41)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← oss-q077](../embeddings/oss-q077.md) · [All cases](../../README.md) · [q44-bat-calls-few-labels →](q44-bat-calls-few-labels.md)
