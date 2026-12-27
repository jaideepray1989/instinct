# How can a vision-language model judge spatial relations without labeled examples?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-q13`

## Problem

A roughly 2B vision-language model answers two-choice questions about whether named objects are left, right, above or below one another. The reference is the unmodified checkpoint, choosing the answer letter with the larger model score. You have a pool of images and questions but no verified answer labels to train on.

**Objective** · Improve held-out accuracy on the same spatial-relation task when predictions are scored by answer-letter likelihood.

### Constraints

- Keep the existing image encoder and language backbone checkpoint. Only small add-on parameters or readout changes are allowed; do not update the original weights.
- Do not use reference answers for fitting or model selection. They are available only for held-out evaluation.
- Use the same images, question and option text, no extra demonstrations, and no separately trained vision system.

## Measured results

Learning one answer-slot vector from spatial labels inferred from attention raised two-choice accuracy from 77.7% for the unmodified vision-language model to 91.8% without human answer labels.

- **Metric** · CV-Bench Relation answer-letter accuracy on held-out folds (%)
- **Comparison** · Head-to-head comparison
- **Effect** · percentage-point increase vs. the frozen model's unadjusted answer likelihoods

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | Frozen Qwen3.5-2B vision-language model with no adaptation | 77.7 | — |
| A | Fit one output-logit bias per answer letter | 87.5 | +9.8 |
| B | Label-free rank-8 low-rank adapter | 90.6 | +12.9 |
| C | **Learn a single answer-slot hidden-state vector from attention-derived spatial labels** · Winner | 91.8 | **+14.1** |

**Limits** · The three modifications are compared for in-domain held-out accuracy, not for training cost or trainable-weight equality. The calibration fits pseudo-labels on all non-test items; the slot learns on training items and uses separate pseudo-labeled validation for epoch selection. The single-vector design's 1.2-point edge over label-free LoRA is a point estimate, with no paired interval reported for that comparison. Gold-trained methods and direct geometric guessing are excluded. The result is for named-object two-choice questions, not generative spatial reasoning.

## Interventions

### A. Fit one output-logit bias per answer letter

Fit a separate scalar offset for each answer letter on non-test pseudo-labels derived from the decoder's visual attention, and add those offsets to frozen answer-letter log-probabilities at inference.

*Source row* · Appendix A, Table A2, Qwen3.5-2B CV-Bench, Letter correction / label-free.

### B. Label-free rank-8 low-rank adapter

Fit rank-8 low-rank weight updates to the existing multimodal decoder on the unlabeled relation adaptation task using pseudo-labels, with the base weights frozen.

*Source row* · §4.3, Table 3, LoRA r=8, label-free, In-domain.

### C. Learn a single answer-slot hidden-state vector from attention-derived spatial labels

Read object-to-image attention from the frozen model, use object attention centroids and the requested axis to generate pseudo-labels, then use them to fit one input-independent vector. Add that learned vector at an intermediate language-decoder layer to a dedicated answer position made by duplicating the last prompt token. Use the answer-slot logits; no attention-rule classifier is needed at inference.

*Source row* · §4.1 Table 1, Qwen3.5-2B CV-Bench Rel., Label-free; §4.3 Table 3, Label-free token, In-domain; Appendix A Table A2, same row.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Modify a decoder hidden state, use gold labels for the offsets, or dynamically recalculate each offset from the current image.
- **B** · Train with reference answers, modify only answer-letter logits, or train just a shared vector at a special answer position rather than a weight adapter.
- **C** · Use the heuristic directly for final answers, use a gold-trained or input-dependent vector, place a soft token at the beginning of the prompt or alter the vision encoder.

</details>

## Study details

- On 650 relation items in five-fold evaluation, the frozen 2B checkpoint scores 77.7% by answer-letter likelihood. The label-free output-offset control scores 87.5%, the in-domain label-free rank-8 weight adapter 90.6%, and the label-free answer-slot vector 91.8%.
- The vector modifies the compact language decoder's hidden state at about 44% of its depth. It deploys 2,048 learned entries; the training-time parametrization is discarded. The decoder and image encoder weights remain frozen.
- The paper reports a 4.3-point paired difference between the slot and label-free calibration controls, with a 95% interval of 2.0 to 6.6 points. The displayed accuracy cells give the signed effects in this key; a separately reported gain from unrounded values can differ by 0.1 point.

## Sources

- [Small Vision-Language Models See More Than They Say: Label-Free Self-Teaching from Their Own Attention](https://arxiv.org/pdf/2612.08398) · 2026-12-04
  - §3.1–3.4; §4.1 Table 1 and §4.3 Table 3; Appendix A Table A2, Qwen3.5-2B CV-Bench row; Appendix C implementation.
- [Publication record](https://arxiv.org/abs/2612.08398)
- [Case prompt](../../../archive/slm/data/cases.jsonl#L14) · [Answer key](../../../archive/slm/data/answers.jsonl#L14)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-q12](slm-q12.md) · [All cases](../../README.md) · [slm-q14 →](slm-q14.md)
