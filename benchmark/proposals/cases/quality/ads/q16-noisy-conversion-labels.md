# What protects ad conversion predictions as label errors change?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Ads and click prediction](README.md) · Original archive · `q16-noisy-conversion-labels`

## Problem

A conversion model is trained continually on a stream of ad conversions. Some observed labels are wrong because of accidental clicks, late or cross-device attribution and logging errors, and the error rate shifts over time and across segments. In a controlled test with 1% injected label noise, the baseline trained on observed labels scores 0.8989 AUC. Predicted probabilities feed bidding, so the serving head has to keep training on observed labels to stay calibrated. Earlier checkpoints are kept.

**Objective** · Raise AUC under label noise.

### Constraints

- No added serving latency.
- The serving head's targets stay the observed labels.

## Measured results

Removing the check against a stable reference model reduced relative AUC lift from 0.31% to 0.12%, a loss of 0.19 percentage points.

- **Metric** · AUC lift (%)
- **Comparison** · Leave-one-out ablation
- **Effect** · points of relative AUC lift lost when the component is removed

| ID | Intervention | Effect |
|---|---|---:|
| A | **Check labels against a stable reference model** · Winner | **+0.19** |
| B | Several auxiliary denoising heads | +0.04 |
| C | Probabilistic soft-label correction | +0.02 |

**Limits** · Head effect is K=2 against K=1 (+0.31 against +0.27).

## Interventions

### A. Check labels against a stable reference model

Compare observed or corrected labels with a slower-moving reference (production model, earlier checkpoint, EMA or teacher) to flag, down-weight or correct suspicious ones, e.g. in an auxiliary task.

### B. Several auxiliary denoising heads

Average or combine multiple auxiliary heads trained on denoised views.

### C. Probabilistic soft-label correction

Replace hard labels in an auxiliary task by softened or denoised targets from a corruption or diffusion model, without a reference check.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Generic label smoothing.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `No Guardrail 0.8999 ± 0.0001 +0.12%`
- `No Label Diffusion 0.9015 ± 0.0001 +0.29%`
- `Full RoLGAL 0.9016 ± 0.00005 +0.31%`

</details>

## Sources

- [RoLGaL: Robust Learning for CVR Prediction via Guardrail-Guided Labeling](https://arxiv.org/abs/2612.15876) · 2026-12-09
  - Table 4
- [Case prompt](../../../archive/original/data/cases.jsonl#L16) · [Answer key](../../../archive/original/data/answers.jsonl#L16)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q08-delayed-conversions](q08-delayed-conversions.md) · [All cases](../../README.md) · [q22-ctr-content-features →](q22-ctr-content-features.md)
