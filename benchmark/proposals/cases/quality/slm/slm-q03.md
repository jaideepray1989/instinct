# How should a narrow 48-layer decoder normalize its residual stream?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-q03`

## Problem

You are training a narrow 48-block decoder with hidden width 512, rotary causal attention and a gated feed-forward sublayer in each block. The reference uses LayerNorm before each sublayer and scales the output projections at initialization by a depth-dependent factor. You want to change how the residual stream is normalized without changing the model's capacity tier.

**Objective** · Reduce final held-out next-token perplexity after the same number of training updates.

### Constraints

- Keep depth, width, attention, feed-forward dimensions, tokenizer, training corpus, sequence length and number of updates fixed.
- Retain the optimizer, batch size and schedule shape. Peak learning rate can be tuned for each layout, and any auxiliary loss must be specific to the residual or normalization design.

## Measured results

Combining two scalar LayerNorms per sublayer, scaled residual updates and a variance penalty cut the best validation perplexity across three seeds from 20.24 with pre-LayerNorm to 19.08.

- **Metric** · lowest final validation perplexity among three seeds at the layout's selected peak learning rate
- **Comparison** · Head-to-head comparison
- **Effect** · perplexity points reduced vs. the GPT-2-style pre-norm control

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | 48-layer GPT-2-style pre-LayerNorm layout with depth-scaled residual output initialization | 20.24 | — |
| A | Depth-scaled pre-LayerNorm | 19.834 | +0.406 |
| B | Skip-amplified double LayerNorm with first-layer exceptions | 20.316 | -0.076 |
| C | **Scalar double LayerNorm with scaled residual writes and a variance penalty** · Winner | 19.08 | **+1.16** |
| D | Normalize only on both sides of each residual transform | 21.365 | -1.125 |
| E | Post-norm prefix and pre-norm suffix | 22.011 | -1.771 |
| F | Plain post-LayerNorm | 24.807 | -4.567 |

**Limits** · Compare full normalization and residual recipes, not one-factor effects. The winner combines inner/outer scalar-affine LayerNorm, forward residual scaling and a training-only penalty. Figures 2(a) and 2(b) are not seed means; the key uses only panel (b)'s best final validation perplexity for each tuned layout. The shared step and batch budget does not establish equal wall-clock cost or identical flop counts.

## Interventions

### A. Depth-scaled pre-LayerNorm

Keep the identity skip and pre-normalization before both attention and feed-forward transformations, but multiply each normalized input by 1/sqrt(k) at block index k; use ordinary final LayerNorm and no residual-output initialization scaling.

*Source row* · Figure 2(b), LayerNorm-Scaling, Best, peak LR 1e-2.

### B. Skip-amplified double LayerNorm with first-layer exceptions

Normalize before each transformation and after each skip addition using standard vector LayerNorm gains without shifts, except omit the outer norm after the first attention sublayer. Upweight the identity skip in blocks after the first; do not add a variance regularizer.

*Source row* · Figure 2(b), KEEL, Best, peak LR 5e-3.

### C. Scalar double LayerNorm with scaled residual writes and a variance penalty

For every attention and feed-forward sublayer, apply distinct scalar-affine LayerNorms before the transformation and after adding the update to the skip connection. At runtime downscale the update by 1/(2L) for L blocks. During training penalize only the variance above 1 of the sum entering the outer norm, using unit loss weight.

*Source row* · Figure 2(b), KiteNorm, Best, peak LR 5e-3.

### D. Normalize only on both sides of each residual transform

Keep the outer skip path as an unnormalized identity. Within the attention and feed-forward branches, apply standard LayerNorm both before and after the transformation, before merging with the skip.

*Source row* · Figure 2(b), Peri-norm, Best, peak LR 1e-3.

### E. Post-norm prefix and pre-norm suffix

Use post-addition LayerNorm in the first quarter of blocks and pre-sublayer LayerNorm in the remaining three quarters; use depth-scaled output initialization only in that suffix and a final norm.

*Source row* · Figure 2(b), Mix-norm, Best, peak LR 1e-3.

### F. Plain post-LayerNorm

Move standard LayerNorm to just after the skip-plus-transformation sum in every attention and feed-forward sublayer. Use no inner norm and no additional residual scaling or variance penalty.

*Source row* · Figure 2(b), Post-norm, Best, peak LR 5e-4.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Scale the transformed update after the sublayer, change only initialization, or apply a constant independent of layer index.
- **B** · Scalar gains and shifts with a pre-outer-norm variance penalty, or running a single plain post-norm after each addition.
- **C** · Double-normalization alone, channel-wise affine norms or RMS-only scaling in place of centered scalar-affine LayerNorm, a penalty on weights or logits, or scaling only at initialization.
- **D** · Apply the second normalization to the sum after the skip addition or omit the first normalization.
- **E** · Alternate the two layouts layer by layer, reverse their order, or put both norms in every sublayer.
- **F** · Keep a second norm on the branch input, penalize activation variance, or normalize only the transformed update before addition.

</details>

## Study details

- At 48 layers, Figure 2(b) reports a GPT-2-style pre-norm best-of-three validation perplexity of 20.240. LayerNorm-Scaling produces 19.834; KEEL 20.316; KiteNorm 19.080; peri-norm 21.365; mix-norm 22.011; and plain post-norm 24.807.
- The comparisons use the same 512-wide backbone, rotary attention and SiLU-gated FFNs, with SlimPajama-627B data, 2,048-token sequences, global batches of 128 sequences, 12,207 updates, AdamW and four A100s. Peak learning rate is selected separately for each layout before the two reseeded runs.
- The winning method also reports a worst-seed value of 19.156, below the best of the other layouts in this panel.

## Sources

- [KiteNorm: Variance Regularisation for Stable and Scalable Post-LN Transformers](https://arxiv.org/html/2611.12729v1) · 2026-11-09
  - §3.1–3.3; §4.1 Figure 2(b), 48-layer comparison, Best column; Appendix B.1 Table 1 and B.2 Table 2, exact shared setup and sublayer definitions.
- [Publication record](https://arxiv.org/abs/2611.12729)
- [Case prompt](../../../archive/slm/data/cases.jsonl#L4) · [Answer key](../../../archive/slm/data/answers.jsonl#L4)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-q02](slm-q02.md) · [All cases](../../README.md) · [slm-q04 →](slm-q04.md)
