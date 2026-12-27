# Which recurrent state update improves zero-shot language understanding?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-q07`

## Problem

You are pretraining a roughly 1.55B decoder with three recurrent linear-attention layers before every full-attention layer. The reference mixer uses input-dependent channel-wise decay and independent channel-wise erase and write gates. The erase operation reads along a gated key direction but applies the correction along the ungated key. The team wants to modify the update rule to control amplification of the recurrent state during training.

**Objective** · Raise the final average zero-shot score across the nine-task commonsense and language-understanding suite, not the result on a long-context retrieval probe.

### Constraints

- Keep the same attention layout, recurrent state dimensions and independent channel-wise control of erasing and writing.
- Train from scratch for the same number of steps with the same 64K packing, data stream, optimizer and seeds; compare the final checkpoints.
- Change the recurrent update itself, not the precision of stored states, the corpus or the global-attention budget.

## Measured results

Symmetric erasure and decay-controlled residual writes raised mean accuracy on nine zero-shot tasks from 49.91% to 50.53% versus the original asymmetric update. WikiText perplexity worsened.

- **Metric** · average zero-shot accuracy (%) across nine language and commonsense tasks, using normalized accuracy where specified
- **Comparison** · Head-to-head comparison
- **Effect** · percentage-point increase vs. the unmodified hybrid state update

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | Hybrid Gated DeltaNet-2 with asymmetric erasure | 49.91 | — |
| A | Cap the internal decay factors by erase-operator gain | 50.29 | +0.38 |
| B | Shrink erase-gate channel deviations as needed | 49.68 | -0.23 |
| C | **Symmetric channel-wise erasure with decay-regulated residual writing** · Winner | 50.53 | **+0.62** |

**Limits** · One designated seed pair supplies the downstream comparison; the 0.24-point lead over the closest eligible arm is not a seed-averaged result. The winner's WikiText perplexity is worse than the unmodified hybrid's in this table; this is not a general perplexity claim or a claim about shorter pretraining sequences. The 50.36 KDA row ties erase and write to a scalar and is outside the retained independent channel-wise controls. Equal tokens do not establish equal FLOPs. Symmetric erasure and decay-regulated residual writing were evaluated together here.

## Interventions

### A. Cap the internal decay factors by erase-operator gain

Keep the asymmetric erase operator and original write term. Cap each state-decay factor at the reciprocal of the erase operator's spectral norm so that the composed propagation is non-expansive.

*Source row* · Table 2, Hybrid Setting, Average, D-Clip.

### B. Shrink erase-gate channel deviations as needed

Keep the original decay and write term. When the erasure would violate the sufficient propagation bound, shrink the erase-gate's channel deviations toward its key-weighted mean while preserving that mean.

*Source row* · Table 2, Hybrid Setting, Average, β-Guard.

### C. Symmetric channel-wise erasure with decay-regulated residual writing

Make both factors of the rank-one erase operator the same key weighted by the square root of the channel-wise erase gate. Keep a separate channel-wise value-write gate and supplement the symmetric gated-key write with a residual along the difference between the raw and gated keys, scaled by the square root of one minus squared retention for each channel (or an equivalent decay-complement formulation).

*Source row* · Table 2, Hybrid Setting, Average, Ours.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Clip hidden activations after the update, clip optimizer gradients, shrink erase-gate channel deviations, or make the two erase directions identical.
- **B** · Replace the erase gate with a fixed scalar, cap the decay rather than altering erase deviations, or change both erasure factors and add a residual write.
- **C** · Only make the erase operator symmetric, retain a completely unregulated original write term, tie erase and write to a single scalar, or address state growth only by clipping decay.

</details>

## Study details

- Table 2, Hybrid Setting, Average column: the unmodified GDN-2 scores 49.91, D-Clip scores 50.29, β-Guard scores 49.68, and the authors' symmetric-erase and regulated-write update scores 50.53.
- Section 5.1 compares from-scratch 20-layer hybrids with three linear-attention layers before each full-attention layer. The reported recipe uses the same ProLong retokenization and 64K packing, one approximately 82.78B-token epoch (39,473 steps), and the same final checkpoint step and initialization/data-order seeds. GDN-2 and the proposed variant have the same approximately 1.55B parameter count.
- The reported average is over PIQA, HellaSwag, WinoGrande, ARC-C, ARC-E, OpenBookQA, SocialIQA, BoolQ and LAMBADA, not the separate WikiText perplexity or RULER columns.

## Sources

- [Stable Gated DeltaNet-2: Understanding and Mitigating Recurrent State Instability](https://arxiv.org/html/2611.34051v1) · 2026-11-25
  - §2.2 Eq. 4 for the baseline; §4.1 Eqs. 11–14 and Fig. 3 for the proposed update; §§5.1.1–5.1.3 for data, comparator definitions, and training; Table 2, Hybrid Setting, Average column.
- [Publication record](https://arxiv.org/abs/2611.34051)
- [Case prompt](../../../archive/slm/data/cases.jsonl#L8) · [Answer key](../../../archive/slm/data/answers.jsonl#L8)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-q06](slm-q06.md) · [All cases](../../README.md) · [slm-q08 →](slm-q08.md)
