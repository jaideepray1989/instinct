# Which sequence mixer trains a 350M decoder fastest on four GH200s?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-p03`

## Problem

You are pretraining a decoder in the 350M-parameter class using causal softmax attention in every block. You can replace the sequence mixer and adjust layer count within the same parameter envelope, but you want a single mixer design throughout the stack.

**Objective** · Increase measured training throughput on the existing single-node setup. Treat quality as a separate measurement, not as a matched target for the throughput comparison.

### Constraints

- Keep the same web-text corpus, tokenizer, 15B training-token budget, BF16, and AdamW optimizer family.
- Use 4,096-token sequences, a global batch of 128 sequences, 16 examples per GPU per microbatch, and the same four GH200 GPUs.
- Do not interleave two different mixer families, change the context length, or reduce the number of token positions trained.

## Measured results

On four GH200s, a delta-rule mixer with scalar decay in every layer trained fastest. Softmax attention reached 81.7% of that rate and had lower held-out loss at 2.413 versus 2.433.

- **Metric** · training throughput as a percentage of the fastest measured run in the sweep
- **Comparison** · Head-to-head comparison
- **Effect** · percentage-point increase in normalized tokens/s vs. dense softmax with AdamW

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | Causal softmax attention in all blocks, AdamW | 81.7 | — |
| A | Pure delta-rule mixer without state decay | 91.9 | +10.2 |
| B | Pure delta-rule mixer with channel-wise key decay | 73.6 | -8.1 |
| C | Pure channel-decay delta mixer with separate erase and write vectors | 81.9 | +0.2 |
| D | **Pure delta-rule mixer with scalar state decay** · Winner | 100 | **+18.3** |

**Limits** · Restricted to same-optimizer homogeneous stacks, not hybrid rows or the separate sequence-length timing experiment. Kernels and depth are architecture-specific and LR is not established to be identical for every arm. These are single runs. This is not speed at matched quality: the winning row has final held-out cross-entropy 2.433 vs. 2.413 for dense softmax. Use arXiv metadata for the posted date; the PDF front matter prints July 10, 2026.

## Interventions

### A. Pure delta-rule mixer without state decay

Replace softmax throughout the stack with recurrent matrix memory that reads at the current key and writes the scaled prediction error back at that key. Do not decay the whole previous memory before the update.

*Source row* · Table 2, DeltaNet / AdamW / pure, Relative speed.

### B. Pure delta-rule mixer with channel-wise key decay

Use a delta-rule mixer in every block with distinct decay on each key channel, while retaining one shared scalar to gate the corrective erase and write.

*Source row* · Table 2, Kimi Delta Attention / AdamW / pure, Relative speed.

### C. Pure channel-decay delta mixer with separate erase and write vectors

Use a delta-rule mixer throughout the stack with channel-wise forgetting and distinct channel-wise controls: one gate on the key-side erase and another on the value-side write.

*Source row* · Table 2, Gated DeltaNet-2 / AdamW / pure, Relative speed.

### D. Pure delta-rule mixer with scalar state decay

Replace every softmax mixer with a delta-rule matrix-state mixer that uses a learned token-dependent scalar per head to decay the previous state before applying a key-specific corrective write. Do not retain softmax layers.

*Source row* · Table 2, Gated DeltaNet / AdamW / pure, Relative speed.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Do not use additive writes of the raw value, learned forgetting gates, or interleave any softmax blocks.
- **B** · Do not substitute one decay scalar for the state (D), split erase and write into separate vectors (C), or use a hybrid stack.
- **C** · Do not tie erase and write to one shared scalar (B), use scalar forgetting (D), or use a hybrid stack.
- **D** · Do not remove the decay, use per-key-channel decay, write only raw values as in a decay-only state-space mixer, or interleave global or local softmax.

</details>

## Study details

- The shared 350M-class sweep fixes FineWeb-Edu, LLaMA2 tokenization, BF16, 4,096 tokens/sequence, 128 global examples and 16 examples per GPU per microbatch on one four-GPU GH200 node. Models are near 312M where counts were recorded; depth differs (20–24 layers) to keep the scale comparable.
- For the AdamW all-one-mixer rows of Table 2, the measured throughput index is 81.7 for softmax, 91.9 for ungated DeltaNet, 73.6 for KDA, 81.9 for Gated DeltaNet-2 and 100.0 for scalar-decay Gated DeltaNet. The index is normalized from measured training throughput, not an estimate from FLOPs.

## Sources

- [Linear Attention Architectures: Mechanisms, Trade-offs, and Cross-Layer Routing](https://arxiv.org/html/2607.07953v1) · 2026-07-08
  - §6.1 Table 2, Relative speed column; for each architecture use only the all-one-mixer AdamW row (dense Softmax, pure recurrent); §§3.1–3.5 and §5.1 Table 1.
- [Publication record](https://arxiv.org/abs/2607.07953)
- [Case prompt](../../../archive/slm/data/cases.jsonl#L17) · [Answer key](../../../archive/slm/data/answers.jsonl#L17)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-p02](slm-p02.md) · [All cases](../../README.md) · [slm-p04 →](slm-p04.md)
