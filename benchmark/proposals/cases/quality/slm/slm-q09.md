# Which sparse decoder design lowers loss on 32K sequences at fixed compute?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-q09`

## Problem

You are choosing the architecture for a decoder trained on 32K-token web-text sequences. The current model interleaves full-sequence blocks with blocks that update only selected tokens; other tokens bypass those blocks. You have room for more stored weights, but want to stay in the same roughly 550M active-capacity class.

**Objective** · Lower held-out next-token loss at the same total pretraining FLOP budget.

### Constraints

- Keep the training corpus, tokenizer, context length and held-out evaluation protocol fixed. The number of training tokens can change if computation per token changes.
- Keep the total model below 3B stored weights and the active-equivalent scale near the current model. The deployed model must support causal next-token prediction.

## Measured results

Stacking blocks that process selected tokens between periodic dense layers lowered 32K validation loss from 2.692 with alternating blocks to 2.549. The same compute budget covered more training tokens.

- **Metric** · language-model validation loss on held-out FineWeb-Edu shards at 10^20 training FLOPs
- **Comparison** · Head-to-head comparison
- **Effect** · validation-loss units reduced from the alternating sparse-depth reference

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | Original alternating sparse/dense mixture-of-depths model at the 556M active-equivalent scale | 2.692 | — |
| A | Dense attention and top-k feed-forward experts | 2.564 | +0.128 |
| B | **Stack token-routed Transformer blocks between periodic dense layers** · Winner | 2.549 | **+0.143** |
| C | Use an ordinary dense decoder | 2.773 | -0.081 |

**Limits** · This compares whole architectures matched on total training compute and approximate active capacity, not equal training token counts, exact weights, inference FLOPs or wall time. The lower per-token FLOP budget permits the winning design to process more training tokens. Larger MoE and X-MoD rows in the same table exceed this case's storage ceiling. The 0.015-loss lead over the best other arm is a point estimate and not an isolated effect of anchor spacing.

## Interventions

### A. Dense attention and top-k feed-forward experts

Use full sequence attention in the normal-depth stack and route the feed-forward computation across a fine-grained expert bank. Combine always-on shared FFNs with conditionally selected routed FFNs, rather than routing tokens around entire layers. The measured design uses six routed selections out of 64 plus two always-on experts per layer.

*Source row* · Table 1, 556M / MoE 8:64 / Loss; Appendix B.2 Table 6, same row for 6:64+2 and model size.

### B. Stack token-routed Transformer blocks between periodic dense layers

After a dense prefix, put many token-routed blocks between periodic full-sequence anchor blocks. In the sparse blocks restrict both attention (including keys/values) and the FFN to selected tokens, gate the whole residual, and discourage repeatedly selecting a token before the next anchor. The tested A4K8 design selects one eighth of tokens per sparse block during training.

*Source row* · Table 1, 556M / X-MoD A4K8 / Loss; §§2.2–2.3 and Appendix B.2 Table 6.

### C. Use an ordinary dense decoder

Replace the alternating sparse-depth stack with the matched active-scale dense reference: every token goes through full attention and the normal FFN at every block, with no conditional routing.

*Source row* · Table 1, 556M / Dense / Loss; Appendix B.2 Table 6.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Skip entire blocks, use only dense FFNs, tie expert weights across depth, or use a separate larger expert-bank budget.
- **B** · Alternate one sparse block with one dense block, route only FFNs or queries with full-sequence keys and values, or make a fixed pruning decision that removes the same blocks for every token.
- **C** · Route to different experts at the same layer or keep any token-dependent block bypass.

</details>

## Study details

- At 32,768 tokens of context and the 10^20 logged training FLOP endpoint, the held-out losses are 2.692 for alternating sparse-depth routing, 2.564 for the fine-grained MoE, 2.549 for the deeper sparse stack, and 2.773 for Dense.
- The 556M table heading is the nominal active-equivalent comparison scale. Total parameters are 0.87B, 2.46B, 2.64B and 0.54B in that same order; every weight in the 0.54B dense row is available on the full path. Approximate training FLOPs per token are 7.7B, 8.4B, 3.9B and 8.4B, respectively.
- All four use the same corpus, tokenizer, sequence length and total compute budget. The paper evaluates the two sparse-depth variants using causal threshold routing rather than the training-time top-fraction operator.

## Sources

- [X-MoD: Practical Scaling Laws for Sparse-Depth Routing Beyond Mixture-of-Depths](https://arxiv.org/html/2609.34212) · 2026-09-28
  - §§2.1–2.3 and 4.1, 4.3; Table 1, 556M block, Loss column for Dense, MoD, MoE 8:64 and X-MoD A4K8; Appendix B.2–B.3, Table 6; Appendix B.7 causal evaluation rule.
- [Publication record](https://arxiv.org/abs/2609.34212)
- [Case prompt](../../../archive/slm/data/cases.jsonl#L10) · [Answer key](../../../archive/slm/data/answers.jsonl#L10)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-q08](slm-q08.md) · [All cases](../../README.md) · [slm-q10 →](slm-q10.md)
