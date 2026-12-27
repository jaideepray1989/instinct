# Which recurrent mixer lowers perplexity on a blend of web text and Python?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-q06`

## Problem

You are training a compact eight-layer decoder to model web text and Python. Each group of four layers ends with full causal attention; the preceding three layers use fixed-size recurrent memory with four equal-width heads. The reference recurrent mixer uses a scalar forget gate and a shared scalar for erasing the old association and writing the new one. Its query, key and value projections each use a four-tap causal convolution.

**Objective** · Lower overall held-out next-token perplexity on the mixed web and Python validation set.

### Constraints

- Change the recurrent token mixer, not the number or placement of full-attention layers or the recurrent head and state dimensions.
- Compare from-scratch runs with the same corpus, batch order, optimizer, training steps and evaluation set.
- Use the overall language-modeling metric, not a result limited to retrieval probes or unusually long prompts.

## Measured results

Filtering only half the query heads over two tokens cut mean web and Python perplexity from 87.9 to 82.0 across five seeds. The baseline filtered all queries, keys and values over four tokens.

- **Metric** · five-seed mean overall held-out Web+Python next-token perplexity
- **Comparison** · Head-to-head comparison
- **Effect** · perplexity points reduced (baseline minus measured mean)

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | Scalar Gated DeltaNet with four-tap convolution on query, key and value | 87.9 | — |
| A | Channel-wise state decay with a tied scalar edit | 87.4 | +0.5 |
| B | Independent channel-wise decay, erase and write | 88.2 | -0.3 |
| C | **Scalar recurrence with a two-tap shift on half the query heads** · Winner | 82 | **+5.9** |

**Limits** · A matched five-seed small-proxy pretraining comparison, not measurements of the 79M/318M or released 4B/9B models discussed elsewhere. The paper gives dimensions but not an exact total parameter count for this tier. Gate parameter counts differ across the mixers; the table's gate multipliers refer to 9B geometry, not this proxy. Equal steps and batch order do not imply equal FLOPs. The matched runs do not isolate the effect of filter width from query/key/value placement in the winning bundle.

## Interventions

### A. Channel-wise state decay with a tied scalar edit

Change recurrent forgetting to a separate input-dependent decay per key channel, while retaining one shared scalar for the erase and write terms and the original four-tap Q/K/V convolutions.

*Source row* · Table 1, Total, KDA (k=4).

### B. Independent channel-wise decay, erase and write

Use channel-wise decay with distinct channel-wise erase on the key side and write on the value side, keeping the four-tap Q/K/V convolutions. For erasure read the old association with the gated key but apply its correction along the ungated key.

*Source row* · Table 1, Total, GDN-2 (k=4).

### C. Scalar recurrence with a two-tap shift on half the query heads

Retain the original scalar forget and delta-update gates. In each recurrent mixer use a two-tap causal query filter (current token plus one predecessor) on half the query heads; keep the other queries, keys and values current-token-only at this convolution site.

*Source row* · Table 1, Total, GDN (SC-2+Q).

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Use separate channel-wise erase and write gates, retain scalar forgetting, or separately redesign the convolution.
- **B** · Make only the decay channel-wise with a tied scalar edit, symmetrize the erase factors, or change where the convolution acts.
- **C** · Shorten the filter symmetrically on all Q/K/V streams, put the shift on keys, values or full-attention heads, merely say to shrink the convolution, or add channel-wise gates.

</details>

## Study details

- Table 1, Total column: scalar GDN with four taps measures 87.9 ± 0.9; the KDA and GDN-2 rows with four taps measure 87.4 ± 0.5 and 88.2 ± 0.6; the two-tap query-split scalar GDN measures 82.0 ± 0.7. Section 3.2 reports that the last variant has the lowest overall perplexity in each of five seeds.
- Appendix A.1, tier 3, specifies an eight-layer proxy (width 256, four heads with 64-dimensional keys and values), with six recurrent layers and two full-attention layers. The variants use 1,200 steps, the same optimizer and batch order on interleaved OpenWebText and GitHub Python, and 101.6K held-out evaluation tokens.
- The score is full-set perplexity, not the separate ambiguous-repeat or distant-identifier columns. The candidate with split queries keeps the scalar state gates and makes the one-token shift available to half the query heads only.

## Sources

- [How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?](https://arxiv.org/html/2612.01267v2) · 2026-12-01
  - Initial arXiv posting 2026-12-01; measurements in v2 (2026-12-02), §3.2, Table 1, Total column; §2.1 and Fig. 3 for the convolution placement; Appendix A.1 tier 3 for the matched recipe and Appendix A.3 for gate definitions and accounting.
- [Publication record](https://arxiv.org/abs/2612.01267)
- [Case prompt](../../../archive/slm/data/cases.jsonl#L7) · [Answer key](../../../archive/slm/data/answers.jsonl#L7)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-q05](slm-q05.md) · [All cases](../../README.md) · [slm-q07 →](slm-q07.md)
