# How should a ranker encode noisy clicks that occur at irregular intervals?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Recommender systems](README.md) · Original archive · `q11-behaviour-sequence-encoder`

## Problem

Your ranking model encodes user behaviour sequences with a LLaMA-style causal transformer (pre-LayerNorm, SwiGLU, no gating, no positional information yet) whose output feeds a candidate-aware scorer. Behaviour logs are noisy, with accidental clicks, and unevenly spaced: two adjacent events may be seconds or weeks apart. Stacking more layers brings less and less AUC. Production P99 latency is tight.

**Objective** · Pick the change to the sequence encoder that adds the most offline AUC.

### Constraints

- Encoder FLOPs may grow by about 15% at most.

## Measured results

Encoding time gaps alongside event order in attention raised offline AUC by 0.12% relative to the baseline for that comparison.

- **Metric** · offline AUC
- **Comparison** · Each change compared with its control
- **Effect** · relative AUC gain (%) over that component's own baseline

| ID | Intervention | Effect |
|---|---|---:|
| A | Ordinal positional encoding only | +0.04 |
| B | Candidate-aware cross-attention decoder | +0.05 |
| C | Gates that suppress noisy behaviours | +0.06 |
| D | Post-LayerNorm | 0 |
| E | Stabilised normalisation for depth | +0.08 |
| F | **Encode real elapsed time between events** · Winner | **+0.12** |
| G | Mixture-of-experts feed-forward in the encoder | 0 |

**Limits** · Each group in Table 3 has its own baseline, so effects are comparable but not additive.

## Interventions

### A. Ordinal positional encoding only

Add order-based positions (RoPE, learned or sinusoidal) without real time.

### B. Candidate-aware cross-attention decoder

Add a lightweight cross-attention decoder in which the candidate queries the encoded sequence.

### C. Gates that suppress noisy behaviours

Gating on attention outputs or values so noisy events contribute less.

### D. Post-LayerNorm

Move LayerNorm after the residual addition.

### E. Stabilised normalisation for depth

Change the normalisation or residual scheme so deeper stacks train stably.

### F. Encode real elapsed time between events

Use event timestamps or time gaps in the attention (time-aware rotary or relative encodings, usually at several granularities), alone or with order positions.

### G. Mixture-of-experts feed-forward in the encoder

Replace the encoder's feed-forward layers with MoE.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **F** · Ordinal positions only.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `RoPE + RoTE +0.12%`
- `SRN +0.08%`
- `+ MoE in T +0.00%`

</details>

## Sources

- [From Language to Behavior: Scaling Sequence Transformers for Industrial Recommendation Ranking with Rec-Native Designs](https://arxiv.org/abs/2609.01240) · 2026-09-01
  - Table 3
- [Case prompt](../../../archive/original/data/cases.jsonl#L11) · [Answer key](../../../archive/original/data/answers.jsonl#L11)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q52-entity-tagging-with-search](../llm/q52-entity-tagging-with-search.md) · [All cases](../../README.md) · [q21-graph-cf-noisy-clicks →](q21-graph-cf-noisy-clicks.md)
