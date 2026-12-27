# How can a 1.7B assistant decode faster without changing its greedy output?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-p07`

## Problem

An interactive assistant runs a 1.7B, 24-layer instruction-tuned decoder on one 24 GB GPU. The current path produces one token per full forward pass. You can train a small add-on for this checkpoint, but do not want to serve a second full language model or depend on an external text corpus at inference.

**Objective** · Improve mean wall-clock decoding speedup over ordinary autoregressive generation across a mix of chat, summarization, retrieval-grounded generation, translation, short answers and math.

### Constraints

- Keep the target checkpoint and tokenizer fixed. The output must follow the same greedy choices as full autoregressive decoding.
- Measure one request at a time in FP16 on the same GPU and prompt mix. Include the cost of drafting and checking candidates.

## Measured results

On one A5500, a single layer that predicted hidden features and built a confidence-ranked draft tree delivered a mean 1.81× speedup over ordinary greedy decoding across six tasks.

- **Metric** · mean wall-clock speedup ratio over autoregressive decoding across six SpecBench tasks
- **Comparison** · Head-to-head comparison
- **Effect** · additive change in the normalized wall-clock speedup ratio

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | SmolLM2-1.7B-Instruct standard autoregressive greedy decoding | 1 | — |
| A | Shallow target prefix with a learned adapter and confidence stop | 1.16 | +0.16 |
| B | Jacobi guesses within the target plus a continuation cache | 1.15 | +0.15 |
| C | **Single-layer feature autoregression with a confidence-ranked draft tree** · Winner | 1.81 | **+0.81** |
| D | Single continuation from the current context | 1.34 | +0.34 |

**Limits** · Retrospective EACL paper. This is a comparison of tuned complete methods, not a parameter-, tree-budget- or training-compute-matched ablation. Appendix C gives an EAGLE-2 budget of 48 draft tokens, depth 3 and top-k 20, and a Kangaroo exit at layer 2 with confidence 0.7 and draft-step cap 7. No claim about higher concurrency or other accelerators. The speedup ratios are wall-clock measurements, not mean generated length.

## Interventions

### A. Shallow target prefix with a learned adapter and confidence stop

Draft by running the first few blocks of the target into a trained adapter and the shared vocabulary head. Stop extending the draft when token confidence drops, and verify the tentative tokens at full depth.

*Source row* · Table 1, SmolLM2-1.7B / Kangaroo / Speedup.

### B. Jacobi guesses within the target plus a continuation cache

Generate tentative future tokens in parallel by iterating a window of guesses within the target, collect n-grams from those Jacobi iterations, and verify candidate continuations.

*Source row* · Table 1, SmolLM2-1.7B / Lookahead / Speedup.

### C. Single-layer feature autoregression with a confidence-ranked draft tree

Train a lightweight single Transformer layer to autoregress on the target's hidden features, reusing its vocabulary projection. Use draft confidence to expand or prune alternative token paths, and verify a branching tree in parallel with the unchanged target.

*Source row* · Table 1, SmolLM2-1.7B / EAGLE-2 / Speedup.

### D. Single continuation from the current context

Look up a suffix of the active token context elsewhere in that same context, copy a following span as the single proposed continuation and ask the target to verify it.

*Source row* · Table 1, SmolLM2-1.7B / PLD / Speedup.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Use a separate feature-space Transformer fed by late target features, or commit early-exit tokens without target verification.
- **B** · Only copy an existing prompt continuation or train a feature-level draft head.
- **C** · Run a shallow prefix of the target plus an adapter, use a single unbranched continuation, attach independent next-position logit heads, or replace feature autoregression with direct token prediction from fused multilayer features.
- **D** · Retrieve from an outside datastore, build a tree from multiple matches, or populate a cache from Jacobi iterations.

</details>

## Study details

- Table 1, SmolLM2-1.7B Speedup column: 1.16 for Kangaroo, 1.15 for Lookahead, 1.81 for EAGLE-2 and 1.34 for prompt lookup. The no-speculation baseline is 1.00 by the paper’s speedup definition (§3.4). Reported run SDs for these four rows are 0.00, 0.00, 0.01 and 0.00 at table precision.
- The target, 480 SpecBench prompts (80 per task), one NVIDIA A5500 24 GB, batch 1, FP16 and greedy decoding are common. The paper reports mean performance across three runs and trains the two learned add-ons on ShareGPT.
- The draft-time breakdown (Appendix D, Table 6) is 1.0 ms per draft token for EAGLE-2 versus 1.7 ms for Kangaroo on this target. The separate tree-versus-chain ablation (§4.4, Fig. 4) supports a branching contribution, not attribution of the full speed difference to branching.

## Sources

- [An Empirical Study of Speculative Decoding for Small Language Models](https://aclanthology.org/2026.eacl-long.255.pdf) · 2026-03-04
  - §§3.1–3.4 and 4.2–4.4; Table 1, SmolLM2-1.7B Speedup; Appendix C Table 5 and Appendix D Table 6, same model. Date from the same-paper Zenodo conference-paper record, not conference opening day.
- [Publication record](https://zenodo.org/records/20020774)
- [Case prompt](../../../archive/slm/data/cases.jsonl#L21) · [Answer key](../../../archive/slm/data/answers.jsonl#L21)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-p06](slm-p06.md) · [All cases](../../README.md) · [slm-p08 →](slm-p08.md)
