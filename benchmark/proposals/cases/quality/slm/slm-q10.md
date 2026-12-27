# How should a 12-block decoder distribute expert capacity across layers?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-q10`

## Problem

You have a 12-block sparse decoder with about 3.4B stored and 250M active weights. After a dense first block, every routed block uses the same feed-forward recipe: project the token into a latent space, run selected experts, then map the result back. The routed blocks currently repeat the more spacious of two hardware-feasible expert configurations with nearly identical aggregate cost.

**Objective** · Lower held-out language-modeling loss after the same pretraining budget.

### Constraints

- Keep the leading dense block and the attention backbone unchanged. Use the same data, optimizer, sequence length and training token count.
- Keep total weights, active expert computation and expert-parallel dispatch volume approximately matched. Change how expert capacity is allocated rather than increasing the budget.

## Measured results

Using more narrow experts in the first four routed blocks and fewer wide experts in the next seven reduced validation loss from 2.2305 with wide experts throughout to 2.2234 after 20B tokens.

- **Metric** · held-out language-modeling validation loss after the 20B-token pretraining run
- **Comparison** · Head-to-head comparison
- **Effect** · validation-loss units reduced from the uniform wide latent-expert control

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | Uniform wide near-square latent experts in all 11 routed blocks | 2.2305 | — |
| A | Use the narrow near-square configuration throughout | 2.2391 | -0.0086 |
| B | Place higher-capacity experts first, narrower experts at the end | 2.2433 | -0.0128 |
| C | **Use narrower latent experts in early blocks and raise per-expert capacity deeper** · Winner | 2.2234 | **+0.0071** |

**Limits** · Counts are nominal budget labels. Near-matching dispatch and functional per-layer footprints does not establish equal wall time. Validation-loss results are reported point estimates for these placements. They show an advantage for this shallow-to-deep direction, not that measuring intrinsic dimension is necessary or superior to a simple rule that chooses the same split.

## Interventions

### A. Use the narrow near-square configuration throughout

Repeat the lower-capacity latent configuration in all 11 routed blocks, with narrower expert input latents and compensating larger candidate and top-k counts at about the same cost. The measured layout uses a 352-wide latent, 448 intermediate channels, and top-20 of 640.

*Source row* · Table 3, 3.4B, Uniform narrow, Val. loss.

### B. Place higher-capacity experts first, narrower experts at the end

Take the exact same multiset of wide and narrow routed blocks and reverse their order: seven wider-latent, fewer-expert blocks followed by four narrower-latent, more-expert blocks, after the dense opener.

*Source row* · Table 3, 3.4B, Exchange (matched count), Val. loss.

### C. Use narrower latent experts in early blocks and raise per-expert capacity deeper

Use two contiguous routed regimes: lower per-expert latent capacity with more candidate and active experts early, then wider expert input latents with fewer candidate and active experts for the middle and deeper blocks. Keep the expert shapes near square and compensate both routed/active budgets; the measured split is four narrow blocks then seven wide. The published split follows intrinsic dimension measured from block inputs.

*Source row* · Tables 1 and 3, 3.4B ID-guided, four narrow then seven wide, Val. loss.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Narrow only the early or late blocks, leave wide experts everywhere, or reduce expert input width without compensating the aggregate expert compute.
- **B** · Keep the narrow regime first, make all blocks identical, or swap only the regime assignment across the original 4/7 boundary (that would change the counts).
- **C** · Apply the same compression everywhere, put the larger experts first, alternate regimes across depth, vary only expert count or k without changing shape, or call for profiling without committing to a placement.

</details>

## Study details

- Under the matched 3.4B-total/250M-active scale, the Table 3 losses are 2.2305 (uniform wide), 2.2391 (uniform narrow), 2.2433 (same regime counts with wide first), and 2.2234 (narrow first). The reversed schedule preserves the physical multiset of block configurations and changes only their order.
- The narrow settings are latent/intermediate dimensions 352/448 and top-20 of 640, and the wide settings are 512/440 and top-14 of 448. The authors match routed parameter count and routed computation exactly at this scale, with about a 1.8% within-regime dispatch difference. The leading non-MoE block is unchanged.
- The comparison uses the same 20B-token Nemotron-CC data setup, 4,096-token sequence length, optimizer and training recipe. The four/seven division derives from the ordinal depth profile of the intrinsic-dimension estimate.

## Sources

- [Shaping Latent Mixture-of-Experts: From Expert Geometry to Layerwise Capacity Allocation](https://arxiv.org/html/2610.14644) · 2026-10-10
  - §§4.1–4.2, Table 1 (3.4B regime definitions); §5.3, Table 3 (3.4B panel, Val. loss); Appendix B.1–B.2 (3.4B-A250M budget and training), Appendix D, Table 8 (boundary sensitivity).
- [Publication record](https://arxiv.org/abs/2610.14644)
- [Case prompt](../../../archive/slm/data/cases.jsonl#L11) · [Answer key](../../../archive/slm/data/answers.jsonl#L11)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-q09](slm-q09.md) · [All cases](../../README.md) · [slm-q11 →](slm-q11.md)
