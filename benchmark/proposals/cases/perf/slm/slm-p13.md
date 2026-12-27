# How can faster math rollouts raise training throughput per GPU?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-p13`

## Problem

A roughly 1.7B language model is being trained to solve math. Each update starts with responses from a frozen snapshot of the current policy. Standard full-context autoregressive generation dominates runtime as chains grow to thousands of tokens, and the policy changes after every update.

**Objective** · Increase measured end-to-end post-training tokens per second per GPU.

### Constraints

- Keep the policy, workload, H100 node, prompts per step, responses per prompt, response cap and target sampling settings fixed.
- Rollout changes should preserve the dense target sampling distribution. Count actor updates, reward and system overhead, not just drafter throughput.

## Measured results

On eight H100s, the policy drafted with selected history and verified with full attention. With adaptive scheduling, training reached 3,213.8 tokens per second per GPU versus 2,308.6 with dense rollouts.

- **Metric** · End-to-end training throughput (tokens/s/GPU)
- **Comparison** · Matched complete systems
- **Effect** · tokens/s/GPU

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | Dense autoregressive rollouts | 2,308.6 | — |
| A | Prompt and response suffix lookup | 1,671 | -637.6 |
| B | Reuse earlier rollouts for the same prompt | 2,412.7 | +104.1 |
| C | Use a frozen separate trained proposer | 2,562 | +253.4 |
| D | **Sparse same-policy drafts with dense verification** · Winner | 3,213.8 | **+905.2** |

**Limits** · Head-to-head complete systems; the winning path includes adaptive KV-aware scheduling and the frozen neural proposer has different draft length. The measurement does not isolate the cost contribution from sparse drafting alone. The original broader benchmark used this study's separate admission experiment.

## Interventions

### A. Prompt and response suffix lookup

Speculatively propose continuations from matching token suffixes in the active prompt or the current response.

### B. Reuse earlier rollouts for the same prompt

Retrieve candidate continuations from prior responses to the same prompt and verify them against the current policy.

### C. Use a frozen separate trained proposer

Run a separately pretrained neural proposer whose weights stay fixed as the rollout target adapts, followed by target verification.

### D. Sparse same-policy drafts with dense verification

Reuse the current policy weights to draft with selected historical KV entries, then verify and sample against full attention using the dense historical KV cache.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · A database of earlier rollouts, or changing the policy to sparse attention.
- **B** · Suffix lookup only within the current request.
- **C** · Using compressed attention with the target weights, or periodically updating the proposer.
- **D** · Sparse generation without dense verification, a separately trained drafter, or changing only admission limits.

</details>

## Study details

- Table 1 reports post-warm-up end-to-end throughput on the 1.7B model for standard dense generation and four draft schemes, on one eight-H100 node.

## Sources

- [S3R: Fast and Faithful RL Rollouts via Self-Sparse Speculative Decoding](https://arxiv.org/html/2610.13202) · 2026-10-09
  - arXiv v1; §§6.1–6.2, Table 1, Qwen3-1.7B grouped rows, Throughput; Appendix C.
- [Case prompt](../../../archive/slm/data/cases.jsonl#L27) · [Answer key](../../../archive/slm/data/answers.jsonl#L27)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-p12](slm-p12.md) · [All cases](../../README.md) · [p08-recommender-grpo-step →](../gr/p08-recommender-grpo-step.md)
