# How should a speculative decoder allocate its 64 draft tree nodes?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-p08`

## Problem

A roughly 4B hybrid attention and recurrent decoder checks a tree of possible continuations from a fixed one-pass drafter. The tree builder ranks prefixes by multiplying the drafter’s independent per-position token probabilities. The server has room to verify only a fixed number of nodes each round.

**Objective** · Increase measured decoded output tokens per second across math, code and chat by changing how the draft tree assigns its limited nodes.

### Constraints

- Keep both model checkpoints, the tree builder and verifier implementation, the 64-node budget and 23 draft positions fixed. Do not add another drafter pass or train model weights.
- Offline preprocessing is allowed. Keep the same batch-one greedy serving workload on an RTX 5090, with thinking disabled and at most 2,048 new tokens.
- Do not relax the target's token acceptance rule. Measure output tokens per second, including the cost of building and checking the tree.

## Measured results

On an RTX 5090, correcting draft scores for token associations with the previous two tokens, more strongly after a fork, raised decoding from 515 to 554 tokens per second versus independent scores.

- **Metric** · measured decoding throughput in output tokens per second
- **Comparison** · Head-to-head comparison
- **Effect** · output tokens per second gained versus the uncorrected marginal tree

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | Qwen3.5-4B with a 64-node tree scored by uncorrected draft marginals | 515 | — |
| A | Raw conditional count probability with a single weight | 531 | +16 |
| B | Immediate-parent PMI with a single weight | 543 | +28 |
| C | Two-token-context PMI with a single weight | 550 | +35 |
| D | **Two-token-context PMI weighted more after a fork** · Winner | 554 | **+39** |

**Limits** · This is a comparison of complete scoring rules against one common reference; successive differences are not independent gains. The full recipe uses 0.3 weight on the top-1 path and 0.6 after a fork, keeps unlisted candidate probability as a neutral tail, and does not force the greedy path into the tree. The 4 tok/s lead over fixed-weight trigram is a point estimate: Appendix B says its confidence interval includes zero. The 39 tok/s improvement is not an effect of scaling the drafter or changing the verification kernel. Exact greedy verification is the algorithmic rule; Appendix B reports real BF16 outputs can differ from ordinary autoregression at numerical near-ties, so this is not a bit-identical-output or quality gain claim.

## Interventions

### A. Raw conditional count probability with a single weight

Add the log conditional n-gram probability from local branch tokens to the drafter’s node score at one common weight; do not divide by the unigram probability of the proposed token.

*Source row* · Table 2, (b) raw log-prob / single λ / tok/s.

### B. Immediate-parent PMI with a single weight

Reweight candidate nodes by the log ratio of the bigram probability given the previous branch token to the unigram probability, using one common weight in the tree.

*Source row* · Table 2, (c) bigram PMI / single λ / tok/s.

### C. Two-token-context PMI with a single weight

Reweight candidate nodes by the log ratio of the trigram conditional probability from the preceding two tokens on that branch to the candidate's unigram probability. Use the same weight before and after the branch diverges from the draft's greedy path.

*Source row* · Table 2, (d) trigram PMI / single λ / tok/s.

### D. Two-token-context PMI weighted more after a fork

Count sequences on target-generated text offline. In tree construction, adjust the drafter's scores using trigram PMI from each candidate's own preceding two tokens, dividing the conditional probability by its unigram prior. Use a larger correction once the branch leaves the drafter's greedy path than while it still matches that path.

*Source row* · Table 2, (e) trigram PMI / fork-aware / tok/s.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Apply a conditional-to-unigram ratio (PMI), or use the count table to propose a replacement chain instead of scoring the given tree candidates.
- **B** · Condition on the two previous branch tokens, use uncorrected bigram probability, or rescore only the final selected output.
- **C** · Use only the immediate parent, skip the unigram correction or raise the weight after the branch takes a non-top-1 token.
- **D** · Use a uniform weight, use only bigram PMI, use raw trigram likelihood without the unigram correction, train an extra prediction head or rerun the drafter from each fork.

</details>

## Study details

- Table 2, Qwen3.5-4B, tok/s column: no path statistic 515 (a), raw sequence log-probability 531 (b), bigram PMI 543 (c), trigram PMI at one fixed weight 550 (d), and trigram PMI weighted by whether the path has forked 554 (e). The winner's absolute advantage over the uncorrected tree is 39 tok/s, computed from the published rounded values.
- §5.1 uses SGLang 0.5.22 on RTX 5090, batch 1, released BF16 DFlash draft checkpoints, thinking disabled, and a cap of 2,048 new tokens on the math, code and conversation suite. Table 2 rows (a)–(e) hold the draft checkpoint, 64-node capacity, 23 draft positions, optional greedy path, layer-wise tree construction and verifier constant.
- The path statistics are counted offline on outputs of the target rather than obtained by learning new network parameters. The trigram term corrects a draft candidate using the last two tokens on its own branch; a stronger correction is applied after the path first leaves the drafter's top-1 sequence.

## Sources

- [DForkTree: Accelerating Speculative Decoding with Fork-Aware Block Diffusion Draft Trees](https://arxiv.org/html/2611.12356v2) · 2026-11-12
  - ArXiv v2; §§4.1–4.4, 5.1–5.3; Table 2, Qwen3.5-4B, tok/s column, rows (a) through (e); Appendix B for agreement and bootstrap caveat.
- [Publication record](https://arxiv.org/abs/2611.12356v2)
- [Case prompt](../../../archive/slm/data/cases.jsonl#L22) · [Answer key](../../../archive/slm/data/answers.jsonl#L22)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-p07](slm-p07.md) · [All cases](../../README.md) · [slm-p09 →](slm-p09.md)
