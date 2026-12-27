# How can a phone decode faster at 4K context while meeting a quality floor?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-p04`

## Problem

An offline assistant uses a 1.8B decoder with 16 blocks, full grouped-query attention in every block, and separate input and output token matrices. It fits on the target phone, but response streaming is slow when the conversation gets long. You may derive a smaller dense checkpoint from this parent and continue training it before deployment.

**Objective** · Increase measured decode throughput, in generated tokens per second, at the 4K context setting.

### Constraints

- Stay on the same Snapdragon 8 Elite phone CPU, using four threads, the same runtime and tokenizer, and only operators already supported by that runtime.
- Use 4-bit groupwise weights, dynamic 8-bit activations and a quantized key/value cache in all timed variants.
- Screen candidates before deployment using the same nine-task reasoning, reading and knowledge suite: the pretrained checkpoint must average at least 48%. This is a quality floor, not a requirement to match the parent score exactly.

## Measured results

On a Galaxy S25 CPU at 4K context, a narrower 650M model with tied embeddings and attention in 8 of 13 blocks decoded 60.74 tokens per second versus 25.69 for the 1.8B parent. It cleared the 48% quality floor.

- **Metric** · measured phone CPU decode rate at the 4K context setting (generated tokens/s)
- **Comparison** · Head-to-head comparison
- **Effect** · generated tokens/s gained versus the unpruned parent

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | MobileLLM-Pro-Shallow-1.8B, untied 16-block parent with full attention in all 16 blocks | 25.69 | — |
| A | Tie token input and output weights while retaining the full stack | 34.01 | +8.32 |
| B | **Narrow a tied decoder and keep global attention in eight of thirteen blocks** · Winner | 60.74 | **+35.05** |

**Limits** · Retrospective: the cited arXiv version predates July 2026. The 48% floor defines this decision; it is not a paper claim or a guarantee for the quantized runtime. The descendants share a parent/tokenizer and reported adaptation schedule, but differ in parameter count, operations and final learned weights; the unpruned parent does not receive their search-and-recovery treatment. These timings rank full designs, not embedding tying, width, depth or attention removal in isolation. Do not infer equal quality, same training cost with the parent, or a latency result for unreported sliding-window variants.

## Interventions

### A. Tie token input and output weights while retaining the full stack

Tie the token embedding and vocabulary projection. Keep the 16-block architecture, its residual and feed-forward widths, and global grouped-query attention in all 16 blocks. Adapt the resulting roughly 1.4B descendant.

*Source row* · Table 5, MobileLLM-Flash-1.4B topology; Table 6, same row, 4k Decode rate.

### B. Narrow a tied decoder and keep global attention in eight of thirteen blocks

Reuse the parent to build a roughly 650M dense descendant: tie input and output token weights, reduce the trunk to 13 blocks at residual width 1,280 and MLP width 6,144, and keep global grouped-query attention in eight blocks, bypassing the attention sublayer in the other five while retaining their feed-forward paths.

*Source row* · Table 5, MobileLLM-Flash-650M topology; Table 6, same row, 4k Decode rate.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

Match the whole architecture setting, not a generic instruction to prune or share weights. An equivalent description of the tested topology is sufficient; exact retained layer indices are not necessary when the pruning site and measured scale are clear.

These examples do not qualify for the corresponding intervention.

- **A** · Tie together successive Transformer blocks, reduce attention to a sliding window, or also remove attention sublayers or shrink the trunk.
- **B** · Only tie embeddings; prune 5 entire attention/FFN pairs; use sliding windows instead of removing selected attention branches; or shrink to the different 12-block, 350M design.

</details>

## Study details

- On the Samsung Galaxy S25 CPU, the unpruned 1.8B parent reached 25.69 generated tokens/s, the 1.4B descendant reached 34.01, and the 650M descendant reached 60.74 in the 4K column of Table 6. Table 5 identifies the tied-embedding full stack and the narrower stack that omits attention in five blocks.
- The timed exports use ExecuTorch 1.1.0 with XNNPACK, four CPU threads, 4-bit weights in groups of 32, dynamic 8-bit activations and a quantized KV cache. Each result averages three runs following warmup.
- On the separate pretrained-checkpoint suite the parent, 1.4B and 650M rows average 56.20%, 55.06% and 48.57%. The 350M descendant reaches 95.55 generated tokens/s at 4K but averages 45.46% and is outside the case's quality floor.

## Sources

- [MobileLLM-Flash: Latency-Guided On-Device LLM Design for Industry Scale Deployment](https://arxiv.org/html/2603.15954v2) · 2026-04-27
  - ArXiv v2; §§3.3, 4.1 and Table 5 (same-parent architecture settings); §§4.2.1–4.2.2 and Table 6, 4k Decode rate and Avg columns, MobileLLM-Pro-Shallow-1.8B and its MobileLLM-Flash-650M / 1.4B descendants.
- [Publication record](https://arxiv.org/abs/2603.15954)
- [Case prompt](../../../archive/slm/data/cases.jsonl#L18) · [Answer key](../../../archive/slm/data/answers.jsonl#L18)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-p03](slm-p03.md) · [All cases](../../README.md) · [slm-p05 →](slm-p05.md)
