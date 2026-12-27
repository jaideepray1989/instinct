# How can a hybrid decoder process a 512K-token prompt faster on an H200?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-p09`

## Problem

You serve a roughly 4B-parameter hybrid decoder with grouped-query softmax attention in eight of its 32 layers and recurrent mixing in the rest. Requests arrive one at a time on an H200. On a 512K-token prompt, the baseline runs dense attention in each of the eight full-attention layers.

**Objective** · Propose one inference-time change to the full-attention path that reduces wall-clock latency to process the entire prompt, counting any work required to select and lay out the attention inputs.

### Constraints

- Keep all checkpoint weights fixed and retain the full 512K-token input. Leave the recurrent layers unchanged and use the same GPU and BF16 precision.
- Sparse variants should budget about 1/32 of the nominal prompt for selected history per query, apart from the common dense early-context and current-chunk rules. Do not add a separate attention-sink block.
- Rank by measured prefill latency; evaluate long-range retrieval separately rather than assuming the quality is unchanged.

## Measured results

On one H200, selecting similar keys in clusters averaging 2,048 tokens cut 512K prefill time from 40.1 seconds with dense attention to 14.8 seconds. Retrieval scores fell on two separate tests.

- **Metric** · whole-model wall-clock prefill latency (seconds) for a nominal 512K-token prompt
- **Comparison** · Head-to-head comparison
- **Effect** · seconds saved vs. dense prefill

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | Qwen3.5-4B, dense attention with chunked prefill on the same vLLM build | 40.1 | — |
| A | Contiguous 16-token key blocks, shared over 32 query positions | 22.1 | +18 |
| B | Per-prompt semantic key clusters, 1,024-token mean | 17.1 | +23 |
| C | **Per-prompt semantic key clusters, 2,048-token mean** · Winner | 14.8 | **+25.3** |

**Limits** · The dense reference uses conventional chunked prefill, while the sparse paths use their corresponding schedules and selection kernels; the difference is between complete paths, not a timing of only clustering. Table 25 has a separate quality experiment: without a fixed initial block, the fast configuration scores 82.7/76.7 on MK-3/MK-2, versus 96/99 for dense and 87.0/88.0 for the smaller clusters. The ranking is latency-only and at this budget, not matched retrieval quality. These are prefill results, not cache-capacity savings or batch throughput.

## Interventions

### A. Contiguous 16-token key blocks, shared over 32 query positions

Make blocks of 16 consecutive history tokens, represent each by its mean pre-RoPE key, and score the blocks jointly for 32 neighboring prompt-query positions so all 32 share the selected block set. Keep the common sparse budget and original token-level causal attention within the selected blocks.

*Source row* · Appendix F.4, Table 25, Positional, shared, B=16, g=32, Prefill (s).

### B. Per-prompt semantic key clusters, 1,024-token mean

Build a fresh spherical k-means key index for each prompt, separately for each full-attention layer and KV head, with a target mean of 1,024 tokens per cluster. Score cluster centroids separately for each query position, share its selection across query heads in its GQA group, and attend causally to the selected original keys and values. Execute by gathering queries that selected the same cluster.

*Source row* · Appendix F.4, Table 25, Ours, per query, u=1,024, g=1, Prefill (s).

### C. Per-prompt semantic key clusters, 2,048-token mean

Build a fresh spherical k-means index from pre-RoPE keys for each prompt and each full-attention layer and KV head. Target a mean of 2,048 tokens per cluster, with membership based on key similarity rather than sequence adjacency. Select clusters separately for each query position using centroid scores aggregated across its GQA query heads, then batch queries that chose the same cluster and attend causally to its original keys and values.

*Source row* · Appendix F.4, Table 25, Ours, per query, u=2,048, g=1, Prefill (s).

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Do not score noncontiguous clusters or choose independently for every query position; other block sizes or sharing spans are not this measured setting.
- **B** · A 2,048-token target, fixed positional blocks, centroids fitted once on a shared corpus, or one selection shared across separate query positions is not this arm.
- **C** · Generic sparse attention, contiguous blocks, fixed corpus centroids, 1,024-token clusters, or sharing selections across neighboring positions is not the timed setting; pooling key/value contents into replacement tokens is also different.

</details>

## Study details

- Table 25 reports 40.1 s dense, 22.1 s for contiguous 16-token blocks shared over 32 positions, 17.1 s for smaller semantic clusters and 14.8 s for larger semantic clusters. Other timed contiguous settings in that table take 26.8, 32.0 and 51.5 s; one positional setting has no timing.
- All rows are for Qwen3.5-4B at nominal 512K; the sparse alternatives share a nominal selected-history budget of L/32. The reported prefill times do not use the separate fixed initial block. One BF16 request runs on one H200; the whole-model metric includes indexing, selection, gather and related overhead where applicable.

## Sources

- [Coarse Semantic Blocks for Efficient Training-Free Sparse Attention](https://arxiv.org/html/2611.04313v1) · 2026-11-03
  - Appendix F.4, Table 25, Prefill (s) column, dense and selected sparse rows; §§3–4 and Appendices B–C for mechanisms, schedules and timing protocol.
- [Case prompt](../../../archive/slm/data/cases.jsonl#L23) · [Answer key](../../../archive/slm/data/answers.jsonl#L23)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-p08](slm-p08.md) · [All cases](../../README.md) · [slm-p10 →](slm-p10.md)
