# Which paged KV cache policy improves throughput for 64 long generations?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-p10`

## Problem

You serve a roughly 1B-parameter instruction-tuned decoder on an A100 40 GB with a paged KV cache. The reference retains all key and value states. Long generations under concurrent load leave the decoder reading increasingly long histories, and you can change the cache policy without replacing its attention kernels.

**Objective** · Increase aggregate input-plus-output tokens processed per second for 64 concurrent requests, each with a synthetic 1,024-token prompt and 8,192-token output.

### Constraints

- Use the same checkpoint, hardware, page size of 16 tokens and non-speculative decoding. Keep the existing CUDA attention kernels.
- For restricted-cache alternatives, target a cache budget of 1,024 tokens rather than shortening the requested output.
- Compare throughput independently of output quality; check summarization and retrieval quality separately before deploying.

## Measured results

On an A100 with 64 requests, token scoring by value-to-key norm ratio and eviction of whole pages raised combined input and output throughput from about 2,200 tokens per second with a full cache to about 3,020.

- **Metric** · aggregate input-plus-output throughput (tokens/s), rounded as reported
- **Comparison** · Head-to-head comparison
- **Effect** · additional aggregate tokens/s vs. full cache, from the reported approximate rates

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | Llama-3.2-1B-Instruct with paged full KV cache and no eviction | 2,200 | — |
| A | Attention sinks plus a token-level recency window | 2,920 | +720 |
| B | **KV-norm-ratio scoring with page-aligned decode eviction** · Winner | 3,020 | **+820** |
| C | Per-token inverse key-norm pruning | 2,170 | -30 |

**Limits** · Retrospective source. The original rates in §5.4 are approximate; effects are differences of those printed rates, not more precise results. The 100 tokens/s lead over StreamingLLM is a point estimate rather than a significance claim. Scoring and eviction granularity change together in the winning implementation. The separate LongBench results do not make this a matched-quality throughput comparison. This is not throughput for generated tokens alone, and it does not measure peak VRAM.

## Interventions

### A. Attention sinks plus a token-level recency window

Preserve the first few attention-sink tokens and a sliding set of recent tokens; evict one old non-sink token per decode step and only free a whole page after its evictable slots have been removed, as in the benchmarked StreamingLLM integration.

*Source row* · §5.4 and Figure 3(a), StreamingLLM at a 1,024-token budget.

### B. KV-norm-ratio scoring with page-aligned decode eviction

Rank prefill tokens by value L2 norm divided by key L2 norm and remove the lowest-scoring tokens before paging. During decode average that ratio over tokens in each page and evict the least important whole page only when the newest page fills; update the existing page table without changing the attention kernel.

*Source row* · §5.4 and Figure 3(a), PagedEviction at a 1,024-token budget.

### C. Per-token inverse key-norm pruning

Use inverse L2 norm of the cached key as the importance proxy; evict high-key-norm tokens at token granularity on each decode step under the fixed budget, regardless of page alignment.

*Source row* · §1 Hardware Benefits and §5.4/Figure 3(a), Inverse Key L2-Norm at a 1,024-token budget.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Do not rank candidate pages by key/value salience, implement a recent-only window without sinks, or compact by moving individual tokens across pages.
- **B** · Evict individual tokens every decode step, rank solely by key norm or attention scores, evict by age alone, or simply quantize or offload the full cache.
- **C** · Do not incorporate value norms, key-vector similarity, or the mean importance of a whole page as the eviction unit.

</details>

## Study details

- For the 1B model on NVIDIA A100 40 GB with vLLM 0.9.0, the paper reports roughly 2,200 aggregate tokens/s with the full cache and roughly 2,920, 3,020 and 2,170 tokens/s for the three capacity-restricted variants above.
- The synthetic workload has 64 concurrent sequences, with 1,024 input tokens and 8,192 generated tokens each. Cache-restricted variants use the same nominal 1,024-token budget and the standard 16-token page size; the reference has no token cap.

## Sources

- [PagedEviction: Structured Block-wise KV Cache Pruning for Efficient Large Language Model Inference](https://arxiv.org/html/2509.04377v1) · 2025-09-04
  - §§4.1–4.3 for intervention, §§5.1–5.2 for workload and alternatives, §5.4 and Figure 3(a), Llama-3.2-1B-Instruct, 1,024-token budget, plus full-cache dashed reference.
- [Publication record](https://arxiv.org/abs/2509.04377)
- [Case prompt](../../../archive/slm/data/cases.jsonl#L24) · [Answer key](../../../archive/slm/data/answers.jsonl#L24)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-p09](slm-p09.md) · [All cases](../../README.md) · [slm-p11 →](slm-p11.md)
