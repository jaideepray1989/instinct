# How can a RAG service reduce first-token latency while preserving throughput?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Large language models (LLM)](README.md) · Original archive · `p16-rag-ttft`

## Problem

Qwen3-32B in BF16 serves a RAG workload on sixteen H200 GPUs in two nodes with RDMA: 2,000 input tokens, 100 output tokens, 100 concurrent users, half of the prompt tokens hitting the prefix cache. The default deployment runs eight replicas with tensor parallelism 2 and the engine's conservative defaults for memory fraction, running sequences and batch tokens. TTFT P90 is 995 ms at 24.6 requests/s.

**Objective** · Bring TTFT P90 down as far as possible without giving up meaningful throughput.

### Constraints

- Same GPUs and model.
- Configuration and routing changes only.

## Measured results

Moving from eight two-GPU replicas to two eight-GPU replicas and raising engine limits cut 90th-percentile time to first token by 691 ms, from 995 to 304 ms. The wider replicas alone performed worst.

- **Metric** · TTFT P90 (ms)
- **Comparison** · Head-to-head comparison
- **Effect** · ms of TTFT P90 saved against the default

| ID | Intervention | Effect |
|---|---|---:|
| A | Raise engine limits only | Improved, size unavailable |
| B | Cache-aware request routing | +17 |
| C | **Fewer, wider replicas with raised engine limits** · Winner | **+691** |
| D | Prefill/decode disaggregation | +494 |

**Limits** · With default engine settings the TP8 layout was the worst option; the gain needs both changes.

## Interventions

### A. Raise engine limits only

Keep the eight TP2 replicas and only tune memory fraction, running sequences, block size or batch tokens.

Helps in every topology, but the source gives this value only in a chart.

### B. Cache-aware request routing

Route requests to the replica that already holds their prefix or has the shortest queue.

Measured on top of the winner and at a calibrated load.

### C. Fewer, wider replicas with raised engine limits

Move to higher tensor parallelism with fewer replicas (e.g. two TP8 replicas), normally with memory fraction, running-sequence and batch limits raised to match.

### D. Prefill/decode disaggregation

Split the GPUs into prefill and decode groups with KV transfer.

Tuned 6P+2D; 320 ms with default settings.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **C** · Only raising engine limits on the existing replicas.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `3.4 Tuned (2xTP8) TTFT P90: 304ms`
- `PD Disaggregated TTFT P90: 501ms`
- `3.4 Tuned + EPP (2xTP8) TTFT P90: 287ms`

</details>

## Sources

- [How I massively improved my AI inference performance without buying new hardware](https://developers.redhat.com/articles/2026/09/23/i-improved-my-ai-inference-performance-without-buying-new-hardware) · 2026-09-23
  - Results after tuning; TTFT progression
- [Case prompt](../../../archive/original/data/cases.jsonl#L70) · [Answer key](../../../archive/original/data/answers.jsonl#L70)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← p12-serverless-cold-start](p12-serverless-cold-start.md) · [All cases](../../README.md) · [p04-rl-trainer-offload →](../moe/p04-rl-trainer-offload.md)
