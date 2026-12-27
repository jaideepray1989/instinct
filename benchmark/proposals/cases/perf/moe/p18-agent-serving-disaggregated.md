# How can separate prefill and decode servers handle more coding agent requests?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Mixture of experts (MoE)](README.md) · Original archive · `p18-agent-serving-disaggregated`

## Problem

A large MoE LLM serves 126 concurrent coding agents on 36 GB300 GPUs with SGLang, prefill/decode disaggregation and a host-memory KV pool shared by the nodes. The static split of four prefill and five decode nodes is the best one an offline sweep found. Each agent request appends tool output to a long prefix computed in earlier steps, and agents branch, finish and leave old histories behind. Throughput is 4.62 requests/s and mean TTFT is 15.7 s; 95% of prompt tokens hit cached KV, yet prefill GPUs are idle 24% of the time while requests queue. Routing is cache-aware by prefix match.

**Objective** · Raise throughput.

### Constraints

- Same GPUs and model.

## Measured results

Routing by load and expected cache reuse while evicting entries unlikely to be reused raised throughput by 22.3% over asynchronous fetching alone. The two results were 1.37 and 1.12 times baseline throughput.

- **Metric** · requests/s
- **Comparison** · Successive changes in a pipeline
- **Effect** · % throughput over the previous rung

| ID | Intervention | Effect |
|---|---|---:|
| A | Pause or throttle agents | -5 |
| B | **Evict and route by expected KV reuse** · Winner | **+22.3** |
| C | Fetch cached KV asynchronously | +12 |
| D | Adapt the prefill/decode split online | -0.3 |

**Limits** · The winner's 22.3% is 1.37 divided by 1.12, computed by the benchmark authors.

## Interventions

### A. Pause or throttle agents

Limit or pause agent programs to relieve KV memory pressure.

### B. Evict and route by expected KV reuse

Evict KV that no active branch will need again, protect KV that will be reused, and route by reuse together with prefill load across nodes.

### C. Fetch cached KV asynchronously

Load KV from the pool in the background so prefill iterations do not wait for it.

### D. Adapt the prefill/decode split online

Switch nodes between prefill and decode as the load changes.

Measured when the static split was already the best one.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **B** · Plain LRU, or adding more cache capacity.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `asynchronous KV fetching alone achieves 1.12$×$ the throughput of upstream SGLang`
- `alone achieve 1.37$×$ the throughput of the best static split`
- `KV-reuse-aware routing and eviction contribute the rest`

</details>

## Sources

- [Evolving Infra: Agent-Adaptive LLM Serving at Scale](https://arxiv.org/abs/2611.12304) · 2026-11-09
  - Section 6.4, Table D.5
- [Case prompt](../../../archive/original/data/cases.jsonl#L72) · [Answer key](../../../archive/original/data/answers.jsonl#L72)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← p15-all-reduce-suspect](p15-all-reduce-suspect.md) · [All cases](../../README.md) · [p01-rec-training-sparse-frontend →](../recsys/p01-rec-training-sparse-frontend.md)
