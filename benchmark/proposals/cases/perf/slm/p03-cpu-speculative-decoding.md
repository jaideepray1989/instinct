# How can speculative decoding run faster on eight CPU threads?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Small language models (SLM)](README.md) · Original archive · `p03-cpu-speculative-decoding`

## Problem

On eight CPU threads you run a 3B model in 8-bit with a 1B draft model using llama.cpp. Plain decoding gives 2.19 tokens/s and speculative decoding gives 6.47 tokens/s at a 2,048-token context. The draft and target models run as two runtime contexts, each with its own graph, thread pool and KV cache, and control passes between them at every speculative step. When draft tokens are rejected, the KV cache is rolled back.

**Objective** · Make speculative decoding faster.

### Constraints

- CPU only.
- The output distribution must not change.

## Measured results

Running the draft and target models in one persistent graph with a shared thread pool raised CPU throughput by 23.4% in the first step, from 6.47 to 7.98 tokens per second.

- **Metric** · tokens/s
- **Comparison** · Successive changes in a pipeline
- **Effect** · % throughput over the previous rung

| ID | Intervention | Effect |
|---|---|---:|
| A | Constant-time KV rollback | +9.4 |
| B | **One persistent graph for draft and target** · Winner | **+23.4** |
| C | Cheaper draft model with low-bit kernels | +6.3 |

## Interventions

### A. Constant-time KV rollback

Make rollback a pointer or length reset in preallocated memory, without copying or reallocating.

### B. One persistent graph for draft and target

Merge draft and target into a single cached or prebuilt graph, context and thread pool so nothing is rebuilt or switched between speculative steps.

### C. Cheaper draft model with low-bit kernels

Use a more heavily quantised or distilled draft (e.g. ternary) with matching SIMD kernels.

<details>
<summary>Evidence excerpts from the archive</summary>

- `7.981 ± 0.098`
- `8.733 ± 0.085`
- `9.285 ± 0.076`

</details>

## Sources

- [Accelerating CPU Speculative Decoding via Unified Graph Execution and Transactional KV Isolation](https://arxiv.org/abs/2610.28671) · 2026-10-17
  - Table 1
- [Case prompt](../../../archive/original/data/cases.jsonl#L57) · [Answer key](../../../archive/original/data/answers.jsonl#L57)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← oss-q087](../../quality/code/oss-q087.md) · [All cases](../../README.md) · [p07-nanogpt-speedrun →](p07-nanogpt-speedrun.md)
