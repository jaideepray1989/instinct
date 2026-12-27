# How can a coding assistant reduce idle time between speculative decoding steps?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Mixture of experts (MoE)](README.md) · Original archive · `p06-speculative-decode-bubbles`

## Problem

A sparse-attention MoE LLM in NVFP4 serves coding agents on eight B300 GPUs with SGLang. Prompts are about 80K tokens, replies about 220 tokens per turn, and 92% of prompt tokens hit the prefix cache. Speculative decoding with the model's multi-token head is on and accepts about five tokens per step. At batch size 1 a timeline shows the GPUs going idle between consecutive decode iterations. Per layer, the sparse-attention indexer starts with a dozen small memory-bound kernels, and the unquantised BF16 matrix multiplies use the vendor library.

**Objective** · Raise end-to-end single-user tokens/s.

### Constraints

- Same model, precision and acceptance behaviour.

## Measured results

Letting the next speculative decoding step launch without waiting for the CPU raised end-to-end throughput by 11% over synchronous scheduling at batch size one.

- **Metric** · end-to-end tokens/s at batch size 1
- **Comparison** · Head-to-head comparison
- **Effect** · % end-to-end decode speed

| ID | Intervention | Effect |
|---|---|---:|
| A | Fuse the indexer's prologue kernels | +8 |
| B | **Remove host-device synchronisation between steps** · Winner | **+11** |
| C | Faster BF16 matrix-multiply kernels | +4 |

**Limits** · Reported per change in the post, not as one controlled ladder. Kernel-only speedups without an end-to-end number are left out.

## Interventions

### A. Fuse the indexer's prologue kernels

Fuse the small kernels that prepare the sparse-attention indexer's inputs.

### B. Remove host-device synchronisation between steps

Make scheduling and speculative-decoding bookkeeping asynchronous or overlapped so the next step launches without waiting for the CPU.

### C. Faster BF16 matrix-multiply kernels

Replace the vendor library's BF16 GEMMs with custom kernels tuned for small batches.

<details>
<summary>Evidence excerpts from the archive</summary>

- `we saw an 11% end-to-end TPS speedup`
- `decode throughput improves by roughly 8%`
- `the end-to-end decoding speedup is approximately 4%`

</details>

## Sources

- [Serving GLM5.2 NVFP4 Agentic Workload with SGLang: Reaching 500 TPS in 2 Weeks](https://www.lmsys.org/blog/2026-07-13-glm52-optimization) · 2026-07-14
  - Sections on zero-overhead scheduling, indexer fusion and GEMM kernels
- [Case prompt](../../../archive/original/data/cases.jsonl#L60) · [Answer key](../../../archive/original/data/answers.jsonl#L60)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← p05-single-user-decode-speed](p05-single-user-decode-speed.md) · [All cases](../../README.md) · [p09-moe-offload-one-gpu →](p09-moe-offload-one-gpu.md)
