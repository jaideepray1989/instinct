# How can an expert model train faster on long trajectories with CPU offloading?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Mixture of experts (MoE)](README.md) · Original archive · `p04-rl-trainer-offload`

## Problem

One node with eight B200 GPUs trains a hybrid-attention MoE on 131K-token agent trajectories. Memory is tight, so FSDP2 offloads parameters, gradients and optimizer state to host memory; experts are distributed with expert parallelism. Each optimizer step accumulates gradients over several micro-steps. On an 8-layer cut of the model the trainer reaches 2,391 tokens/s per GPU. On the full model a 32K-token micro-step takes about 51 s although its compute needs about 8 s, and the GPUs sit at 7 to 8% utilisation. MoE dispatch uses a DeepEP-style kernel, sparse attention uses the vendor kernel, and nothing is compiled.

**Objective** · Raise trainer throughput.

### Constraints

- Same model, batch and sequence length.
- One node; the optimizer state does not fit in GPU memory.

## Measured results

On the eight-layer model, keeping expert gradients on the GPU across micro-steps raised throughput by 154% over the preceding setup, to 8,587 tokens per second per GPU.

- **Metric** · tokens/s/GPU
- **Comparison** · Successive changes in a pipeline
- **Effect** · % throughput over the previous rung

| ID | Intervention | Effect |
|---|---|---:|
| A | Pinned host memory for offload copies | +7.6 |
| B | Model-specific sparse attention kernel | +13.6 |
| C | Faster fused MoE kernel | +24.6 |
| D | Fuse small decoder kernels | +14.2 |
| E | torch.compile | -19.9 |
| F | Prefetch expert weights | -0.6 |
| G | Better expert placement | +1 |
| H | Keep parameters on the GPU across micro-steps | +64 |
| I | Host table lookup from the GPU | +5.6 |
| J | **Accumulate expert gradients on the GPU** · Winner | **+154** |

**Limits** · The utilisation figures come from the full model; the ladder was measured on the 8-layer cut. Order matters in a cumulative ladder.

## Interventions

### A. Pinned host memory for offload copies

Use pinned or pre-registered host buffers for the offload transfers.

2.6% for the arena, then 4.8% for pinned gradient copies.

### B. Model-specific sparse attention kernel

Write a sparse-attention kernel suited to this model's grouped-query layout.

### C. Faster fused MoE kernel

Replace dispatch, expert compute and combine with a fused or model-specific MoE megakernel.

### D. Fuse small decoder kernels

Fuse gated residuals, normalisation and other glue operations into fewer kernels.

### E. torch.compile

Compile the model blocks with torch.compile.

At this starting point; +2% on the final stack.

### F. Prefetch expert weights

Prefetch or stream expert weights ahead of use.

### G. Better expert placement

Rebalance experts across ranks by load.

### H. Keep parameters on the GPU across micro-steps

Avoid re-fetching, re-gathering or freeing parameters after each forward; keep them resident for the whole optimizer step.

### I. Host table lookup from the GPU

Read a host-resident embedding or n-gram table directly from the GPU instead of gathering on the CPU.

### J. Accumulate expert gradients on the GPU

Keep (expert/MoE) gradients in GPU memory across micro-steps instead of copying them to the host at every micro-step.

A separate 12.0% rung for accumulating dense gradients belongs to the same idea.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **J** · Only making the host copies faster (pinned memory).

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `L5 + GPU-resident expert gradients 8,587 +154.0%`
- `+ parameters resident across micro steps 3,142 +64.0%`
- `+ torch.compile (token-local blocks) 1,916`
- `with the GPUs at 7–8% utilization`

</details>

## Sources

- [FlashNext-RL: A System Optimization Study for Long-Horizon Agentic RL of Qwen3.8-Flash-Next](https://arxiv.org/abs/2610.28998) · 2026-10-20
  - Table 10, Section 3.2.2
- [Case prompt](../../../archive/original/data/cases.jsonl#L58) · [Answer key](../../../archive/original/data/answers.jsonl#L58)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← p16-rag-ttft](../llm/p16-rag-ttft.md) · [All cases](../../README.md) · [p05-single-user-decode-speed →](p05-single-user-decode-speed.md)
