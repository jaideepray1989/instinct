# What speeds up single-user decoding in a sparse mixture of experts?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Mixture of experts (MoE)](README.md) · Original archive · `p05-single-user-decode-speed`

## Problem

You want the highest possible decode speed for a single user on a large sparse-MoE LLM with several parallel residual streams, served by SGLang on a handful of GPUs. The first implementation uses data-parallel attention and expert-parallel MoE. A decode step takes 9.8 ms and yields one token, so the user sees 102 tokens/s. At this batch size kernels do little arithmetic: time goes to weight reads, kernel launches, synchronisation and communication on a serial critical path. You may write custom kernels.

**Objective** · Raise single-user tokens/s.

### Constraints

- Same model weights and output quality.
- Concurrency 1.

## Measured results

With a simulated average of 5.5 accepted tokens per step, adding speculative decoding to the tensor-parallel setup raised single-user speed by 294%, from 133 to 524 tokens per second.

- **Metric** · decode tokens/s
- **Comparison** · Successive changes in a pipeline
- **Effect** · % decode speed over the previous rung

| ID | Intervention | Effect |
|---|---|---:|
| A | Fuse communication with compute and overlap kernels | +44.5 |
| B | Fuse residual-stream and quantisation kernels | +10.4 |
| C | **Speculative decoding** · Winner | **+294** |
| D | Restructure the attention dataflow | +13.4 |
| E | MoE megakernel | +13.3 |
| F | Tensor parallelism instead of data/expert parallelism | +30.4 |

**Limits** · Speculative rungs use a simulated acceptance length of 5.5.

## Interventions

### A. Fuse communication with compute and overlap kernels

Fuse collectives with neighbouring kernels, run independent work on parallel streams, or let dependent kernels launch early.

### B. Fuse residual-stream and quantisation kernels

Collapse the residual-stream mixing steps and quantisation into fewer passes.

### C. Speculative decoding

Draft several tokens per step (draft model, MTP or block drafter) and verify them in one forward pass.

### D. Restructure the attention dataflow

Move sparse-attention indexing and similar operations off the critical path.

### E. MoE megakernel

Fuse routing, expert GEMMs and combine into one low-latency MoE kernel.

### F. Tensor parallelism instead of data/expert parallelism

Split attention and MoE by tensor parallelism so every GPU works on the single request.

<details>
<summary>Evidence excerpts from the archive</summary>

- `Low-latency backend / TP 7.52 133`
- `DSpark speculative decoding 10.5 524`
- `MegaLLMoE 5.12 1074`

</details>

## Sources

- [Toward the Decode Limit: ERNIE 5.5 Flash at 1074 tokens/s on SGLang](https://www.lmsys.org/blog/2026-11-23-ernie55-flash-low-latency) · 2026-11-23
  - Results table
- [Case prompt](../../../archive/original/data/cases.jsonl#L59) · [Answer key](../../../archive/original/data/answers.jsonl#L59)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← p04-rl-trainer-offload](p04-rl-trainer-offload.md) · [All cases](../../README.md) · [p06-speculative-decode-bubbles →](p06-speculative-decode-bubbles.md)
