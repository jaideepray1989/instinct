# What cuts the time to first token on a fresh vLLM server?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Large language models (LLM)](README.md) · Original archive · `p12-serverless-cold-start`

## Problem

A serverless LLM platform starts a 7B model with vLLM on a server that has never run it. From request to first token takes 72.9 s. The 15 GB checkpoint is already on the server's NVMe drive and loads in 3.1 s. The rest covers process and engine start-up, inspecting the model, compiling the model and its Triton kernels, profiling memory to size the KV cache, and capturing CUDA graphs. Servers share a fast memory pool. Every server repeats this work the first time it sees a model.

**Objective** · Cut the cold-start time on a fresh server.

### Constraints

- Same model and engine features.
- No idle GPU kept warm for each model.

## Measured results

Disabling cross-server reuse of compiled model code and Triton kernels added 26.2 seconds to cold starts, from 16.3 seconds with the full system to 42.5 seconds.

- **Metric** · cold-start seconds
- **Comparison** · Leave-one-out ablation
- **Effect** · seconds added when the component is removed from the full system

| ID | Intervention | Effect |
|---|---|---:|
| A | Precomputed compiler cache keys | +1.5 |
| B | Pool of warm generic containers | +17.8 |
| C | Faster weight loading or reused memory estimates | +0.7 |
| D | **Reuse compiled artefacts across servers** · Winner | **+26.2** |
| E | Cache model inspection results | +7.7 |

**Limits** · Full system: 16.3 s. Seconds are computed from the percentages in the text.

## Interventions

### A. Precomputed compiler cache keys

Store the keys so the engine need not hash large libraries at start.

### B. Pool of warm generic containers

Keep pre-started, model-agnostic processes or containers with the runtime already imported.

### C. Faster weight loading or reused memory estimates

Asynchronous, pooled or streamed weight loading, or reusing the CUDA-graph memory estimate.

### D. Reuse compiled artefacts across servers

Share the torch.compile cache and compiled Triton kernels between servers so nothing is recompiled.

### E. Cache model inspection results

Store model metadata or inspection results so engine start-up skips that work.

<details>
<summary>Evidence excerpts from the archive</summary>

- `the cold start becomes 2.6× as long (42.5 s)`
- `Removing the warm container lengthens the cold start by 109%`
- `removing model information by 47%`

</details>

## Sources

- [Fast Serverless LLM Cold Starts by Sharing and Prewarming Startup Work](https://arxiv.org/abs/2611.16180) · 2026-11-12
  - Section 6.4, Figure 8
- [Case prompt](../../../archive/original/data/cases.jsonl#L66) · [Answer key](../../../archive/original/data/answers.jsonl#L66)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← p14-constrained-beam-serving](../gr/p14-constrained-beam-serving.md) · [All cases](../../README.md) · [p16-rag-ttft →](p16-rag-ttft.md)
