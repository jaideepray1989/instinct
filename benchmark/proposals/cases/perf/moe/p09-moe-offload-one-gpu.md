# How can a single GPU decode faster when some experts must run on the CPU?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Mixture of experts (MoE)](README.md) · Original archive · `p09-moe-offload-one-gpu`

## Problem

A 35B-parameter MoE with 3B active parameters runs on one 48 GB GPU, one server CPU and 512 GB of RAM. Only part of the experts fit on the GPU. Whenever a token is routed to an expert that is not on the GPU, that expert runs on the CPU. At batch size 16 decoding reaches 72 tokens/s. In each MoE layer the CPU path takes 3.07 ms while the GPU path finishes in 0.30 ms. The link is PCIe 4.0 x16. How many tokens hit each expert varies a lot, and the routing of a layer is only known once the layer is reached.

**Objective** · Raise decode throughput.

### Constraints

- Exact outputs: no change to routing, precision or weights.
- Same hardware.

## Measured results

Choosing after routing whether to run each missing expert on the CPU or move it to the GPU raised decoding throughput by 24.7%, from 72.44 to 90.31 tokens per second without prefetching.

- **Metric** · decode tokens/s
- **Comparison** · Each change compared with its control
- **Effect** · % throughput when added alone

| ID | Intervention | Effect |
|---|---|---:|
| A | **Assign each missing expert to CPU or GPU after routing** · Winner | **+24.7** |
| B | Predict and prefetch the next layer's experts | +16.8 |

**Limits** · Both together reach 103.35 tokens/s (+42.7%).

## Interventions

### A. Assign each missing expert to CPU or GPU after routing

Once routing is known, decide per missing expert whether to transfer it to the GPU (busy experts) or run it on the CPU, balancing both paths.

### B. Predict and prefetch the next layer's experts

Predict which experts the next layer needs and copy them to the GPU during the current layer.

<details>
<summary>Evidence excerpts from the archive</summary>

- `No assignment 3.074 0.295 3.074 72.44`
- `SA only 2.515 0.408 2.515 84.62`
- `EA only 2.220 2.320 2.320 90.31`

</details>

## Sources

- [Efficient CPU-GPU collaborative MoE inference via Adaptive Expert Assignment](https://arxiv.org/abs/2610.23006) · 2026-10-16
  - Table 3
- [Case prompt](../../../archive/original/data/cases.jsonl#L63) · [Answer key](../../../archive/original/data/answers.jsonl#L63)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← p06-speculative-decode-bubbles](p06-speculative-decode-bubbles.md) · [All cases](../../README.md) · [p13-node-failure-recovery →](p13-node-failure-recovery.md)
