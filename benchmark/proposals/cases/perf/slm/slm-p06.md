# How can a four-pass decoder commit more tokens per second on a Snapdragon?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-p06`

## Problem

You run a 1.4B language model on a Snapdragon phone. Each token traverses the same stack four times. The current decoder copies candidate continuations from matching context, advances ready positions together, and verifies at full depth. Queries in the same round already share an attention operation, but the runtime uses the ordinary cache layout and upstream projection kernels.

**Objective** · Increase measured committed-token throughput during decoding on the phone's neural accelerator.

### Constraints

- Use the same phone, accelerator backend, checkpoint, 4-bit weight representation and math word-problem workload.
- Keep four-round greedy verification and the six-token copy limit. Do not add intermediate prediction checks, change the candidate policy, skip arithmetic rounds, or count uncommitted tokens.
- Change execution of the existing operators, not the model weights or target output policy.

## Measured results

On a OnePlus 15, storing KV entries in the accelerator’s native layout and overlapping weight preparation with projection raised throughput from 19.50 to 25.55 committed tokens per second versus joint attention alone.

- **Metric** · measured decode throughput (committed tokens/s) under four-round greedy CopyLoop on GSM8K
- **Comparison** · Successive versions compared with a shared baseline
- **Effect** · committed tokens/s gained versus the joint-attention baseline

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | LOON-Base, joint attention over queries from each round, ordinary KV layout and upstream projections | 19.5 | — |
| A | Native-layout per-round cache with original projection schedule | 22.41 | +2.91 |
| B | **Native-layout per-round cache plus pipelined preparation of shared projection weights** · Winner | 25.55 | **+6.05** |

**Limits** · These are sequential build endpoints sharing a single baseline. The higher rate is for the two optimizations together: it is not an estimate of the standalone projection pipeline. The table's printed Gain column instead references the earlier 10.93 tokens/s port before joint attention. The final 29.83 tokens/s row adds an intermediate prediction check, which alters candidate processing and is not eligible here. Retaining the greedy commit policy is not a claim of bitwise-identical output across batch shapes.

## Interventions

### A. Native-layout per-round cache with original projection schedule

Keep the existing joint attention within each round, but write each token's key and value directly into the accelerator attention kernel's native tiled layout in its own round-specific cache bank. Read those tiles directly later; leave projection scheduling unchanged.

*Source row* · Table 2, + RoundKV row, Decode column, above + StepPack.

### B. Native-layout per-round cache plus pipelined preparation of shared projection weights

Write per-round keys and values in the accelerator's native attention format. With the ready rows advancing together across recurrent depths, pipeline eligible shared projection blocks: transfer the next quantized block and unpack/prepare it on the vector unit while the matrix unit multiplies the current block. Keep the original readout schedule.

*Source row* · Table 2, + StepPack row, Decode column, after + RoundKV and before + TileCheck.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Only group same-round queries, pack cached keys or values just before each read, change precision, or also pipeline weight preparation with projection.
- **B** · Only change the cache layout; overlap whole layers on separate devices; run a separate weight fetch for each round group; or also add early intermediate-token checks.

</details>

## Study details

- On OnePlus 15 (Hexagon v81, SM8850), the Ouro-1.4B GSM8K configuration runs at 19.50 committed tokens/s with joint attention. Native-layout KV brings the cumulative rate to 22.41; adding the shared-weight projection preparation pipeline brings it to 25.55. The baseline and both alternatives use Q4_0 weights, four greedy rounds and a copy limit of six.
- On a separate operator breakdown of the same model and phone, adding the projection pipeline reduces the cumulative time for Q/K/V, output and feed-forward projections from 652.5 to 471.2 ms. This is not the scored throughput measurement.

## Sources

- [LOON: Efficient Self-Speculative Decoding for Looped Language Models on Mobile NPUs](https://arxiv.org/html/2612.05572v1) · 2026-12-03
  - ArXiv v1; §§3.2–3.4 for operator designs; §5.1 Table 1, OnePlus 15; §§5.2–5.4, Table 2 Decode column at + Joint attention, + RoundKV and + StepPack; Fig. 7 for operator timing.
- [Case prompt](../../../archive/slm/data/cases.jsonl#L20) · [Answer key](../../../archive/slm/data/answers.jsonl#L20)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-p05](slm-p05.md) · [All cases](../../README.md) · [slm-p07 →](slm-p07.md)
