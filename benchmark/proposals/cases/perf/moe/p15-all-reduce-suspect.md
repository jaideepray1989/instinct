# What should be fixed first when all-reduce dominates an eight-GPU prefill trace?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Mixture of experts (MoE)](README.md) · Original archive · `p15-all-reduce-suspect`

## Problem

A 120B-class MoE LLM with 4-bit weights is served by vLLM on eight AMD MI355X GPUs with tensor parallelism 8. A trace of a 4,096-token prefill attributes about half of the step to all-reduce. The slowest rank spends about twice as long there as the fastest, and at one site ranks are 7.8 ms apart. The all-reduce moves about 39 MB, and in a clean run this system sustains 150 to 240 GB/s. Running the same command twice gives 53.3 and 42.9 requests/s, although GPU compute time per iteration repeats within 0.7%.

**Objective** · Decide what to fix first to shorten the step.

### Constraints

- Same model and hardware.

## Measured results

Changing the kernel path and expanding graph capture to reduce CPU launch stalls cut cumulative time on the slowest GPU by 2.17 seconds, from 6.11 to 3.94 seconds.

- **Metric** · cumulative time of the slowest rank (s)
- **Comparison** · Head-to-head comparison
- **Effect** · seconds saved on the bottleneck rank (6.11 s baseline)

| ID | Intervention | Effect |
|---|---|---:|
| A | **Remove host-side launch stalls** · Winner | **+2.17** |
| B | Make the all-reduce itself faster | 0 (analytic bound) |

**Limits** · The second entry's zero is an analytic bound, not a measurement.

## Interventions

### A. Remove host-side launch stalls

Treat the collective as waiting, not slow: get affected operations off eager CPU dispatch (captured graphs, native kernels, more shapes captured) and/or relieve CPU contention on the host.

Kernel-path change 6.11 to 3.97 s, wider graph capture 3.97 to 3.94 s.

### B. Make the all-reduce itself faster

Change the collective's algorithm, compression, topology or transport, or quantise its payload.

Not run: the source bounds the transfer at 0.16 to 0.26 ms of the 7.8 ms gap.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Balancing expert load across ranks.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `bottleneck-rank time decreased from 6.11 s to 3.97 s, a 1.54x improvement`
- `bottleneck-rank time changed from 3.97 s to 3.94 s`
- `the data transfer should take only 0.16–0.26 ms`

</details>

## Sources

- [When the Trace Blamed All-Reduce: Checking a Profiler Against Physical Bounds in vLLM](https://vllm.ai/blog/2026-12-15-when-the-trace-blamed-all-reduce) · 2026-12-15
  - Fix section, Figure 3
- [Case prompt](../../../archive/original/data/cases.jsonl#L69) · [Answer key](../../../archive/original/data/answers.jsonl#L69)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← p13-node-failure-recovery](p13-node-failure-recovery.md) · [All cases](../../README.md) · [p18-agent-serving-disaggregated →](p18-agent-serving-disaggregated.md)
