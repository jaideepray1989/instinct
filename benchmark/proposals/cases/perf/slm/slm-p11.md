# Which weight format speeds up decoding while preserving tool-use quality?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-p11`

## Problem

You serve a roughly 2B-parameter hybrid decoder specialized for tool use on a single A100 80 GB. All layers of the current BF16 checkpoint are GPU-resident, and you're considering a different weight encoding without moving any part of the model off the accelerator.

**Objective** · Choose a weight representation that raises single-stream generation throughput for 128 new tokens starting with an empty context, among formats that pass the existing tool-use quality gate.

### Constraints

- Use the same checkpoint, weight-file format, GPU runtime and hardware; leave both halves of the KV cache in FP16. Do not use speculative decoding.
- Check eligibility on a separate held-out tool-use set. Keep the existing minimums for correct-call precision, recall, and clarification and unsupported-request accuracy, and the limits on needless calls and malformed outputs.
- Optimize the measured output-token rate, not file size, prompt-processing throughput or high-concurrency throughput.

## Measured results

On one A100, 8-bit weights with one scale per 32 weights increased single-stream generation from 251.1 tokens per second with BF16 to 273.8. This was the fastest format to pass the primary tool-use checks.

- **Metric** · mean single-stream generation throughput (output tokens/s) for 128 tokens from empty context
- **Comparison** · Head-to-head comparison
- **Effect** · additional output tokens/s vs. BF16 GGUF weights

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | OpenGrad tool-use-tuned Qwen3.5-2B (1.88B), BF16 GGUF with FP16 K/V | 251.1 | — |
| A | **Q8_0 blockwise INT8 weight encoding** · Winner | 273.8 | **+22.7** |
| B | Q6_K superblock weight encoding | 267.7 | +16.6 |

**Limits** · Q8_0 is the fastest eligible compressed format by point estimate, not the fastest unconstrained format (IQ4_XS reports 306.3 output tokens/s but fails the gate), and not the smallest eligible file (Q6_K). Q6_K's gate pass is narrow; the report does not establish a statistically robust Q8_0 speed lead or equivalence in task quality. None of the compressed files passed the stricter secondary release bar. This is an isolated empty-context decode test, not request latency or loaded-server throughput. The H200/vLLM speed sweep is excluded.

## Interventions

### A. Q8_0 blockwise INT8 weight encoding

Convert the model weights to GGUF Q8_0: the runtime's symmetric 8-bit integer encoding with one scale per 32-weight block. Leave the key and value caches FP16 and use the same GPU execution path for the measurement.

*Source row* · Results, 'Generation, 128 tokens' chart, Q8_0; companion model card, Every format table, Q8_0 row, gen tok/s and frozen gate.

### B. Q6_K superblock weight encoding

Convert the model weights to GGUF Q6_K, its 6-bit K-quant encoding with grouped scales, using the same calibration importance matrix and FP16 key and value caches.

*Source row* · Results, 'Generation, 128 tokens' chart, Q6_K; companion model card, Every format table, Q6_K row, gen tok/s and frozen gate.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Do not quantize only the K/V cache, use an FP8 or GPTQ encoding, or just ask for generic 8-bit inference without specifying the compatible block encoding.
- **B** · Generic lower precision, a 4/5-bit K-quant or quantization of the KV cache instead of the weights is not this measured configuration.

</details>

## Study details

- The first-party report measures the same tool-use checkpoint on one A100-SXM4-80GB with llama.cpp d3146f2 CUDA, all layers on-GPU, FP16 K/V, and three llama-bench repetitions per file. Output throughput from an empty context is 251.1 for BF16, 267.7 for Q6_K, and 273.8 for Q8_0.
- The 1,277-prompt tool-use test is separate from the speed benchmark. Only Q6_K and Q8_0 among the nine compressed variants pass the frozen primary gate on this run; the primary gate references an earlier BF16 vLLM quality run, not a different denominator for the speed measurement. The author model card reproduces the rate and eligibility columns.

## Sources

- [A 2B model in ten GGUF formats on one A100](https://experimentalmachines.org/experiments/a100-quantization/) · 2026-09-12
  - Results, quality-gate table and 'Generation, 128 tokens' chart, BF16/Q6_K/Q8_0; How we ran it and Limits for protocols.
- [Case prompt](../../../archive/slm/data/cases.jsonl#L25) · [Answer key](../../../archive/slm/data/answers.jsonl#L25)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-p10](slm-p10.md) · [All cases](../../README.md) · [slm-p12 →](slm-p12.md)
