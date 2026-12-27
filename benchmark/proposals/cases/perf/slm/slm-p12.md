# How can pruning about 20% of a decoder’s weights cut GPU latency?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-p12`

## Problem

You are preparing a 2B-class dense decoder with grouped-query attention and gated FFNs for a data-center endpoint. The unpruned BF16 model runs both attention and feed-forward branches at every layer. You can calibrate and physically remove roughly one fifth of total parameters before deployment.

**Objective** · Choose a structural compression approach that reduces median decode milliseconds per output token in eager execution.

### Constraints

- Keep the starting checkpoint, H200 NVL GPU and BF16 precision fixed. Measure one sequence at a time with a 512-token prompt and 128 timed autoregressive steps, separately from prefill.
- Target about 20% of total parameters removed, including embeddings in the denominator. Allow small differences caused by indivisible pruning units.
- Allow procedure-specific calibration or compensation, but no post-pruning LoRA recovery, speculative decoding or change to the serving stack. Assess quality separately.

## Measured results

On an H200 NVL, removing individual attention or feed-forward branches by calibration perplexity cut median decoding from 16.36 to 11.57 ms per token. Mean zero-shot accuracy fell from 66.50% to 53.63%.

- **Metric** · median eager decode latency (milliseconds per generated token), batch 1, 512-token prompt and 128 timed steps
- **Comparison** · Head-to-head comparison
- **Effect** · ms/output token saved vs. the dense model

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | Unpruned BF16 Gemma-2-2B (2.614B parameters), eager attention | 16.35951218304399 | — |
| A | Similarity-weighted merger of adjacent top layers | 12.610695480361755 | +3.748816702682235 |
| B | Globally budgeted FFN-width and KV-group pruning | 15.087931401467358 | +1.271580781576632 |
| C | **Greedy independent attention/FFN sub-block removal** · Winner | 11.567690129595576 | **+4.791822053448414** |

**Limits** · This is a head-to-head comparison of complete deployment variants, not equal realized sparsity or equal quality. CSV zero-shot averages are approximately 66.50% dense, 48.47% MKA, 55.47% GRASPrune and 53.63% BlockPruner. Results are eager decode timings, not quality-adjusted throughput or CUDA-graph timings. The authors may reuse GPU measurements for identical shape signatures; the copied decimal precision does not imply equivalent timing accuracy. The measured memory column is peak allocation for a different, uncached forward-pass setup and is not used to rank these arms.

## Interventions

### A. Similarity-weighted merger of adjacent top layers

Estimate inter-layer similarity from calibrated activations using diffusion embeddings and neighborhood overlap, then repeatedly fuse the final two layers' attention and FFN projection weights with similarity-derived weights and remove the redundant layer until near the parameter target.

*Source row* · table_native_gemma2-2b.csv, method=mka, ratio=0.2, decode_ms_tok_bs1_512.

### B. Globally budgeted FFN-width and KV-group pruning

Train budget-constrained pruning gates across FFN intermediate neurons and GQA KV groups, harden the global allocation, rescale surviving channels for compensation and materialize narrower weight matrices without deleting whole layers.

*Source row* · table_native_gemma2-2b.csv, method=grasprune, ratio=0.2, decode_ms_tok_bs1_512.

### C. Greedy independent attention/FFN sub-block removal

Test bypassing each remaining attention or FFN residual branch independently on calibration data and greedily select the next branch whose removal leaves the lowest perplexity. Physically remove the selected branches and their associated norms, leaving the identity residual path and removing an entire block only if both branches are dropped; stop at the targeted parameter reduction.

*Source row* · table_native_gemma2-2b.csv, method=blockpruner, ratio=0.2, decode_ms_tok_bs1_512.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Do not simply delete complete layers, merge individual FFN neurons within each layer, or average K/V tensors only at runtime.
- **B** · Uniform channel thinning, masking weights without physically shrinking the matrices, or using live input-dependent routing at serving time is not this arm.
- **C** · A whole-layer-only shortlist, structured thinning of neurons or heads inside surviving branches, or computing every branch and merely masking its output is not the measured design.

</details>

## Study details

- The author data report 16.35951218304399 ms/token for dense, 12.610695480361755 for MKA, 15.087931401467358 for GRASPrune, and 11.567690129595576 for BlockPruner. The actual total parameter removal fractions are about 20.85%, 20.00% and 21.39% respectively, at a 20% nominal target.
- The paper specifies one H200 NVL for memory and latency; the eager timing harness uses synthetic token IDs, ten warmups, thirty synchronized repetitions, and the median of the 128-step average decode times after prefill. The public benchmark implementation calibrates each method with its own documented procedure before timing.

## Sources

- [Remove, Compensate, Fold or Factorize? Benchmarking FFN Neuron Pruning in LLMs](https://github.com/jmiravet/FFN-Structural-Pruning-Benchmark/blob/955e4a00506dd68128b5e75dd5111128de92dd10/bench/results/table_native_gemma2-2b.csv) · 2026-12-03
  - Author companion results, table_native_gemma2-2b.csv, decode_ms_tok_bs1_512 for dense (ratio=0.0) and mka/grasprune/blockpruner (ratio=0.2). Paper §3 and companion bench/c1bench/evaluate.py, latency(), for measurement protocol.
- [Publication record](https://arxiv.org/abs/2612.05711)
- [Case prompt](../../../archive/slm/data/cases.jsonl#L26) · [Answer key](../../../archive/slm/data/answers.jsonl#L26)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-p11](slm-p11.md) · [All cases](../../README.md) · [slm-p13 →](slm-p13.md)
