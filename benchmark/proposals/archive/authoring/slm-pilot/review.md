# IdeaBench SLM pilot — source review

Three draft cases: two text-model quality cases and one training-performance case, each from a different paper. `cases.jsonl` is the blind input; `answers.jsonl` and `judge_gold.jsonl` are private keys. The nine calibration fixtures are authored examples, not candidate replies or judge outputs. Nothing was merged, published, or run against models.

## `slm-q01` — Add capacity to a small decoder without expanding the active backbone

[Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings](https://arxiv.org/pdf/2612.13575), [arXiv submission dated **2026-12-08**](https://arxiv.org/abs/2612.13575). §4.1 Table 4, **478M column in the 956M-total block**; cross-check Appendix B Table 18, Avg, and Appendix A Table 16.

| Letter | Configuration | Avg., % | Gain, percentage points | Active / total params, M |
|---|---|---:|---:|---:|
| Baseline | Dense, no extra tables | 21.63 | — | 478.3 / 478.3 |
| A | Current-token PLE | 23.27 | +1.64 | 489.3 / 956.4 |
| B | Engram, one early site | 22.52 | +0.89 | 479.4 / 956.4 |
| C | N-gram PLE at multiple depths | 24.91 | **+3.28** | 489.3 / 956.4 |

Same dense hybrid backbone, corpus, 134B-token allowance, context and downstream protocol; the unweighted 11-task mean excludes MBPP+. Total weights match among table variants, not versus the no-table baseline. Active weights differ slightly and training hardware is not specified for these rows. The winning variant combines multi-token keys with distributed, channel-gated residual read-outs; it is not an attribution to any one ingredient. Its lead over A is 1.64 points; the exact comparison does not establish across-seed uncertainty. Do not mix in the larger-table or published-configuration Engram runs.

## `slm-q02` — Choose a compact Transformer under a fixed pretraining budget

[Model Carving: Training Transformers That Optimize Their Own Topology](https://arxiv.org/pdf/2611.27962), arXiv v1 dated **2026-11-20**. §3 and §4.3 describe the protocols; **Table 1, Standard Transformer, 1.3B group** provides the 17-block baseline and carved model; **Appendix G, Table 12, Compute 1.00 rows** supplies the alternatives; Appendix D gives the validation procedure.

| Letter | Configuration | Validation bits/byte | Reduction, bits/byte |
|---|---|---:|---:|
| Baseline | Fixed, 17-block shallow model, trained from scratch | 0.739 | — |
| A | ShortGPT-style whole-block removal and recovery | 0.745 | −0.006 |
| B | In-training static sublayer removal | 0.727 | **+0.012** |
| C | Sheared-LLaMA-style sublayer masking and recovery | 0.742 | −0.003 |
| D | Minitron-style width pruning and teacher-assisted recovery | 0.761 | −0.022 |

The baseline and B use 5.93 × 10²⁰ training FLOPs; the paper matches the pruning pipelines to that budget under its accounting. Inference compute is approximately matched (2.06 vs. 2.03 forward GFLOPs/token for baseline vs. B; Appendix G describes the pruning targets as approximate). Same FineWeb-Edu setup and 16,384 held-out blocks; token counts are not held equal. The authors list several GPU types, not the hardware of each comparison row. B also learns additional residual connections; D includes distillation during recovery. Excluded: the 1.21×-compute pruning row, untouched full-depth final model (above the inference target), and separate distilled students that exclude teacher costs. Appendix I’s repeated carved-vs-full-depth comparison is supportive, not a confidence interval on these rows. Effects here use the printed loss values.

## `slm-p01` — Train a small decoder faster at a fixed 64K workload

[Shorter Sequences, Faster Models: Sequence Length Compression as a Stackable Primitive for LLM Training and Inference](https://arxiv.org/pdf/2612.02368), arXiv v1 dated **2026-12-01**. **Appendix D, Table 9, 537M block, 64k column** supplies exact timings; Appendix C describes the protocol, and §§3.1–3.2 describe the architecture and training computation.

| Letter | Configuration | Thousand original input tokens/s | Gain, thousand original input tokens/s | Speed vs. baseline |
|---|---|---:|---:|---:|
| Baseline | MHA 1× control | 220.4 | — | 1.00× |
| A | MHA, eight originals per trunk position | 632.0 | **+411.6** | **2.87×** |
| B | MHA, two originals per trunk position | 331.1 | +110.7 | 1.50× |
| C | MHA, four originals per trunk position | 484.6 | +264.2 | 2.20× |

Same 537M backbone scale, eight 80 GB H100s, 524,288 original tokens per batch, 64K original tokens per sequence and training pipeline. The model keeps MHA and the next-token targets; the compressed training computation uses complete and partial blocks. The reported numbers are measured, not FLOP estimates. Ratios in the last column divide measured rates; the stored effects subtract the baseline. The paper's DCLM quality evaluation (§5.1, Table 2; scope in §6) uses separate trained configurations evaluated at up to 8K context. **No quality claim at 64K**, and no claim about inference throughput.

This is intentionally one mechanism at three ratios. The normal judge allows some parameter variation, but the exact ratio is the category here: each `match`/`not_match` makes it required. Explicit equivalent wording such as “one-quarter the trunk positions” counts for 4:1. Unspecified factors, ranges and sweeps are `NONE` and score no gain or win; the near-miss fixture isolates an otherwise correct mechanism with no factor. The ratio is not supplied to the candidate in the case prompt.

## Why no fourth case

[LFM3 Technical Report](https://arxiv.org/html/2612.00514v1), published **2026-11-30**, §4.3 Table 6 has direct single-thread FP32 timings for distinct speech codecs. It is a weaker comparison for this pilot: it times standalone waveform decoding, the codecs have independently trained architectures and different code formats, and the caption does not specify the timing utterance set. Table 7 matches the TTS backbone and training protocol but measures generation quality in a separate experiment, not in the timing setup. In §3, the text-backbone measurements compare released models rather than matched architectural variants.

## Isolation and interpretation

- Prompts describe the starting systems, targets and comparison constraints without paper titles, method names, scores or candidate lists.
- Each winner is the best of the measured candidates within its case. Neither public availability dates nor being newer than October 2026 establish Sol's cutoff or rule out memorization. Treat this as pilot material, not a novelty-certified evaluation.
- The stock validator hardcodes the original groups. To validate the isolated draft with no repository changes, point `winidea.core.DATA` to this directory and add the two group mappings in memory before calling `core.validate()`. The stock judge uses just the mechanism descriptions, not measured values, effects or winners.
