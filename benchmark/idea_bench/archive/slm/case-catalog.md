# SLM IdeaBench case catalog

**Answer key preview.** It lists measured winners and should not be given to a model taking the benchmark.
Read `data/cases.jsonl` for only the blind questions. All comparisons are local to the cited test setup.
Publication dates are useful filters, not evidence that a case was unseen by a model.

## Quality

| Case | Engineering decision | Metric (baseline → best) | Source date |
|---|---|---|---|
| [slm-q01](#slm-q01) | small language model parameter allocation | unweighted mean across 11 downstream tasks (%): 21.63 → 24.91 | 2026-12-08 |
| [slm-q02](#slm-q02) | small transformer topology at fixed compute | final held-out next-token loss (bits per byte): 0.739 → 0.727 | 2026-11-20 |
| [slm-q03](#slm-q03) | normalization and residual layout in a deep dense decoder | lowest final validation perplexity among three seeds at the layout's selected peak learning rate: 20.24 → 19.08 | 2026-11-09 |
| [slm-q04](#slm-q04) | embedding and vocabulary-head design in a compact dense decoder | final held-out next-token negative log-likelihood (nats per token): 2.8069 → 2.7868 | 2026-11-07 |
| [slm-q05](#slm-q05) | attention head and projection layout in a dense 1.7B decoder | mean zero-shot accuracy across eight multiple-choice tasks (%): 52.38 → 54.5 | 2026-10-13 |
| [slm-q06](#slm-q06) | local mixing and recurrent state in a hybrid decoder | five-seed mean overall held-out Web+Python next-token perplexity: 87.9 → 82 | 2026-12-01 |
| [slm-q07](#slm-q07) | recurrent state-update stabilization in a hybrid decoder | average zero-shot accuracy (%) across nine language and commonsense tasks, using normalized accuracy where specified: 49.91 → 50.53 | 2026-11-25 |
| [slm-q08](#slm-q08) | expert-router scoring in a sub-billion decoder | FineWeb next-token validation loss at 3,000 steps (nats): 3.6688 → 3.6542 | 2026-10-25 |
| [slm-q09](#slm-q09) | conditional-compute architecture for long-context pretraining | language-model validation loss on held-out FineWeb-Edu shards at 10^20 training FLOPs: 2.692 → 2.549 | 2026-09-28 |
| [slm-q10](#slm-q10) | allocation of latent expert capacity by depth | held-out language-modeling validation loss after the 20B-token pretraining run: 2.2305 → 2.2234 | 2026-10-10 |
| [slm-q11](#slm-q11) | position encoding for long-context retrieval | overall RULER score across 13 tasks at 32K (0–100): 43.3 → 53.9 | 2026-09-29 |
| [slm-q12](#slm-q12) | episodic memory for a fixed-state recurrent decoder | mean RULER needle retrieval accuracy across six tasks at 1M tokens (%): 1.7 → 59.8 | 2026-10-11 |
| [slm-q13](#slm-q13) | compact readout for spatial reasoning in a vision-language decoder | CV-Bench Relation answer-letter accuracy on held-out folds (%): 77.7 → 91.8 | 2026-12-04 |
| [slm-q14](#slm-q14) | Credit assignment across parallel recommendation heads | Toys test NDCG@10 ×100: 5.703 → 6.535 | 2026-11-30 |

## Performance

| Case | Engineering decision | Metric (baseline → best) | Source date |
|---|---|---|---|
| [slm-p01](#slm-p01) | small language model long-context training throughput | measured training throughput (thousand original input tokens per second): 220.4 → 632 | 2026-12-01 |
| [slm-p02](#slm-p02) | execution of weight-shared, multi-pass decoder training | single-H100 training throughput (thousand input tokens/s): 6.5 → 34.1 | 2026-12-02 |
| [slm-p03](#slm-p03) | sequence-mixer architecture for small-decoder pretraining | training throughput as a percentage of the fastest measured run in the sweep: 81.7 → 100 | 2026-07-08 |
| [slm-p04](#slm-p04) | compact decoder architecture for phone CPU inference | measured phone CPU decode rate at the 4K context setting (generated tokens/s): 25.69 → 60.74 | 2026-04-27 |
| [slm-p05](#slm-p05) | shared work in ternary small-model CPU prefill | measured whole-model prefill throughput (prompt tokens/s), median across repetitions then sessions: 383.175 → 704.714 | 2026-12-05 |
| [slm-p06](#slm-p06) | compact execution of a weight-sharing recurrent decoder on a phone NPU | measured decode throughput (committed tokens/s) under four-round greedy CopyLoop on GSM8K: 19.5 → 25.55 | 2026-12-03 |
| [slm-p07](#slm-p07) | draft architecture for small-model greedy decoding | mean wall-clock speedup ratio over autoregressive decoding across six SpecBench tasks: 1 → 1.81 | 2026-03-04 |
| [slm-p08](#slm-p08) | candidate scoring in small-model draft trees | measured decoding throughput in output tokens per second: 515 → 554 | 2026-11-12 |
| [slm-p09](#slm-p09) | long-context prefill on a data-center GPU | whole-model wall-clock prefill latency (seconds) for a nominal 512K-token prompt: 40.1 → 14.8 | 2026-11-03 |
| [slm-p10](#slm-p10) | KV-cache retention policies for concurrent GPU serving | aggregate input-plus-output throughput (tokens/s), rounded as reported: 2200 → 3020 | 2025-09-04 |
| [slm-p11](#slm-p11) | weight formats for single-stream GPU decode | mean single-stream generation throughput (output tokens/s) for 128 tokens from empty context: 251.1 → 273.8 | 2026-09-12 |
| [slm-p12](#slm-p12) | structural pruning for single-stream GPU decoding | median eager decode latency (milliseconds per generated token), batch 1, 512-token prompt and 128 timed steps: 16.3595 → 11.5677 | 2026-12-03 |
| [slm-p13](#slm-p13) | Generating on-policy rollouts from a small reasoning model | End-to-end training throughput (tokens/s/GPU): 2308.6 → 3213.8 | 2026-10-09 |

## Evidence and limits

<a id="slm-q01"></a>
### slm-q01 — small language model parameter allocation

**Decision.** Raise the unweighted mean score on a held-out suite covering knowledge, reasoning, reading, math and code.

**Primary evidence.** [Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings](https://arxiv.org/pdf/2612.13575), 2026-12-08. Sections 2.1–2.3, 3.1 and 3.3–3.5, 4.1; Table 4, 478M small-table block; Appendix B, Table 18, Avg column; Appendix A, Table 16, parameter counts.

**Measurement.** unweighted mean across 11 downstream tasks (%). Reference: 478M dense backbone without extra tables (21.63).
Comparison design: head to head.
Case cohort: Published after October 2026. Original pilot case.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Per-layer single-token memory | 23.27 | +1.64 percentage-point increase vs. the unaugmented dense backbone |
| One early multi-token memory site | 22.52 | +0.89 percentage-point increase vs. the unaugmented dense backbone |
| **Per-layer multi-token memory** | 24.91 | +3.28 percentage-point increase vs. the unaugmented dense backbone |

**Limit.** The extra-weight budget is matched among interventions, not against the unaugmented baseline. Active counts are 489.3M (A/C), 479.4M (B) and 478.3M (baseline); this is an equal-token, not equal-training-FLOPs comparison. Training hardware for these exact quality rows is not specified. The 1.64-point lead over the closest candidate is a point estimate for these runs, not a multi-seed result. The winner is a read-out design bundle; it does not independently estimate the effects of keys, placement and gating.

<a id="slm-q02"></a>
### slm-q02 — small transformer topology at fixed compute

**Decision.** Reduce final held-out next-token loss, in bits per byte.

**Primary evidence.** [Model Carving: Training Transformers That Optimize Their Own Topology](https://arxiv.org/pdf/2611.27962), 2026-11-20. ArXiv v1 cover; Sections 2–3 and 4.3; Table 1, Standard Transformer 1.3B, shallower (17) and carved; Appendix D validation protocol; Appendix G, Table 12, Compute 1.00 rows; Appendix I, Table 15, seed caveat.

**Measurement.** final held-out next-token loss (bits per byte). Reference: 17-block 956M fixed shallow standard Transformer trained from scratch (0.739).
Comparison design: head to head.
Case cohort: Published after October 2026. Original pilot case.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Prune whole blocks by residual change after parent training | 0.745 | -0.006 bits per byte reduced vs. the fixed shallow model (baseline minus measured loss) |
| **Learn static sublayer removal during the original run** | 0.727 | +0.012 bits per byte reduced vs. the fixed shallow model (baseline minus measured loss) |
| Fit structured sublayer masks to a late parent checkpoint | 0.742 | -0.003 bits per byte reduced vs. the fixed shallow model (baseline minus measured loss) |
| Prune width and recover from the parent teacher | 0.761 | -0.022 bits per byte reduced vs. the fixed shallow model (baseline minus measured loss) |

**Limit.** This compares whole topology-selection pipelines. The winner also uses normalized residual writes, learned inter-layer links and adaptive gate pressure; the result is not a gates-only ablation. D adds teacher-based recovery. Compute follows the authors' accounting, not a wall-clock budget; Appendix A lists H100/H200/B200 as training hardware, not a per-row match. Exclude the 1.21× row in Table 12 and the separately distilled students whose accounting excludes teacher training and forward passes. Table 15 repeats the carving advantage against the full-depth model, not the exact shallow/pruning alternatives here.

<a id="slm-p01"></a>
### slm-p01 — small language model long-context training throughput

**Decision.** Maximize measured end-to-end training throughput in original input tokens per second.

**Primary evidence.** [Shorter Sequences, Faster Models: Sequence Length Compression as a Stackable Primitive for LLM Training and Inference](https://arxiv.org/pdf/2612.02368), 2026-12-01. ArXiv v1 cover; §§3.1–3.2 mechanism, §5.3 and Fig. 5 training throughput; App. C timing protocol and App. D Table 9, 537M non-embedding parameters, 64k column, MHA 1×/2×/4×/8× rows; §5.1 Table 2 and §6 for separate quality scope.

**Measurement.** measured training throughput (thousand original input tokens per second). Reference: MHA 1×, no cross-token compression (220.4).
Comparison design: head to head.
Case cohort: Published after October 2026. Original pilot case.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| **Input-side fixed-block projection, exactly 8:1** | 632 | +411.6 thousand original input tokens per second gained vs. the MHA 1× control |
| Input-side fixed-block projection, exactly 2:1 | 331.1 | +110.7 thousand original input tokens per second gained vs. the MHA 1× control |
| Input-side fixed-block projection, exactly 4:1 | 484.6 | +264.2 thousand original input tokens per second gained vs. the MHA 1× control |

**Limit.** These are sizes of one architecture mechanism, not distinct algorithms. The fixed-block module adds a small parameter overhead and uses a shared-full-block attention construction and a minimally modified training kernel; it is not a compression-only kernel ablation. Data order and token budget are reported for the separate DCLM quality runs, not as a full separate 64K pretraining result. No measured quality, prefill or inference claim at this timing point.

<a id="slm-q03"></a>
### slm-q03 — normalization and residual layout in a deep dense decoder

**Decision.** Reduce final held-out next-token perplexity after the same number of training updates.

**Primary evidence.** [KiteNorm: Variance Regularisation for Stable and Scalable Post-LN Transformers](https://arxiv.org/html/2611.12729v1), 2026-11-09. §3.1–3.3; §4.1 Figure 2(b), 48-layer comparison, Best column; Appendix B.1 Table 1 and B.2 Table 2, exact shared setup and sublayer definitions.

**Measurement.** lowest final validation perplexity among three seeds at the layout's selected peak learning rate. Reference: 48-layer GPT-2-style pre-LayerNorm layout with depth-scaled residual output initialization (20.24).
Comparison design: head to head.
Case cohort: Published after October 2026.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Depth-scaled pre-LayerNorm | 19.834 | +0.406 perplexity points reduced vs. the GPT-2-style pre-norm control |
| Skip-amplified double LayerNorm with first-layer exceptions | 20.316 | -0.076 perplexity points reduced vs. the GPT-2-style pre-norm control |
| **Scalar double LayerNorm with scaled residual writes and a variance penalty** | 19.08 | +1.16 perplexity points reduced vs. the GPT-2-style pre-norm control |
| Normalize only on both sides of each residual transform | 21.365 | -1.125 perplexity points reduced vs. the GPT-2-style pre-norm control |
| Post-norm prefix and pre-norm suffix | 22.011 | -1.771 perplexity points reduced vs. the GPT-2-style pre-norm control |
| Plain post-LayerNorm | 24.807 | -4.567 perplexity points reduced vs. the GPT-2-style pre-norm control |

**Limit.** Compare full normalization and residual recipes, not one-factor effects. The winner combines inner/outer scalar-affine LayerNorm, forward residual scaling and a training-only penalty. Figures 2(a) and 2(b) are not seed means; the key uses only panel (b)'s best final validation perplexity for each tuned layout. The shared step and batch budget does not establish equal wall-clock cost or identical flop counts.

<a id="slm-q04"></a>
### slm-q04 — embedding and vocabulary-head design in a compact dense decoder

**Decision.** Reduce final next-token negative log-likelihood on held-out examples drawn from the pretraining mixture.

**Primary evidence.** [onóna: Twin Embeddings with Tied Unembeddings](https://arxiv.org/html/2611.10556v2), 2026-11-07. ArXiv v2 (2026-11-13), §2.2 Eqs. 4–6, §3.3 Table 3, 142M Dense, Validation Loss column; Appendix B, Alternative output layers and their implementation; §4.2 Table 6 for reused checkpoints.

**Measurement.** final held-out next-token negative log-likelihood (nats per token). Reference: 142.47M dense decoder with one tied input/output vocabulary table and standard softmax (2.8069).
Comparison design: head to head.
Case cohort: Published after October 2026.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Two softmax contexts with one tied vocabulary table | 2.8239 | -0.017 nats per token reduced vs. the one-table tied-softmax baseline |
| Single tied sigmoid-weighted softmax | 2.7992 | +0.0077 nats per token reduced vs. the one-table tied-softmax baseline |
| Two sigmoid-weighted softmax contexts | 2.7974 | +0.0095 nats per token reduced vs. the one-table tied-softmax baseline |
| Independent embedding and scoring tables | 2.8132 | -0.0063 nats per token reduced vs. the one-table tied-softmax baseline |
| **Two input-tied vocabulary tables with a token-conditioned output mixture** | 2.7868 | +0.0201 nats per token reduced vs. the one-table tied-softmax baseline |

**Limit.** Matched token budget and backbone, not matched FLOPs or parameter counts across every arm. This is a single-seed run with one common optimization recipe and no per-head tuning. Effects are calculated from Table 3's rounded absolute cells; its separately rounded delta column can differ from direct subtraction by 0.0001. Do not use the separate primary validation windows in Table 1 or the resource-control scores in Table 5. The winner needs two projections for exact scoring and greedy decoding and does not have the lowest LAMBADA perplexity.

<a id="slm-q05"></a>
### slm-q05 — attention head and projection layout in a dense 1.7B decoder

**Decision.** Improve mean zero-shot accuracy on eight standard multiple-choice tasks.

**Primary evidence.** [Virtual Head Attention](https://arxiv.org/pdf/2610.17959), 2026-10-13. §§3.2–3.4, 4.1 and 4.4; Table 2, GQA 8-2-2 row, Avg; Table 4, Component @ 1.7B, Premix only / Postmix only / VHA rows, Avg; §5 for query placement and Appendix D, Table 12 and eight-task evaluation protocol.

**Measurement.** mean zero-shot accuracy across eight multiple-choice tasks (%). Reference: 1.7B dense decoder, GQA 8-2-2, with no query or output mixing (52.38).
Comparison design: head to head.
Case cohort: July–October 2026.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Group-specific linear query expansion alone | 53.31 | +0.93 percentage-point increase vs. the compressed 8-query/2-KV GQA baseline without added mixing |
| **Group-specific query expansion and low-rank linear output mixing** | 54.5 | +2.12 percentage-point increase vs. the compressed 8-query/2-KV GQA baseline without added mixing |
| Low-rank linear output mixing alone | 53.95 | +1.57 percentage-point increase vs. the compressed 8-query/2-KV GQA baseline without added mixing |

**Limit.** Effects use the compressed no-mix baseline in Table 2, not Table 4's printed deltas to GQA-8. The joint method changes the effective query expansion and adds train-time parameters and work, so this is matched physical head count, KV-head budget and pretraining tokens, not exact FLOP or parameter matching. No per-arm hardware or multi-seed results are given for these exact 1.7B ablations; the repeated study in Appendix B concerns a different size and comparison. No long-context quality or speed claim is used.

<a id="slm-q06"></a>
### slm-q06 — local mixing and recurrent state in a hybrid decoder

**Decision.** Lower overall held-out next-token perplexity on the mixed web and Python validation set.

**Primary evidence.** [How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?](https://arxiv.org/html/2612.01267v2), 2026-12-01. Initial arXiv posting 2026-12-01; measurements in v2 (2026-12-02), §3.2, Table 1, Total column; §2.1 and Fig. 3 for the convolution placement; Appendix A.1 tier 3 for the matched recipe and Appendix A.3 for gate definitions and accounting.

**Measurement.** five-seed mean overall held-out Web+Python next-token perplexity. Reference: Scalar Gated DeltaNet with four-tap convolution on query, key and value (87.9).
Comparison design: head to head.
Case cohort: Published after October 2026.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Channel-wise state decay with a tied scalar edit | 87.4 | +0.5 perplexity points reduced (baseline minus measured mean) |
| Independent channel-wise decay, erase and write | 88.2 | -0.3 perplexity points reduced (baseline minus measured mean) |
| **Scalar recurrence with a two-tap shift on half the query heads** | 82 | +5.9 perplexity points reduced (baseline minus measured mean) |

**Limit.** A matched five-seed small-proxy pretraining comparison, not measurements of the 79M/318M or released 4B/9B models discussed elsewhere. The paper gives dimensions but not an exact total parameter count for this tier. Gate parameter counts differ across the mixers; the table's gate multipliers refer to 9B geometry, not this proxy. Equal steps and batch order do not imply equal FLOPs. The matched runs do not isolate the effect of filter width from query/key/value placement in the winning bundle.

<a id="slm-q07"></a>
### slm-q07 — recurrent state-update stabilization in a hybrid decoder

**Decision.** Raise the final average zero-shot score across the nine-task commonsense and language-understanding suite, not the result on a long-context retrieval probe.

**Primary evidence.** [Stable Gated DeltaNet-2: Understanding and Mitigating Recurrent State Instability](https://arxiv.org/html/2611.34051v1), 2026-11-25. §2.2 Eq. 4 for the baseline; §4.1 Eqs. 11–14 and Fig. 3 for the proposed update; §§5.1.1–5.1.3 for data, comparator definitions, and training; Table 2, Hybrid Setting, Average column.

**Measurement.** average zero-shot accuracy (%) across nine language and commonsense tasks, using normalized accuracy where specified. Reference: Hybrid Gated DeltaNet-2 with asymmetric erasure (49.91).
Comparison design: head to head.
Case cohort: Published after October 2026.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Cap the internal decay factors by erase-operator gain | 50.29 | +0.38 percentage-point increase vs. the unmodified hybrid state update |
| Shrink erase-gate channel deviations as needed | 49.68 | -0.23 percentage-point increase vs. the unmodified hybrid state update |
| **Symmetric channel-wise erasure with decay-regulated residual writing** | 50.53 | +0.62 percentage-point increase vs. the unmodified hybrid state update |

**Limit.** One designated seed pair supplies the downstream comparison; the 0.24-point lead over the closest eligible arm is not a seed-averaged result. The winner's WikiText perplexity is worse than the unmodified hybrid's in this table; this is not a general perplexity claim or a claim about shorter pretraining sequences. The 50.36 KDA row ties erase and write to a scalar and is outside the retained independent channel-wise controls. Equal tokens do not establish equal FLOPs. Symmetric erasure and decay-regulated residual writing were evaluated together here.

<a id="slm-q08"></a>
### slm-q08 — expert-router scoring in a sub-billion decoder

**Decision.** Lower the held-out next-token loss on web text at the end of the short pretraining run.

**Primary evidence.** [HobbyLM: A Sparse Mixture-of-Experts Model Family on a Hobby Budget](https://arxiv.org/pdf/2610.34582), 2026-10-25. ArXiv v1 cover; §§3.2, 3.4–3.5; Table 2, 130M preset/layout; Table 3, baseline, softmax, aux_loss and no_renorm rows, Val loss column.

**Measurement.** FineWeb next-token validation loss at 3,000 steps (nats). Reference: Top-4 sigmoid routing over 32 experts, with selection bias and selected-score renormalization (3.6688).
Comparison design: head to head.
Case cohort: July–October 2026.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Softmax instead of sigmoid expert scores | 3.6677 | +0.0011 nats of validation loss reduced from the top-4 control |
| Replace the selection-bias balancing mechanism with classic auxiliary balancing | 3.7048 | -0.036 nats of validation loss reduced from the top-4 control |
| **Keep the raw selected sigmoid weights** | 3.6542 | +0.0146 nats of validation loss reduced from the top-4 control |

**Limit.** The active estimate assumes the preset dimensions and counting convention, not a published ablation-row count. The study also found a lower loss at top-8, which increases active computation and is outside this fixed-top-4 decision. No repeated seeds are reported for these selected arms, and the authors treat the softmax/sigmoid difference as negligible; the winner is the lowest reported loss within this constraint.

<a id="slm-q09"></a>
### slm-q09 — conditional-compute architecture for long-context pretraining

**Decision.** Lower held-out next-token loss at the same total pretraining FLOP budget.

**Primary evidence.** [X-MoD: Practical Scaling Laws for Sparse-Depth Routing Beyond Mixture-of-Depths](https://arxiv.org/html/2609.34212), 2026-09-28. §§2.1–2.3 and 4.1, 4.3; Table 1, 556M block, Loss column for Dense, MoD, MoE 8:64 and X-MoD A4K8; Appendix B.2–B.3, Table 6; Appendix B.7 causal evaluation rule.

**Measurement.** language-model validation loss on held-out FineWeb-Edu shards at 10^20 training FLOPs. Reference: Original alternating sparse/dense mixture-of-depths model at the 556M active-equivalent scale (2.692).
Comparison design: head to head.
Case cohort: July–October 2026.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Dense attention and top-k feed-forward experts | 2.564 | +0.128 validation-loss units reduced from the alternating sparse-depth reference |
| **Stack token-routed Transformer blocks between periodic dense layers** | 2.549 | +0.143 validation-loss units reduced from the alternating sparse-depth reference |
| Use an ordinary dense decoder | 2.773 | -0.081 validation-loss units reduced from the alternating sparse-depth reference |

**Limit.** This compares whole architectures matched on total training compute and approximate active capacity, not equal training token counts, exact weights, inference FLOPs or wall time. The lower per-token FLOP budget permits the winning design to process more training tokens. Larger MoE and X-MoD rows in the same table exceed this case's storage ceiling. The 0.015-loss lead over the best other arm is a point estimate and not an isolated effect of anchor spacing.

<a id="slm-q10"></a>
### slm-q10 — allocation of latent expert capacity by depth

**Decision.** Lower held-out language-modeling loss after the same pretraining budget.

**Primary evidence.** [Shaping Latent Mixture-of-Experts: From Expert Geometry to Layerwise Capacity Allocation](https://arxiv.org/html/2610.14644), 2026-10-10. §§4.1–4.2, Table 1 (3.4B regime definitions); §5.3, Table 3 (3.4B panel, Val. loss); Appendix B.1–B.2 (3.4B-A250M budget and training), Appendix D, Table 8 (boundary sensitivity).

**Measurement.** held-out language-modeling validation loss after the 20B-token pretraining run. Reference: Uniform wide near-square latent experts in all 11 routed blocks (2.2305).
Comparison design: head to head.
Case cohort: July–October 2026.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Use the narrow near-square configuration throughout | 2.2391 | -0.0086 validation-loss units reduced from the uniform wide latent-expert control |
| Place higher-capacity experts first, narrower experts at the end | 2.2433 | -0.0128 validation-loss units reduced from the uniform wide latent-expert control |
| **Use narrower latent experts in early blocks and raise per-expert capacity deeper** | 2.2234 | +0.0071 validation-loss units reduced from the uniform wide latent-expert control |

**Limit.** Counts are nominal budget labels. Near-matching dispatch and functional per-layer footprints does not establish equal wall time. Validation-loss results are reported point estimates for these placements. They show an advantage for this shallow-to-deep direction, not that measuring intrinsic dimension is necessary or superior to a simple rule that chooses the same split.

<a id="slm-q11"></a>
### slm-q11 — position encoding for long-context retrieval

**Decision.** Raise the overall score across the 13 tasks in the 32K evaluation, rather than optimizing only a single lookup task.

**Primary evidence.** [Shifting Mechanisms: How Positional Encoding Choice Shapes In-Context Retrieval](https://arxiv.org/html/2609.38530v1), 2026-09-29. §4.2; §5 Tables 4–5, 32K rows; Appendix A.3 and A.5; Appendix D Table 8, 32K rows.

**Measurement.** overall RULER score across 13 tasks at 32K (0–100). Reference: 665M RoPE model with global causal attention at every layer (43.3).
Comparison design: head to head.
Case cohort: July–October 2026.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Alternate local and global attention with RoPE throughout | 45.7 | +2.4 score points gained vs. the all-global RoPE reference |
| **Alternate local RoPE and global attention without position encoding** | 53.9 | +10.6 score points gained vs. the all-global RoPE reference |

**Limit.** A and B are complete alternatives to the all-global baseline. Only B versus A isolates dropping global RoPE within the evaluated sliding-window pattern; there is no all-global NoPE arm. This measures in-range 32K accuracy, not length extrapolation or speed. Provenance: this is the September authors' own 500-example-per-task re-evaluation, but the checkpoints and this architectural contrast had been published previously by Qiao et al. (June 2026, https://arxiv.org/abs/2606.15378); the earlier 200-example-per-task scores are not used here.

<a id="slm-q12"></a>
### slm-q12 — episodic memory for a fixed-state recurrent decoder

**Decision.** Improve the mean accuracy across six retrieval tasks covering single and multiple needles, keys, values and queries at one million input tokens.

**Primary evidence.** [History Replays Itself: Unleashing Long-Context Capability in Linear Attention](https://arxiv.org/html/2610.15715), 2026-10-11. §3.2, §6.3 Table 4, RULER @ 1M (both memory-access rows, Frozen and LoRA columns); Appendix B.4 and C.1–C.4.

**Measurement.** mean RULER needle retrieval accuracy across six tasks at 1M tokens (%). Reference: Frozen 1.3B Gated DeltaNet, ordinary recurrent state, no replay or adapters (1.7).
Comparison design: head to head.
Case cohort: July–October 2026.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| **Native sparse span archive and replay with frozen readout** | 59.8 | +58.1 percentage-point increase vs. plain frozen recurrent inference |
| Adapt the recurrent reader without any replay | 1.7 | +0 percentage-point increase vs. plain frozen recurrent inference |
| Native sparse span replay with low-rank read-stage adaptation | 58.4 | +56.7 percentage-point increase vs. plain frozen recurrent inference |

**Limit.** These are four observed combinations, not the sum of separate effects. The 1.4-point lead over the adapted replay arm is a point estimate on the synthetic retrieval suite. It does not show adapters generally hurt: on the same paper's LongBench subset, read adaptation often helps. The paper's 70.3% headline uses two notes and is not the score keyed here. The sparse archive grows with stream length even though the backbone state does not.

<a id="slm-q13"></a>
### slm-q13 — compact readout for spatial reasoning in a vision-language decoder

**Decision.** Improve held-out accuracy on the same spatial-relation task when predictions are scored by answer-letter likelihood.

**Primary evidence.** [Small Vision-Language Models See More Than They Say: Label-Free Self-Teaching from Their Own Attention](https://arxiv.org/pdf/2612.08398), 2026-12-04. §3.1–3.4; §4.1 Table 1 and §4.3 Table 3; Appendix A Table A2, Qwen3.5-2B CV-Bench row; Appendix C implementation.

**Measurement.** CV-Bench Relation answer-letter accuracy on held-out folds (%). Reference: Frozen Qwen3.5-2B vision-language model with no adaptation (77.7).
Comparison design: head to head.
Case cohort: Published after October 2026.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Fit one output-logit bias per answer letter | 87.5 | +9.8 percentage-point increase vs. the frozen model's unadjusted answer likelihoods |
| Label-free rank-8 low-rank adapter | 90.6 | +12.9 percentage-point increase vs. the frozen model's unadjusted answer likelihoods |
| **Learn a single answer-slot hidden-state vector from attention-derived spatial labels** | 91.8 | +14.1 percentage-point increase vs. the frozen model's unadjusted answer likelihoods |

**Limit.** The three modifications are compared for in-domain held-out accuracy, not for training cost or trainable-weight equality. The calibration fits pseudo-labels on all non-test items; the slot learns on training items and uses separate pseudo-labeled validation for epoch selection. The single-vector design's 1.2-point edge over label-free LoRA is a point estimate, with no paired interval reported for that comparison. Gold-trained methods and direct geometric guessing are excluded. The result is for named-object two-choice questions, not generative spatial reasoning.

<a id="slm-q14"></a>
### slm-q14 — Credit assignment across parallel recommendation heads

**Decision.** Improve held-out full-catalog NDCG@10 without changing the number of readout slots or inference computation.

**Primary evidence.** [LAMP: Language-Aligned Multi-Intent Parallel Decoding of Semantic IDs for Generative Recommendation](https://arxiv.org/pdf/2611.41409), 2026-11-30. §4.3 and Table 2(b), Toys, 100× NDCG@10, seed 42.

**Measurement.** Toys test NDCG@10 ×100. Reference: Four readout slots trained with mean slot cross-entropy (5.703).
Comparison design: matched head to head.
Case cohort: Published after October 2026.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Supervise only the final slot | 5.823 | +0.12 NDCG@10 points on the 100× scale |
| **Soft credit routing using whole-code likelihood** | 6.535 | +0.832 NDCG@10 points on the 100× scale |

**Limit.** Absolute differences use the printed values. This is a fixed-four-slot, single-seed loss comparison, not the original broader benchmark's contrast for adding slots or changing identifier resolution.

<a id="slm-p02"></a>
### slm-p02 — execution of weight-shared, multi-pass decoder training

**Decision.** Increase the rate of input training tokens processed on one 80 GB H100.

**Primary evidence.** [Recurloop Transformer: Superposition Across Depth and Tokens](https://arxiv.org/pdf/2612.03907), 2026-12-02. Appendix I.3 table (printed visually as I.3), 400M (4k) row, only the first three single-H100 tok/s(k) subcolumns; Appendix I.1–I.2 and Table I.1 K=2 row for scope.

**Measurement.** single-H100 training throughput (thousand input tokens/s). Reference: Native eager BF16, 400M two-stream looped transformer (6.5).
Comparison design: head to head.
Case cohort: Published after October 2026.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Architecture-specific fused training path in BF16 | 31.5 | +25 thousand additional input training tokens/s vs. native eager BF16 |
| **Fused two-stream training with selective FP8 projections** | 34.1 | +27.6 thousand additional input training tokens/s vs. native eager BF16 |

**Limit.** Direct comparison of three complete configurations against eager. B builds on A; it is not a measured FP8-only arm. The fused BF16 row cross-references a microbatch of four and no checkpointing; the exact native and FP8 microbatch settings are not stated in Table I.3, so this is not asserted to be a microbatch-matched kernel isolation. No 8-GPU data, calculated time-to-loss, inference latency or proven matched convergence are used.

<a id="slm-p03"></a>
### slm-p03 — sequence-mixer architecture for small-decoder pretraining

**Decision.** Increase measured training throughput on the existing single-node setup. Treat quality as a separate measurement, not as a matched target for the throughput comparison.

**Primary evidence.** [Linear Attention Architectures: Mechanisms, Trade-offs, and Cross-Layer Routing](https://arxiv.org/html/2607.07953v1), 2026-07-08. §6.1 Table 2, Relative speed column; for each architecture use only the all-one-mixer AdamW row (dense Softmax, pure recurrent); §§3.1–3.5 and §5.1 Table 1.

**Measurement.** training throughput as a percentage of the fastest measured run in the sweep. Reference: Causal softmax attention in all blocks, AdamW (81.7).
Comparison design: head to head.
Case cohort: July–October 2026.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Pure delta-rule mixer without state decay | 91.9 | +10.2 percentage-point increase in normalized tokens/s vs. dense softmax with AdamW |
| Pure delta-rule mixer with channel-wise key decay | 73.6 | -8.1 percentage-point increase in normalized tokens/s vs. dense softmax with AdamW |
| Pure channel-decay delta mixer with separate erase and write vectors | 81.9 | +0.2 percentage-point increase in normalized tokens/s vs. dense softmax with AdamW |
| **Pure delta-rule mixer with scalar state decay** | 100 | +18.3 percentage-point increase in normalized tokens/s vs. dense softmax with AdamW |

**Limit.** Restricted to same-optimizer homogeneous stacks, not hybrid rows or the separate sequence-length timing experiment. Kernels and depth are architecture-specific and LR is not established to be identical for every arm. These are single runs. This is not speed at matched quality: the winning row has final held-out cross-entropy 2.433 vs. 2.413 for dense softmax. Use arXiv metadata for the posted date; the PDF front matter prints July 10, 2026.

<a id="slm-p04"></a>
### slm-p04 — compact decoder architecture for phone CPU inference

**Decision.** Increase measured decode throughput, in generated tokens per second, at the 4K context setting.

**Primary evidence.** [MobileLLM-Flash: Latency-Guided On-Device LLM Design for Industry Scale Deployment](https://arxiv.org/html/2603.15954v2), 2026-04-27. ArXiv v2; §§3.3, 4.1 and Table 5 (same-parent architecture settings); §§4.2.1–4.2.2 and Table 6, 4k Decode rate and Avg columns, MobileLLM-Pro-Shallow-1.8B and its MobileLLM-Flash-650M / 1.4B descendants.

**Measurement.** measured phone CPU decode rate at the 4K context setting (generated tokens/s). Reference: MobileLLM-Pro-Shallow-1.8B, untied 16-block parent with full attention in all 16 blocks (25.69).
Comparison design: head to head.
Case cohort: Retrospective (before July 2026).

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Tie token input and output weights while retaining the full stack | 34.01 | +8.32 generated tokens/s gained versus the unpruned parent |
| **Narrow a tied decoder and keep global attention in eight of thirteen blocks** | 60.74 | +35.05 generated tokens/s gained versus the unpruned parent |

**Limit.** Retrospective: the cited arXiv version predates July 2026. The 48% floor defines this decision; it is not a paper claim or a guarantee for the quantized runtime. The descendants share a parent/tokenizer and reported adaptation schedule, but differ in parameter count, operations and final learned weights; the unpruned parent does not receive their search-and-recovery treatment. These timings rank full designs, not embedding tying, width, depth or attention removal in isolation. Do not infer equal quality, same training cost with the parent, or a latency result for unreported sliding-window variants.

<a id="slm-p05"></a>
### slm-p05 — shared work in ternary small-model CPU prefill

**Decision.** Increase measured whole-model prompt-processing throughput for a 512-token prefill.

**Primary evidence.** [RegLUT: Register-Blocked Lookup for Batched Ternary LLM Inference on Edge CPUs](https://arxiv.org/html/2612.08817v1), 2026-12-05. ArXiv v1; §§4.5, 4.7 and 5.3, Fig. 7; authors' pinned results/m1/share_summary.json, cells t6|N512|sh0, sh1, sh2 and rl, median field.

**Measurement.** measured whole-model prefill throughput (prompt tokens/s), median across repetitions then sessions. Reference: RegLUT within the same runtime, with both forms of sharing disabled (sh0) (383.175).
Comparison design: head to head.
Case cohort: Published after October 2026.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Share the activation quantization only | 549.215 | +166.04 prompt tokens/s gained versus neither sharing optimization |
| **Share both activation quantization and activation lookup-table construction** | 704.714 | +321.539 prompt tokens/s gained versus neither sharing optimization |
| Share lookup-table construction only | 502.608 | +119.433 prompt tokens/s gained versus neither sharing optimization |

**Limit.** This is a same-kernel two-factor ablation, not a comparison to stock ternary quantization, and reported effects are absolute differences from the neither-enabled median, not added marginal effects. Startup, weight repacking and batch-one generation are outside the timed metric. Shared lookup construction may duplicate boundary tiles when splitting work for balance; the ranking need not hold at other prompt lengths or thread counts.

<a id="slm-p06"></a>
### slm-p06 — compact execution of a weight-sharing recurrent decoder on a phone NPU

**Decision.** Increase measured committed-token throughput during decoding on the phone's neural accelerator.

**Primary evidence.** [LOON: Efficient Self-Speculative Decoding for Looped Language Models on Mobile NPUs](https://arxiv.org/html/2612.05572v1), 2026-12-03. ArXiv v1; §§3.2–3.4 for operator designs; §5.1 Table 1, OnePlus 15; §§5.2–5.4, Table 2 Decode column at + Joint attention, + RoundKV and + StepPack; Fig. 7 for operator timing.

**Measurement.** measured decode throughput (committed tokens/s) under four-round greedy CopyLoop on GSM8K. Reference: LOON-Base, joint attention over queries from each round, ordinary KV layout and upstream projections (19.5).
Comparison design: sequential.
Case cohort: Published after October 2026.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Native-layout per-round cache with original projection schedule | 22.41 | +2.91 committed tokens/s gained versus the joint-attention baseline |
| **Native-layout per-round cache plus pipelined preparation of shared projection weights** | 25.55 | +6.05 committed tokens/s gained versus the joint-attention baseline |

**Limit.** These are sequential build endpoints sharing a single baseline. The higher rate is for the two optimizations together: it is not an estimate of the standalone projection pipeline. The table's printed Gain column instead references the earlier 10.93 tokens/s port before joint attention. The final 29.83 tokens/s row adds an intermediate prediction check, which alters candidate processing and is not eligible here. Retaining the greedy commit policy is not a claim of bitwise-identical output across batch shapes.

<a id="slm-p07"></a>
### slm-p07 — draft architecture for small-model greedy decoding

**Decision.** Improve mean wall-clock decoding speedup over ordinary autoregressive generation across a mix of chat, summarization, retrieval-grounded generation, translation, short answers and math.

**Primary evidence.** [An Empirical Study of Speculative Decoding for Small Language Models](https://aclanthology.org/2026.eacl-long.255.pdf), 2026-03-04. §§3.1–3.4 and 4.2–4.4; Table 1, SmolLM2-1.7B Speedup; Appendix C Table 5 and Appendix D Table 6, same model. Date from the same-paper Zenodo conference-paper record, not conference opening day.

**Measurement.** mean wall-clock speedup ratio over autoregressive decoding across six SpecBench tasks. Reference: SmolLM2-1.7B-Instruct standard autoregressive greedy decoding (1).
Comparison design: head to head.
Case cohort: Retrospective (before July 2026).

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Shallow target prefix with a learned adapter and confidence stop | 1.16 | +0.16 additive change in the normalized wall-clock speedup ratio |
| Jacobi guesses within the target plus a continuation cache | 1.15 | +0.15 additive change in the normalized wall-clock speedup ratio |
| **Single-layer feature autoregression with a confidence-ranked draft tree** | 1.81 | +0.81 additive change in the normalized wall-clock speedup ratio |
| Single continuation from the current context | 1.34 | +0.34 additive change in the normalized wall-clock speedup ratio |

**Limit.** Retrospective EACL paper. This is a comparison of tuned complete methods, not a parameter-, tree-budget- or training-compute-matched ablation. Appendix C gives an EAGLE-2 budget of 48 draft tokens, depth 3 and top-k 20, and a Kangaroo exit at layer 2 with confidence 0.7 and draft-step cap 7. No claim about higher concurrency or other accelerators. The speedup ratios are wall-clock measurements, not mean generated length.

<a id="slm-p08"></a>
### slm-p08 — candidate scoring in small-model draft trees

**Decision.** Increase measured decoded output tokens per second across math, code and chat by changing how the draft tree assigns its limited nodes.

**Primary evidence.** [DForkTree: Accelerating Speculative Decoding with Fork-Aware Block Diffusion Draft Trees](https://arxiv.org/html/2611.12356v2), 2026-11-12. ArXiv v2; §§4.1–4.4, 5.1–5.3; Table 2, Qwen3.5-4B, tok/s column, rows (a) through (e); Appendix B for agreement and bootstrap caveat.

**Measurement.** measured decoding throughput in output tokens per second. Reference: Qwen3.5-4B with a 64-node tree scored by uncorrected draft marginals (515).
Comparison design: head to head.
Case cohort: Published after October 2026.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Raw conditional count probability with a single weight | 531 | +16 output tokens per second gained versus the uncorrected marginal tree |
| Immediate-parent PMI with a single weight | 543 | +28 output tokens per second gained versus the uncorrected marginal tree |
| Two-token-context PMI with a single weight | 550 | +35 output tokens per second gained versus the uncorrected marginal tree |
| **Two-token-context PMI weighted more after a fork** | 554 | +39 output tokens per second gained versus the uncorrected marginal tree |

**Limit.** This is a comparison of complete scoring rules against one common reference; successive differences are not independent gains. The full recipe uses 0.3 weight on the top-1 path and 0.6 after a fork, keeps unlisted candidate probability as a neutral tail, and does not force the greedy path into the tree. The 4 tok/s lead over fixed-weight trigram is a point estimate: Appendix B says its confidence interval includes zero. The 39 tok/s improvement is not an effect of scaling the drafter or changing the verification kernel. Exact greedy verification is the algorithmic rule; Appendix B reports real BF16 outputs can differ from ordinary autoregression at numerical near-ties, so this is not a bit-identical-output or quality gain claim.

<a id="slm-p09"></a>
### slm-p09 — long-context prefill on a data-center GPU

**Decision.** Propose one inference-time change to the full-attention path that reduces wall-clock latency to process the entire prompt, counting any work required to select and lay out the attention inputs.

**Primary evidence.** [Coarse Semantic Blocks for Efficient Training-Free Sparse Attention](https://arxiv.org/html/2611.04313v1), 2026-11-03. Appendix F.4, Table 25, Prefill (s) column, dense and selected sparse rows; §§3–4 and Appendices B–C for mechanisms, schedules and timing protocol.

**Measurement.** whole-model wall-clock prefill latency (seconds) for a nominal 512K-token prompt. Reference: Qwen3.5-4B, dense attention with chunked prefill on the same vLLM build (40.1).
Comparison design: head to head.
Case cohort: Published after October 2026.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Contiguous 16-token key blocks, shared over 32 query positions | 22.1 | +18 seconds saved vs. dense prefill |
| Per-prompt semantic key clusters, 1,024-token mean | 17.1 | +23 seconds saved vs. dense prefill |
| **Per-prompt semantic key clusters, 2,048-token mean** | 14.8 | +25.3 seconds saved vs. dense prefill |

**Limit.** The dense reference uses conventional chunked prefill, while the sparse paths use their corresponding schedules and selection kernels; the difference is between complete paths, not a timing of only clustering. Table 25 has a separate quality experiment: without a fixed initial block, the fast configuration scores 82.7/76.7 on MK-3/MK-2, versus 96/99 for dense and 87.0/88.0 for the smaller clusters. The ranking is latency-only and at this budget, not matched retrieval quality. These are prefill results, not cache-capacity savings or batch throughput.

<a id="slm-p10"></a>
### slm-p10 — KV-cache retention policies for concurrent GPU serving

**Decision.** Increase aggregate input-plus-output tokens processed per second for 64 concurrent requests, each with a synthetic 1,024-token prompt and 8,192-token output.

**Primary evidence.** [PagedEviction: Structured Block-wise KV Cache Pruning for Efficient Large Language Model Inference](https://arxiv.org/html/2509.04377v1), 2025-09-04. §§4.1–4.3 for intervention, §§5.1–5.2 for workload and alternatives, §5.4 and Figure 3(a), Llama-3.2-1B-Instruct, 1,024-token budget, plus full-cache dashed reference.

**Measurement.** aggregate input-plus-output throughput (tokens/s), rounded as reported. Reference: Llama-3.2-1B-Instruct with paged full KV cache and no eviction (2200).
Comparison design: head to head.
Case cohort: Retrospective (before July 2026).

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Attention sinks plus a token-level recency window | 2920 | +720 additional aggregate tokens/s vs. full cache, from the reported approximate rates |
| **KV-norm-ratio scoring with page-aligned decode eviction** | 3020 | +820 additional aggregate tokens/s vs. full cache, from the reported approximate rates |
| Per-token inverse key-norm pruning | 2170 | -30 additional aggregate tokens/s vs. full cache, from the reported approximate rates |

**Limit.** Retrospective source. The original rates in §5.4 are approximate; effects are differences of those printed rates, not more precise results. The 100 tokens/s lead over StreamingLLM is a point estimate rather than a significance claim. Scoring and eviction granularity change together in the winning implementation. The separate LongBench results do not make this a matched-quality throughput comparison. This is not throughput for generated tokens alone, and it does not measure peak VRAM.

<a id="slm-p11"></a>
### slm-p11 — weight formats for single-stream GPU decode

**Decision.** Choose a weight representation that raises single-stream generation throughput for 128 new tokens starting with an empty context, among formats that pass the existing tool-use quality gate.

**Primary evidence.** [A 2B model in ten GGUF formats on one A100](https://experimentalmachines.org/experiments/a100-quantization/), 2026-09-12. Results, quality-gate table and 'Generation, 128 tokens' chart, BF16/Q6_K/Q8_0; How we ran it and Limits for protocols.

**Measurement.** mean single-stream generation throughput (output tokens/s) for 128 tokens from empty context. Reference: OpenGrad tool-use-tuned Qwen3.5-2B (1.88B), BF16 GGUF with FP16 K/V (251.1).
Comparison design: head to head.
Case cohort: July–October 2026.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| **Q8_0 blockwise INT8 weight encoding** | 273.8 | +22.7 additional output tokens/s vs. BF16 GGUF weights |
| Q6_K superblock weight encoding | 267.7 | +16.6 additional output tokens/s vs. BF16 GGUF weights |

**Limit.** Q8_0 is the fastest eligible compressed format by point estimate, not the fastest unconstrained format (IQ4_XS reports 306.3 output tokens/s but fails the gate), and not the smallest eligible file (Q6_K). Q6_K's gate pass is narrow; the report does not establish a statistically robust Q8_0 speed lead or equivalence in task quality. None of the compressed files passed the stricter secondary release bar. This is an isolated empty-context decode test, not request latency or loaded-server throughput. The H200/vLLM speed sweep is excluded.

<a id="slm-p12"></a>
### slm-p12 — structural pruning for single-stream GPU decoding

**Decision.** Choose a structural compression approach that reduces median decode milliseconds per output token in eager execution.

**Primary evidence.** [Remove, Compensate, Fold or Factorize? Benchmarking FFN Neuron Pruning in LLMs](https://github.com/jmiravet/FFN-Structural-Pruning-Benchmark/blob/955e4a00506dd68128b5e75dd5111128de92dd10/bench/results/table_native_gemma2-2b.csv), 2026-12-03. Author companion results, table_native_gemma2-2b.csv, decode_ms_tok_bs1_512 for dense (ratio=0.0) and mka/grasprune/blockpruner (ratio=0.2). Paper §3 and companion bench/c1bench/evaluate.py, latency(), for measurement protocol.

**Measurement.** median eager decode latency (milliseconds per generated token), batch 1, 512-token prompt and 128 timed steps. Reference: Unpruned BF16 Gemma-2-2B (2.614B parameters), eager attention (16.3595).
Comparison design: head to head.
Case cohort: Published after October 2026.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Similarity-weighted merger of adjacent top layers | 12.6107 | +3.74882 ms/output token saved vs. the dense model |
| Globally budgeted FFN-width and KV-group pruning | 15.0879 | +1.27158 ms/output token saved vs. the dense model |
| **Greedy independent attention/FFN sub-block removal** | 11.5677 | +4.79182 ms/output token saved vs. the dense model |

**Limit.** This is a head-to-head comparison of complete deployment variants, not equal realized sparsity or equal quality. CSV zero-shot averages are approximately 66.50% dense, 48.47% MKA, 55.47% GRASPrune and 53.63% BlockPruner. Results are eager decode timings, not quality-adjusted throughput or CUDA-graph timings. The authors may reuse GPU measurements for identical shape signatures; the copied decimal precision does not imply equivalent timing accuracy. The measured memory column is peak allocation for a different, uncached forward-pass setup and is not used to rank these arms.

<a id="slm-p13"></a>
### slm-p13 — Generating on-policy rollouts from a small reasoning model

**Decision.** Increase measured end-to-end post-training tokens per second per GPU.

**Primary evidence.** [S3R: Fast and Faithful RL Rollouts via Self-Sparse Speculative Decoding](https://arxiv.org/html/2610.13202), 2026-10-09. arXiv v1; §§6.1–6.2, Table 1, Qwen3-1.7B grouped rows, Throughput; Appendix C.

**Measurement.** End-to-end training throughput (tokens/s/GPU). Reference: Dense autoregressive rollouts (2308.6).
Comparison design: matched systems.
Case cohort: July–October 2026.

| Tested change | Measured value | Improvement vs. reference |
|---|---:|---:|
| Prompt and response suffix lookup | 1671 | -637.6 tokens/s/GPU |
| Reuse earlier rollouts for the same prompt | 2412.7 | +104.1 tokens/s/GPU |
| Use a frozen separate trained proposer | 2562 | +253.4 tokens/s/GPU |
| **Sparse same-policy drafts with dense verification** | 3213.8 | +905.2 tokens/s/GPU |

**Limit.** Head-to-head complete systems; the winning path includes adaptive KV-aware scheduling and the frozen neural proposer has different draft length. The measurement does not isolate the cost contribution from sparse drafting alone. The original broader benchmark used this study's separate admission experiment.

