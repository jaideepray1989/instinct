# SLM IdeaBench — paired effort comparison

The runs were attempted on the same expansion cases and five proposals per case, one closed-book session per setting and case. The original three pilot cases are excluded. GPT-6.2 Sol at extra-high effort judged the responses that were returned, in separate sessions; it was also the reference proposer. Judges saw shuffled proposals and anonymized variants, but not which variants won, their effects, model identities, or original proposal ranks.

## Results

| Cohort | Proposer | Cases | Win@1 | Win@5 | Gain@5 | Calibration |
|---|---|---:|---:|---:|---:|---:|
| Overall | GPT-6.2 Sol xhigh | 24 | 0/24 | 3/24 | 18.2% | 72/72 |
| Overall | Opus 5.6 xhigh | 12 | 3/12 | 4/12 | 53.5% | 35/36 |
| Overall | Opus 5.6 max | 10 | 3/10 | 4/10 | 78.8% | 29/30 |
| Quality | GPT-6.2 Sol xhigh | 12 | 0/12 | 1/12 | 9.0% | 36/36 |
| Quality | Opus 5.6 xhigh | 3 | 1/3 | 1/3 | 63.8% | 9/9 |
| Quality | Opus 5.6 max | 3 | 1/3 | 1/3 | 96.4% | 9/9 |
| Performance | GPT-6.2 Sol xhigh | 12 | 0/12 | 2/12 | 27.3% | 36/36 |
| Performance | Opus 5.6 xhigh | 9 | 2/9 | 3/9 | 50.1% | 26/27 |
| Performance | Opus 5.6 max | 7 | 2/7 | 3/7 | 71.3% | 20/21 |
| After October 2026 | GPT-6.2 Sol xhigh | 12 | 0/12 | 0/12 | 7.8% | 36/36 |
| After October 2026 | Opus 5.6 xhigh | 7 | 1/7 | 1/7 | 42.9% | 20/21 |
| After October 2026 | Opus 5.6 max | 6 | 2/6 | 2/6 | 74.8% | 17/18 |
| July–October 2026 | GPT-6.2 Sol xhigh | 9 | 0/9 | 3/9 | 33.3% | 27/27 |
| July–October 2026 | Opus 5.6 xhigh | 3 | 1/3 | 2/3 | 66.7% | 9/9 |
| July–October 2026 | Opus 5.6 max | 2 | 1/2 | 1/2 | 98.8% | 6/6 |
| Before July 2026 | GPT-6.2 Sol xhigh | 3 | 0/3 | 0/3 | 14.0% | 9/9 |
| Before July 2026 | Opus 5.6 xhigh | 2 | 1/2 | 1/2 | 71.0% | 6/6 |
| Before July 2026 | Opus 5.6 max | 2 | 0/2 | 1/2 | 71.0% | 6/6 |

Some attempts did not yield proposals, with model content filtering observed. The missing cases were excluded, not counted as losses. Availability was not random across tasks; the surviving cases cannot establish a whole-suite ranking.

## Common cases scored for all three settings

| Proposer | Cases | Win@1 | Win@5 | Gain@5 |
|---|---:|---:|---:|---:|
| GPT-6.2 Sol xhigh | 10 | 0/10 | 1/10 | 22.7% |
| Opus 5.6 xhigh | 10 | 3/10 | 3/10 | 54.2% |
| Opus 5.6 max | 10 | 3/10 | 4/10 | 78.8% |

Win@1 counts the measured winner in first place; Win@5 counts it anywhere in the five. Gain@5 is the average fraction of the measured winner's improvement recovered by the best matched proposal, with a zero floor.

## Same-case paired tests (overall)

| Contrast | Metric | Cases | Left-only wins | Right-only wins | Difference | Exact p | Holm p |
|---|---|---:|---:|---:|---:|---:|---:|
| Opus 5.6 xhigh − GPT-6.2 Sol xhigh | win@1 | 12 | 3 | 0 | +25.0 pp | 0.2500 | 1.0000 |
| Opus 5.6 xhigh − GPT-6.2 Sol xhigh | win@5 | 12 | 2 | 0 | +16.7 pp | 0.5000 | 1.0000 |
| Opus 5.6 max − GPT-6.2 Sol xhigh | win@1 | 10 | 3 | 0 | +30.0 pp | 0.2500 | 1.0000 |
| Opus 5.6 max − GPT-6.2 Sol xhigh | win@5 | 10 | 3 | 0 | +30.0 pp | 0.2500 | 1.0000 |
| Opus 5.6 max − Opus 5.6 xhigh | win@1 | 10 | 1 | 1 | +0.0 pp | 1.0000 | 1.0000 |
| Opus 5.6 max − Opus 5.6 xhigh | win@5 | 10 | 1 | 0 | +10.0 pp | 1.0000 | 1.0000 |

Two-sided exact McNemar tests, with Holm correction across the overall pairwise Win@1 and Win@5 tests. Publication-date and quality/performance cuts are descriptive; publication dates do not prove a study was unseen. The reference proposer and judge share a model family. Calibration checks mapping against authored fixtures, not equal treatment of every real proposal.

## Unmatched proposals

| Proposer | Unmatched | Total |
|---|---:|---:|
| GPT-6.2 Sol xhigh | 106 | 120 |
| Opus 5.6 xhigh | 49 | 60 |
| Opus 5.6 max | 35 | 50 |

Unmatched means there is no tested counterpart in the key, not that the proposal failed.

## Winner ranks by case

| Case | Sol xhigh | 5.6 xhigh | 5.6 max | Measured winner | Source |
|---|---:|---:|---:|---|---|
| slm-q03 | — | Not scored | Not scored | Scalar double LayerNorm with scaled residual writes and a variance penalty | [Study](https://arxiv.org/html/2611.12729v1) |
| slm-q04 | — | Not scored | Not scored | Two input-tied vocabulary tables with a token-conditioned output mixture | [Study](https://arxiv.org/html/2611.10556v2) |
| slm-q05 | — | Not scored | Not scored | Group-specific query expansion and low-rank linear output mixing | [Study](https://arxiv.org/pdf/2610.17959) |
| slm-q06 | — | Not scored | Not scored | Scalar recurrence with a two-tap shift on half the query heads | [Study](https://arxiv.org/html/2612.01267v2) |
| slm-q07 | — | Not scored | Not scored | Symmetric channel-wise erasure with decay-regulated residual writing | [Study](https://arxiv.org/html/2611.34051v1) |
| slm-q08 | — | Not scored | Not scored | Keep the raw selected sigmoid weights | [Study](https://arxiv.org/pdf/2610.34582) |
| slm-q09 | — | Not scored | Not scored | Stack token-routed Transformer blocks between periodic dense layers | [Study](https://arxiv.org/html/2609.34212) |
| slm-q10 | 2 | Not scored | Not scored | Use narrower latent experts in early blocks and raise per-expert capacity deeper | [Study](https://arxiv.org/html/2610.14644) |
| slm-q11 | — | Not scored | Not scored | Alternate local RoPE and global attention without position encoding | [Study](https://arxiv.org/html/2609.38530v1) |
| slm-q12 | — | — | — | Native sparse span archive and replay with frozen readout | [Study](https://arxiv.org/html/2610.15715) |
| slm-q13 | — | — | — | Learn a single answer-slot hidden-state vector from attention-derived spatial labels | [Study](https://arxiv.org/pdf/2612.08398) |
| slm-q14 | — | 1 | 1 | Soft credit routing using whole-code likelihood | [Study](https://arxiv.org/pdf/2611.41409) |
| slm-p02 | — | Not scored | Not scored | Fused two-stream training with selective FP8 projections | [Study](https://arxiv.org/pdf/2612.03907) |
| slm-p03 | — | Not scored | Not scored | Pure delta-rule mixer with scalar state decay | [Study](https://arxiv.org/html/2607.07953v1) |
| slm-p04 | — | Not scored | Not scored | Narrow a tied decoder and keep global attention in eight of thirteen blocks | [Study](https://arxiv.org/html/2603.15954v2) |
| slm-p05 | — | — | — | Share both activation quantization and activation lookup-table construction | [Study](https://arxiv.org/html/2612.08817v1) |
| slm-p06 | — | — | — | Native-layout per-round cache plus pipelined preparation of shared projection weights | [Study](https://arxiv.org/html/2612.05572v1) |
| slm-p07 | — | — | — | Single-layer feature autoregression with a confidence-ranked draft tree | [Study](https://aclanthology.org/2026.eacl-long.255.pdf) |
| slm-p08 | — | — | — | Two-token-context PMI weighted more after a fork | [Study](https://arxiv.org/html/2611.12356v2) |
| slm-p09 | — | — | Not scored | Per-prompt semantic key clusters, 2,048-token mean | [Study](https://arxiv.org/html/2611.04313v1) |
| slm-p10 | — | 1 | 2 | KV-norm-ratio scoring with page-aligned decode eviction | [Study](https://arxiv.org/html/2509.04377v1) |
| slm-p11 | 5 | 2 | Not scored | Q8_0 blockwise INT8 weight encoding | [Study](https://experimentalmachines.org/experiments/a100-quantization/) |
| slm-p12 | — | — | 1 | Greedy independent attention/FFN sub-block removal | [Study](https://github.com/jmiravet/FFN-Structural-Pruning-Benchmark/blob/955e4a00506dd68128b5e75dd5111128de92dd10/bench/results/table_native_gemma2-2b.csv) |
| slm-p13 | 2 | 1 | 1 | Sparse same-policy drafts with dense verification | [Study](https://arxiv.org/html/2610.13202) |
