# SLM IdeaBench expansion — GPT-6.2 Sol at extra-high effort

Scored 24 of 24 new cases. The original three pilot cases are separate and were not rerun.
One closed-book proposal session per case, with five ranked ideas. Separate sessions of the same model matched shuffled ideas and fixtures against anonymized tested variants without seeing the measured outcomes or original idea ranks.

## Results by track

| Scope | Cases | Win@1 | Win@5 | MRR | Gain@5 | Calibration |
|---|---:|---:|---:|---:|---:|---:|
| Overall | 24 | 0/24 | 3/24 | 0.050 | 18.2% | 72/72 |
| Quality | 12 | 0/12 | 1/12 | 0.042 | 9.0% | 36/36 |
| Performance | 12 | 0/12 | 2/12 | 0.058 | 27.3% | 36/36 |

## Results by source date

| Scope | Cases | Win@1 | Win@5 | MRR | Gain@5 | Calibration |
|---|---:|---:|---:|---:|---:|---:|
| After October 2026 | 12 | 0/12 | 0/12 | 0.000 | 7.8% | 36/36 |
| July–October 2026 | 9 | 0/9 | 3/9 | 0.133 | 33.3% | 27/27 |
| Before July 2026 | 3 | 0/3 | 0/3 | 0.000 | 14.0% | 9/9 |

Overall descriptive 95% Wilson intervals: Win@1 0%–14%; Win@5 4%–31%.
Across 120 proposals: 3 matched a measured winner, 11 matched another measured change, and 106 matched no tested change.

Win@1 and Win@5 count cases in which the measured winner appeared first or anywhere in the five proposals. MRR is mean reciprocal rank; Gain@5 is the mean fraction of the measured winner's improvement recovered by the best matched proposal, with a floor of zero.

## Case-level evidence

| Case | First idea | Winner rank | Measured winner | Source |
|---|---|---:|---|---|
| slm-q03 | Scale-matched Peri-LN | — | Scalar double LayerNorm with scaled residual writes and a variance penalty | [Study](https://arxiv.org/html/2611.12729v1) |
| slm-q04 | Two-component softmax mixture | — | Two input-tied vocabulary tables with a token-conditioned output mixture | [Study](https://arxiv.org/html/2611.10556v2) |
| slm-q05 | Token-conditioned channel gates | — | Group-specific query expansion and low-rank linear output mixing | [Study](https://arxiv.org/pdf/2610.17959) |
| slm-q06 | Per-key-channel forgetting | — | Scalar recurrence with a two-tap shift on half the query heads | [Study](https://arxiv.org/html/2612.01267v2) |
| slm-q07 | Square-root-gated symmetric erase | — | Symmetric channel-wise erasure with decay-regulated residual writing | [Study](https://arxiv.org/html/2611.34051v1) |
| slm-q08 | Unit-energy mixture weights | — | Keep the raw selected sigmoid weights | [Study](https://arxiv.org/pdf/2610.34582) |
| slm-q09 | Top-1 expert FFNs | — | Stack token-routed Transformer blocks between periodic dense layers | [Study](https://arxiv.org/html/2609.34212) |
| slm-q10 | Alternate expert configurations | 2 | Use narrower latent experts in early blocks and raise per-expert capacity deeper | [Study](https://arxiv.org/html/2610.14644) |
| slm-q11 | Periodic position-free attention | — | Alternate local RoPE and global attention without position encoding | [Study](https://arxiv.org/html/2609.38530v1) |
| slm-q12 | Exact-key evidence replay | — | Native sparse span archive and replay with frozen readout | [Study](https://arxiv.org/html/2610.15715) |
| slm-q13 | Option-order symmetrization | — | Learn a single answer-slot hidden-state vector from attention-derived spatial labels | [Study](https://arxiv.org/pdf/2612.08398) |
| slm-q14 | Soft best-slot supervision | — | Soft credit routing using whole-code likelihood | [Study](https://arxiv.org/pdf/2611.41409) |
| slm-p02 | FP8 core projections | — | Fused two-stream training with selective FP8 projections | [Study](https://arxiv.org/pdf/2612.03907) |
| slm-p03 | Gated multiscale causal convolution | — | Pure delta-rule mixer with scalar state decay | [Study](https://arxiv.org/html/2607.07953v1) |
| slm-p04 | Prune four decoder blocks | — | Narrow a tied decoder and keep global attention in eight of thirteen blocks | [Study](https://arxiv.org/html/2603.15954v2) |
| slm-p05 | Shard projections by prompt token | — | Share both activation quantization and activation lookup-table construction | [Study](https://arxiv.org/html/2612.08817v1) |
| slm-p06 | Reuse packed weight tiles | — | Native-layout per-round cache plus pipelined preparation of shared projection weights | [Study](https://arxiv.org/html/2612.05572v1) |
| slm-p07 | Hidden-state recurrent drafter | — | Single-layer feature autoregression with a confidence-ranked draft tree | [Study](https://aclanthology.org/2026.eacl-long.255.pdf) |
| slm-p08 | Calibrate to greedy-target hits | — | Two-token-context PMI weighted more after a fork | [Study](https://arxiv.org/html/2611.12356v2) |
| slm-p09 | Contiguous history window | — | Per-prompt semantic key clusters, 2,048-token mean | [Study](https://arxiv.org/html/2611.04313v1) |
| slm-p10 | Rolling page window | — | KV-norm-ratio scoring with page-aligned decode eviction | [Study](https://arxiv.org/html/2509.04377v1) |
| slm-p11 | Mixed 4-bit and 6-bit weights | 5 | Q8_0 blockwise INT8 weight encoding | [Study](https://experimentalmachines.org/experiments/a100-quantization/) |
| slm-p12 | Launch-aware residual-branch pruning | — | Greedy independent attention/FFN sub-block removal | [Study](https://github.com/jmiravet/FFN-Structural-Pruning-Benchmark/blob/955e4a00506dd68128b5e75dd5111128de92dd10/bench/results/table_native_gemma2-2b.csv) |
| slm-p13 | Online feature drafter | 2 | Sparse same-policy drafts with dense verification | [Study](https://arxiv.org/html/2610.13202) |

## Calibration disagreements

None.

The scores describe this fixed case set, not a cross-model ranking. Separate judging sessions do not provide a different judge family. Publication dates do not establish that a model had not seen a study. An unmatched idea is untested here, not a failed experiment. Results are relative to the measured alternatives and do not establish causal transfer to other workloads.
