# SLM training-performance cases

## `slm-p04` — Efficient execution of a two-stream looped decoder

[Recurloop Transformer: Superposition Across Depth and Tokens](https://arxiv.org/pdf/2612.03907), [submitted 2026-12-02](https://arxiv.org/abs/2612.03907). Appendix I, Table I.3, **400M (4k)** row, `tok/s(k)` for the three single-device columns; §§I.1–I.2 describe the implementations, and Table I.1 identifies the matching fused BF16 K=2 configuration.

| Arm | Single-H100 configuration | Thousand training tok/s (published) | Gain (computed) |
|---|---|---:|---:|
| Baseline | Native eager BF16 | 6.5 | — |
| A | Architecture-specific fused BF16 path | 31.5 | 25.0 |
| B | Fused path with selective FP8 backbone projections | 34.1 | **27.6** |

Same 400M model, 4K input, two passes, eight core iterations and four backpropagated iterations per pass. The fused row uses a microbatch of four; per-arm microbatch for eager and FP8 is not stated. B builds on A; do not credit quantization without the fused path or claim that FP8 alone accounts for the increase. Excludes distributed runs and the paper's estimated equal-loss wall-clock ratio.

## `slm-p05` — Homogeneous sequence mixers at a fixed pretraining workload

[Linear Attention Architectures: Mechanisms, Trade-offs, and Cross-Layer Routing](https://arxiv.org/html/2607.07953v1), [submitted 2026-07-08](https://arxiv.org/abs/2607.07953). §6.1 Table 2, **Relative speed** for only the all-one-mixer AdamW rows; §§3.1–3.5 distinguish the gates and §5.1 Table 1 gives the shared controls.

| Arm | Mixer in every block | Speed index, % (published) | Gain, points (computed) |
|---|---|---:|---:|
| Baseline | Causal softmax attention | 81.7 | — |
| A | Delta update, no state decay | 91.9 | 10.2 |
| B | Delta update, per-key-channel decay, tied scalar edit | 73.6 | −8.1 |
| C | Per-key-channel decay and separate channel-wise erase/write | 81.9 | 0.2 |
| D | Delta update after learned scalar state decay | 100.0 | **18.3** |

Measured throughput normalized by authors, not FLOP counts. Same 350M class (near 312M where recorded), four GH200 GPUs, BF16, AdamW, FineWeb-Edu, 15B tokens, 4,096 tokens/sequence, global batch 128 and 16 examples per GPU per microbatch. Depth and kernel paths can differ to fit the parameter envelope; learning-rate equality is not established. These are single runs. Final validation loss is 2.433 for D versus 2.413 for the dense baseline, so this is not a winner at matched loss. The separate Figure 6 timings were not used: the linked sequence-scaling launcher describes an attention-dominated proxy, not the main 350M setup.
