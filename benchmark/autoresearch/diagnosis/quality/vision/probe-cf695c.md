# Infer the required photographic correction

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Computer vision · `diagnosis.vision.probe-cf695c`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

The input is one signed 8 by 16 image with eight 4 by 4 sensor windows. Predict a calibrated scalar response. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic vision information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · RMSE ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Magnitude features make a negative image indistinguishable from its positive. Opposite signed contrasts have identical magnitudes. Expose the signed response. Compare the `contrast` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

The operator supplied the known diagnosis **E** and locked the `contrast` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch a · Spatial averaging loses left versus right polarity. |
| B | Branch d · The central crop drops the exterior marker. |
| C | Branch f · Max pooling saturates on isolated bright regions. |
| D | Branch c · The edge filter is insensitive to a constant luminance shift. |
| E | Branch g · Magnitude features make a negative image indistinguishable from its positive. |
| F | Branch e · The patch average cancels a diagonal against its background. |
| G | Branch b · Strided subsampling misses one lattice phase. |

Starter training loss at the first, middle and last updates

- Seed 209 · 0.961426 · 1.06233 · 0.983813
- Seed 331 · 1.08891 · 0.993089 · 1.08354

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L50) of every registered adapter with the same training budget

| Adapter | Mean RMSE ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.01829 | 256/256 |
| `border` | 1.0186 | 256/256 |
| `texture` | 1.01824 | 256/256 |
| `brightness` | 1.01933 | 256/256 |
| `lateral` | 1.01887 | 256/256 |
| `alias` | 1.0184 | 256/256 |
| `contrast` | 0.188836 | 0/256 |
| `diagonal` | 1.01873 | 256/256 |

## Measurements

Scores use **RMSE ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 481 | 1.01794 · 1.01864 | 1.01829 | 1.0243 · 1.01432 · 1.01646 | 1.01836 |
| **Repair** ✓ | 481 | 0.18955 · 0.188121 | 0.188836 | 0.184391 · 0.182654 · 0.185541 | 0.184196 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.829458 on validation and +0.834166 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.821784, +0.846548]. The required gains were 0.0101829 and 0.0101836, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.02115 and the selection averaged 0.188838. Signed gain was +0.83231 with a 95% paired interval of [+0.819661, +0.844959]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.vision.probe-cf695c .grove/probe-cf695c-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L50) · [Held-out scores](../../../results/research-refits.jsonl#L50) · [Replication](../../../results/research-replication.jsonl#L50) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
