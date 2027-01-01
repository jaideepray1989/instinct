# Does centering recommendation scores change the benefit of rescaling them?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Neural ranking and ads · `interactions.dnn.market-calibration`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Two upstream recommenders score each product. Their offsets and scales vary with the request, and their outputs have different predictive strength. Choose a compact slate scorer. Score the same sixteen candidates with a shared neural network. Center each channel on its slate mean and independently divide it by its within-slate population standard deviation. All arms then bound each channel with tanh(2x) before the same nonlinear head.

**Data** · Simulated choice data. Two noisy recommendation channels with market-dependent affine calibration. Input protocol shared with `transfer.dnn.slate-scale`.

**Evaluation** · Larger between-market differences in the scale of each signal.

**Objective** · NDCG@10 ↑. Each architecture trains for 48 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Scale changes the relative weight of the two channels. Centering can prevent large request offsets from moving hidden units into saturation after division by a small spread.

Factor A switches on `center`. Factor B switches on `scale`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **NDCG@10 ↑**. Each of the 24 refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 97 | 0.660043 · 0.657587 | 0.658815 | 0.631138 – 0.634393 | 0.632969 |
| B | 97 | 0.64572 · 0.643159 | 0.644439 | 0.626517 – 0.631482 | 0.62938 |
| A | 97 | 0.67185 · 0.675547 | 0.673699 | 0.659295 – 0.662583 | 0.660916 |
| **AB** ✓ | 97 | 0.676727 · 0.679519 | 0.678123 | 0.666634 – 0.671058 | 0.668534 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0193079 on validation and +0.0355655 on test. It won 24 of 24 pairs. The 95% paired interval is [+0.0349723, +0.0361588]. The required gains were 0.002 and 0.002, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.0188007 | [+0.0137168, +0.0238845] | synergy | Yes | +0.00442477 |
| First pack | +0.0112072 | [+0.0103652, +0.0120491] | synergy | Yes | +0.00761874 |
| Replication | +0.0308784 | [+0.0297444, +0.0320124] | synergy | Yes | -0.00323853 |

**Synergy** on both packs. The additive forecast missed.

The practical boundaries are ±0.002 on the first pack and ±0.002 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.638558 and the selection averaged 0.65525. Signed gain was +0.0166919 with a 95% paired interval of [+0.0159578, +0.017426]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.dnn.market-calibration .grove/market-calibration-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L103) · [Held-out scores](../../../results/research-refits.jsonl#L103) · [Replication](../../../results/research-replication.jsonl#L103) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
