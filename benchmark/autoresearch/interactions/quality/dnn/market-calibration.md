# Does centering recommendation scores change the benefit of rescaling them?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Neural ranking and ads · `interactions.dnn.market-calibration`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Two upstream recommenders score each product. Their offsets and scales vary with the request, and their outputs have different predictive strength. Choose a compact slate scorer. Score the same sixteen candidates with a shared neural network. Center each channel on its slate mean and independently divide it by its within-slate population standard deviation. Keep the same nonlinear head.

**Data** · Simulated choice data. Two noisy recommendation channels with market-dependent affine calibration. Input protocol shared with `transfer.dnn.slate-scale`.

**Evaluation** · Larger between-market differences in the scale of each signal.

**Objective** · NDCG@10 ↑. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Scale changes the relative weight of the two channels. Centering can prevent large request offsets from moving hidden units into saturation after division by a small spread.

Factor A switches on `center`. Factor B switches on `scale`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 97 | 0.683912 · 0.680675 | 0.682293 | 0.682136 · 0.677303 · 0.676807 | 0.678749 |
| B | 97 | 0.711456 · 0.707912 | 0.709684 | 0.746656 · 0.745996 · 0.741873 | 0.744841 |
| A | 97 | 0.684664 · 0.680157 | 0.682411 | 0.687343 · 0.680176 · 0.681345 | 0.682955 |
| **AB** ✓ | 97 | 0.71316 · 0.713347 | 0.713253 | 0.746781 · 0.742773 · 0.745273 | 0.744942 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0309602 on validation and +0.0661935 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.0611992, +0.0711878]. The required gains were 0.002 and 0.002, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.00345216 | [-0.0283174, +0.0352218] | synergy | No | +0.00356974 |
| Test | -0.00410463 | [-0.0106101, +0.00240082] | antagonism | No | +0.000101103 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.640199 and the selection averaged 0.709199. Signed gain was +0.0689999 with a 95% paired interval of [+0.0624851, +0.0755148]. **Confirmed with interval support**.

The replication contrast was -0.00512256 (antagonism). The interval does not resolve this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.dnn.market-calibration .grove/market-calibration-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L103) · [Held-out scores](../../../results/research-refits.jsonl#L103) · [Replication](../../../results/research-replication.jsonl#L103) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
