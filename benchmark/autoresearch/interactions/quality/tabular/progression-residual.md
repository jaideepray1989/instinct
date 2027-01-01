# Does a direct linear path complement a saturating progression model?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Tabular models · `interactions.tabular.progression-residual`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Predict standardized one-year progression from ten baseline measurements. No additional patient measurements are available. Replace ReLU with tanh(0.25x) and add a zero-initialized linear predictor from the original measurements to the network output.

**Data** · scikit-learn Diabetes, 442 patients, random 60/20/20 split. Train-only target z scores. Input protocol shared with `search.tabular.progression`.

**Evaluation** · Public test partition from the same collection. Each pack samples 90% of these held-out rows, rounded down, without replacement. Packs can overlap.

**Objective** · RMSE ↓. Each architecture trains for 24 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A bounded hidden layer can learn corrections around ordinary measurements. A shortcut may restore linear extrapolation lost in saturated units or amplify outliers.

Factor A switches on `tanh`. Factor B switches on `linear_skip`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **RMSE ↓**. Each of the 24 refits uses the same 80 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 289 | 0.778708 · 0.78786 | 0.783284 | 0.686649 – 0.762393 | 0.729829 |
| **B** ✓ | 300 | 0.782752 · 0.782013 | 0.782382 | 0.675182 – 0.734812 | 0.707155 |
| A | 289 | 0.829845 · 0.845901 | 0.837873 | 0.748875 – 0.835159 | 0.790612 |
| AB | 300 | 0.790451 · 0.798165 | 0.794308 | 0.680858 – 0.729526 | 0.706882 |

**Below confirmation criteria** · The locked model's signed gain over the starter was +0.00090152 on validation and +0.0226741 on test. It won 23 of 24 pairs. The 95% paired interval is [+0.016524, +0.0288243]. The required gains were 0.00783284 and 0.00729829, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | +0.0426638 | [+0.0328255, +0.0525022] | synergy | Yes | -0.0119255 |
| First pack | +0.0610557 | [+0.0555023, +0.066609] | synergy | Yes | +0.000272813 |
| Replication | +0.0497568 | [+0.0436388, +0.0558749] | synergy | Yes | -0.00161872 |

**Synergy** on both packs. The additive forecast missed.

The practical boundaries are ±0.00729829 on the first pack and ±0.00728335 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 80 examples. The starter averaged 0.728335 and the selection averaged 0.687102. Signed gain was +0.041233 with a 95% paired interval of [+0.0313058, +0.0511603]. **Below confirmation criteria**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.tabular.progression-residual .grove/progression-residual-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L128) · [Held-out scores](../../../results/research-refits.jsonl#L128) · [Replication](../../../results/research-replication.jsonl#L128) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
