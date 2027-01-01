# Does a learned event gate still help inside a short listening window?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Generative retrieval · `interactions.gr.session-tail`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

A listener changes playlists mid-session. Some songs are exploratory plays. Decide how much earlier listening to retain when predicting the next genre and artist. Predict one group token and one conditional slot from twelve events. Keep the 64-item catalog and use full-catalog scoring. Test limiting the history average to the last four plays and replacing equal weights with softmax scores learned from event embeddings.

**Data** · Simulated sessions. Two consecutive noisy preference regimes per user, with a late switch. Input protocol shared with `search.gr.session-turn`.

**Evaluation** · Fresh listeners with the same switch pattern.

**Objective** · NDCG@10 ↑. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Windowing excludes older preferences. The gate may then isolate exploratory plays or overfit a few highly weighted tracks.

Factor A switches on `last_window`. Factor B switches on `event_gate`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **NDCG@10 ↑**. Each of the 24 refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 2,184 | 0.165996 · 0.177401 | 0.171699 | 0.137619 – 0.173396 | 0.151012 |
| B | 2,209 | 0.291626 · 0.344186 | 0.317906 | 0.254743 – 0.3053 | 0.279183 |
| **A** ✓ | 2,184 | 0.765747 · 0.785934 | 0.775841 | 0.744443 – 0.777709 | 0.762421 |
| AB | 2,209 | 0.753654 · 0.773342 | 0.763498 | 0.727857 – 0.767741 | 0.751072 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.604142 on validation and +0.611409 on test. It won 24 of 24 pairs. The 95% paired interval is [+0.606723, +0.616095]. The required gains were 0.002 and 0.002, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.15855 | [-0.423188, +0.106088] | antagonism | No | -0.0123426 |
| First pack | -0.139519 | [-0.147377, -0.131662] | antagonism | Yes | -0.0113485 |
| Replication | -0.130806 | [-0.140119, -0.121493] | antagonism | Yes | -0.00828844 |

**Antagonism** on both packs. The additive forecast missed.

The practical boundaries are ±0.002 on the first pack and ±0.002 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.164547 and the selection averaged 0.732652. Signed gain was +0.568105 with a 95% paired interval of [+0.564206, +0.572004]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.gr.session-tail .grove/session-tail-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L112) · [Held-out scores](../../../results/research-refits.jsonl#L112) · [Replication](../../../results/research-replication.jsonl#L112) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
