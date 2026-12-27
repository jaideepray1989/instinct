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

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 2,184 | 0.165996 · 0.177401 | 0.171699 | 0.162033 · 0.14911 · 0.138295 | 0.149813 |
| B | 2,209 | 0.291626 · 0.344186 | 0.317906 | 0.296296 · 0.261107 · 0.261007 | 0.272804 |
| **A** ✓ | 2,184 | 0.765747 · 0.785934 | 0.775841 | 0.762579 · 0.758289 · 0.755175 | 0.758681 |
| AB | 2,209 | 0.753654 · 0.773342 | 0.763498 | 0.750984 · 0.738882 · 0.741627 | 0.743831 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.604142 on validation and +0.608868 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.588569, +0.629168]. The required gains were 0.002 and 0.002, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.15855 | [-0.423188, +0.106088] | antagonism | No | -0.0123426 |
| Test | -0.137841 | [-0.156112, -0.11957] | antagonism | Yes | -0.0148499 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.159424 and the selection averaged 0.752204. Signed gain was +0.59278 with a 95% paired interval of [+0.547527, +0.638032]. **Confirmed with interval support**.

The replication contrast was -0.121466 (antagonism). The interval supports this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.gr.session-tail .grove/session-tail-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L112) · [Held-out scores](../../../results/research-refits.jsonl#L112) · [Replication](../../../results/research-replication.jsonl#L112) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
