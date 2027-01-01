# Rank an item after a short browsing session

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Generative retrieval · `diagnosis.gr.probe-32a4c3`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Rank 64 items in eight groups of eight styles from eight four-field records. The final record supplies the group context. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic gr information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · NDCG@10 ↑. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The intent tower discards variation within each product pair. Adjacent styles map to one coarse bucket. Restore the low bit of the style address. Compare the `intent` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **A** and locked the `intent` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch d · The intent tower discards variation within each product pair. |
| B | Branch e · The basket tower cannot distinguish reversed purchase order. |
| C | Branch f · The account gate suppresses guest preferences. |
| D | Branch a · Uncommon product IDs share an overflow bucket. |
| E | Branch b · The session encoder retains only the opening event. |
| F | Branch g · The neighborhood readout selects only the weakest neighbor. |
| G | Branch c · A shared hash conflates different pairs of bundle roles. |

Starter training loss at the first, middle and last updates

- Seed 209 · 4.16343 · 1.45041 · 1.43844
- Seed 331 · 4.16898 · 1.57232 · 1.45026

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L10) of every registered adapter with the same training budget

| Adapter | Mean NDCG@10 ↑ | Colliding pairs |
|---|---:|---:|
| `standard` | 0.649712 | 256/256 |
| `multiplex` | 0.648816 | 256/256 |
| `neighbors` | 0.656619 | 256/256 |
| `session` | 0.653048 | 256/256 |
| `recency` | 0.647093 | 256/256 |
| `intent` | 0.817627 | 0/256 |
| `tail` | 0.651974 | 256/256 |
| `fields` | 0.643124 | 256/256 |

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 3,904 | 0.659789 · 0.639634 | 0.649712 | 0.655029 · 0.651008 · 0.651131 | 0.652389 |
| **Repair** ✓ | 3,904 | 0.825557 · 0.809698 | 0.817627 | 0.834207 · 0.833486 · 0.821592 | 0.829762 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.167916 on validation and +0.177372 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.161948, +0.192796]. The required gains were 0.002 and 0.002, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 0.648371 and the selection averaged 0.818348. Signed gain was +0.169977 with a 95% paired interval of [+0.161171, +0.178783]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.gr.probe-32a4c3 .grove/probe-32a4c3-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L10) · [Held-out scores](../../../results/research-refits.jsonl#L10) · [Replication](../../../results/research-replication.jsonl#L10) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
