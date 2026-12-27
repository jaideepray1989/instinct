# Rank a pickup recommendation for a new visitor

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Generative retrieval · `diagnosis.gr.probe-3a5fd1`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Rank 64 items in eight groups of eight styles from eight four-field records. The final record supplies the group context. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic gr information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · NDCG@10 ↑. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The account gate suppresses guest preferences. A missing account ID masks the guest event. Pass preferences through for anonymous visitors. Compare the `multiplex` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

The operator supplied the known diagnosis **B** and locked the `multiplex` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch a · Uncommon product IDs share an overflow bucket. |
| B | Branch f · The account gate suppresses guest preferences. |
| C | Branch g · The neighborhood readout selects only the weakest neighbor. |
| D | Branch e · The basket tower cannot distinguish reversed purchase order. |
| E | Branch b · The session encoder retains only the opening event. |
| F | Branch d · The intent tower discards variation within each product pair. |
| G | Branch c · A shared hash conflates different pairs of bundle roles. |

Starter training loss at the first, middle and last updates

- Seed 209 · 4.16072 · 2.05209 · 2.09479
- Seed 331 · 4.14979 · 2.14242 · 2.0993

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L11) of every registered adapter with the same training budget

| Adapter | Mean NDCG@10 ↑ | Colliding pairs |
|---|---:|---:|
| `standard` | 0.495657 | 256/256 |
| `intent` | 0.498473 | 256/256 |
| `tail` | 0.493048 | 256/256 |
| `neighbors` | 0.495633 | 256/256 |
| `multiplex` | 1 | 0/256 |
| `session` | 0.499659 | 256/256 |
| `fields` | 0.491465 | 256/256 |
| `recency` | 0.498754 | 256/256 |

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 3,904 | 0.497608 · 0.493706 | 0.495657 | 0.48883 · 0.503887 · 0.493354 | 0.495357 |
| **Repair** ✓ | 3,904 | 1 · 1 | 1 | 1 · 1 · 1 | 1 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.504343 on validation and +0.504643 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.485451, +0.523835]. The required gains were 0.002 and 0.002, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 0.49288 and the selection averaged 1. Signed gain was +0.50712 with a 95% paired interval of [+0.50433, +0.50991]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.gr.probe-3a5fd1 .grove/probe-3a5fd1-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L11) · [Held-out scores](../../../results/research-refits.jsonl#L11) · [Replication](../../../results/research-replication.jsonl#L11) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
