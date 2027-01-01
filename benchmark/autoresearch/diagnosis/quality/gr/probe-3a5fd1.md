# Rank a pickup recommendation for a new visitor

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Generative retrieval · `diagnosis.gr.probe-3a5fd1`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Rank 64 items in eight groups of eight styles from eight four-field records. The final record supplies the group context. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic gr information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · NDCG@10 ↑. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The account gate suppresses guest preferences. A missing account ID masks the guest event. Pass preferences through for anonymous visitors. Compare the `multiplex` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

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

- Seed 209 · 4.18643 · 2.09299 · 2.07196
- Seed 331 · 4.17081 · 2.10794 · 2.14

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L11) of every registered adapter with the same training budget

| Adapter | Mean NDCG@10 ↑ | Colliding pairs |
|---|---:|---:|
| `standard` | 0.50253 | 256/256 |
| `intent` | 0.497609 | 256/256 |
| `tail` | 0.501331 | 256/256 |
| `neighbors` | 0.502713 | 256/256 |
| `multiplex` | 0.827719 | 0/256 |
| `session` | 0.500343 | 256/256 |
| `fields` | 0.49761 | 256/256 |
| `recency` | 0.504231 | 256/256 |

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 3,904 | 0.500678 · 0.504382 | 0.50253 | 0.507137 · 0.49249 · 0.510377 | 0.503335 |
| **Repair** ✓ | 3,904 | 0.831323 · 0.824115 | 0.827719 | 0.824115 · 0.815465 · 0.815825 | 0.818468 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.325189 on validation and +0.315134 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.293007, +0.33726]. The required gains were 0.002 and 0.002, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 0.493165 and the selection averaged 0.823995. Signed gain was +0.33083 with a 95% paired interval of [+0.310906, +0.350753]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.gr.probe-3a5fd1 .grove/probe-3a5fd1-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L11) · [Held-out scores](../../../results/research-refits.jsonl#L11) · [Replication](../../../results/research-replication.jsonl#L11) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
