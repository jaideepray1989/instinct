# Rank the next refill in a household catalog

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Generative retrieval · `diagnosis.gr.probe-88695a`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Rank 64 items in eight groups of eight styles from eight four-field records. The final record supplies the group context. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic gr information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · NDCG@10 ↑. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Uncommon product IDs share an overflow bucket. Products 8 through 15 collapse to the same ID. Allocate distinct local slots within that bank. Compare the `tail` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **E** and locked the `tail` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch f · The account gate suppresses guest preferences. |
| B | Branch e · The basket tower cannot distinguish reversed purchase order. |
| C | Branch g · The neighborhood readout selects only the weakest neighbor. |
| D | Branch b · The session encoder retains only the opening event. |
| E | Branch a · Uncommon product IDs share an overflow bucket. |
| F | Branch d · The intent tower discards variation within each product pair. |
| G | Branch c · A shared hash conflates different pairs of bundle roles. |

Starter training loss at the first, middle and last updates

- Seed 209 · 4.19327 · 2.15132 · 2.02558
- Seed 331 · 4.18153 · 2.12101 · 2.05356

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L12) of every registered adapter with the same training budget

| Adapter | Mean NDCG@10 ↑ | Colliding pairs |
|---|---:|---:|
| `standard` | 0.501246 | 256/256 |
| `fields` | 0.499515 | 256/256 |
| `session` | 0.493605 | 256/256 |
| `intent` | 0.499225 | 256/256 |
| `multiplex` | 0.498458 | 256/256 |
| `recency` | 0.50328 | 256/256 |
| `neighbors` | 0.499781 | 256/256 |
| `tail` | 0.817267 | 0/256 |

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 3,904 | 0.488473 · 0.514019 | 0.501246 | 0.494267 · 0.498551 · 0.493047 | 0.495288 |
| **Repair** ✓ | 3,904 | 0.814023 · 0.820511 | 0.817267 | 0.841055 · 0.81979 · 0.829882 | 0.830242 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.316021 on validation and +0.334954 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.302963, +0.366944]. The required gains were 0.002 and 0.002, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 0.507209 and the selection averaged 0.826518. Signed gain was +0.319309 with a 95% paired interval of [+0.309201, +0.329417]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.gr.probe-88695a .grove/probe-88695a-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L12) · [Held-out scores](../../../results/research-refits.jsonl#L12) · [Replication](../../../results/research-replication.jsonl#L12) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
