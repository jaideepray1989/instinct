# Rank the next add-on in an equipment bundle

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Generative retrieval · `diagnosis.gr.probe-e0a810`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Rank 64 items in eight groups of eight styles from eight four-field records. The final record supplies the group context. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic gr information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · NDCG@10 ↑. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A shared hash conflates different pairs of bundle roles. A compensating change in one role cancels another modulo eight. Separate the accessory slot from the combined index. Compare the `fields` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **C** and locked the `fields` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch d · The intent tower discards variation within each product pair. |
| B | Branch a · Uncommon product IDs share an overflow bucket. |
| C | Branch c · A shared hash conflates different pairs of bundle roles. |
| D | Branch g · The neighborhood readout selects only the weakest neighbor. |
| E | Branch f · The account gate suppresses guest preferences. |
| F | Branch e · The basket tower cannot distinguish reversed purchase order. |
| G | Branch b · The session encoder retains only the opening event. |

Starter training loss at the first, middle and last updates

- Seed 209 · 4.17 · 2.11511 · 2.06491
- Seed 331 · 4.17491 · 2.07452 · 2.0574

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L14) of every registered adapter with the same training budget

| Adapter | Mean NDCG@10 ↑ | Colliding pairs |
|---|---:|---:|
| `standard` | 0.49665 | 256/256 |
| `multiplex` | 0.49402 | 256/256 |
| `fields` | 0.819069 | 0/256 |
| `recency` | 0.492755 | 256/256 |
| `session` | 0.502552 | 256/256 |
| `neighbors` | 0.497845 | 256/256 |
| `intent` | 0.494836 | 256/256 |
| `tail` | 0.494354 | 256/256 |

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 3,904 | 0.489525 · 0.503774 | 0.49665 | 0.490282 · 0.484424 · 0.504327 | 0.493011 |
| **Repair** ✓ | 3,904 | 0.815465 · 0.822673 | 0.819069 | 0.821232 · 0.821952 · 0.818348 | 0.820511 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.322419 on validation and +0.3275 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.297373, +0.357627]. The required gains were 0.002 and 0.002, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 0.489928 and the selection averaged 0.823154. Signed gain was +0.333226 with a 95% paired interval of [+0.31562, +0.350832]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.gr.probe-e0a810 .grove/probe-e0a810-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L14) · [Held-out scores](../../../results/research-refits.jsonl#L14) · [Replication](../../../results/research-replication.jsonl#L14) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
