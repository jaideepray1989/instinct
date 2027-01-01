# Rank a returning shopper's next item

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Generative retrieval · `diagnosis.gr.probe-24eae9`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Rank 64 items in eight groups of eight styles from eight four-field records. The final record supplies the group context. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic gr information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · NDCG@10 ↑. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The session encoder retains only the opening event. A late event can change without changing the first item. Expose the third event to the ranker. Compare the `session` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **D** and locked the `session` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch f · The account gate suppresses guest preferences. |
| B | Branch g · The neighborhood readout selects only the weakest neighbor. |
| C | Branch d · The intent tower discards variation within each product pair. |
| D | Branch b · The session encoder retains only the opening event. |
| E | Branch a · Uncommon product IDs share an overflow bucket. |
| F | Branch c · A shared hash conflates different pairs of bundle roles. |
| G | Branch e · The basket tower cannot distinguish reversed purchase order. |

Starter training loss at the first, middle and last updates

- Seed 209 · 4.15933 · 2.14688 · 2.06908
- Seed 331 · 4.1862 · 2.03032 · 2.07972

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L9) of every registered adapter with the same training budget

| Adapter | Mean NDCG@10 ↑ | Colliding pairs |
|---|---:|---:|
| `standard` | 0.493368 | 256/256 |
| `session` | 0.815104 | 0/256 |
| `multiplex` | 0.496328 | 256/256 |
| `tail` | 0.488954 | 256/256 |
| `fields` | 0.4979 | 256/256 |
| `intent` | 0.491672 | 256/256 |
| `neighbors` | 0.500023 | 256/256 |
| `recency` | 0.496936 | 256/256 |

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 3,904 | 0.497979 · 0.488757 | 0.493368 | 0.494805 · 0.488107 · 0.498396 | 0.493769 |
| **Repair** ✓ | 3,904 | 0.816186 · 0.814023 | 0.815104 | 0.815825 · 0.831323 · 0.820511 | 0.822553 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.321737 on validation and +0.328784 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.297704, +0.359864]. The required gains were 0.002 and 0.002, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 0.49439 and the selection averaged 0.822914. Signed gain was +0.328523 with a 95% paired interval of [+0.310208, +0.346838]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.gr.probe-24eae9 .grove/probe-24eae9-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L9) · [Held-out scores](../../../results/research-refits.jsonl#L9) · [Replication](../../../results/research-replication.jsonl#L9) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
