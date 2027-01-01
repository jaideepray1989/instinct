# Rank the follow-on item after a mixed basket

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Generative retrieval · `diagnosis.gr.probe-dba6f1`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Rank 64 items in eight groups of eight styles from eight four-field records. The final record supplies the group context. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic gr information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · NDCG@10 ↑. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The basket tower cannot distinguish reversed purchase order. Swapping the first and last item leaves the average unchanged. Encode the last event explicitly. Compare the `recency` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **G** and locked the `recency` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch b · The session encoder retains only the opening event. |
| B | Branch g · The neighborhood readout selects only the weakest neighbor. |
| C | Branch d · The intent tower discards variation within each product pair. |
| D | Branch c · A shared hash conflates different pairs of bundle roles. |
| E | Branch f · The account gate suppresses guest preferences. |
| F | Branch a · Uncommon product IDs share an overflow bucket. |
| G | Branch e · The basket tower cannot distinguish reversed purchase order. |

Starter training loss at the first, middle and last updates

- Seed 209 · 4.16033 · 1.82083 · 1.66789
- Seed 331 · 4.17001 · 1.82504 · 1.38444

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L13) of every registered adapter with the same training budget

| Adapter | Mean NDCG@10 ↑ | Colliding pairs |
|---|---:|---:|
| `standard` | 0.692742 | 256/256 |
| `session` | 0.694344 | 256/256 |
| `fields` | 0.689296 | 256/256 |
| `recency` | 0.825196 | 0/256 |
| `neighbors` | 0.68771 | 256/256 |
| `tail` | 0.69574 | 256/256 |
| `multiplex` | 0.691279 | 256/256 |
| `intent` | 0.687555 | 256/256 |

## Measurements

Scores use **NDCG@10 ↑**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 3,904 | 0.694952 · 0.690533 | 0.692742 | 0.692283 · 0.671175 · 0.683943 | 0.682467 |
| **Repair** ✓ | 3,904 | 0.826277 · 0.824115 | 0.825196 | 0.818348 · 0.818348 · 0.815465 | 0.817387 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.132454 on validation and +0.13492 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.107703, +0.162137]. The required gains were 0.002 and 0.002, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 0.676924 and the selection averaged 0.816907. Signed gain was +0.139983 with a 95% paired interval of [+0.122186, +0.157779]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.gr.probe-dba6f1 .grove/probe-dba6f1-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L13) · [Held-out scores](../../../results/research-refits.jsonl#L13) · [Replication](../../../results/research-replication.jsonl#L13) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
