# Complete a nested call with its return code

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Small language models · `diagnosis.slm.probe-81a265`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Predict one of eight next symbols from eight consecutive four-token records. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic slm information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · Log loss ↓. Each architecture trains for 224 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The call stack readout drops distant context. The most recent call token is identical across twins. Extend the window back to the original call site. Compare the `context` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **D** and locked the `context` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch g · A high-ID sentinel always wins the dispatch reduction. |
| B | Branch a · Averaging the header erases token order. |
| C | Branch h · Folding equal phase positions loses the cycle number. |
| D | Branch b · The call stack readout drops distant context. |
| E | Branch f · A valid command separator is interpreted as padding. |
| F | Branch e · Max pooling over packet indicators discards repetition. |
| G | Branch d · The page encoder decimates the final token of a block. |
| H | Branch c · The instruction embedding aliases two vocabulary banks. |

Starter training loss at the first, middle and last updates

- Seed 209 · 2.09764 · 2.05707 · 1.98845
- Seed 331 · 2.08618 · 2.08528 · 2.07343

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L25) of every registered adapter with the same training budget

| Adapter | Mean Log loss ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 2.12774 | 256/256 |
| `vocabulary` | 2.1435 | 256/256 |
| `stride` | 2.15412 | 256/256 |
| `routing` | 2.13982 | 256/256 |
| `phase` | 2.13396 | 256/256 |
| `context` | 0.221654 | 0/256 |
| `frequency` | 2.12958 | 256/256 |
| `mask` | 2.14268 | 256/256 |
| `positions` | 2.12925 | 256/256 |

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 3,512 | 2.12881 · 2.12668 | 2.12774 | 2.14488 · 2.12133 · 2.12821 | 2.13147 |
| **Repair** ✓ | 3,512 | 0.109379 · 0.333928 | 0.221654 | 0.33162 · 0.562641 · 0.234648 | 0.376303 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +1.90609 on validation and +1.75517 on test. It won 3 of 3 pairs. The 95% paired interval is [+1.32086, +2.18948]. The required gains were 0.0212774 and 0.0213147, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 2.12413 and the selection averaged 0.272981. Signed gain was +1.85115 with a 95% paired interval of [+1.27657, +2.42573]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.slm.probe-81a265 .grove/probe-81a265-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L25) · [Held-out scores](../../../results/research-refits.jsonl#L25) · [Replication](../../../results/research-replication.jsonl#L25) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
