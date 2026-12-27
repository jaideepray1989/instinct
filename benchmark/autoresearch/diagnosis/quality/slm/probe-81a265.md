# Complete a nested call with its return code

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Small language models · `diagnosis.slm.probe-81a265`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Predict one of eight next symbols from eight consecutive four-token records. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic slm information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · Log loss ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The call stack readout drops distant context. The most recent call token is identical across twins. Extend the window back to the original call site. Compare the `context` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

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

- Seed 209 · 2.09486 · 2.01394 · 2.1166
- Seed 331 · 2.0913 · 2.02452 · 2.06122

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L25) of every registered adapter with the same training budget

| Adapter | Mean Log loss ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 2.12897 | 256/256 |
| `vocabulary` | 2.13876 | 256/256 |
| `stride` | 2.12002 | 256/256 |
| `routing` | 2.12996 | 256/256 |
| `phase` | 2.12806 | 256/256 |
| `context` | 0.00253616 | 0/256 |
| `frequency` | 2.13284 | 256/256 |
| `mask` | 2.13335 | 256/256 |
| `positions` | 2.13108 | 256/256 |

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 3,512 | 2.12431 · 2.13363 | 2.12897 | 2.10178 · 2.11908 · 2.12748 | 2.11612 |
| **Repair** ✓ | 3,512 | 0.00260755 · 0.00246477 | 0.00253616 | 0.0024034 · 0.00263657 · 0.00230966 | 0.00244988 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +2.12643 on validation and +2.11367 on test. It won 3 of 3 pairs. The 95% paired interval is [+2.08108, +2.14626]. The required gains were 0.0212897 and 0.0211612, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 2.11932 and the selection averaged 0.00258888. Signed gain was +2.11673 with a 95% paired interval of [+2.08947, +2.144]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.slm.probe-81a265 .grove/probe-81a265-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L25) · [Held-out scores](../../../results/research-refits.jsonl#L25) · [Replication](../../../results/research-replication.jsonl#L25) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
