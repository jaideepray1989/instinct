# Recover the trailer token of a framed message

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Small language models · `diagnosis.slm.probe-06ad32`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Predict one of eight next symbols from eight consecutive four-token records. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic slm information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · Log loss ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Averaging the header erases token order. Swapping the opening and closing symbols preserves a token histogram. Read the opening slot before the sequence reduction. Compare the `positions` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

The operator supplied the known diagnosis **C** and locked the `positions` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch e · Max pooling over packet indicators discards repetition. |
| B | Branch g · A high-ID sentinel always wins the dispatch reduction. |
| C | Branch a · Averaging the header erases token order. |
| D | Branch f · A valid command separator is interpreted as padding. |
| E | Branch h · Folding equal phase positions loses the cycle number. |
| F | Branch d · The page encoder decimates the final token of a block. |
| G | Branch c · The instruction embedding aliases two vocabulary banks. |
| H | Branch b · The call stack readout drops distant context. |

Starter training loss at the first, middle and last updates

- Seed 209 · 2.09143 · 1.47726 · 1.23108
- Seed 331 · 2.07735 · 1.44283 · 1.17075

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L22) of every registered adapter with the same training budget

| Adapter | Mean Log loss ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.33318 | 256/256 |
| `positions` | 0.00240786 | 0/256 |
| `routing` | 1.34908 | 256/256 |
| `stride` | 1.32468 | 256/256 |
| `mask` | 1.33661 | 256/256 |
| `phase` | 1.33185 | 256/256 |
| `context` | 1.33453 | 256/256 |
| `vocabulary` | 1.35285 | 256/256 |
| `frequency` | 1.32804 | 256/256 |

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 3,512 | 1.34663 · 1.31974 | 1.33318 | 1.29333 · 1.27534 · 1.29555 | 1.28807 |
| **Repair** ✓ | 3,512 | 0.00254518 · 0.00227055 | 0.00240786 | 0.00256069 · 0.00230603 · 0.00229407 | 0.00238693 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +1.33078 on validation and +1.28569 on test. It won 3 of 3 pairs. The 95% paired interval is [+1.2583, +1.31307]. The required gains were 0.0133318 and 0.0128807, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.31939 and the selection averaged 0.00235867. Signed gain was +1.31703 with a 95% paired interval of [+1.27726, +1.35681]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.slm.probe-06ad32 .grove/probe-06ad32-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L22) · [Held-out scores](../../../results/research-refits.jsonl#L22) · [Replication](../../../results/research-replication.jsonl#L22) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
