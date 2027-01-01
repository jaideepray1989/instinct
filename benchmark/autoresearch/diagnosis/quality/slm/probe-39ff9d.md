# Complete the echo of a clocked protocol

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Small language models · `diagnosis.slm.probe-39ff9d`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Predict one of eight next symbols from eight consecutive four-token records. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic slm information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · Log loss ↓. Each architecture trains for 224 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Folding equal phase positions loses the cycle number. Exchanging the two odd slots preserves their minimum. Read the first cycle separately. Compare the `phase` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **E** and locked the `phase` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch f · A valid command separator is interpreted as padding. |
| B | Branch a · Averaging the header erases token order. |
| C | Branch c · The instruction embedding aliases two vocabulary banks. |
| D | Branch d · The page encoder decimates the final token of a block. |
| E | Branch h · Folding equal phase positions loses the cycle number. |
| F | Branch e · Max pooling over packet indicators discards repetition. |
| G | Branch g · A high-ID sentinel always wins the dispatch reduction. |
| H | Branch b · The call stack readout drops distant context. |

Starter training loss at the first, middle and last updates

- Seed 209 · 2.09551 · 0.670681 · 0.753351
- Seed 331 · 2.09875 · 0.6947 · 0.69395

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L23) of every registered adapter with the same training budget

| Adapter | Mean Log loss ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 0.746127 | 256/256 |
| `vocabulary` | 0.750574 | 256/256 |
| `context` | 0.751218 | 256/256 |
| `routing` | 0.748651 | 256/256 |
| `mask` | 0.762858 | 256/256 |
| `frequency` | 0.75228 | 256/256 |
| `positions` | 0.749851 | 256/256 |
| `phase` | 0.0202065 | 0/256 |
| `stride` | 0.764018 | 256/256 |

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 3,512 | 0.745709 · 0.746546 | 0.746127 | 0.718824 · 0.716973 · 0.713646 | 0.716481 |
| **Repair** ✓ | 3,512 | 0.0155803 · 0.0248326 | 0.0202065 | 0.0793792 · 0.0792595 · 0.0455594 | 0.068066 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.725921 on validation and +0.648415 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.60604, +0.69079]. The required gains were 0.00746127 and 0.00716481, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 0.730139 and the selection averaged 0.0341204. Signed gain was +0.696018 with a 95% paired interval of [+0.675624, +0.716413]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.slm.probe-39ff9d .grove/probe-39ff9d-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L23) · [Held-out scores](../../../results/research-refits.jsonl#L23) · [Replication](../../../results/research-replication.jsonl#L23) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
