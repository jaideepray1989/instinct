# Predict the destination token for a queued message

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Small language models · `diagnosis.slm.probe-73ada8`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Predict one of eight next symbols from eight consecutive four-token records. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic slm information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · Log loss ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A high-ID sentinel always wins the dispatch reduction. The largest token index is constant when the sentinel is present. Read the dispatch slot directly. Compare the `routing` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

The operator supplied the known diagnosis **A** and locked the `routing` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch g · A high-ID sentinel always wins the dispatch reduction. |
| B | Branch f · A valid command separator is interpreted as padding. |
| C | Branch d · The page encoder decimates the final token of a block. |
| D | Branch h · Folding equal phase positions loses the cycle number. |
| E | Branch c · The instruction embedding aliases two vocabulary banks. |
| F | Branch e · Max pooling over packet indicators discards repetition. |
| G | Branch b · The call stack readout drops distant context. |
| H | Branch a · Averaging the header erases token order. |

Starter training loss at the first, middle and last updates

- Seed 209 · 2.05532 · 2.04833 · 2.09763
- Seed 331 · 2.08953 · 2.0503 · 2.03205

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L24) of every registered adapter with the same training budget

| Adapter | Mean Log loss ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 2.12282 | 256/256 |
| `context` | 2.12454 | 256/256 |
| `mask` | 2.12623 | 256/256 |
| `frequency` | 2.12453 | 256/256 |
| `routing` | 0.0025708 | 0/256 |
| `phase` | 2.1194 | 256/256 |
| `vocabulary` | 2.13218 | 256/256 |
| `positions` | 2.12978 | 256/256 |
| `stride` | 2.11453 | 256/256 |

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 3,512 | 2.11616 · 2.12948 | 2.12282 | 2.09129 · 2.10828 · 2.10259 | 2.10072 |
| **Repair** ✓ | 3,512 | 0.00278694 · 0.00235466 | 0.0025708 | 0.00247938 · 0.00231041 · 0.00262642 | 0.00247207 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +2.12025 on validation and +2.09825 on test. It won 3 of 3 pairs. The 95% paired interval is [+2.07662, +2.11987]. The required gains were 0.0212282 and 0.0210072, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 2.11145 and the selection averaged 0.0025222. Signed gain was +2.10893 with a 95% paired interval of [+2.07717, +2.14069]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.slm.probe-73ada8 .grove/probe-73ada8-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L24) · [Held-out scores](../../../results/research-refits.jsonl#L24) · [Replication](../../../results/research-replication.jsonl#L24) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
