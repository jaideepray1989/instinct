# Predict the destination token for a queued message

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Small language models · `diagnosis.slm.probe-73ada8`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Predict one of eight next symbols from eight consecutive four-token records. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic slm information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · Log loss ↓. Each architecture trains for 224 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A high-ID sentinel always wins the dispatch reduction. The largest token index is constant when the sentinel is present. Read the dispatch slot directly. Compare the `routing` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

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

- Seed 209 · 2.1325 · 2.04076 · 2.07342
- Seed 331 · 2.09126 · 2.05294 · 2.11144

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L24) of every registered adapter with the same training budget

| Adapter | Mean Log loss ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 2.13028 | 256/256 |
| `context` | 2.13764 | 256/256 |
| `mask` | 2.14378 | 256/256 |
| `frequency` | 2.14224 | 256/256 |
| `routing` | 0.0401221 | 0/256 |
| `phase` | 2.14128 | 256/256 |
| `vocabulary` | 2.15126 | 256/256 |
| `positions` | 2.12215 | 256/256 |
| `stride` | 2.14049 | 256/256 |

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 3,512 | 2.12224 · 2.13832 | 2.13028 | 2.10622 · 2.11887 · 2.12199 | 2.11569 |
| **Repair** ✓ | 3,512 | 0.0237814 · 0.0564629 | 0.0401221 | 0.0455743 · 0.0220145 · 0.134802 | 0.0674635 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +2.09016 on validation and +2.04823 on test. It won 3 of 3 pairs. The 95% paired interval is [+1.90942, +2.18704]. The required gains were 0.0213028 and 0.0211569, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 2.12828 and the selection averaged 0.0200753. Signed gain was +2.10821 with a 95% paired interval of [+2.07685, +2.13957]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.slm.probe-73ada8 .grove/probe-73ada8-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L24) · [Held-out scores](../../../results/research-refits.jsonl#L24) · [Replication](../../../results/research-replication.jsonl#L24) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
