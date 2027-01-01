# Decode a consensus symbol from replicated packets

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Small language models · `diagnosis.slm.probe-ea3588`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Predict one of eight next symbols from eight consecutive four-token records. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic slm information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · Log loss ↓. Each architecture trains for 224 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Max pooling over packet indicators discards repetition. Changing a three-to-one vote to one-to-three leaves support intact. Pool token frequencies. Compare the `frequency` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **B** and locked the `frequency` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch f · A valid command separator is interpreted as padding. |
| B | Branch e · Max pooling over packet indicators discards repetition. |
| C | Branch h · Folding equal phase positions loses the cycle number. |
| D | Branch d · The page encoder decimates the final token of a block. |
| E | Branch g · A high-ID sentinel always wins the dispatch reduction. |
| F | Branch c · The instruction embedding aliases two vocabulary banks. |
| G | Branch a · Averaging the header erases token order. |
| H | Branch b · The call stack readout drops distant context. |

Starter training loss at the first, middle and last updates

- Seed 209 · 2.10659 · 0.830382 · 0.731034
- Seed 331 · 2.08874 · 0.785651 · 0.709916

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L29) of every registered adapter with the same training budget

| Adapter | Mean Log loss ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 0.732565 | 256/256 |
| `routing` | 0.734004 | 256/256 |
| `positions` | 0.737513 | 256/256 |
| `frequency` | 0.116359 | 0/256 |
| `context` | 0.761337 | 256/256 |
| `vocabulary` | 0.736381 | 256/256 |
| `mask` | 0.736981 | 256/256 |
| `stride` | 0.742806 | 256/256 |
| `phase` | 0.735413 | 256/256 |

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 3,512 | 0.735316 · 0.729813 | 0.732565 | 0.728 · 0.715518 · 0.734727 | 0.726082 |
| **Repair** ✓ | 3,512 | 0.0572353 · 0.175482 | 0.116359 | 0.0575331 · 0.086465 · 0.0480791 | 0.0640257 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.616206 on validation and +0.662056 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.588266, +0.735847]. The required gains were 0.00732565 and 0.00726082, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 0.740251 and the selection averaged 0.0500519. Signed gain was +0.690199 with a 95% paired interval of [+0.669088, +0.711309]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.slm.probe-ea3588 .grove/probe-ea3588-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L29) · [Held-out scores](../../../results/research-refits.jsonl#L29) · [Replication](../../../results/research-replication.jsonl#L29) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
