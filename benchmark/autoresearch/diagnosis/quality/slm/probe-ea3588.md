# Decode a consensus symbol from replicated packets

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Small language models · `diagnosis.slm.probe-ea3588`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Predict one of eight next symbols from eight consecutive four-token records. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic slm information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · Log loss ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Max pooling over packet indicators discards repetition. Changing a three-to-one vote to one-to-three leaves support intact. Pool token frequencies. Compare the `frequency` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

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

- Seed 209 · 2.09263 · 0.695947 · 0.762404
- Seed 331 · 2.08544 · 0.770414 · 0.721838

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L29) of every registered adapter with the same training budget

| Adapter | Mean Log loss ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 0.719235 | 256/256 |
| `routing` | 0.719216 | 256/256 |
| `positions` | 0.719478 | 256/256 |
| `frequency` | 0.0147372 | 0/256 |
| `context` | 0.718445 | 256/256 |
| `vocabulary` | 0.720467 | 256/256 |
| `mask` | 0.718332 | 256/256 |
| `stride` | 0.717851 | 256/256 |
| `phase` | 0.71915 | 256/256 |

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 3,512 | 0.72541 · 0.713061 | 0.719235 | 0.711615 · 0.715144 · 0.714566 | 0.713775 |
| **Repair** ✓ | 3,512 | 0.0160459 · 0.0134285 | 0.0147372 | 0.0138772 · 0.0144719 · 0.0142896 | 0.0142129 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.704498 on validation and +0.699562 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.695607, +0.703517]. The required gains were 0.00719235 and 0.00713775, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 0.711444 and the selection averaged 0.0110948. Signed gain was +0.70035 with a 95% paired interval of [+0.671456, +0.729243]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.slm.probe-ea3588 .grove/probe-ea3588-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L29) · [Held-out scores](../../../results/research-refits.jsonl#L29) · [Replication](../../../results/research-replication.jsonl#L29) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
