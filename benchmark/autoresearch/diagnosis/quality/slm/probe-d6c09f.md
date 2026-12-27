# Infer the next instruction in a compact program

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Small language models · `diagnosis.slm.probe-d6c09f`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Predict one of eight next symbols from eight consecutive four-token records. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic slm information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · Log loss ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The instruction embedding aliases two vocabulary banks. IDs four apart share an address. Use separate embedding addresses for all eight opcodes. Compare the `vocabulary` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

The operator supplied the known diagnosis **H** and locked the `vocabulary` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch f · A valid command separator is interpreted as padding. |
| B | Branch a · Averaging the header erases token order. |
| C | Branch d · The page encoder decimates the final token of a block. |
| D | Branch b · The call stack readout drops distant context. |
| E | Branch e · Max pooling over packet indicators discards repetition. |
| F | Branch g · A high-ID sentinel always wins the dispatch reduction. |
| G | Branch h · Folding equal phase positions loses the cycle number. |
| H | Branch c · The instruction embedding aliases two vocabulary banks. |

Starter training loss at the first, middle and last updates

- Seed 209 · 2.07984 · 0.706808 · 0.686784
- Seed 331 · 2.07781 · 0.823946 · 0.720006

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L26) of every registered adapter with the same training budget

| Adapter | Mean Log loss ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 0.721385 | 256/256 |
| `phase` | 0.723538 | 256/256 |
| `frequency` | 0.723282 | 256/256 |
| `context` | 0.723456 | 256/256 |
| `mask` | 0.724787 | 256/256 |
| `positions` | 0.723498 | 256/256 |
| `routing` | 0.723697 | 256/256 |
| `stride` | 0.722475 | 256/256 |
| `vocabulary` | 0.00252956 | 0/256 |

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 3,512 | 0.720457 · 0.722314 | 0.721385 | 0.70821 · 0.739971 · 0.709295 | 0.719159 |
| **Repair** ✓ | 3,512 | 0.00256897 · 0.00249015 | 0.00252956 | 0.00243984 · 0.00244502 · 0.00256268 | 0.00248252 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.718856 on validation and +0.716676 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.671806, +0.761547]. The required gains were 0.00721385 and 0.00719159, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 0.719309 and the selection averaged 0.0024462. Signed gain was +0.716862 with a 95% paired interval of [+0.706287, +0.727438]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.slm.probe-d6c09f .grove/probe-d6c09f-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L26) · [Held-out scores](../../../results/research-refits.jsonl#L26) · [Replication](../../../results/research-replication.jsonl#L26) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
