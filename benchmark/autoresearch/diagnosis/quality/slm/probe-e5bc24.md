# Choose the continuation of a paged document

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Small language models · `diagnosis.slm.probe-e5bc24`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Predict one of eight next symbols from eight consecutive four-token records. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic slm information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · Log loss ↓. Each architecture trains for 224 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The page encoder decimates the final token of a block. The last two slots need not agree. Align the decimation endpoint to the end of the page. Compare the `stride` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **F** and locked the `stride` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch f · A valid command separator is interpreted as padding. |
| B | Branch g · A high-ID sentinel always wins the dispatch reduction. |
| C | Branch e · Max pooling over packet indicators discards repetition. |
| D | Branch h · Folding equal phase positions loses the cycle number. |
| E | Branch c · The instruction embedding aliases two vocabulary banks. |
| F | Branch d · The page encoder decimates the final token of a block. |
| G | Branch b · The call stack readout drops distant context. |
| H | Branch a · Averaging the header erases token order. |

Starter training loss at the first, middle and last updates

- Seed 209 · 2.07456 · 2.02738 · 2.03622
- Seed 331 · 2.09512 · 2.11017 · 2.09329

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L28) of every registered adapter with the same training budget

| Adapter | Mean Log loss ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 2.13472 | 256/256 |
| `mask` | 2.16485 | 256/256 |
| `frequency` | 2.14483 | 256/256 |
| `routing` | 2.14751 | 256/256 |
| `phase` | 2.14514 | 256/256 |
| `context` | 2.15413 | 256/256 |
| `stride` | 0.541788 | 0/256 |
| `vocabulary` | 2.1406 | 256/256 |
| `positions` | 2.13767 | 256/256 |

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 3,512 | 2.14157 · 2.12786 | 2.13472 | 2.13997 · 2.13002 · 2.11887 | 2.12962 |
| **Repair** ✓ | 3,512 | 0.571272 · 0.512305 | 0.541788 | 0.362887 · 0.353565 · 0.467472 | 0.394641 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +1.59293 on validation and +1.73498 on test. It won 3 of 3 pairs. The 95% paired interval is [+1.55518, +1.91478]. The required gains were 0.0213472 and 0.0212962, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 2.16075 and the selection averaged 0.155361. Signed gain was +2.00539 with a 95% paired interval of [+1.92308, +2.0877]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.slm.probe-e5bc24 .grove/probe-e5bc24-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L28) · [Held-out scores](../../../results/research-refits.jsonl#L28) · [Replication](../../../results/research-replication.jsonl#L28) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
