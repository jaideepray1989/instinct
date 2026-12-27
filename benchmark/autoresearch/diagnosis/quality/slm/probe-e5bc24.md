# Choose the continuation of a paged document

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Small language models · `diagnosis.slm.probe-e5bc24`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Predict one of eight next symbols from eight consecutive four-token records. Each example has a shuffled twin with a different target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic slm information-loss experiment with paired interventions and a fixed-size neural readout.

**Evaluation** · Independent draws of shuffled pairs under the same intervention, with fresh nuisance variables.

**Objective** · Log loss ↓. Each architecture trains for 96 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The page encoder decimates the final token of a block. The last two slots need not agree. Align the decimation endpoint to the end of the page. Compare the `stride` adapter with the same head and optimizer. The other adapters preserve the colliding representations.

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

- Seed 209 · 2.09119 · 2.03096 · 2.02572
- Seed 331 · 2.0859 · 2.10039 · 2.03616

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L28) of every registered adapter with the same training budget

| Adapter | Mean Log loss ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 2.12825 | 256/256 |
| `mask` | 2.13405 | 256/256 |
| `frequency` | 2.12799 | 256/256 |
| `routing` | 2.1363 | 256/256 |
| `phase` | 2.13787 | 256/256 |
| `context` | 2.11751 | 256/256 |
| `stride` | 0.00240211 | 0/256 |
| `vocabulary` | 2.12806 | 256/256 |
| `positions` | 2.13006 | 256/256 |

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 3,512 | 2.12742 · 2.12908 | 2.12825 | 2.10353 · 2.11401 · 2.10698 | 2.10817 |
| **Repair** ✓ | 3,512 | 0.00232873 · 0.00247549 | 0.00240211 | 0.00252135 · 0.00239344 · 0.00275896 | 0.00255791 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +2.12585 on validation and +2.10562 on test. It won 3 of 3 pairs. The 95% paired interval is [+2.0921, +2.11913]. The required gains were 0.0212825 and 0.0210817, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 2.09823 and the selection averaged 0.00255703. Signed gain was +2.09568 with a 95% paired interval of [+2.07867, +2.11268]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.slm.probe-e5bc24 .grove/probe-e5bc24-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L28) · [Held-out scores](../../../results/research-refits.jsonl#L28) · [Replication](../../../results/research-replication.jsonl#L28) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
