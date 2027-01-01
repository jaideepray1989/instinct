# Predict the argument token of a command

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Small language models · `diagnosis.slm.probe-df8c84`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Predict one of eight next symbols from eight consecutive four-token records. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic slm information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · Log loss ↓. Each architecture trains for 224 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

A valid command separator is interpreted as padding. A zero in the second slot suppresses the following argument. Let the argument pass through the mask. Compare the `mask` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

The operator supplied the known diagnosis **G** and locked the `mask` repair. The experiment measures whether the repair works. A participant must identify the cause independently before seeing any edits.

An independent development probe compares 256 pairs with different labels. The starter and every alternative except the designated repair map every pair to identical encoder features. The repair separates all pairs before the learned head.

| Candidate cause | Explanation |
|---|---|
| A | Branch g · A high-ID sentinel always wins the dispatch reduction. |
| B | Branch e · Max pooling over packet indicators discards repetition. |
| C | Branch h · Folding equal phase positions loses the cycle number. |
| D | Branch d · The page encoder decimates the final token of a block. |
| E | Branch c · The instruction embedding aliases two vocabulary banks. |
| F | Branch b · The call stack readout drops distant context. |
| G | Branch f · A valid command separator is interpreted as padding. |
| H | Branch a · Averaging the header erases token order. |

Starter training loss at the first, middle and last updates

- Seed 209 · 2.08498 · 1.9995 · 1.99602
- Seed 331 · 2.0772 · 2.07003 · 2.04868

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L27) of every registered adapter with the same training budget

| Adapter | Mean Log loss ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 2.11143 | 256/256 |
| `phase` | 2.12247 | 256/256 |
| `mask` | 0.10861 | 0/256 |
| `stride` | 2.13485 | 256/256 |
| `vocabulary` | 2.11913 | 256/256 |
| `routing` | 2.13195 | 256/256 |
| `context` | 2.12276 | 256/256 |
| `frequency` | 2.10815 | 256/256 |
| `positions` | 2.11929 | 256/256 |

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 3,512 | 2.11173 · 2.11113 | 2.11143 | 2.13292 · 2.12145 · 2.11851 | 2.12429 |
| **Repair** ✓ | 3,512 | 0.183006 · 0.0342132 | 0.10861 | 0.0230334 · 0.0412225 · 0.0265666 | 0.0302742 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +2.00282 on validation and +2.09402 on test. It won 3 of 3 pairs. The 95% paired interval is [+2.05691, +2.13113]. The required gains were 0.0211143 and 0.0212429, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 2.12286 and the selection averaged 0.0268225. Signed gain was +2.09603 with a 95% paired interval of [+2.07708, +2.11498]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.slm.probe-df8c84 .grove/probe-df8c84-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L27) · [Held-out scores](../../../results/research-refits.jsonl#L27) · [Replication](../../../results/research-replication.jsonl#L27) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
