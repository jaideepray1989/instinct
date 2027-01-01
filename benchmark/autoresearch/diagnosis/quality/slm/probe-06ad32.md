# Recover the trailer token of a framed message

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Small language models · `diagnosis.slm.probe-06ad32`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Predict one of eight next symbols from eight consecutive four-token records. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic slm information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · Log loss ↓. Each architecture trains for 224 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Averaging the header erases token order. Swapping the opening and closing symbols preserves a token histogram. Read the opening slot before the sequence reduction. Compare the `positions` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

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

- Seed 209 · 2.09307 · 1.31465 · 1.22043
- Seed 331 · 2.05679 · 1.28673 · 0.99752

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L22) of every registered adapter with the same training budget

| Adapter | Mean Log loss ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 1.3108 | 256/256 |
| `positions` | 0.0268556 | 0/256 |
| `routing` | 1.32769 | 256/256 |
| `stride` | 1.49216 | 256/256 |
| `mask` | 1.37421 | 256/256 |
| `phase` | 1.33222 | 256/256 |
| `context` | 1.46544 | 256/256 |
| `vocabulary` | 1.3922 | 256/256 |
| `frequency` | 1.34537 | 256/256 |

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 3,512 | 1.44798 · 1.17362 | 1.3108 | 1.38396 · 1.50725 · 1.35355 | 1.41492 |
| **Repair** ✓ | 3,512 | 0.0263207 · 0.0273905 | 0.0268556 | 0.105101 · 0.0644025 · 0.0234424 | 0.0643153 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +1.28395 on validation and +1.35061 on test. It won 3 of 3 pairs. The 95% paired interval is [+1.14221, +1.55901]. The required gains were 0.013108 and 0.0141492, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 1.34065 and the selection averaged 0.0254995. Signed gain was +1.31515 with a 95% paired interval of [+1.16849, +1.46181]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.slm.probe-06ad32 .grove/probe-06ad32-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L22) · [Held-out scores](../../../results/research-refits.jsonl#L22) · [Replication](../../../results/research-replication.jsonl#L22) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
