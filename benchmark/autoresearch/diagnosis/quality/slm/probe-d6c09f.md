# Infer the next instruction in a compact program

[AutoResearch](../../../README.md) › [Diagnosis](../../README.md) › Small language models · `diagnosis.slm.probe-d6c09f`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Predict one of eight next symbols from eight consecutive four-token records. Examples are independently sampled. A visible context changes how a hidden distinction affects the target. Find the encoder branch that loses the distinction. Explain why training the downstream network cannot recover it before trying one-branch repairs.

**Data** · Controlled synthetic slm information-loss experiment with context-dependent targets and a fixed-size neural readout.

**Evaluation** · Independent draws with fresh contexts and nuisance variables.

**Objective** · Log loss ↓. Each architecture trains for 224 AdamW steps at learning rate 0.009, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

The instruction embedding aliases two vocabulary banks. IDs four apart share an address. Use separate embedding addresses for all eight opcodes. Compare the `vocabulary` adapter with the same head and optimizer. The other adapters preserve the collision when only the causal factor changes.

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

- Seed 209 · 2.09836 · 0.670258 · 0.702612
- Seed 331 · 2.07035 · 0.717468 · 0.665141

Separate [validation audit](../../../results/diagnosis-ablations.jsonl#L26) of every registered adapter with the same training budget

| Adapter | Mean Log loss ↓ | Colliding pairs |
|---|---:|---:|
| `standard` | 0.724689 | 256/256 |
| `phase` | 0.728113 | 256/256 |
| `frequency` | 0.725996 | 256/256 |
| `context` | 0.727913 | 256/256 |
| `mask` | 0.735087 | 256/256 |
| `positions` | 0.733751 | 256/256 |
| `routing` | 0.729068 | 256/256 |
| `stride` | 0.727733 | 256/256 |
| `vocabulary` | 0.0298187 | 0/256 |

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 1,024 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Starter | 3,512 | 0.715341 · 0.734036 | 0.724689 | 0.720454 · 0.707894 · 0.714983 | 0.714444 |
| **Repair** ✓ | 3,512 | 0.0355704 · 0.0240669 | 0.0298187 | 0.0344373 · 0.042775 · 0.0212272 | 0.0328132 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.69487 on validation and +0.681631 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.644831, +0.71843]. The required gains were 0.00724689 and 0.00714444, respectively.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 1,024 examples. The starter averaged 0.734663 and the selection averaged 0.0290002. Signed gain was +0.705663 with a 95% paired interval of [+0.658579, +0.752746]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export diagnosis.slm.probe-d6c09f .grove/probe-d6c09f-packet`

[Task and model code](../../../diagnosis.py) · [Locked validation trials](../../../results/research-search.jsonl#L26) · [Held-out scores](../../../results/research-refits.jsonl#L26) · [Replication](../../../results/research-replication.jsonl#L26) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
