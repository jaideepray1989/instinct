# Does wider filter spacing improve peak-based pulse classification?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Time series · `interactions.temporal.pulse-spacing`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Determine the direction of a bipolar pulse in 32 noisy samples. The pulse location is unavailable. Test dilation two in a five-tap temporal convolution and replace mean pooling with maximum pooling over time.

**Data** · Simulated signed pulses with random strength and position in independent noise. Input protocol shared with `transfer.temporal.pulse-direction`.

**Evaluation** · Triggers occur nearer the beginning or end of the capture.

**Objective** · Log loss ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Dilation can span both pulse lobes while missing narrow peaks. Max pooling tests whether the wider filter produces a more discriminative single response.

Factor A switches on `dilated`. Factor B switches on `max_pool`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 194 | 0.690433 · 0.678745 | 0.684589 | 0.682744 · 0.689992 · 0.67686 | 0.683199 |
| **B** ✓ | 194 | 0.129774 · 0.112208 | 0.120991 | 0.114844 · 0.100758 · 0.132934 | 0.116179 |
| A | 194 | 0.688382 · 0.678571 | 0.683476 | 0.688221 · 0.692581 · 0.682553 | 0.687785 |
| AB | 194 | 0.191813 · 0.184756 | 0.188284 | 0.176708 · 0.162598 · 0.184362 | 0.174556 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.563598 on validation and +0.56702 on test. It won 3 of 3 pairs. The 95% paired interval is [+0.510712, +0.623329]. The required gains were 0.00684589 and 0.00683199, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.0684063 | [-0.123249, -0.0135638] | antagonism | Yes | -0.0672936 |
| Test | -0.053791 | [-0.0714849, -0.0360972] | antagonism | Yes | -0.0583773 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.678 and the selection averaged 0.0918226. Signed gain was +0.586177 with a 95% paired interval of [+0.547013, +0.625341]. **Confirmed with interval support**.

The replication contrast was -0.0481535 (antagonism). The interval supports this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.temporal.pulse-spacing .grove/pulse-spacing-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L132) · [Held-out scores](../../../results/research-refits.jsonl#L132) · [Replication](../../../results/research-replication.jsonl#L132) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
