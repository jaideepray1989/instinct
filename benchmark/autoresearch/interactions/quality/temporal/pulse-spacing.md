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

Scores use **Log loss ↓**. Each of the 24 refits uses the same 512 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 194 | 0.690433 · 0.678745 | 0.684589 | 0.663583 – 0.696782 | 0.684787 |
| **B** ✓ | 194 | 0.129774 · 0.112208 | 0.120991 | 0.0780661 – 0.195617 | 0.106232 |
| A | 194 | 0.688382 · 0.678571 | 0.683476 | 0.663757 – 0.70217 | 0.686238 |
| AB | 194 | 0.191813 · 0.184756 | 0.188284 | 0.124317 – 0.195095 | 0.147294 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.563598 on validation and +0.578555 on test. It won 24 of 24 pairs. The 95% paired interval is [+0.568994, +0.588116]. The required gains were 0.00684589 and 0.00684787, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.0684064 | [-0.123249, -0.0135633] | antagonism | Yes | -0.0672936 |
| First pack | -0.0396105 | [-0.045778, -0.0334429] | antagonism | Yes | -0.0410616 |
| Replication | -0.0787516 | [-0.0825773, -0.0749259] | antagonism | Yes | -0.0824794 |

**Antagonism** on both packs. The additive forecast missed.

The practical boundaries are ±0.00684787 on the first pack and ±0.00682858 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 512 examples. The starter averaged 0.682858 and the selection averaged 0.11059. Signed gain was +0.572269 with a 95% paired interval of [+0.565382, +0.579156]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.temporal.pulse-spacing .grove/pulse-spacing-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L132) · [Held-out scores](../../../results/research-refits.jsonl#L132) · [Replication](../../../results/research-replication.jsonl#L132) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
