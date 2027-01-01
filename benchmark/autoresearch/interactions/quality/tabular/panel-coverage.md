# Should coverage scaling also apply to learned missing values?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Tabular models · `interactions.tabular.panel-coverage`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

Classify a specimen from thirty standardized measurements arranged in three blocks of ten. A second channel marks the available readings. Replace missing zeros with a learned value per measurement initialized two standard deviations below the mean. Independently divide each block after imputation by its observed fraction, floored at one quarter.

**Data** · scikit-learn Wisconsin diagnostic breast cancer, 569 samples, stratified 60/20/20 split. Simulated missing entries, one in five on average in development. Input protocol shared with `transfer.tabular.panel-outage`.

**Evaluation** · An entire measurement block occasionally fails alongside isolated omissions.

**Objective** · Log loss ↓. Each architecture trains for 24 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Coverage scaling can restore the magnitude of observed inputs. During a complete outage it multiplies all ten imputed values by four, which could distort the decision.

Factor A switches on `block_scale`. Factor B switches on `sentinel`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the 24 refits uses the same 114 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Held-out range | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 794 | 0.11021 · 0.114004 | 0.112107 | 0.130067 – 0.188252 | 0.150779 |
| B | 824 | 0.203727 · 0.208095 | 0.205911 | 0.438033 – 0.687349 | 0.538384 |
| **A** ✓ | 794 | 0.0993526 · 0.0972819 | 0.0983172 | 0.129071 – 0.175143 | 0.141194 |
| AB | 824 | 0.228554 · 0.228641 | 0.228598 | 0.876865 – 1.78703 | 1.32588 |

**Confirmed with interval support** · The locked model's signed gain over the starter was +0.0137897 on validation and +0.00958438 on test. It won 24 of 24 pairs. The 95% paired interval is [+0.00840831, +0.0107605]. The required gains were 0.00112107 and 0.00150779, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Point estimate | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.0364769 | [-0.0465383, -0.0264155] | antagonism | Yes | -0.13028 |
| First pack | -0.797083 | [-0.864486, -0.72968] | antagonism | Yes | -1.18469 |
| Replication | -1.09496 | [-1.18848, -1.00145] | antagonism | Yes | -1.53628 |

**Antagonism** on both packs. The additive forecast missed.

The practical boundaries are ±0.00150779 on the first pack and ±0.00168684 on replication. Both paired intervals must lie wholly within the same region. Raw per-seed scores are linked below.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 114 examples. The starter averaged 0.168684 and the selection averaged 0.156968. Signed gain was +0.0117169 with a 95% paired interval of [+0.0108406, +0.0125931]. **Confirmed with interval support**.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.tabular.panel-coverage .grove/panel-coverage-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L127) · [Held-out scores](../../../results/research-refits.jsonl#L127) · [Replication](../../../results/research-replication.jsonl#L127) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
