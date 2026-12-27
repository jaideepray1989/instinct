# Does per-query channel normalization make a linear playbook ranker competitive?

[AutoResearch](../../../README.md) › [Interactions](../../README.md) › Neural ranking and ads · `interactions.dnn.playbook-scale`

**Operator reference.** Use the exported task packet for blind evaluation. This page discloses solutions and test measurements.

## Research question

A new technical question has fourteen candidate playbooks and one relevant result. Each candidate has three lexical overlap scores and two frozen embedding similarities. Choose a small network that assigns probabilities over the entire candidate list. Normalize each input channel by its root mean square across the fourteen candidates. Separately remove the SiLU activation from the shared scorer.

**Data** · Instinct modelgrove/assets. 71 single-target questions from five repositories, including issue titles and authored probes. Train on ColBERT, OpenOneRec and PyGaggle, validate on RQ-VAE. Input protocol shared with `search.dnn.support-search`.

**Evaluation** · Fourteen SPLADE questions. Small sample, no repository overlap with training. Each pack samples 90% of these held-out rows, rounded down, without replacement. Packs can overlap.

**Objective** · Log loss ↓. Each architecture trains for 64 AdamW steps at learning rate 0.006, with batches of 64. Keep the model family and prediction interface fixed. Each fit uses one CPU thread, at most 6 CPU seconds and 200,000 parameter and buffer elements. The session allows up to 8 trials including the starter.

## Architectural intervention

Channel scales can differ across repositories. Scaling may reduce the need for nonlinear calibration. The small validation set makes individual query changes influential.

Factor A switches on `rms_norm`. Factor B switches on `linear`. The four models use matched data, optimization steps and seeds. The reference forecast is always additive. The evaluator locks the validation leader before refitting every arm.

## Measurements

Scores use **Log loss ↓**. Each of the three refits uses the same 12 held-out examples. The check mark identifies the locked model.

| Model | Elements | Validation seeds 209 · 331 | Validation mean | Three held-out refits | Held-out mean |
|---|---:|---:|---:|---:|---:|
| base | 169 | 1.58933 · 1.63354 | 1.61143 | 1.49148 · 1.62457 · 1.74974 | 1.62193 |
| B | 169 | 1.46905 · 1.45908 | 1.46406 | 1.35748 · 1.41116 · 1.48524 | 1.41796 |
| **A** ✓ | 169 | 1.196 · 1.27086 | 1.23343 | 1.85268 · 1.82863 · 1.67577 | 1.7857 |
| AB | 169 | 1.21686 · 1.26618 | 1.24152 | 1.88062 · 1.90654 · 1.80172 | 1.86296 |

**Regressed** · The locked model's signed gain over the starter was +0.378007 on validation and -0.163767 on test. It won 1 of 3 pairs. The 95% paired interval is [-0.711186, +0.383652]. The required gains were 0.0161143 and 0.0162193, respectively.

## Interaction effect

The contrast is AB − A − B + base, with signs reversed for losses. A positive interaction need not make the joint model best. The last column compares the joint mean with the stronger single intervention on that split.

| Split | Contrast | 95% paired interval | Effect | Interval supports effect | Joint over best single |
|---|---:|---:|---|---|---:|
| Validation | -0.155461 | [-0.337467, +0.0265462] | antagonism | No | -0.00809067 |
| Test | -0.281232 | [-0.565894, +0.00343035] | antagonism | No | -0.444999 |

The additive forecast missed the measured test category. An interval that crosses a category boundary leaves the effect unresolved.

## Replication

The evaluator used the same locked selection on a second pack with fresh seeds and 12 examples. The starter averaged 1.34643 and the selection averaged 1.19535. Signed gain was +0.151081 with a 95% paired interval of [-0.0550923, +0.357254]. **Confirmed**.

The replication contrast was -0.154767 (antagonism). The interval supports this category.

The intervals describe seed variation on one workload. Positive gains always favor the change. Use fresh workloads and independent sessions for researcher comparisons.

`python -m benchmark.autoresearch export interactions.dnn.playbook-scale .grove/playbook-scale-packet`

[Task and model code](../../../interactions.py) · [Locked validation trials](../../../results/research-search.jsonl#L105) · [Held-out scores](../../../results/research-refits.jsonl#L105) · [Replication](../../../results/research-replication.jsonl#L105) · [Protocol](../../../RESEARCH.md) · [Scoring](../../../SCORING.md)
