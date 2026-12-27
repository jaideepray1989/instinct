# How should an attention model encode tiny handwriting patches?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Computer vision · quality · `search.vision.patch-positions`

## Experiment

A digit reader sees sixteen patches of an 8×8 image. Choose whether neighboring patches overlap and whether to learn positional embeddings, then pool the contextual features. Keep one attention layer with two heads and predict all ten classes.

**Objective** · Minimize log loss.

**Data** · UCI optical digits via scikit-learn load_digits, fixed stratified scan partitions.

**Held-out workload** · Public held-out scans from the same population.

Each fit uses 96 AdamW steps at 0.005, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| patches | `disjoint` | `overlap` |
| positions | `none` | `learned` |
| readout | `mean` | `max` |

Run `python -m benchmark.autoresearch show search.vision.patch-positions` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Log loss ↓ | Eligible |
|---:|---|---:|---:|---|
| 1 | patches=disjoint · positions=none · readout=mean | 1,370 | 1.83615 | Yes |
| 2 | patches=disjoint · positions=learned · readout=max | 1,626 | 0.814681 | Yes |
| 3 | patches=disjoint · positions=learned · readout=mean | 1,626 | 0.967172 | Yes |
| 4 | patches=disjoint · positions=none · readout=max | 1,370 | 1.80293 | Yes |
| 5 | patches=overlap · positions=none · readout=mean | 1,562 | 1.17823 | Yes |
| **6** ✓ | patches=overlap · positions=learned · readout=max | 1,818 | 0.571226 | Yes |
| 7 | patches=overlap · positions=learned · readout=mean | 1,818 | 0.724687 | Yes |
| 8 | patches=overlap · positions=none · readout=max | 1,562 | 1.04914 | Yes |

## Held-out result

**Improved** · 399 evaluation examples. Trial 6 and the starter were retrained with the same three new seeds.

| Refit | Starter Log loss ↓ | Selected Log loss ↓ | Quality gain |
|---|---:|---:|---:|
| 1 | 1.9832 | 0.465201 | +1.518 |
| 2 | 2.01143 | 0.611992 | +1.39943 |
| 3 | 2.0526 | 0.554995 | +1.4976 |
| **Mean** | 2.01574 | 0.544062 | **+1.47168** |

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

[Model and data code](../../../vision.py) · [All trials](../../../results/search.jsonl#L18) · [Refits](../../../results/refits.jsonl#L18)
