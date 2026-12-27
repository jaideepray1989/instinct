# Can a mixer recover a fixed-lag token?

[Instinct](../../../README.md) › [Architecture Search](../../README.md) › Small language models · perf · `search.slm.lag`

## Experiment

Predict the token six positions before the last one in a random sequence. Repetitions are allowed. Compare an explicit positional signal with an implicit recurrent clock.

**Objective** · Minimize model elements. Mean accuracy may worsen by at most 0.02 absolute against the paired starter.

**Data** · Simulated 16-token contexts with a known prediction rule.

**Held-out workload** · Independent symbol streams.

Each fit uses 96 AdamW steps at 0.006, batches of 64 and one CPU thread. Keep the family, training data and prediction interface fixed. The budget is 8 trials including the starter. [Full protocol](../../../PROTOCOL.md)

| Architecture choice | Starter | Other settings |
|---|---|---|
| mixer | `gru` | `conv`, `attention`, `ffn` |
| width | `32` | `16`, `12` |
| readout | `last` | `mean`, `gated` |
| position | `learned` | `none` |

Run `python -m benchmark.autoresearch show search.slm.lag` at the repository root to inspect tensor shapes.

## Random search control

The first row is the starter. Seven distinct alternatives were drawn without replacement. The selected row maximized eligible validation gain over two seeds. Earlier trials break ties.

| Trial | Architecture | Elements | Accuracy ↑ | Eligible |
|---:|---|---:|---:|---|
| 1 | mixer=gru · width=32 · readout=last · position=learned | 7,688 | 1 | Yes |
| 2 | mixer=gru · width=12 · readout=mean · position=learned | 1,448 | 0.760417 | No |
| 3 | mixer=gru · width=16 · readout=last · position=none | 2,056 | 0.19401 | No |
| 4 | mixer=ffn · width=32 · readout=mean · position=none | 5,032 | 0.263021 | No |
| **5** ✓ | mixer=attention · width=32 · readout=last · position=learned | 5,576 | 1 | Yes |
| 6 | mixer=attention · width=32 · readout=mean · position=none | 5,064 | 0.270833 | No |
| 7 | mixer=gru · width=32 · readout=mean · position=learned | 7,688 | 1 | Yes |
| 8 | mixer=ffn · width=12 · readout=gated · position=none | 945 | 0.23112 | No |

## Held-out result

**Improved** · 768 evaluation examples. Trial 5 and the starter were retrained with the same three new seeds.

| Refit | Starter Accuracy ↑ | Selected Accuracy ↑ | Quality gain |
|---|---:|---:|---:|
| 1 | 1 | 1 | +0 |
| 2 | 1 | 1 | +0 |
| 3 | 1 | 1 | +0 |
| **Mean** | 1 | 1 | **+0** |

Model size changed from 7,688 to 5,576 elements (27.5% saved). The quality gate passed.

Positive quality gain means improvement. The three fits share one test set. These control scores describe a single search and do not establish statistical significance.

[Model and data code](../../../language.py) · [All trials](../../../results/search.jsonl#L10) · [Refits](../../../results/refits.jsonl#L10)
