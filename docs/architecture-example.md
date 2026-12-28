# Predicting demand under a shift in sensor readings

The same demand matters more when there is little capacity to handle it. An agent built a model around that idea and compared it with a neural network that already used capacity information. On two held-out workloads with 20% larger inputs, it cut root mean squared error (RMSE) by **35.59% and 28.71%**. It won all six paired refits.

This page gives away a solution to [`discovery.tabular.normalized-load`](../benchmark/autoresearch/discovery/quality/tabular/normalized-load.md), so keep it out of [blind evaluations](evaluation.md).

## What changed in the model?

Each row holds 16 simulated sensor readings, in four panels of four. The first panel stands for demand and the second for capacity. The [task](../benchmark/autoresearch/discovery.py#L779-L796) divides the length of the first panel's vector by one plus the length of the second, then adds a little noise. The last two panels carry no signal.

The [incumbent](../benchmark/autoresearch/discovery/candidates.jsonl#L30) is the model to beat. It summarizes all four panels, and a small neural network uses those summaries and their reciprocals to decide how much each panel counts. Its validation RMSE was 0.066034, down from 0.208239 for the original starter.

The agent's **proposal F** gives the first two panels different jobs and ignores the rest. It computes five summaries per panel, including the mean and the root mean square (RMS). It turns each capacity summary into four reciprocals, using offsets of 0.15, 0.5, 1 and 2.

[![Proposal F multiplies 48 demand features by 48 features learned from reciprocal capacity. It joins these products with 24 features learned from both panels and makes one prediction.](figures/proposal-f.svg)](figures/proposal-f.svg)

The last lines of its `forward` method bring the two panels together.

```python
scale = stats[:, 1].abs().unsqueeze(2)
inv = (scale + self.offsets).reciprocal().flatten(1)
coupled = self.demand(stats[:, 0]) * self.capacity(inv)
return self.head(torch.cat([coupled, self.additive(stats.flatten(1))], 1))
```

Each of the two learned projections produces 48 values. Multiplying them pair by pair lets capacity scale the demand signal. A second path learns 24 features from both panels together. One linear layer turns all 72 features into a prediction.

**Why might this work?** With four readings, the length of a vector is twice its RMS. Without noise, the target is therefore `RMS(demand) / (0.5 + RMS(capacity))`. Both networks have the ingredients for this ratio, but F can directly multiply a demand feature by the reciprocal it needs.

## Run the comparison

### 1. Inspect the models

Use Bash on Linux x86-64 with Python 3.12, from a checkout or an extracted release bundle. If you already have the [CPU environment](quickstart.md#train-and-score-a-model), run only the last command. After setup, all three example commands work offline.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmark/autoresearch/requirements.txt
python -m examples.architecture_example --source
```

This prints four small programs. Read them before you train, because training runs their Python code on your computer. The [example script](../examples/architecture_example.py) first checks that they match the reviewed versions. For anyone else's submission, follow the [security guidance](../SECURITY.md#running-submissions).

### 2. Train on public data

```bash
python -m examples.architecture_example --train
```

This trains each of the four models twice, from scratch. Every model gets the same 2,048 training rows, 768 validation rows and two seeds. The [training loop](../benchmark/autoresearch/engine.py) takes 80 AdamW steps with batches of 64 and a learning rate of 0.005. A fit can use one CPU thread, six CPU seconds and 200,000 parameter and buffer elements.

| Model | Elements | Seed 209 | Seed 331 | Mean validation RMSE ↓ |
|---|---:|---:|---:|---:|
| Incumbent · learned panel weights | 1,197 | 0.073962 | 0.058105 | 0.066034 |
| A · capacity gate | 1,561 | 0.080020 | 0.091618 | 0.085819 |
| B · learned division across all panels | 5,857 | 0.065836 | 0.067384 | 0.066610 |
| **F · demand × reciprocal capacity features** | **1,637** | **0.050344** | **0.046948** | **0.048646** |

Your numbers may differ slightly on another CPU. F beat the incumbent on both seeds, with 1,633 parameters and four fixed offsets. B was larger, and its mean error was slightly higher than the incumbent's.

### 3. Replay the held-out comparison

```bash
python -m examples.architecture_example
```

This step runs no model code. The [official scorer](../benchmark/autoresearch/discovery_report.py) checks the [locked trials](../benchmark/autoresearch/results/discovery-hard/sessions.jsonl#L30) and recomputes the results from the saved [paired measurements](../benchmark/autoresearch/results/discovery-hard/refits.jsonl#L30). The original private workloads and their training seeds are not included.

| Archived workload | Incumbent RMSE | B RMSE | F RMSE | F reduction | F wins |
|---|---:|---:|---:|---:|---:|
| Pack 1 | 0.086880 | 0.083350 | **0.055956** | 35.59% | 3/3 |
| Pack 2 | 0.080982 | 0.088772 | **0.057729** | 28.71% | 3/3 |

Each workload has 768 examples and three matched training seeds. Each line below connects two models trained with the same seed and evaluated on the same workload.

[![Proposal F had lower RMSE than the incumbent in all three pairs on each pack. The largest gap was in the second pair on pack 1.](figures/paired-refits.svg)](figures/paired-refits.svg)

The [Hard Discovery rules](../benchmark/autoresearch/SCORING.md#hard-discovery) require all three conditions for confirmation.

- mean RMSE at least 3% lower on validation and on each workload
- at least two of three refits won on each workload
- no refit with twice the incumbent's error, or more

F met all three. It earned **+28.71 points**, the smaller of its two reductions. Both paired 95% intervals for the drop in RMSE also cleared the required margins, so the scorer reports `confirmed=True` and `supported=True`.

## How much does this tell us?

This is one success, picked from a larger study, on synthetic data. F changed the inputs, the feature interactions and the model size at the same time, so the comparison can't show which change helped. It also doesn't show that memory gave the agent an advantage. The intervals measure how much results vary between training seeds within each workload. For the wider picture, see [all 50 calibration tasks](../benchmark/autoresearch/discovery/README.md).

The models come from the [GPT-6.3 Astra High calibration study](../benchmark/autoresearch/DISCOVERY.md#matched-difficulty-check). The researcher first saw only the starter and submitted A and B. After reading earlier experiments and paper notes, it [proposed F and kept A](../benchmark/autoresearch/discovery/proposals.jsonl#L30). Each list had two slots. The evaluator later brought in the stronger incumbent but kept the original selections, B and F. That is why B was tested even though the incumbent did better on validation. New Hard Discovery sessions allow six edits, and an agent can choose to keep the incumbent.
