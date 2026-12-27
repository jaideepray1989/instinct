# Predicting demand under a shift in sensor readings

An agent proposed a model that learns how available capacity changes the effect of demand. On two held-out workloads with 20% larger input scales, it cut root mean squared error (RMSE) by **35.59% and 28.71%** against a neural network that already used capacity information. It won all six paired refits.

This example reveals a solution to [`discovery.tabular.normalized-load`](../benchmark/autoresearch/discovery/quality/tabular/normalized-load.md). Keep it outside [blind evaluations](evaluation.md).

## What changed in the model?

Each row has four panels of four readings. The [synthetic task](../benchmark/autoresearch/discovery.py#L779-L796) takes the length of the first panel's vector, divides by one plus the length of the second and adds noise. The last two panels carry no signal. At a fixed level of demand, an extra unit of capacity matters most when capacity is low.

The [incumbent](../benchmark/autoresearch/discovery/candidates.jsonl#L30) summarizes all four panels. A small neural network uses those summaries and their reciprocals to weight each panel's contribution. It achieved 0.066034 validation RMSE, down from the original starter's 0.208239.

The agent's **proposal F** assigns different roles to the first two panels and ignores the rest. It computes five summaries per panel, including mean and root mean square (RMS). It turns each capacity summary into four reciprocal features using offsets of 0.15, 0.5, 1 and 2. The last lines of the model's `forward` method show how the two panels interact.

```python
scale = stats[:, 1].abs().unsqueeze(2)
inv = (scale + self.offsets).reciprocal().flatten(1)
coupled = self.demand(stats[:, 0]) * self.capacity(inv)
return self.head(torch.cat([coupled, self.additive(stats.flatten(1))], 1))
```

The two learned projections each produce 48 values. Multiplying corresponding values lets capacity scale the demand signal. A second path learns 24 features from both panels together. A linear layer combines all 72 features into one prediction.

**Why might this work?** For four readings, the vector length equals twice the RMS. That makes the noise-free target `RMS(demand) / (0.5 + RMS(capacity))`. Both networks have the ingredients for this ratio. F gives the model a direct way to multiply a demand feature by the reciprocal it needs.

## Run the comparison

### 1. Inspect the models

From the checkout or extracted release bundle, use Bash on Linux x86-64 with Python 3.12. Skip the installation commands if you already have the [CPU environment](quickstart.md#train-and-score-a-model). All three example commands work offline after setup.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmark/autoresearch/requirements.txt
python -m examples.architecture_example --source
```

Review the four printed programs before training. The [example script](../examples/architecture_example.py) checks their content against a fixed digest. Training executes Python in the local process. Follow the [security guidance](../SECURITY.md#running-submissions) when working with other submissions.

### 2. Train on public data

```bash
python -m examples.architecture_example --train
```

This reruns eight fits from scratch. Each model gets the same 2,048 training rows, 768 validation rows and two training seeds. The [training loop](../benchmark/autoresearch/engine.py) uses 80 AdamW steps, a learning rate of 0.005 and batches of 64. Each fit has one CPU thread, six CPU seconds and a limit of 200,000 parameter and buffer elements.

| Model | Elements | Seed 209 | Seed 331 | Mean validation RMSE ↓ |
|---|---:|---:|---:|---:|
| Incumbent · learned panel weights | 1,197 | 0.073962 | 0.058105 | 0.066034 |
| A · capacity gate | 1,561 | 0.080020 | 0.091618 | 0.085819 |
| B · learned division across all panels | 5,857 | 0.065836 | 0.067384 | 0.066610 |
| **F · demand × reciprocal capacity features** | **1,637** | **0.050344** | **0.046948** | **0.048646** |

CPU results can vary slightly. F improved on the incumbent on both seeds. It used 1,633 parameters and four fixed offsets. B was larger and had slightly higher mean error than the incumbent.

### 3. Replay the held-out comparison

```bash
python -m examples.architecture_example
```

The [official scorer](../benchmark/autoresearch/discovery_report.py) checks the [locked trials](../benchmark/autoresearch/results/discovery-hard/sessions.jsonl#L30) and recomputes the results from [paired measurements](../benchmark/autoresearch/results/discovery-hard/refits.jsonl#L30). This step runs no model code. The release excludes the original private workloads and their training seeds.

| Archived workload | Incumbent RMSE | B RMSE | F RMSE | F reduction | F wins |
|---|---:|---:|---:|---:|---:|
| Pack 1 | 0.086880 | 0.083350 | **0.055956** | 35.59% | 3/3 |
| Pack 2 | 0.080982 | 0.088772 | **0.057729** | 28.71% | 3/3 |

Each workload has 768 examples and three matched training seeds. [Hard Discovery](../benchmark/autoresearch/SCORING.md#hard-discovery) requires at least 3% lower mean RMSE on validation and each workload, a majority of wins per workload and no individual refit that doubles the incumbent's error. F earned **+28.71 points** from the smaller of its two reductions. Both paired 95% intervals for the absolute RMSE reduction also cleared the required margins, so the scorer reports `confirmed=True` and `supported=True`.

## How much does this tell us?

In the [GPT-6.3 Astra High calibration study](../benchmark/autoresearch/DISCOVERY.md#matched-difficulty-check), the researcher originally saw the starter. The independent shortlist contained A and B. After reviewing earlier experiments and paper notes, the researcher [proposed F and kept A](../benchmark/autoresearch/discovery/proposals.jsonl#L30). Each shortlist had two slots. The evaluator retained the original selections B and F when introducing the stronger incumbent. That explains why B reached testing despite its validation result. New Hard Discovery sessions allow six edits and can keep the incumbent.

This is one selected success on synthetic data. F changed the inputs, feature interactions and model size together. The comparison cannot isolate which change helped or establish an advantage for memory. The intervals measure training-seed variation within each workload. See [all 50 calibration tasks](../benchmark/autoresearch/discovery/README.md) for the broader comparison.
