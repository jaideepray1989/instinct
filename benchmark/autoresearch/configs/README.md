# AutoResearch configuration

[Choose a suite](../README.md#choose-a-suite) · [Run an experiment](../README.md#run-an-experiment) · [Scoring rules](../PROTOCOL.md)

[Diagnosis, Discovery and Interactions](../RESEARCH.md) have distinct submission rules. Diagnosis and Interactions require a prediction before any edit. Discovery uses a reviewed PyTorch file instead of a JSON configuration.

## Propose a model

For a trial, copy an [example JSON file](examples/) and edit the architecture choices. Its filename gives the task ID in `suite.family.slug` form. The session determines which choices are valid. Include every axis, using the string values shown by `show`.

For example, try a dilated convolution with query pooling and a residual head on [Python statement prediction](../plateau/quality/slm/statement.md). Run these commands from the repository root after [installing the CPU dependencies](../README.md#run-an-experiment).

```bash
python -m benchmark.autoresearch show plateau.slm.statement
python -m benchmark.autoresearch start plateau.slm.statement .grove/statement.json --plateau
python -m benchmark.autoresearch trial .grove/statement.json \
  --config-file benchmark/autoresearch/configs/examples/plateau.slm.statement.json \
  --hypothesis 'Weighting earlier tokens by their relevance to the last token should reduce log loss.'
```

The supplied history uses four trials. The command above uses a fifth. Omit `--plateau` on `start` to begin with only the starter. The evaluator keeps the private test workload separate.

## Benchmark settings

The [task catalog](catalog.json) records the 240 active protocol fingerprints, metrics, budgets and refit counts. Run `python -m benchmark.autoresearch.catalog` with the CPU packages to check it. After a reviewed protocol change, regenerate it with `--write` and keep historical results tied to their original revision. The [sample](sample.json) fixes the 12 IDs used in the [paired walkthrough](../../../docs/benchmark.md).

The evaluator reads these files automatically. Leave them fixed when comparing researchers or verifying published results.

| File | Setting | Meaning |
|---|---|---|
| [suites.json](suites.json) | `private` | Final scoring requires a private test pack and a lock receipt. |
| [suites.json](suites.json) | `plateau` | The suite supports an optional four-trial history on `start` and `export`. |
| [suites.json](suites.json) | `tie_break` | `first` keeps the earliest validation winner. `secondary_metric` favors better quality for equal size savings and smaller models for equal quality gains. |
| [discovery.json](discovery.json) | Selection seeds, two-pack requirement, effect thresholds and regression vetoes | [Hard Discovery](../SCORING.md#hard-discovery) |
| [scoring.json](scoring.json) | Effect thresholds and confidence | Minimum practical improvements and paired interval coverage. [Definitions](../SCORING.md) |
| [protocol.json](protocol.json) | `trials`, `batch_size`, `max_elements`, `cpu_seconds_per_fit` | Shared search budget and training limits. |
| [protocol.json](protocol.json) | `validation_seeds`, `public_refit_seeds` | Common validation seeds and test seeds for Architecture Search. Private refit seeds stay in the evaluator's pack. |

Changes to training and suite settings change the protocol fingerprint. Scoring settings have a separate digest. Published histories and receipts require their original settings. Task-specific learning rates, training steps and architecture options appear in `show`.
