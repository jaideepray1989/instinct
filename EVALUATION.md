# Evaluation guide

Start with the [four architecture research categories](benchmark/README.md). The [evaluator walkthrough](docs/evaluation.md) covers validation, participant packets, private workload generation, locking and paired scoring. The [leaderboard](LEADERBOARD.md) reproduces results from saved comparisons.

## Reproduce the checks

```bash
python -m scripts.leaderboard --check
python -m scripts.validate_oss
python benchmark/proposals/archive/verify.py
```

After installing the [CPU environment](docs/quickstart.md#train-and-score-a-model), run `python -m scripts.verify_architectures` to exercise all 240 tasks. Review the [scoring rules](benchmark/autoresearch/SCORING.md) before interpreting comparisons.

## Assistant retrieval

`python -m modelgrove benchmark` uses original tutorial questions. It checks whether the search returns the expected supporting material. These small examples carry no evidence about performance on outside repositories. See [the assistant guide](docs/assistant.md) and [usage terms](THIRD_PARTY.md).
