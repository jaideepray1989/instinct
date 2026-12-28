# Contributing to Instinct

A useful change might be a failing example, a correction to a source citation, a new control or an architecture task that distinguishes between two research strategies. State what a reader can verify after the change. For a new suite or a scoring change, describe the research question and how it could change existing results before scaling up.

## Set up a development checkout

From the repository root, use Python 3.12 on Linux for the full evaluator. The assistant and dependency-free checks also work with Python 3.10+.

Checkout scripts import `core` directly. The [package configuration](pyproject.toml) installs the same code as `instinct_core` and exposes the `instinct` command. Use `python -m core` to run the local CLI before installation.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python scripts/check_docs.py
python -m scripts.leaderboard --check
```

The leaderboard check uses [`scripts.leaderboard.tables()`](scripts/leaderboard.py#L59-L65) to compare all three scorecards with their published summaries. If it reports `Stale LEADERBOARD.md`, run `python -m scripts.leaderboard --write`, review the diff and rerun the check. This refreshes only the generated tables, not the summaries.

Tests requiring the optional CPU stack are skipped in a basic environment. To run those tests and rescore the saved paired refits for all three studies, continue with

```bash
python -m pip install -r benchmark/autoresearch/requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m benchmark.autoresearch.report --check
python -m benchmark.combined.report --check
python -m scripts.scorecard --verify
python -m scripts.utility_scorecard --verify
python -m scripts.unified_scorecard --verify
```

For proposal changes, also run `python benchmark/proposals/oss/bench.py validate`. Verify the credited original cases with `python benchmark/proposals/archive/verify.py` and ensure `python benchmark/proposals/pages.py --check` passes. Include new data only when you can document redistribution rights and verify its source.

## Add a benchmark case

1. Identify one architectural decision and a fixed input contract. State a falsifiable hypothesis, an alternative explanation and an observable failure condition.
2. For a trainable task, start from a related [task definition](benchmark/autoresearch/spec.py) and [suite implementation](benchmark/autoresearch/engine.py). Separate source groups before sampling examples. Document licenses, simulation assumptions, metric direction, resource limits and what participants receive.
3. Exercise the starter, a relevant control, a valid edit and an invalid or duplicate edit. Test deterministic data generation, output shape, split separation and lock behavior. For a private suite, [use fresh packs](docs/evaluation.md). Preserve the sealed test boundary.
4. For a retrospective proposal case, include paired measurements, a source revision and explicit judge matching criteria. [Review the OSS validation rules](benchmark/proposals/oss/README.md#what-validation-establishes). Separate proposer-visible input from operator evidence.
5. Update the relevant case page, index, counts, tests and changelog together. Report negative and inconclusive outcomes. Identify whether an old session can still be scored under the new rules. Keep historical reports reproducible.

## Submit a change

Create a branch and open a pull request with the smallest reproducible example, tests and observed outcome. Explain any score changes by task. Include only code and data you can contribute under the applicable [license](LICENSE) and [upstream terms](THIRD_PARTY.md). Exclude personal data, private packs, credentials, local ledgers and generated build directories.

Review ideas on their evidence. Keep feedback specific, respectful and actionable. Report security concerns [privately](SECURITY.md). For documentation or packaging changes, see the [release checks](docs/release.md).
