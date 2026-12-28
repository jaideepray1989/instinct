# Changelog

## Unreleased

* Renamed the `modelgrove` command to `instinct`. The `instinct-core` distribution installs the Python package as `instinct_core`. From a checkout, use `import core` or `python -m core`. [Migration notes](docs/assistant.md#upgrading-an-existing-installation)

## 0.6.0

* All [240 architecture tasks](benchmark/README.md) run on CPU without a retrieval archive. Two ranking problems now use simulated inputs, with fresh control measurements and new protocol fingerprints. The other 238 task fingerprints are unchanged.
* [Research Proposals](benchmark/proposals/README.md) contains 72 attributed original cases and 106 OSS experiments. The three [published comparisons](results/README.md) use the 175 retained prompts with recorded decisions. Hard Discovery uses all 50 tasks.
* [The assistant](docs/assistant.md) builds its two tutorial catalogs and synthetic validation records locally. Previous repositories, imported issue titles, vector caches and per-user evaluation arrays are excluded.
* The [verification command](scripts/verify_architectures.py) trains all starters, checks all packet exports and evaluates a locked run from every suite. The bundle includes source, tests, case pages and the [updated report](docs/technical-report.md).

## 0.5.0

* Introduced the unified selection and utility ranking comparisons and a reproducible leaderboard.
* Added a [CPU architecture example](docs/architecture-example.md), case attribution and a downloadable evaluation kit.

## 0.4.0

* Introduced complementary generation, a CPU walkthrough, the [evaluator guide](docs/evaluation.md) and offline documentation.
