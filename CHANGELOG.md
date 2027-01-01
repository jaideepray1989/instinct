# Changelog

## Unreleased

* Added [one command for architecture benchmarking](docs/benchmark.md) with a 240-task catalog, a fixed sample, a trusted agent adapter, validated paired results and an offline interactive viewer. The [leaderboard](LEADERBOARD.md) separates the three scripted controls from historical memory comparisons.
* Recalibrated Interactions and removed a paired-input leak from Diagnosis. Use current examples for new comparisons. Earlier results remain labeled as historical.
* Tied offline harness replay to the published menus and checked tradeoff locks during replay.

* Added [Heuristic Learning](benchmark/heuristics/README.md) with 14 streams, 112 source problems, 56 targets, two-probe sessions and [paired Astra Max results](benchmark/heuristics/results/README.md). It has its own scorecard. Existing architecture tasks and thresholds are unchanged.

* Added [Ranking Tradeoffs](benchmark/tradeoffs/README.md), a separate suite for 24 two-objective ranking tasks across search, video, retail, news and delivery, with a validation-only proposer API and [paired memory results](benchmark/tradeoffs/results/README.md).

* Added [ranked memory](docs/ranked-memory.md) for Hard Discovery, with plan-aware recall, paper-grounded architectures, an offline FiLM example and a 35-task comparison. The six-edit budget and scoring rules are unchanged.

* Added [Resilience](benchmark/harnesses/oss/resilience/README.md) as the default OSS comparison. The same decision must survive an update, with two model proposals and one helper call per request. Use `--difficulty hard` to replay earlier single-plan runs.

* Normalized unambiguous JSON wrappers before policy selection, reran [the hard OSS comparison](benchmark/harnesses/oss/hard/README.md) on the same Luna low responses, and renamed the baseline to **Unoptimized**. The CLI accepts `--method unoptimized` and the old `--method starter` alias. The public `show` field is now `unoptimized`.

* Added [hard OSS tool use](benchmark/harnesses/oss/hard/README.md). It measures decisions and execution plans with GPT-6 Luna at low effort. The original run is available with `--difficulty standard`.
* Added the [OSS tool-use track](benchmark/harnesses/oss/README.md) with six harness tasks derived from BFCL, API-Bank and When2Call.
* Added [Harness Optimization](benchmark/harnesses/README.md) with six reusable architecture research harnesses, offline scoring and a comparison of GEPA and supervised Harness². The earlier [architecture selection study](benchmark/harness/README.md) remains available.

* Renamed the `modelgrove` command to `instinct`. The `instinct-core` distribution installs the Python package as `instinct_core`. From a checkout, use `import core` or `python -m core`. [Migration notes](docs/assistant.md#upgrading-an-existing-installation)
* Moved to a single branch, `main`, and removed `stable`. Every file on `stable` is still in the history of `main`. If your clone follows `stable`, switch with these commands. They leave your `.grove/` files alone.

  ```bash
  git remote set-branches origin main
  git fetch origin
  git switch main
  ```

* **Architecture Search has a second version.** Don't compare its scores with earlier ones. Models train four times longer, eight tasks offer more settings, and three new tasks replace `marked`, `motif` and `progression`. Sessions from the first version can still be verified but not continued. [What changed and why](benchmark/autoresearch/PROTOCOL.md#architecture-search-version-two)
* Architecture Search, Transfer and Plateau scores now include `reference`, your share of the gain reached by the [best design on the menu](benchmark/autoresearch/SCORING.md#share-of-the-reference-gain). The policy comparison reports it too.
* PyTorch's one-time optimizer import no longer counts toward a model's CPU limit. It used about three of the six seconds in every new process.
* Rewrote the README and guides in plainer language, starting with the simplest way to use each feature. The citation files and the report now link to pages that exist. `EVALUATION.md` is gone because the [evaluator guide](docs/evaluation.md) and [results](docs/results.md) already covered it.
* The test suite now passes on computers that sign Git commits by default.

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
