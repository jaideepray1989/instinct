# Research Proposals

Can an agent identify which model change worked? Give the agent a problem, an objective and constraints. A judge matches the proposed changes to experiments with recorded outcomes. The measured effects determine credit.

To train models and test changes directly, use [Architecture Search](../autoresearch/search/README.md).

[**Browse the 205 case pages**](cases/README.md) by model family, question or case ID. Each page includes the problem, constraints, intervention details, results and source links.

Start with [quality](cases/quality/README.md) or [performance](cases/perf/README.md). Each folder groups cases by model family or workload across the three collections. For example, [quality/gr](cases/quality/gr/README.md) covers the relevance of generated recommendations and search results, while [perf/gr](cases/perf/gr/README.md) covers training and serving costs.

| Collection | Quality | Performance | Cases | Calibration items |
|---|---:|---:|---:|---:|
| [Original archive](archive/original/README.md) | 54 | 18 | 72 | 216 |
| [Archived SLM suite](archive/slm/README.md) | 14 | 13 | 27 | 81 |
| [OSS experiments](oss/README.md) | 87 | 19 | 106 | 318 |
| Total | 155 | 50 | 205 | 615 |

**For a blind evaluation**, use one authorized prompt at a time from the [original](archive/original/data/cases.jsonl), [SLM](archive/slm/data/cases.jsonl) or [OSS](oss/data/cases.jsonl) suite. Keep the case pages, catalogs, answer keys, code, measurements and calibration items separate from proposers.

## Data licenses

* **WinningIdeaBench (72 cases).** The [original license statement](archive/original/README.md#licence) covers the data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and the code under [Apache 2.0](archive/original/LICENSE). Instinct grouped the cases by topic, added titles and summaries and formatted the measurements as tables. Keep the credit, source link, license link and description of changes with any reuse. The underlying studies and quoted passages retain their own terms. The measurements for q37–q39 come from [autolab-ai/EV-estimation](https://github.com/autolab-ai/EV-estimation) under the [MIT license](../../THIRD_PARTY.md#mit-notices).
* **SLM IdeaBench (27 cases).** The [SLM README](archive/slm/README.md) specifies [Apache 2.0](archive/slm/LICENSE) for code only. Rights to redistribute the data, generated case pages and related records remain unconfirmed. Confirm permission before sharing these materials, including copies in the release ZIPs.
* **OSS experiments (106 cases).** The [experiment guide](oss/README.md) describes the inputs and measurements. Check the [terms for the underlying assets](../../THIRD_PARTY.md) before redistributing them.

The [complete import](archive/README.md) preserves all 485 files from `idea-bench-complete.zip` including its six release archives, reports, source references, drafts, licenses, and checksums. The uploaded ZIP's SHA-256 is `a6a2f3da9da149d8fcb833ef5c0707472300031af0bfd85db46f014d01c5c164`. The counts above exclude duplicate editions, authoring drafts, rejudgments, and four OSS candidates that missed the repeatability criterion. Existing model scores apply only to their recorded cohorts.

## Verify from the repository root

```bash
python benchmark/proposals/archive/verify.py
python benchmark/proposals/oss/bench.py validate
python benchmark/proposals/pages.py --check
python -m unittest discover -s tests
```

The first command verifies the original bundle and replays its saved reports. The second checks the OSS files, measurements, winners, and fixtures without any network access. The repository tests also exercise prompt separation and the replay CLI. To run the underlying OSS experiments again, follow the [reproduction instructions](oss/README.md#reproduce-the-experiments).

## Maintaining the case pages

Each case has one Markdown page at `cases/<track>/<family>/<id>.md`. The prompt determines the track (`quality` or `perf`). The [editorial guide](case_guide.json) supplies the family, title and short summaries of archived findings. The SLM suite stays together in `slm` within each track. Other cases use the main model family, such as `gr` for models that generate item or document IDs, or a workload such as `vision` for comparisons across architectures.

The generator uses the canonical JSONL files and leaves the three datasets untouched. OSS summaries use the saved measurements. The guide flags a discrepancy between the written note and recorded scores for [OSS Q086](cases/quality/code/oss-q086.md#measured-results).

After changing a family, move the page to its new folder and refresh the indexes, links and OSS catalog from the repository root. Use `pages.py --check` to detect missing, stale or extra Markdown files.

```bash
python benchmark/proposals/pages.py
python benchmark/proposals/oss/bench.py catalog > benchmark/proposals/oss/catalog.md
```
