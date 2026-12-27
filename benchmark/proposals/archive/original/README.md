# WinningIdeaBench

WinningIdeaBench asks a researcher to rank five changes to a real ML system. A judge maps the ideas to the team's recorded interventions. A hit means the researcher identified a change that performed best in that specific study.

| Group | Cases | Measured alternatives |
|---|---:|---:|
| Recommendation, ads and search | 32 | 132 |
| Other ML quality problems | 22 | 90 |
| Performance | 18 | 75 |

## Run it

From this directory, run the local checks with Python 3.10 or later.

```bash
python -m winidea validate
python -m unittest discover -s tests
```

Use a separate proposer and judge. The following commands contact the configured providers and may incur charges. Pass only the blind prompt to the proposer and keep tools disabled.

```bash
python -m winidea run --model "$PROPOSER" --case q01-ads-cvr-mixed-features --out runs/ideas.jsonl
python -m winidea judge runs/ideas.jsonl --judge "$JUDGE" --out runs/judged.jsonl
python -m winidea report runs/judged.jsonl
python -m winidea check-judge --judge "$JUDGE"
```

Use a provider prefix with the model ID. For offline generation replay, use `replay:/path/to/replies.jsonl` as the proposer. Store one JSON object per line with `case_id`, `sample` and the raw reply string in `text`. The judge still requires its own provider.

| Prefix | Route | Configuration |
|---|---|---|
| `copilot:` | GitHub Copilot CLI | Sign in with the CLI. Disable external tools and MCP servers. |
| `anthropic:` | Anthropic Messages | `ANTHROPIC_API_KEY` |
| `openai:` | OpenAI Responses or compatible API | `OPENAI_API_KEY`, optional `OPENAI_BASE_URL` |
| `chat:` | OpenAI-compatible Chat Completions | `OPENAI_API_KEY`, optional `OPENAI_BASE_URL` |

## Data

* [Prompts](data/cases.jsonl) contain the situation, objective and constraints.
* [Answer keys](data/answers.jsonl) identify the original sources, intervention matching rules, measured effects and caveats.
* [Calibration items](data/judge_gold.jsonl) test 216 matches before an evaluation.

Cases q08, q38 and q53 have documented co-winners. Cases q37 through q39 use the same underlying study. Some sources give a month of publication without a day. Public examples can be familiar to a model, and the cases differ in statistical power. A successful match does not establish that the intervention will work in another setting.

## Adding a case

Use an independent public source comparing several changes on one task. Record the metric, control, practical constraints, all tested effects, source locator and caveats. Write a prompt that withholds the interventions and winners. Add three judge examples, including a plausible untested change. Update counts, fixtures, checksums and the [reader's guide](../../README.md#maintaining-the-case-pages), then rerun validation.

## Licence

WinningIdeaBench provides its code under [Apache 2.0](LICENSE) and its original data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each [answer](data/answers.jsonl) links to its underlying study. Those sources retain their own terms. The measurements behind q37 through q39 come from [autolab-ai/EV-estimation](https://github.com/autolab-ai/EV-estimation) under the [MIT license](../../../../THIRD_PARTY.md#mit-notices), © 2026 Autolab AI.

Instinct adapted the original collection by using source locators in place of quotation excerpts, organizing the cases into Markdown pages with result tables and consolidating the CLI filters and matching checks from the Apache-licensed evaluator. The original winners and measurement values are preserved. Retain this credit, the source links, license and description of changes with redistributed adaptations.
