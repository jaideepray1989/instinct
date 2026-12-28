# The modeling assistant

The assistant helps you decide what to try next in a model.

- **Search** notes about implementation choices. Each answer points to the code behind it.
- **Record** your validation experiments in a local SQLite file, including the failures.
- **Review** a new idea against earlier results before you spend compute on it.
- **Scan** your own Python project into a searchable draft.

By default it needs only the Python standard library and works offline. It is separate from the [architecture benchmark](evaluation.md), which trains and scores models.

[Install it](quickstart.md#try-the-assistant) · [Record experiments](../MEMORY.md) · [Connect a coding agent](../REFLECT.md)

## Try the modeling assistant in 30 seconds

Run these from the root of a checkout. If you installed the package, type `instinct` in place of `python -m core`.

```bash
python -m core demo
python -m core ask sequence "How does learning rate warmup work?" -k 1
python -m core ask ranking "How can I remove popularity bias?" -k 1
```

`ask` prints JSON. The `playbook` part holds the answer, what to change and what to check. The `evidence` part lists the file and lines behind it.

There are two built-in catalogs. Use `sequence` for attention models, `ranking` for scoring features, or `all` to search both. They are small teaching examples built from [local functions](../core/tutorial.py). They show how the tool works and say nothing about how well it would search your repository.

## Commands

| Command | Use it to |
|---|---|
| `demo` | Watch a new topic being proposed and tested |
| `ask` | Find notes and code for a question |
| `memory` | [Record, search and compare experiments](../MEMORY.md) |
| `reflect` | [Review an idea against earlier results](../REFLECT.md) |
| `harvest` | [Scan your own code](#harvest-another-repository) |
| `verify` | Check a catalog's links and source lines |
| `evaluate` | Score search on questions with known answers |
| `propose`, `assess` | [Draft a topic, then test it](#test-a-new-topic) |
| `benchmark`, `impact` | Compare [search methods](#search-options) on the built-in questions |

Add `--help` to any command to see its options.

## Keep a record of what worked

This example simulates two groups of products. Removing the popularity feature helps one group and hurts the other. The ledger keeps both results, and the review shows them together.

```bash
python -m core memory --db .grove/tutorial.db seed
python -m core memory --db .grove/tutorial.db compare --model dnn --config '{"edit":"no_pop"}'
python -m core reflect ranking "description brand" --dataset target --model dnn --memory .grove/tutorial.db
```

Keep this practice file apart from your own measurements. The [memory guide](../MEMORY.md#record-a-new-experiment) shows how to log real experiments.

## Harvest another repository

`harvest` turns a Python project into a draft catalog. This example scans one local file. Replace `.grove/source` with a project you have permission to inspect.

```bash
mkdir -p .grove/source
cp core/tutorial.py .grove/source/model.py
python -m core harvest .grove/source -o .grove/draft.json
python -m core verify .grove/draft.json --source .grove/source
python -m core ask .grove/draft.json "learning rate" -k 2
```

- **It never runs the project.** It parses Python syntax and looks for configuration keys using [decision templates](../core/taxonomy.py).
- **At the root of a Git repository it reads the last commit**, so uncommitted edits are ignored. In a plain folder it reads the files as they are.
- **For links to GitHub**, add `--repo OWNER/REPO` at the root of a Git repository. Verify against the same revision.
- **Use a new output path** each time.

The result is a draft. Check the actual model, runtime overrides and your validation budget before you act on it. Share a catalog only if you have the rights to its contents.

## Test a new topic

A catalog has topics, the decisions under them and source cards. When search misses several related questions, `propose` drafts a topic that groups the right decisions. `assess` accepts it only if search improves on separate questions.

```bash
python -m core propose sequence --mode lexical -o .grove/leakage.json
python -m core assess sequence .grove/leakage.json --mode routed
python -m core assess sequence .grove/leakage.json --mode lexical -o .grove/accepted.json
```

The second command answers `hold` and the third answers `promote`. The [rules](../core/grow.py) require all of these:

- The topic covers at least three decisions and five source cards.
- Search missed at least three separate groups of questions for one decision.
- The topic isn't nearly the same as an existing one.
- More evaluation questions find all their decisions in the top three results.
- At most 1% of evaluation questions get worse.

`-o` on `assess` writes a new catalog only when the topic is accepted.

To use your own catalog, pass `--queries PATH` to `evaluate`, `propose` or `assess`. The file is a JSON list. Each item needs a unique `id`, the question as `query`, a list of decision IDs as `required`, and a `split` of `discovery` or `evaluation`. Give related questions the same `group`, and keep each group in one split.

## Search options

| Mode | How it ranks |
|---|---|
| `lexical` | Matching words (BM25) in questions, actions and evidence. The default for `ask`. |
| `hybrid` | Matching words mixed with similarity between words and character trigrams. |
| `routed` | The hybrid score plus the score of the parent topic. |
| `code`, `flat`, `combined` | For comparison only: function bodies, decision text, and an equal mix of code and hybrid scores. |

`python -m core impact --json` prints paired results for these methods on the same questions.

All of these work offline. For semantic search with a MiniLM encoder, run `python -m pip install '.[semantic]'` in a checkout and add `--mode hybrid --encoder online`, which downloads a pinned model. Use `--encoder /path/to/local/model` for a copy you already have.

## Use it from Python

Two short programs show the same operations through the Python API. Run them from the root of a checkout.

```bash
python -m examples.audit
python -m examples.agent_memory
```

[`audit.py`](../examples/audit.py) searches a catalog, reads its citations and tests a new topic. [`agent_memory.py`](../examples/agent_memory.py) compares recorded experiments and includes an adapter for your own trainer.

## How the benchmark uses it

The memory studies use this ledger and review code to help an agent improve architectures. **The results so far are mixed.** [Compare the policies](../LEADERBOARD.md)

| Policy | What it does |
|---|---|
| [Combined Reflection](../benchmark/combined/README.md) | Uses [30 arXiv papers](../benchmark/paper_memory/PAPERS.md), the current search and 544 comparisons from related tasks to suggest up to two changes. |
| [Selective memory](../benchmark/combined/SELECTIVE.md) | Checks each draft for repeated failures and looks deeper when a search stalls. |
| [Evidence-gated researcher](../benchmark/combined/RESEARCHER.md) | Tracks earlier hypotheses and designs the next two experiments from validation feedback. |
| [Evidence-gated ranking](../benchmark/combined/EVIDENCE.md) | Protects the first choice. A challenger needs comparable measurements or a broken constraint to replace it. |
| [Complementary generation](../benchmark/combined/COMPLEMENTARY.md) | Looks for an experiment the draft missed. Try `python -m benchmark.combined.reserve --demo`. |
| [Learning from experiments](../benchmark/combined/EXPERIENCE.md) | Feeds successful and failed trials back into the review. |

In one study, Astra High worked on 30 stalled searches in three orders. With Combined Reflection it confirmed 45 of 90 breaks. Without help it confirmed 44, and with papers alone 47. On a second workload the counts were 56, 53 and 54. The lead over plain Astra High is small and uncertain. [Compare all three](../benchmark/combined/RESULTS.md) · [Inspect a decision](../benchmark/combined/README.md#inspect-a-decision)

## Upgrading an existing installation

The command used to be called `modelgrove`. [Install the new package](quickstart.md#try-the-assistant) in a fresh environment, type `instinct` instead and import `instinct_core` in Python.

- **Your ledger still works.** The default file is still `.grove/memory.sqlite3`, and installing the package doesn't change it. Use a separate database for the tutorial, and review an old ledger before you share it.
- **Catalog names changed in version 0.6.** The built-in catalogs are now `sequence` and `ranking`, and the only built-in study is `tutorial`. Pass a file path to use another catalog.
- **Citations moved.** New tutorial citations point to `core/tutorial.py`. Verify older ones against the checkout they came from.
