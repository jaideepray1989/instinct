# The modeling assistant

[Install the package](quickstart.md) · [Python API and memory](../MEMORY.md) · [Agent integration](../REFLECT.md) · [Architecture benchmark](evaluation.md)

Search implementation evidence, compare experiments and test whether a new question improves retrieval. Commands that refer to files assume a repository checkout.

## Try the modeling assistant in 30 seconds

From the repository root, run these commands. With the installed package, substitute `instinct` for `python -m core`. No API key, model download or training job is required.

```bash
python -m core demo
python -m core benchmark
python -m core impact
python -m core ask sequence "How does learning rate warmup work?" -k 1
python -m core ask ranking "How can I remove popularity bias?" -k 1
```

Both catalogs come from [small local functions](../core/tutorial.py). The assistant computes the index, code references and similarity features when you call it. It ships no external source index, issue archive, encoder weights or experiment logs. Use `sequence` for attention decisions, `ranking` for scorer ablations, or `all` for a joint query.

The demo finds incomplete answers about sequence leakage on four discovery questions. A proposed topic links three checks for causality, padding and context length. The lexical search improves from three to four complete answers on four separate evaluation questions. The other modes keep the original graph because they found only two groups of misses on discovery. All these questions are hand-authored teaching examples. They cannot establish a ranking advantage on new repositories.

### Upgrading an existing installation

If you used `modelgrove`, [install the new distribution](quickstart.md#try-the-assistant) in a fresh environment. Replace the old command with `instinct` and change installed Python imports to `instinct_core`. The default ledger is still `.grove/memory.sqlite3`. New tutorial citations point to `core/tutorial.py`; verify older citations against their original checkout.

Version 0.6 replaces the old repository names with `sequence` and `ranking`. Pass your own graph path to inspect another implementation. The only built-in seed study is `tutorial`. Existing SQLite ledgers stay on your machine and remain readable. Installing the package leaves earlier records untouched. Review any old ledger before sharing it, and use a new database for the tutorial.

## Inspect outcomes with a local ledger

```bash
python -m core memory --db .grove/tutorial.db seed
python -m core memory --db .grove/tutorial.db compare --model dnn --config '{"edit":"no_pop"}'
python -m core reflect ranking "description brand" --dataset target --model dnn --memory .grove/tutorial.db
```

The [tutorial](../MEMORY.md) runs a synthetic ranking simulation on your machine. Removing the popularity feature improves accuracy on one population and hurts it on another. The [review API](../REFLECT.md) preserves both outcomes. Keep this example database separate from your own measurements.

## Does reflection help break a plateau?

[See the four-policy Astra Max comparison](../results/complementary/README.md) for 50 Hard Discovery cases and 200 research plans.

[Combined Reflection](../benchmark/combined/README.md) uses [30 arXiv papers](../benchmark/paper_memory/PAPERS.md), the current validation history and 544 comparisons from related tasks. It suggests up to two feasible changes and updates them after three new trials.

[Selective memory](../benchmark/combined/SELECTIVE.md) checks for repeated failures. Full selective memory also asks for a new mechanism after two stalled experiment pairs.

[Complementary generation](../benchmark/combined/COMPLEMENTARY.md) looks for a missing experiment while preserving the original plan order. Try `python -m benchmark.combined.reserve --demo`.

[The evidence-gated researcher](../benchmark/combined/RESEARCHER.md) tracks the outcomes of earlier hypotheses and designs the next experiment pair from validation feedback.

[Evidence-gated ranking](../benchmark/combined/EVIDENCE.md) protects the first choice during a plateau review. A challenger needs comparable measurements or a specific constraint violation to replace it.

[Learn from architecture experiments](../benchmark/combined/EXPERIENCE.md) by adding successful and failed validation trials to Combined Reflection. Run `python -m benchmark.combined.discovery` with the CPU dependencies to inspect a plateau review.

On 30 architecture tasks in three orders, **Astra High with Combined Reflection confirmed 45 of 90 breaks** on the primary workload. Plain High confirmed 44 and literature-only High confirmed 47. Replication yielded 56, 53 and 54 respectively. The small lead over plain High remains uncertain. [Compare all three arms](../benchmark/combined/RESULTS.md) · [Inspect a decision](../benchmark/combined/README.md#inspect-a-decision) · [Original paper-only experiment](../benchmark/paper_memory/README.md)

## Harvest another repository

Run these commands from a source checkout to try the harvester on the local example. You can replace the input directory with a checkout you are authorized to inspect.

```bash
mkdir -p .grove/source
cp core/tutorial.py .grove/source/model.py
python -m core harvest .grove/source -o .grove/draft.json
python -m core verify .grove/draft.json --source .grove/source
python -m core ask .grove/draft.json "learning rate" -k 2
```

The harvester reads committed blobs at Git roots and local files in plain directories. Add `--repo OWNER/REPO` at a Git root for commit permalinks. Use the same revision to verify the result. Choose a new output path on every run.

The harvester parses Python syntax and scans configuration keys using [decision templates](../core/taxonomy.py). It never imports the target project. Check the effective model, runtime overrides and validation budget before following a draft action. Keep harvested graphs local unless you have rights to share their contents.

## Test a new topic

```bash
python -m core propose sequence --mode lexical -o .grove/leakage.json
python -m core assess sequence .grove/leakage.json --mode routed
python -m core assess sequence .grove/leakage.json --mode lexical -o .grove/accepted.json
```

A graph contains topics, decisions and source cards. Proposals add a topic above existing decisions. The [promotion rules](../core/grow.py) require at least three decisions, five evidence cards and three groups of discovery misses for one decision. Near-duplicate topics fail. Evaluation must improve the count of questions where all target decisions appear in the top three. At most 1% of evaluation questions may regress. The `--out` option writes a new graph only after promotion.

For your own graph pass `--queries PATH` to `evaluate`, `propose` or `assess`. Supply a JSON list of objects containing unique `id`, query text in `query` and a list of decision IDs in `required`. Use `split` values `discovery` or `evaluation` and keep related queries in a common `group` on a single split.

## Search options

* **Lexical** ranks questions, actions and evidence using BM25. This is the default for `ask`.
* **Hybrid** mixes lexical and cosine similarity. By default the vectors count words and character trigrams. **Routed** also scores the parent topic.
* **Code**, **flat** and **combined** compare the tutorial function bodies, decision text and an equal-weight mix of code and hybrid scores. Run `python -m core impact --json` for paired results on the same decisions.
* For optional MiniLM features, install `python -m pip install '.[semantic]'` and use `--mode hybrid --encoder online` or `--encoder /path/to/local/model`. The online option downloads the pinned encoder. All queries and documents in a search use the same encoder. The default offline modes require only the standard library.

Try [the audit script](../examples/audit.py) or [the memory example](../examples/agent_memory.py) to inspect these operations in Python.
