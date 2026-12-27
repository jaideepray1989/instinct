# Instinct

**Give a modeling agent the code and the experiment history behind a decision.** Instinct connects L1 questions, L2 playbooks and evidence cards to measured outcomes, failures and training costs. It can also propose missing questions and test whether they improve retrieval.

The Python package and command remain `modelgrove`. Historical studies use the original ModelGrove name.

Python 3.10+ · Zero runtime dependencies for the demo · Optional MiniLM search

## Choose a benchmark

In [**Research Proposals**](benchmark/proposals/README.md), an agent suggests changes and earns credit based on 205 recorded experiments. In [**AutoResearch**](benchmark/autoresearch/README.md), an agent trains and evaluates models on **240 ML architecture tasks** across six suites.

| AutoResearch suite | Tasks | When to use it | Example task ID |
|---|---:|---|---|
| [Architecture Search](benchmark/autoresearch/search/README.md) | 20 | Run a reproducible CPU experiment with a public test split. | [`search.dnn.ad-fields`](benchmark/autoresearch/search/quality/dnn/ad-fields.md) |
| [Transfer](benchmark/autoresearch/transfer/README.md) | 50 | Check whether a change works on a private dataset or a shifted workload. | [`transfer.gr.cross-store`](benchmark/autoresearch/transfer/quality/gr/cross-store.md) |
| [Plateau](benchmark/autoresearch/plateau/README.md) | 30 | Resume a stalled search with four trials left, or start from scratch. | [`plateau.slm.statement`](benchmark/autoresearch/plateau/quality/slm/statement.md) |
| [Diagnosis](benchmark/autoresearch/diagnosis/README.md) | 50 | Identify a representation bottleneck before testing one-branch repairs. | [`diagnosis.dnn.probe-244f47`](benchmark/autoresearch/diagnosis/quality/dnn/probe-244f47.md) |
| [Discovery](benchmark/autoresearch/discovery/README.md) | 50 | Beat a strong incumbent on two unseen workloads. [Hard scoring](benchmark/autoresearch/SCORING.md#hard-discovery). | [`discovery.sets.peak-load`](benchmark/autoresearch/discovery/quality/sets/peak-load.md) |
| [Interactions](benchmark/autoresearch/interactions/README.md) | 40 | Predict whether two architectural changes reinforce or interfere with each other. | [`interactions.slm.byte-bigrams`](benchmark/autoresearch/interactions/quality/slm/byte-bigrams.md) |

Each session allows up to eight trials including the starter. The evaluator retrains the locked selection and its comparison model on three matched seeds per workload. [Discovery](benchmark/autoresearch/DISCOVERY.md) uses a stronger incumbent and requires success on two workloads. Interactions also refits the remaining combinations. [Scoring and uncertainty](benchmark/autoresearch/SCORING.md) · [Matched search baselines](benchmark/autoresearch/BASELINES.md) · [Research protocols](benchmark/autoresearch/RESEARCH.md)

[Run an experiment](benchmark/autoresearch/README.md#run-an-experiment) · [Resume a stalled search](benchmark/autoresearch/README.md#resume-a-stalled-search) · [Configuration files](benchmark/autoresearch/README.md#configuration-files) · [Evaluation protocol](benchmark/autoresearch/PROTOCOL.md)

## Research Proposals

[**Browse all 205 proposal cases**](benchmark/proposals/cases/README.md) by [quality](benchmark/proposals/cases/quality/README.md) or [performance](benchmark/proposals/cases/perf/README.md), then by model family or workload. Each page explains the problem, constraints, tested changes, measured results and sources.

Start with [ad conversion prediction](benchmark/proposals/cases/quality/ads/q01-ads-cvr-mixed-features.md) or [Python name completion](benchmark/proposals/cases/quality/code/oss-q084.md). For a blind evaluation, use the [prompt files only](benchmark/proposals/README.md).

For example, a Python editor completed identifiers correctly 43.8% of the time using a training dictionary. Preferring the most recent matching name in the current file raised accuracy to 65.0% across three held-out file splits. [Check the three measurements](benchmark/proposals/oss/data/measurements.jsonl#L84).

Verify the OSS answer keys and raw scores offline with the Python standard library.

```bash
python benchmark/proposals/oss/bench.py validate
```

## Try the modeling assistant in 30 seconds

From the repository root, run these commands. No API key, model download or training job is required.

```bash
python -m modelgrove demo
python -m modelgrove benchmark
python -m modelgrove impact
python -m modelgrove ask recbole "Which optimizer and learning rate control training?" -k 1
```

The demo finds a gap around prediction, links five playbooks to a proposed L1, and tests the change. The evaluation set stays at 7 of 14 complete results, so the graph keeps its original five L1 questions. The proposal remains available for review.

## Does reflection help break a plateau?

[Combined Reflection](benchmark/combined/README.md) uses [30 arXiv papers](benchmark/paper_memory/PAPERS.md), the current validation history and 544 comparisons from related tasks. It suggests up to two feasible changes and updates them after three new trials.

[Selective memory](benchmark/combined/SELECTIVE.md) checks for repeated failures. Full selective memory also asks for a new mechanism after two stalled experiment pairs.

[Complementary generation](benchmark/combined/COMPLEMENTARY.md) looks for a missing experiment while preserving the original plan order. Try `python -m benchmark.combined.reserve --demo`.

[The evidence-gated researcher](benchmark/combined/RESEARCHER.md) tracks the outcomes of earlier hypotheses and designs the next experiment pair from validation feedback.

[Evidence-gated ranking](benchmark/combined/EVIDENCE.md) protects the first choice during a plateau review. A challenger needs comparable measurements or a specific constraint violation to replace it.

[Learn from architecture experiments](benchmark/combined/EXPERIENCE.md) by adding successful and failed validation trials to Combined Reflection. Run `python -m benchmark.combined.discovery` with the CPU dependencies to inspect a plateau review.

On 30 architecture tasks in three orders, **Astra High with Combined Reflection confirmed 45 of 90 breaks** on the primary workload. Plain High confirmed 44 and literature-only High confirmed 47. Replication yielded 56, 53 and 54 respectively. The small lead over plain High remains uncertain. [Compare all three arms](benchmark/combined/RESULTS.md) · [Inspect a decision](benchmark/combined/README.md#inspect-a-decision) · [Original paper-only experiment](benchmark/paper_memory/README.md)

## Start AutoResearch with independent ideas

The [two-round search adapter](REFLECT.md) asks the coding agent for three proposals and scores them before querying the KB. Reflect then filters out unavailable inputs, previously tried changes and ideas without replicated support. The agent can ignore all suggestions. A separate warning can motivate a diagnostic. Each follow-up competes with the best local result. [See the matched no-KB evaluation](benchmark/independent/README.md).

## Let a coding agent choose the next experiment

`reflect` gives the agent a shortlist of implementation evidence, matched validation outcomes and local feedback. The agent selects one idea or abstains. Instinct checks the selection against the current packet and returns the tags to log with the next trial.

```bash
python -m modelgrove memory --db .grove/patio-review.db seed --study patio
python -m modelgrove reflect all "description brand" --dataset music --model dnn --memory .grove/patio-review.db
```

This command shows the offline policy. [Connect your coding agent](REFLECT.md) with a Python callback or a second CLI call. See the [replay and limitations](benchmark/reflect/README.md) before using the policy to skip trials.

## Use experimental memory

The offline example includes **4,626 validation trials** across five datasets and three model families. The DNN popularity adjustment improved NDCG@10 on all three MovieLens 1M seeds and reduced it on all three Amazon Patio seeds. The same implementation needs different advice on these datasets.

```bash
python -m modelgrove memory seed
python -m modelgrove memory compare --study pilot --model dnn --config '{"edit":"pop"}'
python -m modelgrove memory search --outcome failure --model gr -k 1
python -m modelgrove memory trace native/J1/ml100k/gr --target 0.08
python -m modelgrove ask sasrec "How should I set the learning rate?" --memory .grove/memory.sqlite3 --study grid --model gr -k 1
```

Use [the memory guide](MEMORY.md) to record a new run, freeze a history for an agent or export an L1/L2 graph. The [replay audit](benchmark/memory/audit.json) checks both convergence metrics at 80 checkpoints. The [original GPT study](benchmark/native/README.md) measured the impact of a smaller set of outcome cards. The full archive contains target validation data. Keep it separate from blind agent evaluations.

## Choose data for Amazon Patio

Adding product description similarity to the pilot mixed score raised mean held-out NDCG@10 from **0.05353 to 0.05889** across GR, SLM and DNN on the 2014 five-core review dataset. [See the experiment and limits](benchmark/patio/README.md) and [six paper and repository reviews](benchmark/patio/knowledge/README.md).

```bash
python -m modelgrove memory seed --study patio
python -m modelgrove ask patio "Which product description embeddings could help beyond short catalog titles?" --memory .grove/memory.sqlite3 --study patio -k 1
python -m modelgrove memory compare --study patio --config '{"edit":"description"}'
python -m modelgrove evaluate patio --mode hybrid
```

The `patio` graph is also part of `ask all`. Its 108 validation records require explicit loading. The original eight-repository retrieval benchmark and the original archive remain fixed.

## Search eight model repositories

Across 100 new questions, code search found all the required sources in the first three results 66 times. Curated playbooks found them 80 times. An exploratory combination found them **83 times**. The gain was smaller on real issue titles than on authored questions. [Read the comparison and limitations](results/README.md).

| Name | Scope | Graph |
|---|---|---|
| `colbert` | Late interaction, indexing, distillation and recall | [ColBERT](modelgrove/assets/colbert.json) |
| `splade` | Sparse search, sparsity control and postings | [SPLADE](modelgrove/assets/splade.json) |
| `pygaggle` | MiniLM, MonoT5, DuoT5 and BERT reranking | [PyGaggle](modelgrove/assets/pygaggle.json) |
| `rqvae` | Semantic item IDs, quantization and constrained generation | [RQ-VAE Recommender](modelgrove/assets/rqvae.json) |
| `onerec` | Ad recommendation examples, semantic IDs and ranking metrics | [OpenOneRec](modelgrove/assets/onerec.json) |
| `hstu` | Sequential retrieval | [HSTU](modelgrove/assets/hstu.json) |
| `sasrec` | Self-attention for next-item prediction | [SASRec](modelgrove/assets/sasrec.json) |
| `recbole` | SASRec and GRU4Rec pipelines | [RecBole](modelgrove/assets/recbole.json) |

Specify a repository when known. Use `all` to explore across repositories. Every result carries its source links. The following queries work offline.

```bash
python -m modelgrove ask colbert "How to recall all top_k docs?" --mode combined -k 1
python -m modelgrove ask all "Which passage scores come from MonoT5?"
python -m modelgrove impact --json > impact.json
```

## What grows

A modeling decision can reuse several playbooks. Each playbook carries an answer, an action, a check and one or more source citations.

```mermaid
flowchart TD
    A["L1 · How do I produce recommendations?"] --> C["L2 · Score one item or all items?"]
    A --> D["L2 · How do I load a checkpoint?"]
    B["L1 · Why did my ranking metrics change?"] --> C
    B --> E["L2 · Which candidates are excluded?"]
    C --> F["SASRec and GRU4Rec prediction methods"]
    D --> G["Trainer checkpoint state"]
    E --> H["Trainer history mask"]
    classDef decision fill:#def4ed,stroke:#388675,color:#123b33
    classDef book fill:#e7efff,stroke:#5481b7,color:#163655
    classDef source fill:#fff1d9,stroke:#c79c52,color:#4b3719
    class A,B decision
    class C,D,E book
    class F,G,H source
```

The inference parent in the diagram is a candidate. The [proposal](modelgrove/assets/inference.json) contains its exact branches and links. See the [RecBole graph](modelgrove/assets/recbole.json) for the original nodes.

## Harvest another repository

Install the command, then run it on a local checkout. This example pins the same RecBole revision as the curated demo.

```bash
python -m pip install .
git clone https://github.com/RUCAIBox/RecBole.git .grove/RecBole
git -C .grove/RecBole checkout --detach 2d7158418d1181cd2b9f4fca94923d0aa96bf2ad
modelgrove harvest .grove/RecBole --repo RUCAIBox/RecBole -o .grove/draft.json
modelgrove verify .grove/draft.json --source .grove/RecBole
modelgrove ask .grove/draft.json "How is dropout applied?" -k 2
```

Use a clean checkout for verification. At a Git root the harvester reads committed blobs at HEAD, even when the working tree has other changes. In a plain directory it reads local files. Pass the correct GitHub slug to create source permalinks. An output path must be new.

The harvester parses Python syntax and scans simple configuration keys. It uses [15 editable decision templates](modelgrove/taxonomy.py). It never imports the target project. Each draft card records an identifier, a file path, line numbers and SHA-256 digests. Drafts describe **where** a match occurred. Review model selection, overrides and runtime behavior before making a stronger claim. The bundled playbooks are curated examples with that extra context.

## Grow an L1

```bash
modelgrove propose recbole --mode routed -o .grove/inference.json
modelgrove assess recbole .grove/inference.json --mode routed -o .grove/accepted.json
```

1. Group incomplete discovery queries by their required L2 playbooks. A query can belong to several groups.
2. Find repeated gaps. Reuse a matching reviewed template or draft a question from co-occurring playbooks. Review the wording and proposed links.
3. Compare the original and candidate graphs on the evaluation split using the same ranker and the same questions.
4. Write a separate graph only when the candidate passes every check. A `hold` returns a report and leaves the output path untouched.

To add your own questions, copy the [query format](modelgrove/assets/recbole-queries.json). Use the same graph, mode and query file for both commands. Supply `--queries labels.json` and optionally `--template decision.json` to `propose`. The template contains existing L2 IDs. The output includes clusters even when none qualifies for a draft.

```json
[
  {"id": "d1", "query": "How do I score a single movie?", "required": ["predict"], "split": "discovery"},
  {"id": "e1", "query": "What is removed before top-k?", "required": ["full"], "split": "evaluation"}
]
```

This minimal example illustrates the schema. Use more examples for an actual decision. Assign near duplicates a common `group` so they stay on one side. Never use an evaluation split to tune the candidate and then present it as a fresh test.

## Search options

| Mode | How it ranks playbooks | Works offline |
|---|---|---|
| `lexical` | BM25 across L2, L1 and evidence | Any graph and query |
| `hybrid` | 40% lexical and 60% MiniLM similarity to L2 and evidence titles | Bundled examples |
| `routed` | 80% hybrid and 20% best linked L1 similarity | Bundled examples |

For the five new repos, `ask` also supports `code`, `flat` and `combined`. They score the same candidate IDs using the pinned source excerpts, the playbook text, or the mean of code and hybrid scores. The output always displays the linked playbook and evidence. The controls change ranking only. The matched source index covers the selected evidence, so use a separate code search for other files.

For new semantic queries, install the optional encoder. The first command below installs dependencies. The second downloads the pinned MiniLM model on first use. Encoding runs locally. For offline use, replace `online` with a directory containing the same model and tokenizer files.

```bash
python -m pip install '.[semantic]'
modelgrove ask recbole "How do I protect validation from a random split?" --mode routed --encoder online
```

## Reproduced results

Complete@3 counts queries for which the top three include every required playbook. Recall@3 averages the fraction found for each query.

| Corpus | Questions | Lexical | Hybrid | Routed |
|---|---:|---:|---:|---:|
| HSTU | 24 | 19 | 20 | 20 |
| SASRec | 27 | 12 | 15 | 15 |
| RecBole | 30 | 15 | 17 | 17 |
| ColBERT | 22 | 16 | 19 | 19 |
| SPLADE | 21 | 16 | 17 | 17 |
| PyGaggle | 22 | 14 | 16 | 16 |
| RQ-VAE Recommender | 22 | 13 | 16 | 16 |
| OpenOneRec | 13 | 10 | 12 | 12 |
| **Complete@3** | **181** | **115** | **132** | **132** |
| **Recall@3** | | **70.4%** | **80.4%** | **80.4%** |

Direct L1 embeddings did not increase complete retrieval in this sample. The [evaluation notes](EVALUATION.md) describe sampling, the six checks for promotion and the limits of these results. The benchmark measures playbook retrieval. It does not train recommenders or measure downstream model quality.

## Development

```bash
python -m unittest discover -s tests -v
python -m modelgrove --help
```

The [GitHub Actions workflow](.github/workflows/test.yml) runs tests and exercises a clean package installation. To rebuild the cache after changing the bundled examples, install the semantic dependencies and run `python -m scripts.rebuild_cache`. Optional local model weights can be supplied as the first argument.
