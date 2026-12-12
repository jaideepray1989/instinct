# ModelGrove

**Turn ML repositories into questions you can answer with code.** ModelGrove links modeling decisions to playbooks and source evidence. When users miss the guidance they need, it proposes a new question and measures whether that question helps.

Python 3.10+ · Zero runtime dependencies for the demo · Optional MiniLM search

## Try it in 30 seconds

From the repository root, run these commands. No API key, model download or training job is required.

```bash
python -m modelgrove demo
python -m modelgrove benchmark
python -m modelgrove ask recbole "Which optimizer and learning rate control training?" -k 1
```

The demo finds a gap around prediction, links five playbooks to a proposed L1, and tests the change. The evaluation set stays at 7 of 14 complete results, so the graph keeps its original five L1 questions. The proposal remains available for review.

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
| **Complete@3** | **81** | **46** | **52** | **52** |
| **Recall@3** | | **65.4%** | **74.7%** | **74.7%** |

Direct L1 embeddings did not increase complete retrieval in this sample. The [evaluation notes](EVALUATION.md) describe sampling, the six checks for promotion and the limits of these results. The benchmark measures playbook retrieval. It does not train recommenders or measure downstream model quality.

## Development

```bash
python -m unittest discover -s tests -v
python -m modelgrove --help
```

The [GitHub Actions workflow](.github/workflows/test.yml) runs tests and exercises a clean package installation. To rebuild the cache after changing the bundled examples, install the semantic dependencies and run `python -m scripts.rebuild_cache`. Optional local model weights can be supplied as the first argument.
