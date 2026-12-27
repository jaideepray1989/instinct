# How much does Instinct help?

[Architecture and memory scorecard](complementary/README.md) · [All benchmark results](../docs/results.md)

**The combination of code and curated playbooks found all required evidence for 83 of 100 questions.** Code search alone succeeded on 66. The largest gains came from questions written for the benchmark. In 40 public issue titles, the combined method won six cases and lost two against code search.

Use repository identity as a search filter when available. Keep the source search alongside the curated playbooks. Test the combination on new questions before making it the default.

## What was measured

For each query we labeled one or two source excerpts that an engineer should inspect. Complete@3 requires all labeled excerpts among the first three hits. Every new playbook maps to exactly one source excerpt. All scoped methods have the same 14 candidate excerpts per repository. Only the representation and scoring method change.

The source control is deliberately strong. It already knows which 14 passages to consider. A user searching a whole repository faces many more candidates. This test isolates the value of writing and organizing guidance for those passages. It cannot establish whether a generated answer is correct, whether an issue is fixed, or whether CTR or NDCG improves after training.

| Query set | N | Code | Flat playbooks | KB | Code + KB |
|---|---:|---:|---:|---:|---:|
| Public issue titles | 40 | 27 | 26 | 26 | **31** |
| Authored modeling questions | 60 | 39 | 53 | **54** | 52 |
| **All new questions** | **100** | **66** | **79** | **80** | **83** |
| Require two excerpts, subset | 29 | 14 | 15 | 17 | **19** |
| Same issues with more context, separate rerun | 40 | 29 | 27 | 29 | **35** |

The last two rows overlap the first 100 questions. The context check adds a newline and the first 400 body characters to each title. The combined method recovered six additional cases with zero losses versus code in this rerun. It reuses the same labels and issues.

### Where it helped

| Source and revision | Scope | Issues + probes | Code | KB | Combined | Combined gain |
|---|---|---:|---:|---:|---:|---:|
| [ColBERT](https://github.com/stanford-futuredata/ColBERT/tree/cc4f3dc91c0b45d2d08c251d9d95178285c65f1c) | Token interaction and search budgets | 10 + 12 | 15 | 19 | 20 | +22.7 pp |
| [SPLADE](https://github.com/naver/splade/tree/8dcd33a054d790e74aceda25b128c1b188c5d9c1) | Sparse retrieval and distillation | 9 + 12 | 13 | 17 | 15 | +9.5 pp |
| [PyGaggle](https://github.com/castorini/pygaggle/tree/08339dd31f58ef40fbaa109726402e164eeba125) | Pointwise and pairwise reranking | 10 + 12 | 16 | 16 | 17 | +4.5 pp |
| [RQ-VAE Recommender](https://github.com/EdoardoBotta/RQ-VAE-Recommender/tree/16371a50750b9965f8f57501b74cad6b75ca8826) | Generating semantic item IDs | 10 + 12 | 12 | 16 | 19 | +31.8 pp |
| [OpenOneRec](https://github.com/Kuaishou-OneRec/OpenOneRec/tree/a969edcadd579a06c1966ae1db5984e02f48beff) | Ad examples, video labels and evaluation | 1 + 12 | 10 | 12 | 12 | +15.4 pp |

The gain column is the percentage-point difference from code. The small samples and different question mixes make the per-repository estimates noisy. In particular, OpenOneRec has only one public issue in this set. Its ad results primarily reflect authored questions.

### What contributed

| Scoring method | Any correct first hit | Complete@3 | Recall@3 | MRR@3 |
|---|---:|---:|---:|---:|
| Code, BM25 | 43% | 58% | 64.0% | 0.555 |
| Code, MiniLM | 49% | 57% | 65.5% | 0.597 |
| Code, hybrid | 56% | 66% | 73.0% | 0.670 |
| Flat playbooks, hybrid | 69% | 79% | 85.0% | 0.788 |
| Graph, lexical | 60% | 69% | 74.5% | 0.687 |
| Graph, hybrid | 67% | 80% | 85.0% | 0.773 |
| Graph with added parent embeddings | 67% | 80% | 85.0% | 0.773 |
| Equal mix of code and graph | 70% | 83% | 87.0% | 0.797 |

Recall@3 credits the fraction of required excerpts found. MRR@3 gives reciprocal rank credit for the first relevant hit, or zero for a miss. The flat control includes the question, answer, suggested action, check and evidence title. It recovered 13 of the 14 net gains from code to the graph. Adding graph routing to flat retrieval produced three wins and two losses. Giving L1 embeddings additional weight produced no change in complete coverage.

The code index uses the path, enclosing class and function names and exact cited lines. Compound identifiers are split. Code and flat search combine 40% normalized BM25 and 60% normalized MiniLM similarity, as does graph retrieval after its lexical hierarchy. The [original protocol](../EVALUATION.md) defines the hierarchy. The combined method takes the arithmetic mean of the two hybrid scores per candidate before choosing three hits.

### Where the KB failed

* In [ColBERT issue 382](https://github.com/stanford-futuredata/ColBERT/issues/382), code missed the relevant passage. The graph and combined ranking put [search budget defaults](https://github.com/stanford-futuredata/ColBERT/blob/cc4f3dc91c0b45d2d08c251d9d95178285c65f1c/colbert/searcher.py#L106-L131) first.
* In [SPLADE issue 1](https://github.com/naver/splade/issues/1), direct code search located both the term activation and penalty paths. Combined search favored export and pruning over the penalty. The issue body restored that missing evidence.
* Pooling all repositories reduced complete coverage on the original 81 queries from 38 with three repositories to 30 with eight. With repository scope fixed, all original 52 successes were retained. For the new questions, the pooled graph found 61 complete results versus 80 with scope. A relevant passage from a different implementation does not earn credit.

### What required review

The Python-only scan saw 1,405 files and emitted 1,557 draft cards. The existing identifier templates matched a line in just 26 of the 70 curated passages. Only 33 of 100 questions had all labeled passages touched by this scan. This is a source coverage check before ranking, with no requirement that the matched identifier actually explains the behavior. Reviewers still need to trace the implementation and write the playbooks.

| Repository | Python files | Draft cards | Target passages touched | Questions with every target touched |
|---|---:|---:|---:|---:|
| ColBERT | 114 | 89 | 7/14 | 10/22 |
| SPLADE | 55 | 78 | 4/14 | 5/21 |
| PyGaggle | 97 | 116 | 8/14 | 12/22 |
| RQ-VAE Recommender | 34 | 70 | 5/14 | 5/22 |
| OpenOneRec | 1,105 | 1,204 | 2/14 | 1/13 |

### Evidence and limitations

The five graphs and labels were fixed before the first retrieval comparison. The same author wrote 60 questions after reading the code and playbooks, selected 40 relevant English issues, and assigned labels using issue context. The issue text came from the original repositories. Topic overlap, single-reviewer judgments and selected coverage limit generalization. A relevant passage can help investigate an issue without fully answering it. Results for cases outside the 70 selected passages are unknown.

Paired, two-sided exact McNemar tests use complete retrieval as the outcome. Graph versus code had 25 wins and 11 losses across all 100 questions (p = 0.029), and seven wins and eight losses on public titles (p = 1.00). The 50/50 combination was added after seeing those results. It had 20 wins and three losses overall (p = 0.00049), six wins and two losses on titles (p = 0.289), and six wins with no losses on the context rerun (p = 0.031). Treat these as descriptive. The repeated topics violate a simple independence assumption and the exploratory tests have no multiple-testing correction.

## Reproduce the numbers

Run from the repository root with Python 3.10 or later. The first three commands run offline. The exporter reads the recorded context rankings from this directory.

```bash
python -m modelgrove impact
python -m modelgrove impact --json > impact.json
python -m scripts.export_results
```

[Metrics](metrics.csv) · [Paired wins and losses](paired.csv) · [All 181 rankings](rankings.csv) · [Issue context rerun](issue-context.csv)

To independently rebuild from upstream, use a clean checkout. The commands below fetch the pinned Python snapshots, MiniLM weights and live issue bodies. Edits to public issues can change the last result. The context CSV includes input digests to detect drift. The snapshots are read as source text.

```bash
python -m pip install '.[semantic]'
python -m scripts.snapshots .grove/sources
python -m scripts.audit_harvest .grove/sources
python -m scripts.rebuild_cache
python -m scripts.build_source_index .grove/sources
python -m scripts.issue_context > .grove/issue-context.csv
```

The input JSON files in [modelgrove/assets](../modelgrove/assets) contain labels, provenance and links to each issue. Source helpers check the file and span digests against all 28 cited files. The two compressed indexes contain vectors and lexical features for offline replay. They contain no model weights.
