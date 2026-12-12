# How ModelGrove tests a new decision

The [eight-repository evaluation](results/README.md) covers 181 questions and compares the new repositories with direct source search. This document describes the original three-corpus baseline and the L1 promotion protocol.

## Original scope and provenance

The examples include 15 repository-specific decisions, 49 playbooks and 70 evidence cards. The same L2 can have multiple parents. Card citations use commit permalinks, file fingerprints and inclusive source ranges.

| Example | Pinned source | Labels | Playbooks | Cards |
|---|---|---|---:|---:|
| HSTU | [generative-recommenders](https://github.com/meta-recsys/generative-recommenders/tree/b15aabbba0b56571985101de45e7420ef9386a2b) | [24 authored questions](modelgrove/assets/hstu-queries.json) | 14 | 21 |
| SASRec | [SASRec.pytorch](https://github.com/pmixer/SASRec.pytorch/tree/26a8fa880f312c3700f8dcca5512d5854b257f4e) | [27 issue titles](modelgrove/assets/sasrec-queries.json) | 17 | 22 |
| RecBole | [RecBole](https://github.com/RUCAIBox/RecBole/tree/2d7158418d1181cd2b9f4fca94923d0aa96bf2ad) | [30 issue titles](modelgrove/assets/recbole-queries.json) | 18 | 27 |

The 57 issue records link to their authors and original discussions. One reviewer selected and labeled the issues. HSTU uses questions authored for the earlier study. Query topics repeat, and the examples share a domain. Treat scores as descriptive.

The offline cache stores 384-dimensional vectors from [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41). It contains input hashes and vectors for the bundled inputs. Model weights and upstream training data are excluded. Encoding uses masked mean pooling, L2 normalization and a 256-token limit.

## Ranking and measurement

For each query, BM25 scores three collections independently. Divide scores within each collection by the highest positive score. Give the L2 text 65%, the best connected parent among the two highest scoring L1s 25%, and the best connected card 10%. For hybrid retrieval, normalize this lexical score and the nonnegative L2 embedding similarities independently before blending. Routed search adds the strongest nonnegative cosine similarity to a linked L1 question and its branch conditions. Break ties by playbook ID. Return up to three positive results.

Run `python -m modelgrove evaluate recbole --mode routed` for ranked IDs and missing labels per query. Complete retrieval is a strict subset check. A question requiring two playbooks receives half recall if just one is present and receives zero complete credit.

## RecBole inference proposal

This is a retrospective replay. Earlier work inspected all 30 questions before the split. A production decision needs new queries from a later period or an independent reviewer.

* Discovery contains the first 15 issues by issue number plus 1848, grouped with 506 because they ask nearly the same question.
* The remaining 14 form the comparison set. The same frozen graph, scorer and labels apply before and after the change.
* Four distinct discovery groups missed complete coverage on questions requiring prediction. A reviewed template adds five L2 links covering eight unique cards. The candidate introduces no new L2 text or evidence.
* Across all 30 questions, lexical retrieval improved from 15 to 16. The single win was discovery issue 632. Hybrid and routed search each stayed at 17.
* On the 14 comparison queries each mode stayed at 7 complete results. The proposed L1 therefore stays out of the active graph.

### Default acceptance checks

| Check | Rule |
|---|---|
| Breadth | At least three distinct L2 playbooks |
| Grounding | At least five distinct linked evidence cards |
| Demand | At least three incomplete discovery groups sharing a proposed child |
| Novelty | Maximum Jaccard similarity below 0.85 against every existing L1, using both question terms and child sets |
| Lift | More evaluation questions have complete top-three coverage |
| Regressions | At most 1% of all evaluation questions change from complete to incomplete |

These thresholds are initial policy choices. A small test set can pass on a single win. Inspect the paired wins and losses before adopting a graph. A passing decision alone does not establish statistical significance. The synthetic positive test only exercises the publication path.

## Source integrity

The two historical HSTU and SASRec fixtures use normalized text fingerprints. They normalize line endings and remove trailing newline characters. RecBole and new static drafts hash raw file bytes. All span digests use the selected lines joined by a single newline. The verifier also checks the line bounds and rejects paths outside the checkout.

The scanner skips hidden directories, common build and vendor paths, likely credential filenames, symlinks, and files above two million bytes. It supports Python plus simple key patterns in JSON, TOML, YAML and Gin. It can miss dynamic configuration and flag inactive code. Review generated metadata before sharing a graph from a private checkout.
