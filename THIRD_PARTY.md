# Sources and reuse

The [Apache License 2.0](LICENSE) applies to original Instinct code. Third-party
material retains its own terms. This release includes source excerpts, issue
text, references and derived measurements. Check the terms for the specific
inputs you plan to redistribute. A source citation identifies provenance and
does not itself grant reuse rights.

## Bundled in the Python package

* The curated graphs and query files in `modelgrove/assets` cite upstream authors
  and revisions. See the [HSTU, SASRec and RecBole inventory](https://github.com/jaideepray1989/Instinct/blob/main/EVALUATION.md)
  and the [five additional projects and issue samples](https://github.com/jaideepray1989/Instinct/blob/main/results/README.md).
  The compressed source index includes excerpts from ColBERT, SPLADE, PyGaggle,
  RQ-VAE Recommender and OpenOneRec. Follow the individual source permalinks
  for context, authorship and upstream notices.
* The semantic cache holds vectors computed with
  [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41).
  The optional encoder downloads model files separately when requested.
* The [validation ledgers](https://github.com/jaideepray1989/Instinct/blob/main/MEMORY.md)
  contain experiment records. The [benchmark methodology](https://github.com/jaideepray1989/Instinct/blob/main/benchmark/METHODS.md)
  and [Patio study](https://github.com/jaideepray1989/Instinct/blob/main/benchmark/patio/README.md)
  describe the underlying datasets and experiments.

## Additional sources in the research checkout

* The imported proposal collections preserve the [original](https://github.com/jaideepray1989/Instinct/blob/main/benchmark/proposals/archive/original/LICENSE)
  and [SLM](https://github.com/jaideepray1989/Instinct/blob/main/benchmark/proposals/archive/slm/LICENSE)
  licenses and their release archives. Each [case page](https://github.com/jaideepray1989/Instinct/tree/main/benchmark/proposals/cases)
  links to the associated sources.
* The [OSS experiments](https://github.com/jaideepray1989/Instinct/tree/main/benchmark/proposals/oss)
  use installed libraries, including scikit-learn and its sample datasets.
  The [paper index](https://github.com/jaideepray1989/Instinct/blob/main/benchmark/paper_memory/PAPERS.md)
  credits individual arXiv works. Refer to each paper for its license.
* Dependencies, externally downloaded datasets and model weights have their own
  licenses and access conditions. Review those terms before running an experiment
  that fetches external inputs or sharing any derived artifact.
