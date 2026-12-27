# Sources and reuse

The [Apache License 2.0](LICENSE) covers original Instinct code. Other authors
retain their rights in their work. This inventory covers the full research
checkout, including assets also present in the original `modelgrove` wheel.
For a smaller package or bundle, check which files it actually contains.
Citations identify sources. Permission to reuse material depends on its terms.

## Search assets

Paths here are relative to `modelgrove/assets/`. The [first three projects](https://github.com/jaideepray1989/Instinct/blob/main/EVALUATION.md)
and [five additional projects](https://github.com/jaideepray1989/Instinct/blob/main/results/README.md)
have curated summaries, file and line hashes, and source links in their JSON graphs.

| Graph | Upstream terms at the cited revision |
|---|---|
| `hstu.json` | [Meta generative-recommenders](https://github.com/meta-recsys/generative-recommenders/blob/b15aabbba0b56571985101de45e7420ef9386a2b/README.md#license) · Apache 2.0 with separate terms for some kernels |
| `sasrec.json` | [SASRec.pytorch](https://github.com/pmixer/SASRec.pytorch/blob/26a8fa880f312c3700f8dcca5512d5854b257f4e/LICENSE) · Apache 2.0 |
| `recbole.json` | [RecBole](https://github.com/RUCAIBox/RecBole/blob/2d7158418d1181cd2b9f4fca94923d0aa96bf2ad/LICENSE) · MIT, with an academic-use statement discussed below |
| `colbert.json` | [ColBERT](https://github.com/stanford-futuredata/ColBERT/blob/cc4f3dc91c0b45d2d08c251d9d95178285c65f1c/LICENSE) · MIT |
| `splade.json` | [SPLADE v0.1.1](https://github.com/naver/splade/blob/8dcd33a054d790e74aceda25b128c1b188c5d9c1/LICENSE) · © 2021–present NAVER Corp., CC BY-NC-SA 4.0 |
| `pygaggle.json` | [PyGaggle](https://github.com/castorini/pygaggle/blob/08339dd31f58ef40fbaa109726402e164eeba125/LICENSE) · Apache 2.0 |
| `rqvae.json` | [RQ-VAE Recommender](https://github.com/EdoardoBotta/RQ-VAE-Recommender/blob/16371a50750b9965f8f57501b74cad6b75ca8826/LICENSE) · MIT |
| `onerec.json` | [OpenOneRec](https://github.com/Kuaishou-OneRec/OpenOneRec/blob/a969edcadd579a06c1966ae1db5984e02f48beff/README.md) · Apache 2.0 for code, separate terms for weights |

* **Query text.** Seven `*-queries.json` files include 97 public GitHub issue
  titles and their discussion links. The remaining queries are authored questions.
  See each linked issue for the author. Review permission to republish issue text
  separately from the repository's code license. The context experiment reads
  the first 400 characters of issue bodies. Its `results/issue-context.csv`
  stores query hashes and rankings without those bodies.
* **Code search.** The [index builder](https://github.com/jaideepray1989/Instinct/blob/main/scripts/build_source_index.py)
  splits identifiers in paths, enclosing names and cited lines from ColBERT,
  SPLADE, PyGaggle, RQ-VAE Recommender and OpenOneRec. For each of 70 passages,
  `source-index.json.gz` stores sorted tokens with repetitions and a vector.
  It omits the original source bodies.
* **Semantic search.** `minilm.json.gz` and `patio-vectors.json.gz` map input
  hashes to vectors for curated texts and queries. Both caches and the source index use
  [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41).
  The optional encoder downloads weights separately.

**SPLADE.** The [NAVER source](https://github.com/naver/splade/tree/8dcd33a054d790e74aceda25b128c1b188c5d9c1)
uses [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Pending clarification of how these terms apply to the 14 derived `splade` rows,
treat those rows as noncommercial. For covered material, retain the credit,
source and license links, identify the changes described above, and share
adaptations under the same terms. Obtain separate permission for commercial
use of covered material. These terms do not establish a license for other rows.

**RecBole.** The [README](https://github.com/RUCAIBox/RecBole/blob/2d7158418d1181cd2b9f4fca94923d0aa96bf2ad/README.md#license)
also limits the project's data and code to academic use. Resolve that discrepancy
with RUCAIBox before relying on the MIT file for use outside academia.
RecBole contributes references and issue titles to this checkout. It has no
rows in the code index.

## Experiment data

The [validation ledgers](https://github.com/jaideepray1989/Instinct/blob/main/MEMORY.md)
in `modelgrove/assets/memory-*.jsonl.gz` contain trial records. Some checkout
results also include per-user target counts and rank hit masks. The [benchmark](https://github.com/jaideepray1989/Instinct/blob/main/benchmark/METHODS.md)
and [Patio study](https://github.com/jaideepray1989/Instinct/blob/main/benchmark/patio/README.md)
describe how the experiments used separately downloaded data. Review any
proposed redistribution of per-user results against the dataset terms.

* **MovieLens.** GroupLens at the University of Minnesota collected
  [100K](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt)
  (grid and native trials) and [1M](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt)
  (pilot). Their licenses permit research under specified conditions, require
  acknowledgment in publications and prohibit implying endorsement. Dataset
  redistribution requires separate permission. Commercial or revenue-bearing
  use requires prior permission from a GroupLens faculty member.
  See F. Maxwell Harper and Joseph A. Konstan (2015),
  [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872),
  ACM Transactions on Interactive Intelligent Systems 5(4), article 19.
* **Amazon.** The grid, native, pilot and Patio trials use categories from
  the [2014 review collection](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html).
  See J. McAuley, C. Targett, J. Shi and A. van den Hengel (SIGIR 2015),
  [Image-Based Recommendations on Styles and Substitutes](https://cseweb.ucsd.edu/~jmcauley/pdfs/sigir15.pdf).
* AutoResearch and the [OSS experiments](https://github.com/jaideepray1989/Instinct/tree/main/benchmark/proposals/oss)
  read sample datasets from an installed copy of scikit-learn. Consult the
  [individual dataset descriptions](https://scikit-learn.org/stable/datasets/toy_dataset.html)
  for credits. The [paper index](https://github.com/jaideepray1989/Instinct/blob/main/benchmark/paper_memory/PAPERS.md)
  links to the works summarized in the literature study.

## Research Proposals

The imported files live in `benchmark/proposals/archive/`. The
[case pages](https://github.com/jaideepray1989/Instinct/tree/main/benchmark/proposals/cases)
link back to each study and the archived prompt and key.

* **WinningIdeaBench.** The [original notice](https://github.com/jaideepray1989/Instinct/blob/main/benchmark/proposals/archive/original/README.md#licence)
  licenses code under Apache 2.0 and data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Instinct grouped the 72 original cases by topic, added titles and summaries
  and formatted the measurements as tables. Preserve this credit, the source,
  license link and change description when sharing adaptations. The cited
  studies and quotations retain their own terms. Measurements for q37–q39
  come from [autolab-ai/EV-estimation](https://github.com/autolab-ai/EV-estimation)
  under the [MIT license](https://github.com/autolab-ai/EV-estimation/blob/main/LICENSE).
* **SLM IdeaBench.** The [SLM notice](https://github.com/jaideepray1989/Instinct/blob/main/benchmark/proposals/archive/slm/README.md)
  specifies Apache 2.0 for code only. Redistribution rights for the 27 cases,
  their generated pages and related records remain unconfirmed. Confirm those
  rights before sharing these files, including copies in the release ZIPs.

## MIT notices

The following upstream projects publish the MIT terms reproduced below.

* ColBERT · Copyright (c) 2019, 2020 Stanford Future Data Systems
* RecBole · Copyright (c) 2020 RUCAIBox
* RQ-VAE Recommender · Copyright (c) 2025 Edoardo Botta
* EV-estimation · Copyright (c) 2026 Autolab AI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
