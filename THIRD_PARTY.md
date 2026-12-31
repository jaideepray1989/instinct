# Sources and reuse

The [Apache License 2.0](LICENSE) covers original Instinct code. The entries below distinguish independently authored examples and measurements from input data, upstream research and third-party code. Please retain applicable notices when redistributing an adaptation.

## Architecture experiments

Instinct uses generated problems and data available from locally installed dependencies. Some tasks read sample datasets and Python source from [scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/COPYING). See its [dataset documentation](https://scikit-learn.org/stable/datasets/toy_dataset.html) for individual source credits. Installation obtains these files separately. Review their terms before sharing any exported training packet. The [papers](benchmark/paper_memory/PAPERS.md) have their own authors and licenses. The paper memory uses references and research notes.

The [expanded research memory](examples/research_memory/literature.md) includes bibliographic references, original mechanism summaries and suggested controls. Authors and publishers retain their rights to linked papers and engineering posts. The collection omits full articles, figures and third-party implementations.

The ranking tasks generate simulated features. [Tutorials](core/tutorial.py) generate their own examples. Neither the assistant package nor the training tasks need the former third-party search graphs, GitHub issue titles, source indexes, embedding caches or recommendation histories.

## Ranking tradeoffs

[Ranking Tradeoffs](benchmark/tradeoffs/README.md) downloads data only on request. The repository contains original evaluation code, model decisions and aggregate measurements. Source records and derived impression packets stay local. Review dataset and mirror terms before downloading or sharing data. Apache-2.0 applies to the original code.

* Microsoft Research, [MSLR-WEB10K](https://www.microsoft.com/en-us/research/project/mslr/). The runner uses the [Parquet mirror](https://huggingface.co/datasets/philipphager/MSLR-WEB10k). The mirror does not specify an open data license.
* Gao et al., [KuaiRand](https://kuairand.com/), CIKM 2022, [DOI 10.1145/3511808.3557624](https://doi.org/10.1145/3511808.3557624). See the [project license](https://github.com/chongminggao/KuaiRand/blob/main/LICENSE) and [data release](https://zenodo.org/records/10439422). The runner uses [1K logs](https://huggingface.co/datasets/numberbeat6/kuairand) and [mapped metadata](https://huggingface.co/datasets/RuihaoZhang/KuaiRand-1k). It groups logged exposures, computes first-week histories and transforms feedback into ranking gains.
* [Retailrocket recommender system dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The [event mirror](https://huggingface.co/datasets/DanielKiani/RetailRocket-Recommender-Data/tree/8fd99d33aec35ddce7cbcf5f94d9e51f644be5ca) supplies timestamped actions, aggregated into product-day counts.
* [Open Index Hacker News archive](https://huggingface.co/datasets/open-index/hacker-news/tree/c54ced5973b95d80cd934b8921f44ec8d87c3cd1), [ODC Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/). We compute discussion outcomes and title features. Rights to individual posts remain with their authors. The distribution omits titles, author names, URLs from stories and comment content.
* [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The [six mirrored tables](https://huggingface.co/datasets/bulutttt/olist-raw-data/tree/5acf1f37d7197d4979e714721a1ec13a7c3da728) provide order metadata, fulfillment times and reviews. We group orders by approval date and derive delay and review targets locally.

## Harness optimization

The [harness suite](benchmark/harnesses/README.md) and [architecture selection study](benchmark/harness/README.md) use separately installed [GEPA](https://github.com/gepa-ai/gepa) (MIT) and [Google Research Harness²](https://github.com/google-research/harness2/tree/6868817518876de8fd170c6a8354daca273b6191) (Apache-2.0). The release includes GPT-6 Luna’s rankings of Instinct architecture options. The optimizer packages and model weights are external.

The [OSS tool-use track](benchmark/harnesses/oss/README.md) contains [adapted examples](benchmark/harnesses/oss/examples.jsonl) and new GPT-6 Luna proposals. The [hard setting](benchmark/harnesses/oss/hard/README.md) adds Instinct-generated gateway configurations, execution rules and low-effort model proposals to those same requests. [Resilience](benchmark/harnesses/oss/resilience/README.md) reuses those requests and adds locally generated update events and Luna’s revised plans. The following licenses apply to their respective data. Retain this attribution, the licenses and the change descriptions when sharing adaptations. The [source loader](benchmark/harnesses/oss/sources.py) pins the original files and preserves record identifiers.

* **Berkeley Function Calling Leaderboard V4**, Yan et al., Gorilla project. The [data card](https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data/README.md) declares [Apache 2.0](LICENSE). Instinct selected 168 examples, flattened the single user turn, joined the possible answers and derived binary relevance decisions for 40 records.
* **API-Bank**, Li et al., [EMNLP 2023](https://aclanthology.org/2023.emnlp-main.187/). The [Level 1 data](https://huggingface.co/datasets/liminghao1630/API-Bank/tree/12e8158b7628c168f07e8f31fbbe3445e99f44cf) is distributed under the MIT license below. Instinct kept 24 dialogue contexts, converted input schemas to JSON objects and parsed reference requests into typed argument alternatives.
* **When2Call**, Hayley Ross, Ameya Sunil Mahabaleshwarkar and Yoshi Suhara, NVIDIA, [NAACL 2025](https://aclanthology.org/2025.naacl-long.174/). The [dataset](https://huggingface.co/datasets/nvidia/When2Call/tree/0582f7749df63a96fdc3070932e83e72396ace53) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Instinct selected 48 examples, parsed tool specifications, removed the written answer options and mapped reference labels to three actions. When2Call builds on BFCL V2 Live inputs.

## Research Proposals

* **WinningIdeaBench** contributes the [original 72 cases](benchmark/proposals/archive/original/README.md#licence). Its code is available under [Apache 2.0](benchmark/proposals/archive/original/LICENSE) and data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Instinct replaced quotation excerpts with source locators, added titles and summaries, grouped cases and rendered the measurements as tables. Preserve this attribution, the data license, the [source references](benchmark/proposals/archive/original/data/answers.jsonl) and descriptions of changes. Cited publications retain their own terms.
* Measurements for q37 through q39 credit [autolab-ai/EV-estimation](https://github.com/autolab-ai/EV-estimation), © 2026 Autolab AI, under its [MIT license](https://github.com/autolab-ai/EV-estimation/blob/main/LICENSE).
* The [106 OSS cases](benchmark/proposals/oss/README.md) include 86 that rebuild with public inputs and 20 historical experiments whose original inputs are excluded. Each has a source locator, recorded measurements and checksums. The optional full rebuild accepts a separately authorized local copy. A reference or file hash does not grant reuse rights to the underlying input.
* The results contain [175 retained historical case IDs](results/README.md) and their measured outcomes. The former 27-case imported collection, its keys, provider responses and copies in earlier releases are outside this distribution.

## MIT notices

API-Bank Level 1 test data · Li et al. (2023)

EV-estimation · Copyright (c) 2026 Autolab AI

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
