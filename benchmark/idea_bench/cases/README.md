# IdeaBench case index

Browse **205 cases** by track and model family, or search this page for a case ID. Select a count to open that folder. Cases that span architectures are grouped by workload.

**These pages reveal the answers.** For blind evaluations, use the [original](../archive/original/data/cases.jsonl), [small model](../archive/slm/data/cases.jsonl) or [OSS](../oss/data/cases.jsonl) prompts alone.

| Model family or workload | [Quality (155)](quality/README.md) | [Performance (50)](perf/README.md) |
|---|---:|---:|
| Small language models (SLM) | [15](quality/slm/README.md) | [17](perf/slm/README.md) |
| Generative retrieval and recommendation (GR) | [10](quality/gr/README.md) | [2](perf/gr/README.md) |
| Deep neural network rankers (DNN) | [3](quality/dnn/README.md) | — |
| Large language models (LLM) | [6](quality/llm/README.md) | [2](perf/llm/README.md) |
| Mixture of experts (MoE) | — | [7](perf/moe/README.md) |
| Recommender systems | [15](quality/recsys/README.md) | [3](perf/recsys/README.md) |
| Ads and click prediction | [11](quality/ads/README.md) | — |
| Search and reranking | [16](quality/search/README.md) | — |
| Tabular models and forecasting | [30](quality/tabular/README.md) | — |
| Computer vision | [28](quality/vision/README.md) | — |
| Embeddings and clustering | [6](quality/embeddings/README.md) | — |
| Audio and speech | [3](quality/audio/README.md) | — |
| Text classification | [2](quality/nlp/README.md) | — |
| Code models and tooling | [10](quality/code/README.md) | — |
| CPU kernels and inference | — | [12](perf/runtime/README.md) |
| Storage and compression | — | [7](perf/storage/README.md) |

The archived studies report results under their own protocols. The OSS experiments include paired observations. Compare changes within each case. [Verification and scope](../README.md)

## Quality

### [Small language models (SLM)](quality/slm/README.md)

| Case ID | Question | Metric |
|---|---|---|
| `slm-q01` | [How can a 500M decoder use more weights with little extra work per token?](quality/slm/slm-q01.md) | unweighted mean across 11 downstream tasks (%) |
| `slm-q02` | [Which training strategy lowers loss at a 1B decoder’s inference budget?](quality/slm/slm-q02.md) | final held-out next-token loss (bits per byte) |
| `slm-q03` | [How should a narrow 48-layer decoder normalize its residual stream?](quality/slm/slm-q03.md) | lowest final validation perplexity among three seeds at the layout's selected peak learning rate |
| `slm-q04` | [How should a 142M decoder spend an extra vocabulary table’s worth of weights?](quality/slm/slm-q04.md) | final held-out next-token negative log-likelihood (nats per token) |
| `slm-q05` | [How can grouped-query attention improve accuracy with just two KV heads?](quality/slm/slm-q05.md) | mean zero-shot accuracy across eight multiple-choice tasks (%) |
| `slm-q06` | [Which recurrent mixer lowers perplexity on a blend of web text and Python?](quality/slm/slm-q06.md) | five-seed mean overall held-out Web+Python next-token perplexity |
| `slm-q07` | [Which recurrent state update improves zero-shot language understanding?](quality/slm/slm-q07.md) | average zero-shot accuracy (%) across nine language and commonsense tasks, using normalized accuracy where specified |
| `slm-q08` | [How should a router choose four of 32 experts to lower next-token loss?](quality/slm/slm-q08.md) | FineWeb next-token validation loss at 3,000 steps (nats) |
| `slm-q09` | [Which sparse decoder design lowers loss on 32K sequences at fixed compute?](quality/slm/slm-q09.md) | language-model validation loss on held-out FineWeb-Edu shards at 10^20 training FLOPs |
| `slm-q10` | [How should a 12-block decoder distribute expert capacity across layers?](quality/slm/slm-q10.md) | held-out language-modeling validation loss after the 20B-token pretraining run |
| `slm-q11` | [How should a 665M decoder handle positions and attention across 32K tokens?](quality/slm/slm-q11.md) | overall RULER score across 13 tasks at 32K (0–100) |
| `slm-q12` | [How can a recurrent model recall facts after reading a million tokens?](quality/slm/slm-q12.md) | mean RULER needle retrieval accuracy across six tasks at 1M tokens (%) |
| `slm-q13` | [How can a vision-language model judge spatial relations without labeled examples?](quality/slm/slm-q13.md) | CV-Bench Relation answer-letter accuracy on held-out folds (%) |
| `slm-q14` | [How should four item prediction slots learn to rank the next product?](quality/slm/slm-q14.md) | Toys test NDCG@10 ×100 |
| `oss-q004` | [How should a movie ranker combine title embeddings with viewing history?](quality/slm/oss-q004.md) | NDCG@10 |

[Back to the index](#ideabench-case-index)

### [Generative retrieval and recommendation (GR)](quality/gr/README.md)

| Case ID | Question | Metric |
|---|---|---|
| `q03-generative-retrieval-tail` | [How can a generative retriever find more long-tail items at the same beam width?](quality/gr/q03-generative-retrieval-tail.md) | long-tail Recall@200 (%) |
| `q10-discovery-generative-retrieval` | [How can a visual feed predict the next item with one token per past interaction?](quality/gr/q10-discovery-generative-retrieval.md) | Recall@100 (%) |
| `q13-ecommerce-generative-search` | [What should a product search generator learn in one more supervised training stage?](quality/gr/q13-ecommerce-generative-search.md) | HR@10 |
| `q18-rl-hurts-generative-search` | [How can reinforcement learning recover lost accuracy in generative product search?](quality/gr/q18-rl-hurts-generative-search.md) | HR@6 on order queries |
| `q20-personalised-search-generation` | [How can a personalized search model retrieve more relevant documents in its top ten?](quality/gr/q20-personalised-search-generation.md) | Recall@10 (%) |
| `q27-one-pass-codes-hard-labels` | [How should a recommender train to predict 48 parts of an item code at once?](quality/gr/q27-one-pass-codes-hard-labels.md) | Recall@10 |
| `q33-store-search-generator` | [How can one-step product ID generation return more relevant search results?](quality/gr/q33-store-search-generator.md) | OneDCG@10 |
| `q34-one-pass-genrec-interests` | [How can a toy store recommend products for several interests in one pass?](quality/gr/q34-one-pass-genrec-interests.md) | NDCG@10 (x100) |
| `oss-q003` | [How can a two-token recommender improve instrument and accessory rankings?](quality/gr/oss-q003.md) | NDCG@10 |
| `oss-q005` | [Which signals from past ratings improve a movie decoder’s ranking at inference?](quality/gr/oss-q005.md) | NDCG@10 |

[Back to the index](#ideabench-case-index)

### [Deep neural network rankers (DNN)](quality/dnn/README.md)

| Case ID | Question | Metric |
|---|---|---|
| `oss-q001` | [Which model best predicts the next movie from a viewer’s last five rated films?](quality/dnn/oss-q001.md) | NDCG@10 |
| `oss-q002` | [Which network design helps rank music gear when product pairs rarely repeat?](quality/dnn/oss-q002.md) | NDCG@10 |
| `oss-q006` | [Which catalog field improves garden product rankings without retraining?](quality/dnn/oss-q006.md) | NDCG@10 |

[Back to the index](#ideabench-case-index)

### [Large language models (LLM)](quality/llm/README.md)

| Case ID | Question | Metric |
|---|---|---|
| `q06-continued-pretraining-flat` | [How should a multilingual model spend a billion tokens on Arabic pretraining?](quality/llm/q06-continued-pretraining-flat.md) | mean of four Arabic benchmarks |
| `q12-text-to-sql-agent` | [What helps a text-to-SQL agent return the correct result set?](quality/llm/q12-text-to-sql-agent.md) | BIRD-dev execution accuracy (%) |
| `q19-llm-query-recommender` | [How can a film recommender train a query writer without human search queries?](quality/llm/q19-llm-query-recommender.md) | Recall@10 (%) |
| `q26-llm-ranker-item-vectors` | [How can a book recommender rank better with just one cached vector per title?](quality/llm/q26-llm-ranker-item-vectors.md) | NDCG@10 |
| `q46-essay-scores-few-labels` | [How can 100 graded essays help a language model agree with human raters?](quality/llm/q46-essay-scores-few-labels.md) | quadratic weighted kappa |
| `q52-entity-tagging-with-search` | [How can a language model use web search to tag unfamiliar named entities?](quality/llm/q52-entity-tagging-with-search.md) | micro-F1, mean of four datasets |

[Back to the index](#ideabench-case-index)

### [Recommender systems](quality/recsys/README.md)

| Case ID | Question | Metric |
|---|---|---|
| `q11-behaviour-sequence-encoder` | [How should a ranker encode noisy clicks that occur at irregular intervals?](quality/recsys/q11-behaviour-sequence-encoder.md) | offline AUC |
| `q21-graph-cf-noisy-clicks` | [How should a graph recommender handle accidental clicks?](quality/recsys/q21-graph-cf-noisy-clicks.md) | Recall@5 |
| `q23-conversational-music-fusion` | [How should a conversational music system combine 14 ranked track lists?](quality/recsys/q23-conversational-music-fusion.md) | nDCG@20 |
| `q25-audio-app-three-domains` | [How can one model improve recommendations for songs, playlists and podcasts?](quality/recsys/q25-audio-app-three-domains.md) | NDCG@10, mean relative change over songs, playlists and podcasts |
| `q30-feed-confounded-signal` | [How should a social feed use predicted viewing time to rank posts?](quality/recsys/q30-feed-confounded-signal.md) | time spent in the feed |
| `q31-million-item-negatives` | [Which negatives help predict the next item among 1.9 million products?](quality/recsys/q31-million-item-negatives.md) | Recall@20 |
| `q32-two-tower-easy-negatives` | [Where should a two-tower feed retriever get more informative negatives?](quality/recsys/q32-two-tower-easy-negatives.md) | HR@50 |
| `oss-q014` | [How can recent sales predict tomorrow’s bestsellers as demand shifts?](quality/recsys/oss-q014.md) | NDCG@10 |
| `oss-q015` | [Which browsing patterns help predict the next click in a session?](quality/recsys/oss-q015.md) | NDCG@10 |
| `oss-q016` | [How should a feed weigh past events when a user’s interests change?](quality/recsys/oss-q016.md) | NDCG@10 |
| `oss-q017` | [How should a shopping feed weigh views, saves and purchases?](quality/recsys/oss-q017.md) | NDCG@10 |
| `oss-q019` | [How should a movie recommender account for differences in how viewers rate films?](quality/recsys/oss-q019.md) | NDCG@10 |
| `oss-q020` | [How can a recommender rank new products from catalog metadata alone?](quality/recsys/oss-q020.md) | NDCG@10 |
| `oss-q022` | [How can ten recommendations cover more of a shopper’s preferred categories?](quality/recsys/oss-q022.md) | category recall@10 |
| `oss-q024` | [How can a recommender find related products in short and long browsing sessions?](quality/recsys/oss-q024.md) | NDCG@10 |

[Back to the index](#ideabench-case-index)

### [Ads and click prediction](quality/ads/README.md)

| Case ID | Question | Metric |
|---|---|---|
| `q01-ads-cvr-mixed-features` | [What improves post-click conversion prediction with mixed ad features?](quality/ads/q01-ads-cvr-mixed-features.md) | test AUC |
| `q02-sponsored-search-history` | [Which shopper actions should a sponsored search ranker use to predict orders?](quality/ads/q02-sponsored-search-history.md) | order-7d AUC (% vs production) |
| `q05-ctr-saturated-architecture` | [What can raise ad click prediction AUC once deeper interaction blocks stop helping?](quality/ads/q05-ctr-saturated-architecture.md) | AUC (%) |
| `q08-delayed-conversions` | [How can an ad model learn when conversion labels take up to 12 days to arrive?](quality/ads/q08-delayed-conversions.md) | RCE |
| `q16-noisy-conversion-labels` | [What protects ad conversion predictions as label errors change?](quality/ads/q16-noisy-conversion-labels.md) | AUC lift (%) |
| `q22-ctr-content-features` | [How can product content improve click prediction in shopping search?](quality/ads/q22-ctr-content-features.md) | AUC (percentage points) |
| `q24-ctr-history-depth` | [What improves deep attention over shopper histories at a fixed compute budget?](quality/ads/q24-ctr-history-depth.md) | AUC (percentage points) |
| `q35-search-ads-ambiguous-queries` | [How can search ads cover several meanings of a short query?](quality/ads/q35-search-ads-ambiguous-queries.md) | Recall@100 (%) |
| `q36-ads-compressed-history` | [How can compressed user histories improve display ad click prediction?](quality/ads/q36-ads-compressed-history.md) | normalised entropy |
| `oss-q018` | [How can a ranker estimate click rates if every offer gets equal exposure?](quality/ads/oss-q018.md) | NDCG@10 |
| `oss-q025` | [How should an offer ranker compare price with a shopper’s budget?](quality/ads/oss-q025.md) | NDCG@10 |

[Back to the index](#ideabench-case-index)

### [Search and reranking](quality/search/README.md)

| Case ID | Question | Metric |
|---|---|---|
| `q04-reranker-distillation` | [How should an 8B reranker learn from a larger teacher and still score in one pass?](quality/search/q04-reranker-distillation.md) | mean nDCG@10 over four suites |
| `q09-learned-sparse-product-search` | [What would improve top-ten hits in learned sparse product search?](quality/search/q09-learned-sparse-product-search.md) | Hit@10 (%) |
| `q14-pointwise-reranker-objective` | [How can a passage reranker improve ordering while keeping a useful score cutoff?](quality/search/q14-pointwise-reranker-objective.md) | BEIR nDCG@10 |
| `q15-legal-reranker-negatives` | [Which training negatives help a reranker find relevant legal provisions?](quality/search/q15-legal-reranker-negatives.md) | NDCG on the CSAID benchmark |
| `q28-resume-vacancy-matching` | [How can cached résumé and job embeddings reproduce a language model’s grades?](quality/search/q28-resume-vacancy-matching.md) | macro-F1 over eight dimensions |
| `q29-product-query-expansion` | [How can generated product queries add useful terms without drifting off topic?](quality/search/q29-product-query-expansion.md) | irrelevant share of the top five generated queries |
| `oss-q007` | [What should a playbook index include beyond the question?](quality/search/oss-q007.md) | NDCG@3 |
| `oss-q008` | [How should search match support queries that mix prose and code identifiers?](quality/search/oss-q008.md) | NDCG@3 |
| `oss-q009` | [How much weight should repeated names carry in code search?](quality/search/oss-q009.md) | NDCG@3 |
| `oss-q010` | [Which evidence field helps users find code by describing its behavior?](quality/search/oss-q010.md) | NDCG@3 |
| `oss-q011` | [How can code search preserve relevance with just 384 bits per embedding?](quality/search/oss-q011.md) | NDCG@3 |
| `oss-q012` | [How can search distinguish playbooks that share a parent topic?](quality/search/oss-q012.md) | NDCG@3 |
| `oss-q013` | [How should a code search tool route queries across five repositories?](quality/search/oss-q013.md) | NDCG@3 |
| `oss-q021` | [How should a retriever score a passage when only a few words match the query?](quality/search/oss-q021.md) | NDCG@10 |
| `oss-q023` | [How can vector search recover near neighbors across index cell boundaries?](quality/search/oss-q023.md) | NDCG@10 |
| `oss-q026` | [Which training negatives help a reranker reject misleading keyword matches?](quality/search/oss-q026.md) | NDCG@10 |

[Back to the index](#ideabench-case-index)

### [Tabular models and forecasting](quality/tabular/README.md)

| Case ID | Question | Metric |
|---|---|---|
| `q07-tabular-foundation-regression` | [How can synthetic pretraining improve regression on real tables?](quality/tabular/q07-tabular-foundation-regression.md) | regression Elo |
| `q37-taxi-fare` | [What reduces New York taxi fare errors within a 15-minute training budget?](quality/tabular/q37-taxi-fare.md) | RMSE (dollars) |
| `q38-tabular-playground` | [How should a classifier use 28 numeric fields and a ten-letter string?](quality/tabular/q38-tabular-playground.md) | ROC AUC |
| `q47-retail-sales-forecast` | [What makes total sales forecasts more accurate over a replenishment window?](quality/tabular/q47-retail-sales-forecast.md) | accuracy improvement over the old model, planning window (%) |
| `q51-mlp-tabular-regression` | [Which training change reduces regression error across 41 tabular datasets?](quality/tabular/q51-mlp-tabular-regression.md) | median relative RMSE improvement over 41 datasets |
| `q54-tabular-models-latency` | [Which tabular model setup scores highest within a 0.8-second budget?](quality/tabular/q54-tabular-models-latency.md) | Elo on the benchmark |
| `oss-q027` | [Which tree ensemble gives better probability estimates for wine cultivars?](quality/tabular/oss-q027.md) | Brier score |
| `oss-q028` | [Which two numbers should a wine analyzer send to a cultivar classifier?](quality/tabular/oss-q028.md) | log loss |
| `oss-q029` | [How should a flower classifier model correlations among petal and sepal sizes?](quality/tabular/oss-q029.md) | log loss |
| `oss-q030` | [Can unlabeled flowers improve species identification with only nine labels?](quality/tabular/oss-q030.md) | accuracy |
| `oss-q031` | [How can a diagnostic classifier screen 330 measurements with about 400 samples?](quality/tabular/oss-q031.md) | ROC AUC |
| `oss-q032` | [How should an SVM turn its margin into the probability of a benign finding?](quality/tabular/oss-q032.md) | Brier score |
| `oss-q033` | [How can a classifier balance recall with only twelve malignant training examples?](quality/tabular/oss-q033.md) | balanced accuracy |
| `oss-q034` | [How should predicted probabilities change when benign findings rise to 90%?](quality/tabular/oss-q034.md) | Brier score |
| `oss-q035` | [How should a model handle lab values that go missing more often when high?](quality/tabular/oss-q035.md) | RMSE |
| `oss-q036` | [How can a regression model withstand inflated disease progression scores?](quality/tabular/oss-q036.md) | RMSE |
| `oss-q037` | [How can a model estimate the 90th percentile of annual disease progression?](quality/tabular/oss-q037.md) | 90th percentile pinball loss |
| `oss-q038` | [How should a conversion model encode merchant IDs with few observations?](quality/tabular/oss-q038.md) | ROC AUC |
| `oss-q039` | [How can an inspection model capture interactions among process signals?](quality/tabular/oss-q039.md) | ROC AUC |
| `oss-q040` | [Which alert threshold improves F1 when failures are rare?](quality/tabular/oss-q040.md) | F1 |
| `oss-q041` | [How can a classifier stay reliable when its primary sensor drops out?](quality/tabular/oss-q041.md) | Brier score |
| `oss-q042` | [How should a claims model handle policies lasting from one day to a year?](quality/tabular/oss-q042.md) | mean Poisson deviance |
| `oss-q043` | [How can a model predict spending per visit when most shoppers buy nothing?](quality/tabular/oss-q043.md) | RMSE |
| `oss-q044` | [How can a repair shop reduce absolute errors on widely varying bills?](quality/tabular/oss-q044.md) | mean absolute error |
| `oss-q045` | [How can a model account for differences across branches with few records?](quality/tabular/oss-q045.md) | RMSE |
| `oss-q046` | [How should a pressure model represent bearings near the 360-degree boundary?](quality/tabular/oss-q046.md) | RMSE |
| `oss-q047` | [How can a calibration curve capture a sensor’s response near saturation?](quality/tabular/oss-q047.md) | RMSE |
| `oss-q048` | [How can 80 sensor channels predict five related quality scores with few samples?](quality/tabular/oss-q048.md) | mean per-output RMSE |
| `oss-q049` | [How can a model predict power draw beyond the highest tested load?](quality/tabular/oss-q049.md) | RMSE |
| `oss-q050` | [How should a model adapt when a sensor’s relationship to the outcome reverses?](quality/tabular/oss-q050.md) | RMSE |

[Back to the index](#ideabench-case-index)

### [Computer vision](quality/vision/README.md)

| Case ID | Question | Metric |
|---|---|---|
| `q17-detector-few-labels` | [How can a waste detector improve when only 5% of images have box labels?](quality/vision/q17-detector-few-labels.md) | mAP50-95 |
| `q40-plants-in-plot-photos` | [How can single-plant training photos help identify every species in a plot?](quality/vision/q40-plants-in-plot-photos.md) | private macro-F1 |
| `q42-knee-mri-report-labels` | [How should a knee MRI classifier learn with 58 expert reads reserved for validation?](quality/vision/q42-knee-mri-report-labels.md) | out-of-fold mean ROC AUC |
| `q43-tree-species-from-bark` | [How can a model identify tree species more accurately from bark photos?](quality/vision/q43-tree-species-from-bark.md) | photo-level accuracy (%) |
| `q45-xray-rare-findings` | [How can a chest X-ray classifier detect rare findings more reliably?](quality/vision/q45-xray-rare-findings.md) | mAP |
| `q49-solar-filaments` | [What improves detection and segmentation of solar filaments in telescope images?](quality/vision/q49-solar-filaments.md) | panoptic quality |
| `q50-drone-small-objects` | [How can a small detector find tiny vehicles and people in drone photos?](quality/vision/q50-drone-small-objects.md) | AP on test-dev |
| `oss-q051` | [How can a digit reader handle one-pixel shifts in scanned handwriting?](quality/vision/oss-q051.md) | accuracy |
| `oss-q052` | [Which training views help a digit reader recognize tilted handwriting?](quality/vision/oss-q052.md) | accuracy |
| `oss-q053` | [How should a handwriting reader choose just six templates per digit?](quality/vision/oss-q053.md) | accuracy |
| `oss-q054` | [How should a digit classifier account for variation in nearby pixels?](quality/vision/oss-q054.md) | accuracy |
| `oss-q055` | [How can unlabeled scans help a reader with three labeled samples per digit?](quality/vision/oss-q055.md) | accuracy |
| `oss-q056` | [How can a scanner detect a digit missing from its training set?](quality/vision/oss-q056.md) | novelty AUROC |
| `oss-q057` | [How can a scanner remove salt-and-pepper noise without losing thin strokes?](quality/vision/oss-q057.md) | mean squared intensity error |
| `oss-q058` | [How can a scanner reduce Gaussian noise in low-resolution glyphs?](quality/vision/oss-q058.md) | mean squared intensity error |
| `oss-q059` | [How can a scanner reconstruct a failed column in an 8×8 digit image?](quality/vision/oss-q059.md) | missing-column MSE |
| `oss-q060` | [How can a decoder undo known optical blur in noisy glyph images?](quality/vision/oss-q060.md) | mean squared intensity error |
| `oss-q061` | [How can a decoder reconstruct an 8×8 digit from a 4×4 thumbnail?](quality/vision/oss-q061.md) | mean squared intensity error |
| `oss-q062` | [Which ten coefficients best preserve a handwritten digit image?](quality/vision/oss-q062.md) | mean squared intensity error |
| `oss-q063` | [Which four gray levels minimize pixel error in digit images?](quality/vision/oss-q063.md) | mean squared intensity error |
| `oss-q064` | [How should a scanner separate ink from background as exposure changes?](quality/vision/oss-q064.md) | pixel F1 |
| `oss-q065` | [How can an image counter distinguish overlapping bright spots?](quality/vision/oss-q065.md) | absolute count error |
| `oss-q066` | [Which edge detector best locates circular boundaries in noisy images?](quality/vision/oss-q066.md) | boundary average precision |
| `oss-q067` | [How can a camera estimate the orientation of a noisy fabric pattern?](quality/vision/oss-q067.md) | angular error (degrees) |
| `oss-q068` | [How can an imager locate a bright spot against uneven illumination?](quality/vision/oss-q068.md) | localization error (pixels) |
| `oss-q069` | [How can a camera measure the shift between two noisy views of a disk?](quality/vision/oss-q069.md) | displacement error (pixels) |
| `oss-q070` | [How can a sensor remove horizontal bands that repeat every four rows?](quality/vision/oss-q070.md) | pixel MSE |
| `oss-q071` | [How can three mixed sensor channels reveal three independent image layers?](quality/vision/oss-q071.md) | matched absolute correlation |

[Back to the index](#ideabench-case-index)

### [Embeddings and clustering](quality/embeddings/README.md)

| Case ID | Question | Metric |
|---|---|---|
| `oss-q072` | [How can clustering separate two interlocking crescents in an embedding?](quality/embeddings/oss-q072.md) | adjusted Rand index |
| `oss-q073` | [Which model separates overlapping clusters with different shapes?](quality/embeddings/oss-q073.md) | adjusted Rand index |
| `oss-q074` | [How can a sensor group materials by spectrum despite changes in brightness?](quality/embeddings/oss-q074.md) | adjusted Rand index |
| `oss-q075` | [How should a model estimate the number of elongated clusters in a point cloud?](quality/embeddings/oss-q075.md) | absolute cluster count error |
| `oss-q076` | [How can 48 paired examples align the features of two image encoders?](quality/embeddings/oss-q076.md) | coordinate MSE |
| `oss-q077` | [Which 2D map preserves neighborhoods among handwritten digits?](quality/embeddings/oss-q077.md) | trustworthiness at 10 |

[Back to the index](#ideabench-case-index)

### [Audio and speech](quality/audio/README.md)

| Case ID | Question | Metric |
|---|---|---|
| `q41-wetland-soundscapes` | [What improves species detection in wetland recordings under a CPU time limit?](quality/audio/q41-wetland-soundscapes.md) | private macro ROC AUC |
| `q44-bat-calls-few-labels` | [How can unlabeled calls improve recognition of 18 bat species?](quality/audio/q44-bat-calls-few-labels.md) | species macro-F1 (%) |
| `q48-who-said-what` | [How can a multilingual transcript assign words to speakers more accurately?](quality/audio/q48-who-said-what.md) | tcpMER (%) |

[Back to the index](#ideabench-case-index)

### [Text classification](quality/nlp/README.md)

| Case ID | Question | Metric |
|---|---|---|
| `q39-author-identification` | [How can a classifier tell three horror authors apart from a single sentence?](quality/nlp/q39-author-identification.md) | log loss |
| `q53-emotion-text-rare-classes` | [How should synthetic comments help an emotion classifier learn rare classes?](quality/nlp/q53-emotion-text-rare-classes.md) | macro-F1 |

[Back to the index](#ideabench-case-index)

### [Code models and tooling](quality/code/README.md)

| Case ID | Question | Metric |
|---|---|---|
| `oss-q078` | [How much byte history helps compress unfamiliar Python code?](quality/code/oss-q078.md) | bits per byte |
| `oss-q079` | [How should a streaming compressor adapt to naming patterns in each Python file?](quality/code/oss-q079.md) | bits per byte |
| `oss-q080` | [Which nearby tokens help restore a missing Python separator?](quality/code/oss-q080.md) | accuracy |
| `oss-q081` | [How can an editor predict whether a Python identifier starts a call?](quality/code/oss-q081.md) | accuracy |
| `oss-q082` | [How can a migration tool restore missing underscores in Python names?](quality/code/oss-q082.md) | accuracy |
| `oss-q083` | [How can a formatter infer indentation changes between two Python lines?](quality/code/oss-q083.md) | accuracy |
| `oss-q084` | [How should an editor complete a Python name after just two characters?](quality/code/oss-q084.md) | accuracy |
| `oss-q085` | [Which identifier best matches a typo when several names fit one deletion?](quality/code/oss-q085.md) | accuracy |
| `oss-q086` | [Which text features identify the source package of a Python snippet?](quality/code/oss-q086.md) | macro F1 |
| `oss-q087` | [Which feature helps distinguish Python comments from code without a tokenizer?](quality/code/oss-q087.md) | macro F1 |

[Back to the index](#ideabench-case-index)

## Performance

### [Small language models (SLM)](perf/slm/README.md)

| Case ID | Question | Metric |
|---|---|---|
| `p03-cpu-speculative-decoding` | [How can speculative decoding run faster on eight CPU threads?](perf/slm/p03-cpu-speculative-decoding.md) | tokens/s |
| `p07-nanogpt-speedrun` | [How can NanoGPT reach its target validation loss faster on eight H100 GPUs?](perf/slm/p07-nanogpt-speedrun.md) | seconds to target |
| `p10-rollout-kv-pressure` | [How can long reinforcement learning rollouts stay fast as the KV cache fills?](perf/slm/p10-rollout-kv-pressure.md) | tokens/s/GPU |
| `p11-activation-swapping` | [How can GPT-2 XL train faster with half the memory needed for activations?](perf/slm/p11-activation-swapping.md) | % of unlimited-memory throughput |
| `slm-p01` | [How can eight H100s train a causal decoder faster on 64K-token sequences?](perf/slm/slm-p01.md) | measured training throughput (thousand original input tokens per second) |
| `slm-p02` | [How can one H100 train a two-pass decoder with a shared core faster?](perf/slm/slm-p02.md) | single-H100 training throughput (thousand input tokens/s) |
| `slm-p03` | [Which sequence mixer trains a 350M decoder fastest on four GH200s?](perf/slm/slm-p03.md) | training throughput as a percentage of the fastest measured run in the sweep |
| `slm-p04` | [How can a phone decode faster at 4K context while meeting a quality floor?](perf/slm/slm-p04.md) | measured phone CPU decode rate at the 4K context setting (generated tokens/s) |
| `slm-p05` | [How can a ternary model process a 512-token prompt faster on an M1 Pro?](perf/slm/slm-p05.md) | measured whole-model prefill throughput (prompt tokens/s), median across repetitions then sessions |
| `slm-p06` | [How can a four-pass decoder commit more tokens per second on a Snapdragon?](perf/slm/slm-p06.md) | measured decode throughput (committed tokens/s) under four-round greedy CopyLoop on GSM8K |
| `slm-p07` | [How can a 1.7B assistant decode faster without changing its greedy output?](perf/slm/slm-p07.md) | mean wall-clock speedup ratio over autoregressive decoding across six SpecBench tasks |
| `slm-p08` | [How should a speculative decoder allocate its 64 draft tree nodes?](perf/slm/slm-p08.md) | measured decoding throughput in output tokens per second |
| `slm-p09` | [How can a hybrid decoder process a 512K-token prompt faster on an H200?](perf/slm/slm-p09.md) | whole-model wall-clock prefill latency (seconds) for a nominal 512K-token prompt |
| `slm-p10` | [Which paged KV cache policy improves throughput for 64 long generations?](perf/slm/slm-p10.md) | aggregate input-plus-output throughput (tokens/s), rounded as reported |
| `slm-p11` | [Which weight format speeds up decoding while preserving tool-use quality?](perf/slm/slm-p11.md) | mean single-stream generation throughput (output tokens/s) for 128 tokens from empty context |
| `slm-p12` | [How can pruning about 20% of a decoder’s weights cut GPU latency?](perf/slm/slm-p12.md) | median eager decode latency (milliseconds per generated token), batch 1, 512-token prompt and 128 timed steps |
| `slm-p13` | [How can faster math rollouts raise training throughput per GPU?](perf/slm/slm-p13.md) | End-to-end training throughput (tokens/s/GPU) |

[Back to the index](#ideabench-case-index)

### [Generative retrieval and recommendation (GR)](perf/gr/README.md)

| Case ID | Question | Metric |
|---|---|---|
| `p08-recommender-grpo-step` | [Where can a generative recommender save time in a GRPO step?](perf/gr/p08-recommender-grpo-step.md) | seconds per step |
| `p14-constrained-beam-serving` | [How can constrained beam search serve more catalog queries at the same latency?](perf/gr/p14-constrained-beam-serving.md) | closed-loop throughput |

[Back to the index](#ideabench-case-index)

### [Large language models (LLM)](perf/llm/README.md)

| Case ID | Question | Metric |
|---|---|---|
| `p12-serverless-cold-start` | [What cuts the time to first token on a fresh vLLM server?](perf/llm/p12-serverless-cold-start.md) | cold-start seconds |
| `p16-rag-ttft` | [How can a RAG service reduce first-token latency while preserving throughput?](perf/llm/p16-rag-ttft.md) | TTFT P90 (ms) |

[Back to the index](#ideabench-case-index)

### [Mixture of experts (MoE)](perf/moe/README.md)

| Case ID | Question | Metric |
|---|---|---|
| `p04-rl-trainer-offload` | [How can an expert model train faster on long trajectories with CPU offloading?](perf/moe/p04-rl-trainer-offload.md) | tokens/s/GPU |
| `p05-single-user-decode-speed` | [What speeds up single-user decoding in a sparse mixture of experts?](perf/moe/p05-single-user-decode-speed.md) | decode tokens/s |
| `p06-speculative-decode-bubbles` | [How can a coding assistant reduce idle time between speculative decoding steps?](perf/moe/p06-speculative-decode-bubbles.md) | end-to-end tokens/s at batch size 1 |
| `p09-moe-offload-one-gpu` | [How can a single GPU decode faster when some experts must run on the CPU?](perf/moe/p09-moe-offload-one-gpu.md) | decode tokens/s |
| `p13-node-failure-recovery` | [How can a 256-GPU training job resume sooner after a node fails?](perf/moe/p13-node-failure-recovery.md) | seconds to first step |
| `p15-all-reduce-suspect` | [What should be fixed first when all-reduce dominates an eight-GPU prefill trace?](perf/moe/p15-all-reduce-suspect.md) | cumulative time of the slowest rank (s) |
| `p18-agent-serving-disaggregated` | [How can separate prefill and decode servers handle more coding agent requests?](perf/moe/p18-agent-serving-disaggregated.md) | requests/s |

[Back to the index](#ideabench-case-index)

### [Recommender systems](perf/recsys/README.md)

| Case ID | Question | Metric |
|---|---|---|
| `p01-rec-training-sparse-frontend` | [What speeds up ad model training with 519 embedding tables on eight GPUs?](perf/recsys/p01-rec-training-sparse-frontend.md) | instances/s per GPU |
| `p02-rec-training-sparse-path` | [How can a video ranker cut training time with embeddings on parameter servers?](perf/recsys/p02-rec-training-sparse-path.md) | step time (ms) |
| `p17-compile-time` | [What speeds up PyTorch compilation for a recommender with a cold cache?](perf/recsys/p17-compile-time.md) | compile time (s) |

[Back to the index](#ideabench-case-index)

### [CPU kernels and inference](perf/runtime/README.md)

| Case ID | Question | Metric |
|---|---|---|
| `oss-p001` | [How can a CPU score 64 queries against 341 document vectors faster?](perf/runtime/oss-p001.md) | CPU µs per call |
| `oss-p002` | [How can a reranker return the top 20 of 60,000 scores faster?](perf/runtime/oss-p002.md) | CPU µs per call |
| `oss-p003` | [How can a CPU sum 80,000 gradient updates with repeated row IDs faster?](perf/runtime/oss-p003.md) | CPU µs per call |
| `oss-p004` | [How can a pipeline compute every 256-sample moving average faster?](perf/runtime/oss-p004.md) | CPU µs per call |
| `oss-p005` | [How can a decision tree classify 256 digit images faster?](perf/runtime/oss-p005.md) | CPU µs per call |
| `oss-p006` | [How can a CPU compute all pairwise squared embedding distances faster?](perf/runtime/oss-p006.md) | CPU µs per call |
| `oss-p007` | [How can a worker count scores at or above 512 cutoffs faster?](perf/runtime/oss-p007.md) | CPU µs per call |
| `oss-p008` | [How can a fixed triangular transform whiten 96 observations faster?](perf/runtime/oss-p008.md) | CPU µs per call |
| `oss-p009` | [How can a feature tower project 1,024 category IDs faster?](perf/runtime/oss-p009.md) | CPU µs per call |
| `oss-p010` | [How can a 9×9 averaging filter run faster with reflected image borders?](perf/runtime/oss-p010.md) | CPU µs per call |
| `oss-p011` | [How can a linear head with fixed channel scaling and shifting run faster?](perf/runtime/oss-p011.md) | CPU µs per call |
| `oss-p012` | [How can a classifier speed up stable softmax across 1,024 rows?](perf/runtime/oss-p012.md) | CPU µs per call |

[Back to the index](#ideabench-case-index)

### [Storage and compression](perf/storage/README.md)

| Case ID | Question | Metric |
|---|---|---|
| `oss-p013` | [Which layout stores sparse document term counts in the fewest bytes?](perf/storage/oss-p013.md) | payload bytes |
| `oss-p014` | [How can a digit archive shrink binary foreground masks without loss?](perf/storage/oss-p014.md) | payload bytes |
| `oss-p015` | [Which compact pixel format preserves all 17 gray levels and direct access?](perf/storage/oss-p015.md) | payload bytes |
| `oss-p016` | [How can a tokenizer shrink a sorted vocabulary of variable-length names?](perf/storage/oss-p016.md) | payload bytes |
| `oss-p017` | [How can training logs use less space while preserving exact JSON lines?](perf/storage/oss-p017.md) | payload bytes |
| `oss-p018` | [How can a cache shrink sentence embeddings while preserving every float32 bit?](perf/storage/oss-p018.md) | payload bytes |
| `oss-p019` | [How can retrieval batches use less space for variable-length documents?](perf/storage/oss-p019.md) | payload bytes |

[Back to the index](#ideabench-case-index)
