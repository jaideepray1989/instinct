# IdeaBench case index

Browse **205 cases** by topic or search this page for a case ID. Each question opens a page with the problem, constraints, tested interventions, results and sources.

**These pages reveal the answers.** For blind evaluations, use the [original](../archive/original/data/cases.jsonl), [small model](../archive/slm/data/cases.jsonl) or [OSS](../oss/data/cases.jsonl) prompts alone.

| Edition | Quality | Performance | Cases |
|---|---|---|---:|
| [WinningIdeaBench](../archive/original/README.md) | [Original ranking and search (32)](#original-ranking-and-search) · [Original machine learning tasks (22)](#original-machine-learning-tasks) | [Original performance (18)](#original-performance) | 72 |
| [SLM IdeaBench](../archive/slm/README.md) | [Small model quality (14)](#small-model-quality) | [Small model performance (13)](#small-model-performance) | 27 |
| [OSS IdeaBench](../oss/README.md) | [OSS recommendation and search (26)](#oss-recommendation-and-search) · [OSS tabular modeling (24)](#oss-tabular-modeling) · [OSS vision and representations (27)](#oss-vision-and-representations) · [OSS code modeling (10)](#oss-code-modeling) | [OSS CPU performance (12)](#oss-cpu-performance) · [OSS storage (7)](#oss-storage) | 106 |

The archived studies report results under their own protocols. The OSS experiments include paired observations. Compare changes within each case. [Verification and scope](../README.md)

## Original ranking and search

| Case ID | Question | Metric |
|---|---|---|
| `q01-ads-cvr-mixed-features` | [What improves post-click conversion prediction with mixed ad features?](q01-ads-cvr-mixed-features.md) | test AUC |
| `q02-sponsored-search-history` | [Which shopper actions should a sponsored search ranker use to predict orders?](q02-sponsored-search-history.md) | order-7d AUC (% vs production) |
| `q03-generative-retrieval-tail` | [How can a generative retriever find more long-tail items at the same beam width?](q03-generative-retrieval-tail.md) | long-tail Recall@200 (%) |
| `q04-reranker-distillation` | [How should an 8B reranker learn from a larger teacher and still score in one pass?](q04-reranker-distillation.md) | mean nDCG@10 over four suites |
| `q05-ctr-saturated-architecture` | [What can raise ad click prediction AUC once deeper interaction blocks stop helping?](q05-ctr-saturated-architecture.md) | AUC (%) |
| `q08-delayed-conversions` | [How can an ad model learn when conversion labels take up to 12 days to arrive?](q08-delayed-conversions.md) | RCE |
| `q09-learned-sparse-product-search` | [What would improve top-ten hits in learned sparse product search?](q09-learned-sparse-product-search.md) | Hit@10 (%) |
| `q10-discovery-generative-retrieval` | [How can a visual feed predict the next item with one token per past interaction?](q10-discovery-generative-retrieval.md) | Recall@100 (%) |
| `q11-behaviour-sequence-encoder` | [How should a ranker encode noisy clicks that occur at irregular intervals?](q11-behaviour-sequence-encoder.md) | offline AUC |
| `q13-ecommerce-generative-search` | [What should a product search generator learn in one more supervised training stage?](q13-ecommerce-generative-search.md) | HR@10 |
| `q14-pointwise-reranker-objective` | [How can a passage reranker improve ordering while keeping a useful score cutoff?](q14-pointwise-reranker-objective.md) | BEIR nDCG@10 |
| `q15-legal-reranker-negatives` | [Which training negatives help a reranker find relevant legal provisions?](q15-legal-reranker-negatives.md) | NDCG on the CSAID benchmark |
| `q16-noisy-conversion-labels` | [What protects ad conversion predictions as label errors change?](q16-noisy-conversion-labels.md) | AUC lift (%) |
| `q18-rl-hurts-generative-search` | [How can reinforcement learning recover lost accuracy in generative product search?](q18-rl-hurts-generative-search.md) | HR@6 on order queries |
| `q19-llm-query-recommender` | [How can a film recommender train a query writer without human search queries?](q19-llm-query-recommender.md) | Recall@10 (%) |
| `q20-personalised-search-generation` | [How can a personalized search model retrieve more relevant documents in its top ten?](q20-personalised-search-generation.md) | Recall@10 (%) |
| `q21-graph-cf-noisy-clicks` | [How should a graph recommender handle accidental clicks?](q21-graph-cf-noisy-clicks.md) | Recall@5 |
| `q22-ctr-content-features` | [How can product content improve click prediction in shopping search?](q22-ctr-content-features.md) | AUC (percentage points) |
| `q23-conversational-music-fusion` | [How should a conversational music system combine 14 ranked track lists?](q23-conversational-music-fusion.md) | nDCG@20 |
| `q24-ctr-history-depth` | [What improves deep attention over shopper histories at a fixed compute budget?](q24-ctr-history-depth.md) | AUC (percentage points) |
| `q25-audio-app-three-domains` | [How can one model improve recommendations for songs, playlists and podcasts?](q25-audio-app-three-domains.md) | NDCG@10, mean relative change over songs, playlists and podcasts |
| `q26-llm-ranker-item-vectors` | [How can a book recommender rank better with just one cached vector per title?](q26-llm-ranker-item-vectors.md) | NDCG@10 |
| `q27-one-pass-codes-hard-labels` | [How should a recommender train to predict 48 parts of an item code at once?](q27-one-pass-codes-hard-labels.md) | Recall@10 |
| `q28-resume-vacancy-matching` | [How can cached résumé and job embeddings reproduce a language model’s grades?](q28-resume-vacancy-matching.md) | macro-F1 over eight dimensions |
| `q29-product-query-expansion` | [How can generated product queries add useful terms without drifting off topic?](q29-product-query-expansion.md) | irrelevant share of the top five generated queries |
| `q30-feed-confounded-signal` | [How should a social feed use predicted viewing time to rank posts?](q30-feed-confounded-signal.md) | time spent in the feed |
| `q31-million-item-negatives` | [Which negatives help predict the next item among 1.9 million products?](q31-million-item-negatives.md) | Recall@20 |
| `q32-two-tower-easy-negatives` | [Where should a two-tower feed retriever get more informative negatives?](q32-two-tower-easy-negatives.md) | HR@50 |
| `q33-store-search-generator` | [How can one-step product ID generation return more relevant search results?](q33-store-search-generator.md) | OneDCG@10 |
| `q34-one-pass-genrec-interests` | [How can a toy store recommend products for several interests in one pass?](q34-one-pass-genrec-interests.md) | NDCG@10 (x100) |
| `q35-search-ads-ambiguous-queries` | [How can search ads cover several meanings of a short query?](q35-search-ads-ambiguous-queries.md) | Recall@100 (%) |
| `q36-ads-compressed-history` | [How can compressed user histories improve display ad click prediction?](q36-ads-compressed-history.md) | normalised entropy |

[Back to the index](#ideabench-case-index)

## Original machine learning tasks

| Case ID | Question | Metric |
|---|---|---|
| `q06-continued-pretraining-flat` | [How should a multilingual model spend a billion tokens on Arabic pretraining?](q06-continued-pretraining-flat.md) | mean of four Arabic benchmarks |
| `q07-tabular-foundation-regression` | [How can synthetic pretraining improve regression on real tables?](q07-tabular-foundation-regression.md) | regression Elo |
| `q12-text-to-sql-agent` | [What helps a text-to-SQL agent return the correct result set?](q12-text-to-sql-agent.md) | BIRD-dev execution accuracy (%) |
| `q17-detector-few-labels` | [How can a waste detector improve when only 5% of images have box labels?](q17-detector-few-labels.md) | mAP50-95 |
| `q37-taxi-fare` | [What reduces New York taxi fare errors within a 15-minute training budget?](q37-taxi-fare.md) | RMSE (dollars) |
| `q38-tabular-playground` | [How should a classifier use 28 numeric fields and a ten-letter string?](q38-tabular-playground.md) | ROC AUC |
| `q39-author-identification` | [How can a classifier tell three horror authors apart from a single sentence?](q39-author-identification.md) | log loss |
| `q40-plants-in-plot-photos` | [How can single-plant training photos help identify every species in a plot?](q40-plants-in-plot-photos.md) | private macro-F1 |
| `q41-wetland-soundscapes` | [What improves species detection in wetland recordings under a CPU time limit?](q41-wetland-soundscapes.md) | private macro ROC AUC |
| `q42-knee-mri-report-labels` | [How should a knee MRI classifier learn with 58 expert reads reserved for validation?](q42-knee-mri-report-labels.md) | out-of-fold mean ROC AUC |
| `q43-tree-species-from-bark` | [How can a model identify tree species more accurately from bark photos?](q43-tree-species-from-bark.md) | photo-level accuracy (%) |
| `q44-bat-calls-few-labels` | [How can unlabeled calls improve recognition of 18 bat species?](q44-bat-calls-few-labels.md) | species macro-F1 (%) |
| `q45-xray-rare-findings` | [How can a chest X-ray classifier detect rare findings more reliably?](q45-xray-rare-findings.md) | mAP |
| `q46-essay-scores-few-labels` | [How can 100 graded essays help a language model agree with human raters?](q46-essay-scores-few-labels.md) | quadratic weighted kappa |
| `q47-retail-sales-forecast` | [What makes total sales forecasts more accurate over a replenishment window?](q47-retail-sales-forecast.md) | accuracy improvement over the old model, planning window (%) |
| `q48-who-said-what` | [How can a multilingual transcript assign words to speakers more accurately?](q48-who-said-what.md) | tcpMER (%) |
| `q49-solar-filaments` | [What improves detection and segmentation of solar filaments in telescope images?](q49-solar-filaments.md) | panoptic quality |
| `q50-drone-small-objects` | [How can a small detector find tiny vehicles and people in drone photos?](q50-drone-small-objects.md) | AP on test-dev |
| `q51-mlp-tabular-regression` | [Which training change reduces regression error across 41 tabular datasets?](q51-mlp-tabular-regression.md) | median relative RMSE improvement over 41 datasets |
| `q52-entity-tagging-with-search` | [How can a language model use web search to tag unfamiliar named entities?](q52-entity-tagging-with-search.md) | micro-F1, mean of four datasets |
| `q53-emotion-text-rare-classes` | [How should synthetic comments help an emotion classifier learn rare classes?](q53-emotion-text-rare-classes.md) | macro-F1 |
| `q54-tabular-models-latency` | [Which tabular model setup scores highest within a 0.8-second budget?](q54-tabular-models-latency.md) | Elo on the benchmark |

[Back to the index](#ideabench-case-index)

## Original performance

| Case ID | Question | Metric |
|---|---|---|
| `p01-rec-training-sparse-frontend` | [What speeds up ad model training with 519 embedding tables on eight GPUs?](p01-rec-training-sparse-frontend.md) | instances/s per GPU |
| `p02-rec-training-sparse-path` | [How can a video ranker cut training time with embeddings on parameter servers?](p02-rec-training-sparse-path.md) | step time (ms) |
| `p03-cpu-speculative-decoding` | [How can speculative decoding run faster on eight CPU threads?](p03-cpu-speculative-decoding.md) | tokens/s |
| `p04-rl-trainer-offload` | [How can an expert model train faster on long trajectories with CPU offloading?](p04-rl-trainer-offload.md) | tokens/s/GPU |
| `p05-single-user-decode-speed` | [What speeds up single-user decoding in a sparse mixture of experts?](p05-single-user-decode-speed.md) | decode tokens/s |
| `p06-speculative-decode-bubbles` | [How can a coding assistant reduce idle time between speculative decoding steps?](p06-speculative-decode-bubbles.md) | end-to-end tokens/s at batch size 1 |
| `p07-nanogpt-speedrun` | [How can NanoGPT reach its target validation loss faster on eight H100 GPUs?](p07-nanogpt-speedrun.md) | seconds to target |
| `p08-recommender-grpo-step` | [Where can a generative recommender save time in a GRPO step?](p08-recommender-grpo-step.md) | seconds per step |
| `p09-moe-offload-one-gpu` | [How can a single GPU decode faster when some experts must run on the CPU?](p09-moe-offload-one-gpu.md) | decode tokens/s |
| `p10-rollout-kv-pressure` | [How can long reinforcement learning rollouts stay fast as the KV cache fills?](p10-rollout-kv-pressure.md) | tokens/s/GPU |
| `p11-activation-swapping` | [How can GPT-2 XL train faster with half the memory needed for activations?](p11-activation-swapping.md) | % of unlimited-memory throughput |
| `p12-serverless-cold-start` | [What cuts the time to first token on a fresh vLLM server?](p12-serverless-cold-start.md) | cold-start seconds |
| `p13-node-failure-recovery` | [How can a 256-GPU training job resume sooner after a node fails?](p13-node-failure-recovery.md) | seconds to first step |
| `p14-constrained-beam-serving` | [How can constrained beam search serve more catalog queries at the same latency?](p14-constrained-beam-serving.md) | closed-loop throughput |
| `p15-all-reduce-suspect` | [What should be fixed first when all-reduce dominates an eight-GPU prefill trace?](p15-all-reduce-suspect.md) | cumulative time of the slowest rank (s) |
| `p16-rag-ttft` | [How can a RAG service reduce first-token latency while preserving throughput?](p16-rag-ttft.md) | TTFT P90 (ms) |
| `p17-compile-time` | [What speeds up PyTorch compilation for a recommender with a cold cache?](p17-compile-time.md) | compile time (s) |
| `p18-agent-serving-disaggregated` | [How can separate prefill and decode servers handle more coding agent requests?](p18-agent-serving-disaggregated.md) | requests/s |

[Back to the index](#ideabench-case-index)

## Small model quality

| Case ID | Question | Metric |
|---|---|---|
| `slm-q01` | [How can a 500M decoder use more weights with little extra work per token?](slm-q01.md) | unweighted mean across 11 downstream tasks (%) |
| `slm-q02` | [Which training strategy lowers loss at a 1B decoder’s inference budget?](slm-q02.md) | final held-out next-token loss (bits per byte) |
| `slm-q03` | [How should a narrow 48-layer decoder normalize its residual stream?](slm-q03.md) | lowest final validation perplexity among three seeds at the layout's selected peak learning rate |
| `slm-q04` | [How should a 142M decoder spend an extra vocabulary table’s worth of weights?](slm-q04.md) | final held-out next-token negative log-likelihood (nats per token) |
| `slm-q05` | [How can grouped-query attention improve accuracy with just two KV heads?](slm-q05.md) | mean zero-shot accuracy across eight multiple-choice tasks (%) |
| `slm-q06` | [Which recurrent mixer lowers perplexity on a blend of web text and Python?](slm-q06.md) | five-seed mean overall held-out Web+Python next-token perplexity |
| `slm-q07` | [Which recurrent state update improves zero-shot language understanding?](slm-q07.md) | average zero-shot accuracy (%) across nine language and commonsense tasks, using normalized accuracy where specified |
| `slm-q08` | [How should a router choose four of 32 experts to lower next-token loss?](slm-q08.md) | FineWeb next-token validation loss at 3,000 steps (nats) |
| `slm-q09` | [Which sparse decoder design lowers loss on 32K sequences at fixed compute?](slm-q09.md) | language-model validation loss on held-out FineWeb-Edu shards at 10^20 training FLOPs |
| `slm-q10` | [How should a 12-block decoder distribute expert capacity across layers?](slm-q10.md) | held-out language-modeling validation loss after the 20B-token pretraining run |
| `slm-q11` | [How should a 665M decoder handle positions and attention across 32K tokens?](slm-q11.md) | overall RULER score across 13 tasks at 32K (0–100) |
| `slm-q12` | [How can a recurrent model recall facts after reading a million tokens?](slm-q12.md) | mean RULER needle retrieval accuracy across six tasks at 1M tokens (%) |
| `slm-q13` | [How can a vision-language model judge spatial relations without labeled examples?](slm-q13.md) | CV-Bench Relation answer-letter accuracy on held-out folds (%) |
| `slm-q14` | [How should four item prediction slots learn to rank the next product?](slm-q14.md) | Toys test NDCG@10 ×100 |

[Back to the index](#ideabench-case-index)

## Small model performance

| Case ID | Question | Metric |
|---|---|---|
| `slm-p01` | [How can eight H100s train a causal decoder faster on 64K-token sequences?](slm-p01.md) | measured training throughput (thousand original input tokens per second) |
| `slm-p02` | [How can one H100 train a two-pass decoder with a shared core faster?](slm-p02.md) | single-H100 training throughput (thousand input tokens/s) |
| `slm-p03` | [Which sequence mixer trains a 350M decoder fastest on four GH200s?](slm-p03.md) | training throughput as a percentage of the fastest measured run in the sweep |
| `slm-p04` | [How can a phone decode faster at 4K context while meeting a quality floor?](slm-p04.md) | measured phone CPU decode rate at the 4K context setting (generated tokens/s) |
| `slm-p05` | [How can a ternary model process a 512-token prompt faster on an M1 Pro?](slm-p05.md) | measured whole-model prefill throughput (prompt tokens/s), median across repetitions then sessions |
| `slm-p06` | [How can a four-pass decoder commit more tokens per second on a Snapdragon?](slm-p06.md) | measured decode throughput (committed tokens/s) under four-round greedy CopyLoop on GSM8K |
| `slm-p07` | [How can a 1.7B assistant decode faster without changing its greedy output?](slm-p07.md) | mean wall-clock speedup ratio over autoregressive decoding across six SpecBench tasks |
| `slm-p08` | [How should a speculative decoder allocate its 64 draft tree nodes?](slm-p08.md) | measured decoding throughput in output tokens per second |
| `slm-p09` | [How can a hybrid decoder process a 512K-token prompt faster on an H200?](slm-p09.md) | whole-model wall-clock prefill latency (seconds) for a nominal 512K-token prompt |
| `slm-p10` | [Which paged KV cache policy improves throughput for 64 long generations?](slm-p10.md) | aggregate input-plus-output throughput (tokens/s), rounded as reported |
| `slm-p11` | [Which weight format speeds up decoding while preserving tool-use quality?](slm-p11.md) | mean single-stream generation throughput (output tokens/s) for 128 tokens from empty context |
| `slm-p12` | [How can pruning about 20% of a decoder’s weights cut GPU latency?](slm-p12.md) | median eager decode latency (milliseconds per generated token), batch 1, 512-token prompt and 128 timed steps |
| `slm-p13` | [How can faster math rollouts raise training throughput per GPU?](slm-p13.md) | End-to-end training throughput (tokens/s/GPU) |

[Back to the index](#ideabench-case-index)

## OSS recommendation and search

| Case ID | Question | Metric |
|---|---|---|
| `oss-q001` | [Which model best predicts the next movie from a viewer’s last five rated films?](oss-q001.md) | NDCG@10 |
| `oss-q002` | [Which network design helps rank music gear when product pairs rarely repeat?](oss-q002.md) | NDCG@10 |
| `oss-q003` | [How can a two-token recommender improve instrument and accessory rankings?](oss-q003.md) | NDCG@10 |
| `oss-q004` | [How should a movie ranker combine title embeddings with viewing history?](oss-q004.md) | NDCG@10 |
| `oss-q005` | [Which signals from past ratings improve a movie decoder’s ranking at inference?](oss-q005.md) | NDCG@10 |
| `oss-q006` | [Which catalog field improves garden product rankings without retraining?](oss-q006.md) | NDCG@10 |
| `oss-q007` | [What should a playbook index include beyond the question?](oss-q007.md) | NDCG@3 |
| `oss-q008` | [How should search match support queries that mix prose and code identifiers?](oss-q008.md) | NDCG@3 |
| `oss-q009` | [How much weight should repeated names carry in code search?](oss-q009.md) | NDCG@3 |
| `oss-q010` | [Which evidence field helps users find code by describing its behavior?](oss-q010.md) | NDCG@3 |
| `oss-q011` | [How can code search preserve relevance with just 384 bits per embedding?](oss-q011.md) | NDCG@3 |
| `oss-q012` | [How can search distinguish playbooks that share a parent topic?](oss-q012.md) | NDCG@3 |
| `oss-q013` | [How should a code search tool route queries across five repositories?](oss-q013.md) | NDCG@3 |
| `oss-q014` | [How can recent sales predict tomorrow’s bestsellers as demand shifts?](oss-q014.md) | NDCG@10 |
| `oss-q015` | [Which browsing patterns help predict the next click in a session?](oss-q015.md) | NDCG@10 |
| `oss-q016` | [How should a feed weigh past events when a user’s interests change?](oss-q016.md) | NDCG@10 |
| `oss-q017` | [How should a shopping feed weigh views, saves and purchases?](oss-q017.md) | NDCG@10 |
| `oss-q018` | [How can a ranker estimate click rates if every offer gets equal exposure?](oss-q018.md) | NDCG@10 |
| `oss-q019` | [How should a movie recommender account for differences in how viewers rate films?](oss-q019.md) | NDCG@10 |
| `oss-q020` | [How can a recommender rank new products from catalog metadata alone?](oss-q020.md) | NDCG@10 |
| `oss-q021` | [How should a retriever score a passage when only a few words match the query?](oss-q021.md) | NDCG@10 |
| `oss-q022` | [How can ten recommendations cover more of a shopper’s preferred categories?](oss-q022.md) | category recall@10 |
| `oss-q023` | [How can vector search recover near neighbors across index cell boundaries?](oss-q023.md) | NDCG@10 |
| `oss-q024` | [How can a recommender find related products in short and long browsing sessions?](oss-q024.md) | NDCG@10 |
| `oss-q025` | [How should an offer ranker compare price with a shopper’s budget?](oss-q025.md) | NDCG@10 |
| `oss-q026` | [Which training negatives help a reranker reject misleading keyword matches?](oss-q026.md) | NDCG@10 |

[Back to the index](#ideabench-case-index)

## OSS tabular modeling

| Case ID | Question | Metric |
|---|---|---|
| `oss-q027` | [Which tree ensemble gives better probability estimates for wine cultivars?](oss-q027.md) | Brier score |
| `oss-q028` | [Which two numbers should a wine analyzer send to a cultivar classifier?](oss-q028.md) | log loss |
| `oss-q029` | [How should a flower classifier model correlations among petal and sepal sizes?](oss-q029.md) | log loss |
| `oss-q030` | [Can unlabeled flowers improve species identification with only nine labels?](oss-q030.md) | accuracy |
| `oss-q031` | [How can a diagnostic classifier screen 330 measurements with about 400 samples?](oss-q031.md) | ROC AUC |
| `oss-q032` | [How should an SVM turn its margin into the probability of a benign finding?](oss-q032.md) | Brier score |
| `oss-q033` | [How can a classifier balance recall with only twelve malignant training examples?](oss-q033.md) | balanced accuracy |
| `oss-q034` | [How should predicted probabilities change when benign findings rise to 90%?](oss-q034.md) | Brier score |
| `oss-q035` | [How should a model handle lab values that go missing more often when high?](oss-q035.md) | RMSE |
| `oss-q036` | [How can a regression model withstand inflated disease progression scores?](oss-q036.md) | RMSE |
| `oss-q037` | [How can a model estimate the 90th percentile of annual disease progression?](oss-q037.md) | 90th percentile pinball loss |
| `oss-q038` | [How should a conversion model encode merchant IDs with few observations?](oss-q038.md) | ROC AUC |
| `oss-q039` | [How can an inspection model capture interactions among process signals?](oss-q039.md) | ROC AUC |
| `oss-q040` | [Which alert threshold improves F1 when failures are rare?](oss-q040.md) | F1 |
| `oss-q041` | [How can a classifier stay reliable when its primary sensor drops out?](oss-q041.md) | Brier score |
| `oss-q042` | [How should a claims model handle policies lasting from one day to a year?](oss-q042.md) | mean Poisson deviance |
| `oss-q043` | [How can a model predict spending per visit when most shoppers buy nothing?](oss-q043.md) | RMSE |
| `oss-q044` | [How can a repair shop reduce absolute errors on widely varying bills?](oss-q044.md) | mean absolute error |
| `oss-q045` | [How can a model account for differences across branches with few records?](oss-q045.md) | RMSE |
| `oss-q046` | [How should a pressure model represent bearings near the 360-degree boundary?](oss-q046.md) | RMSE |
| `oss-q047` | [How can a calibration curve capture a sensor’s response near saturation?](oss-q047.md) | RMSE |
| `oss-q048` | [How can 80 sensor channels predict five related quality scores with few samples?](oss-q048.md) | mean per-output RMSE |
| `oss-q049` | [How can a model predict power draw beyond the highest tested load?](oss-q049.md) | RMSE |
| `oss-q050` | [How should a model adapt when a sensor’s relationship to the outcome reverses?](oss-q050.md) | RMSE |

[Back to the index](#ideabench-case-index)

## OSS vision and representations

| Case ID | Question | Metric |
|---|---|---|
| `oss-q051` | [How can a digit reader handle one-pixel shifts in scanned handwriting?](oss-q051.md) | accuracy |
| `oss-q052` | [Which training views help a digit reader recognize tilted handwriting?](oss-q052.md) | accuracy |
| `oss-q053` | [How should a handwriting reader choose just six templates per digit?](oss-q053.md) | accuracy |
| `oss-q054` | [How should a digit classifier account for variation in nearby pixels?](oss-q054.md) | accuracy |
| `oss-q055` | [How can unlabeled scans help a reader with three labeled samples per digit?](oss-q055.md) | accuracy |
| `oss-q056` | [How can a scanner detect a digit missing from its training set?](oss-q056.md) | novelty AUROC |
| `oss-q057` | [How can a scanner remove salt-and-pepper noise without losing thin strokes?](oss-q057.md) | mean squared intensity error |
| `oss-q058` | [How can a scanner reduce Gaussian noise in low-resolution glyphs?](oss-q058.md) | mean squared intensity error |
| `oss-q059` | [How can a scanner reconstruct a failed column in an 8×8 digit image?](oss-q059.md) | missing-column MSE |
| `oss-q060` | [How can a decoder undo known optical blur in noisy glyph images?](oss-q060.md) | mean squared intensity error |
| `oss-q061` | [How can a decoder reconstruct an 8×8 digit from a 4×4 thumbnail?](oss-q061.md) | mean squared intensity error |
| `oss-q062` | [Which ten coefficients best preserve a handwritten digit image?](oss-q062.md) | mean squared intensity error |
| `oss-q063` | [Which four gray levels minimize pixel error in digit images?](oss-q063.md) | mean squared intensity error |
| `oss-q064` | [How should a scanner separate ink from background as exposure changes?](oss-q064.md) | pixel F1 |
| `oss-q065` | [How can an image counter distinguish overlapping bright spots?](oss-q065.md) | absolute count error |
| `oss-q066` | [Which edge detector best locates circular boundaries in noisy images?](oss-q066.md) | boundary average precision |
| `oss-q067` | [How can a camera estimate the orientation of a noisy fabric pattern?](oss-q067.md) | angular error (degrees) |
| `oss-q068` | [How can an imager locate a bright spot against uneven illumination?](oss-q068.md) | localization error (pixels) |
| `oss-q069` | [How can a camera measure the shift between two noisy views of a disk?](oss-q069.md) | displacement error (pixels) |
| `oss-q070` | [How can a sensor remove horizontal bands that repeat every four rows?](oss-q070.md) | pixel MSE |
| `oss-q071` | [How can three mixed sensor channels reveal three independent image layers?](oss-q071.md) | matched absolute correlation |
| `oss-q072` | [How can clustering separate two interlocking crescents in an embedding?](oss-q072.md) | adjusted Rand index |
| `oss-q073` | [Which model separates overlapping clusters with different shapes?](oss-q073.md) | adjusted Rand index |
| `oss-q074` | [How can a sensor group materials by spectrum despite changes in brightness?](oss-q074.md) | adjusted Rand index |
| `oss-q075` | [How should a model estimate the number of elongated clusters in a point cloud?](oss-q075.md) | absolute cluster count error |
| `oss-q076` | [How can 48 paired examples align the features of two image encoders?](oss-q076.md) | coordinate MSE |
| `oss-q077` | [Which 2D map preserves neighborhoods among handwritten digits?](oss-q077.md) | trustworthiness at 10 |

[Back to the index](#ideabench-case-index)

## OSS code modeling

| Case ID | Question | Metric |
|---|---|---|
| `oss-q078` | [How much byte history helps compress unfamiliar Python code?](oss-q078.md) | bits per byte |
| `oss-q079` | [How should a streaming compressor adapt to naming patterns in each Python file?](oss-q079.md) | bits per byte |
| `oss-q080` | [Which nearby tokens help restore a missing Python separator?](oss-q080.md) | accuracy |
| `oss-q081` | [How can an editor predict whether a Python identifier starts a call?](oss-q081.md) | accuracy |
| `oss-q082` | [How can a migration tool restore missing underscores in Python names?](oss-q082.md) | accuracy |
| `oss-q083` | [How can a formatter infer indentation changes between two Python lines?](oss-q083.md) | accuracy |
| `oss-q084` | [How should an editor complete a Python name after just two characters?](oss-q084.md) | accuracy |
| `oss-q085` | [Which identifier best matches a typo when several names fit one deletion?](oss-q085.md) | accuracy |
| `oss-q086` | [Which text features identify the source package of a Python snippet?](oss-q086.md) | macro F1 |
| `oss-q087` | [Which feature helps distinguish Python comments from code without a tokenizer?](oss-q087.md) | macro F1 |

[Back to the index](#ideabench-case-index)

## OSS CPU performance

| Case ID | Question | Metric |
|---|---|---|
| `oss-p001` | [How can a CPU score 64 queries against 341 document vectors faster?](oss-p001.md) | CPU µs per call |
| `oss-p002` | [How can a reranker return the top 20 of 60,000 scores faster?](oss-p002.md) | CPU µs per call |
| `oss-p003` | [How can a CPU sum 80,000 gradient updates with repeated row IDs faster?](oss-p003.md) | CPU µs per call |
| `oss-p004` | [How can a pipeline compute every 256-sample moving average faster?](oss-p004.md) | CPU µs per call |
| `oss-p005` | [How can a decision tree classify 256 digit images faster?](oss-p005.md) | CPU µs per call |
| `oss-p006` | [How can a CPU compute all pairwise squared embedding distances faster?](oss-p006.md) | CPU µs per call |
| `oss-p007` | [How can a worker count scores at or above 512 cutoffs faster?](oss-p007.md) | CPU µs per call |
| `oss-p008` | [How can a fixed triangular transform whiten 96 observations faster?](oss-p008.md) | CPU µs per call |
| `oss-p009` | [How can a feature tower project 1,024 category IDs faster?](oss-p009.md) | CPU µs per call |
| `oss-p010` | [How can a 9×9 averaging filter run faster with reflected image borders?](oss-p010.md) | CPU µs per call |
| `oss-p011` | [How can a linear head with fixed channel scaling and shifting run faster?](oss-p011.md) | CPU µs per call |
| `oss-p012` | [How can a classifier speed up stable softmax across 1,024 rows?](oss-p012.md) | CPU µs per call |

[Back to the index](#ideabench-case-index)

## OSS storage

| Case ID | Question | Metric |
|---|---|---|
| `oss-p013` | [Which layout stores sparse document term counts in the fewest bytes?](oss-p013.md) | payload bytes |
| `oss-p014` | [How can a digit archive shrink binary foreground masks without loss?](oss-p014.md) | payload bytes |
| `oss-p015` | [Which compact pixel format preserves all 17 gray levels and direct access?](oss-p015.md) | payload bytes |
| `oss-p016` | [How can a tokenizer shrink a sorted vocabulary of variable-length names?](oss-p016.md) | payload bytes |
| `oss-p017` | [How can training logs use less space while preserving exact JSON lines?](oss-p017.md) | payload bytes |
| `oss-p018` | [How can a cache shrink sentence embeddings while preserving every float32 bit?](oss-p018.md) | payload bytes |
| `oss-p019` | [How can retrieval batches use less space for variable-length documents?](oss-p019.md) | payload bytes |

[Back to the index](#ideabench-case-index)
