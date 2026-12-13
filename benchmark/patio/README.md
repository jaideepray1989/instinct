# Which data helps Amazon Patio?

**Use product descriptions alongside titles and directed item pairs.** The selected description score increased mean held-out NDCG@10 from 0.05353 to 0.05889 (+10.02%). The absolute change was +0.00536 with a paired 95% user bootstrap interval of [+0.00267, +0.00825]. This result measures a feature change in the existing reranker. It does not measure the effect of giving an agent a KB.

## Held-out confirmation

| Family | Reference NDCG@10 | With descriptions | Relative change |
|---|---:|---:|---:|
| GR, two-token retrieval | 0.05497 | 0.06181 | +12.45% |
| SLM, frozen title encoder and learned ranker | 0.05237 | 0.05716 | +9.13% |
| DNN, collaborative MLP | 0.05324 | 0.05770 | +8.37% |
| **Equal-weight mean** | **0.05353** | **0.05889** | **+10.02%** |

Mean Recall@10 increased from 9.96% to 10.82% and hit rate from 11.58% to 12.55%. Each of the 15 family and seed comparisons improved NDCG@10. They share the same 1,409 users and are dependent. The interval resamples users jointly across models and seeds and conditions on the fitted models. It does not quantify uncertainty across other domains, temporal splits or future training runs.

The [plan](PLAN.md), training code, [validation log](results/validation.jsonl) and [winner](results/selection.json) were locked in [bb84e22](https://github.com/jaideepray1989/modelgrove/commit/bb84e22ce6851d16b836dd2e4920f63eaa1c939b) before confirmation. Only the selected policy and the mixed reference ran on held-out targets, with five fresh seeds. [Confirmation results](results/confirmation.json) are separate from the search graph and experimental memory.

## What to collect

The [2014 Amazon review collection](https://snap.stanford.edu/data/amazon/productGraph/) contains review events and catalog metadata. We used its Patio, Lawn and Garden five-core extract. We kept one event per user and product, grouped events by review date, and retained users with at least four dates. The final two date groups form validation and test, respectively. Each query ranks the full catalog with seen products masked. This measures which item is reviewed next. It does not measure conversion, repeat ordering or revenue.

| Field | Observed coverage | Use |
|---|---:|---|
| Title | 957 of 962 items | Retain the mixed model's title signal. |
| Description | 702 of 962 items | Preserve item ID, description text, language and the time each version became available. Verify the remaining 260 products before assuming a backfill will help. |
| Category path | 962 of 962 items | A full path match gave a small validation gain. |
| Brand | 751 of 962 items | Keep missing values distinct from a match. Brand alone did not help on average. |
| Reviewer, ASIN and date | 13,272 events before filtering | Build directed training pairs. Keep same-date events together. The median validation prefix had four products. |

The catalog is a snapshot with no reliable historical version for each field. This analysis assumes catalog features were available. A production check should join descriptions as of each prediction time and split on a common calendar cutoff. We excluded Amazon's related-product edges, sales ranks, target timestamps, ratings and review text. Review dates do not identify orders. No experiment here measures the benefit of missing descriptions, images, real basket IDs or seasonal weather data.

## What changed in scoring

Start with the [pilot mixed model](../native/pilot.py#L32-L64). Use the trained network, normalized forward counts, title cosine and log popularity. The [description probe](features.py#L48-L58) uses the same frozen MiniLM encoder as the titles. It takes up to 128 tokens, centers the vectors for nonempty descriptions over the catalog, normalizes each vector and assigns a zero vector to missing text. At scoring time use the five most recent visible items.

```python
# D contains centered unit vectors. Unknown descriptions have a zero row.
recent = D[history[-5:]]
scores = mixed_scores + 3.0 * (normalize(recent.sum(axis=0)) @ D.T)
```

Normalization maps an all-zero prefix to zero. The model and its fitted weights stay fixed for each within-seed comparison. The frozen encoder and side features require additional preparation. CPU times in memory cover scoring from existing logits only. The log repeats the shared network fit and logit time across all twelve interventions for a given seed and family. Count it once per fit.

## Validation screen

The nine reference scores reproduced the pilot within 4 × 10⁻¹¹. Three families and three seeds produced nine fits, reused for 108 scored configurations. The screen picks one shared policy by mean validation NDCG@10. The last two rows diagnose the existing model and were ineligible for selection.

| Change to mixed model | Validation NDCG@10 | Relative change |
|---|---:|---:|
| Mixed reference | 0.07650 | Reference |
| Add description cosine | 0.07913 | +3.44% |
| Add category path match | 0.07678 | +0.36% |
| Add category and brand | 0.07665 | +0.19% |
| Decay title weights with time | 0.07644 | −0.08% |
| Add brand match | 0.07605 | −0.59% |
| Add two-hop reviewer graph | 0.07532 | −1.54% |
| Combine category, brand, same-day and graph | 0.07420 | −3.01% |
| Add same-day co-review edges | 0.07413 | −3.10% |
| Add reversed transitions | 0.05051 | −33.98% |
| Remove explicit popularity | 0.07716 | +0.86% |
| Remove explicit title similarity | 0.07244 | −5.31% |

Fixed weights and short histories limit interpretation. Reversed edges also increase the total weight of pairs. A weak additive feature cannot rule out a trained architecture. [The six papers and six source repositories](knowledge/README.md) motivate these choices. We tested local probes, without training those six research systems.

**Exploratory check.** After selection, we randomly reassigned description vectors among the same 702 covered products, holding missingness fixed. Across [99 validation shuffles](results/shuffle.json), mean NDCG@10 was 0.07578. The largest was 0.07880, below 0.07913 for correctly assigned text. This supports product-specific alignment. It is a post-selection diagnostic, with no additional test queries.

## Use the KB

From the repository root, run the following commands. The first loads only the new validation scores into the selected ledger.

```bash
python -m modelgrove memory --db .grove/patio.db seed --study patio --source .
python -m modelgrove ask patio "Which product description embeddings could help beyond short catalog titles?" --memory .grove/patio.db --study patio -k 1
python -m modelgrove memory --db .grove/patio.db compare --config '{"edit":"description"}'
python -m modelgrove evaluate patio --mode hybrid
python -m modelgrove verify patio --source .
```

## Reproduce the benchmark

Use the [benchmark dependency versions](../requirements.txt) for PyTorch, NumPy, transformers and safetensors. OpenEvolve is unnecessary for this fixed feature screen. Run from the repository root. The first command downloads only the checksummed encoder and Patio inputs if absent. Use a new output directory. The scripts refuse to overwrite recorded results.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmark/patio/prepare_patio.py
python benchmark/patio/study.py screen --out .grove/patio-replay
python benchmark/patio/study.py confirm --out .grove/patio-replay
python benchmark/patio/shuffle.py --out .grove/patio-replay/shuffle.json
(cd benchmark/patio && python -m unittest test_features -v)
python -m unittest discover -s tests -v
```

Compare scores with the committed files. Elapsed CPU measurements and their dependent log digests vary across runs. [Source verification](knowledge/README.md) is independent of training.
