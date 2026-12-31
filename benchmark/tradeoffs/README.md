# Ranking Tradeoffs

A researcher has six experiments to improve a ranking for two goals. On the click gallery, moving a short, enticing video up the list can help clicks and hurt long views. On web search, the most relevant result may receive few historical clicks. Each candidate produces **one ordering** for both goals.

[Held-out comparison](results/README.md) · [Evaluation protocol](PROTOCOL.md) · [Researcher interface](custom.py) · [Source terms](../../THIRD_PARTY.md#ranking-tradeoffs)

## Inspect the experiment

From the repository root, Python 3.12 can replay the saved comparison using just the standard library.

```bash
python -m benchmark.tradeoffs list
python -m benchmark.tradeoffs replay
python -m benchmark.tradeoffs replay --task gallery.click-long_view
python -m benchmark.tradeoffs replay --task delivery.dispatch-transit
```

Replay checks the proposed architectures against the memory snapshot, reconstructs the validation choices, checks the test receipts and recomputes the summaries. It reads recorded measurements. To independently verify the fits, use the training commands below.

## The 24 problems

| Setting | Left objective | Competing objectives | Test groups |
|---|---|---|---:|
| Web search | Graded relevance | URL dwell, query–URL clicks, URL clicks | 1,880 queries |
| Web search | Query–URL clicks | URL dwell | 1,880 queries |
| Two-column gallery | Click | Long view, completion, watch seconds | 20,000 groups |
| Two-column gallery | Completion | Watch seconds | 20,000 groups |
| Autoplay feed | Long view | Completion, like | 20,000 groups |
| Autoplay feed | Watch seconds | Completion, like | 20,000 groups |
| Retail | Distinct viewers | Cart users, buyers | 3,584 groups |
| Retail | Cart users | Returning viewers | 3,584 groups |
| Retail | New viewers | Returning viewers | 3,584 groups |
| News | Story points | Discussion breadth, first response speed, thread depth | 4,100 groups |
| News | First response speed | Thread depth | 4,100 groups |
| Delivery | Dispatch time | Poor review, transit time | 1,450 groups |
| Delivery | Total wait | Poor review | 1,450 groups |
| Delivery | Late arrival | Dispatch time | 1,450 groups |

Rows within a setting share data. These 24 pairs are a separate benchmark from the 240 core architecture tasks. They were constructed for Instinct from public logged data. No random responses or fabricated relevance grades are used.

### Web search

The [Microsoft Learning to Rank dataset](https://www.microsoft.com/en-us/research/project/mslr/) includes grades from 0 to 4 and historical user behavior. See the [open-source ranking example](https://github.com/lezzhov/learning_to_rank/tree/3f7c8fdb4f7a829403e56aff7a58d6991928e44a) and [field map](https://github.com/michaelliu03/Search-Recommend-InAction/blob/06408c9a4ec23aad0e604267903be96cb2892ea1/chapter8/tree/feature_head.txt). The map counts grade and query ID, shifting the displayed offsets by one from the one-based feature indices.

We use [this MSLR-WEB10K Parquet release](https://huggingface.co/datasets/philipphager/MSLR-WEB10k/tree/e8b9021084b6824f950175d3d23df7ffbfb14bac). For each query with at least 32 candidates, select 32 uniformly without replacement using a query-specific seed. There are 5,616 training, 1,859 validation and 1,880 test queries with disjoint IDs. The input is the signed log transform of features 1–131. **No model sees the two quality scores or any of features 134–136 as inputs.** The latter three become engagement targets. URL aggregates may reflect exposure and historical site popularity. Neither dwell nor clicks establish satisfaction.

| Target | Gain for NDCG and training |
|---|---|
| Relevance | (2^grade − 1) / 15 |
| Query–URL clicks | Feature 134, capped at 1,000, then log(1 + count) / log(1,001) |
| URL clicks | Feature 135, transformed the same way |
| URL dwell | Feature 136, capped at 300 source units, then log(1 + dwell) / log(301) |

### Video ranking

We use [KuaiRand-1K](https://github.com/chongminggao/KuaiRand), [standard exposure logs](https://huggingface.co/datasets/numberbeat6/kuairand/tree/b86438794b71ac3ebb95d96e167f52d22edccda7) and [mapped item metadata](https://huggingface.co/datasets/RuihaoZhang/KuaiRand-1k/tree/69344b394642cb79afcaaa3b3bf8c6683a1e4dac). Following the [authors’ explanation](https://github.com/chongminggao/KuaiRand/issues/3#issuecomment-2597604672), both files are checked for the same two most frequent tabs. Tab 1 is autoplay and tab 0 is the two-column gallery. **Only tab 0 supplies the click objective.** In tab 1 the field represents a valid play.

Use metadata with a positive duration band. Group by interface, user and exact timestamp, keep the first occurrence of any duplicate item and sample six distinct items without using feedback. These are reconstructed exposure groups. They may differ from the original serving request. The evaluation cannot estimate causal effects of changing the logging policy.

| Period in 2022 | Use per interface |
|---|---|
| April 8–14 | Freeze historical rates |
| April 15–21 | Train on 16,384 groups |
| April 22–28 | Select on 10,000 groups |
| April 29–May 8 | Test on 20,000 groups |

Inputs are categorical metadata, duration band, activity counts and smoothed first-week rates for the user, creator and user interactions with duration, music type and video type. The trainer never sees ordered IDs, playback, clicks or responses from the current exposure as inputs. We use the published long-view and like flags. A complete play requires positive duration and watch time at least as long as that duration. Watch seconds are capped at 60 and scaled to [0,1]. In the gallery, downstream gains require a click. A long view usually means 18 seconds or finishing a shorter video, following the [dataset definitions](https://kuairand.com/).

### Retail product discovery

At the beginning of each UTC day, pick five products out of 16 to feature. A product that attracts first-time visitors can have little returning interest. A high-traffic product can also convert fewer distinct buyers than a niche alternative.

The [Retailrocket event log](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) contains views, cart additions and transactions. [The loader](retail.py) discards the two partial boundary days. Use 14 days to initialize the history, then forecast 67 training days, 28 validation days and 28 test days in chronological order. Each day the 2,048 products with the highest distinct viewer counts over the preceding 14 days are shuffled into 128 lists. Input features use only earlier completed days. History advances daily, including during evaluation. The model stays fixed.

Each gain counts distinct shoppers that day for one product. Reach counts viewers, carts counts shoppers adding the item, and buyers counts shoppers completing a transaction for the item. New and returning partition today's viewers by whether they viewed that product in the previous 14 days. Counts are capped at 100 and transformed by log(1 + count) / log(101). These logs do not identify all impressions or measure incremental sales from placement.

### Community news

Choose three stories from eight submitted in the same UTC hour. Promoting a story that gets a fast reply can favor a different discussion from one that develops a deep thread.

We use the [Open Index archive of Hacker News](https://huggingface.co/datasets/open-index/hacker-news) and [the public API definitions](https://github.com/HackerNews/API). The [loader](news.py) uses title and host indicators, URL length and calendar features. It keeps nonempty titles without using votes or replies for admission. January–February 2020 provides 7,218 training lists, March provides 4,043 for validation and April provides 4,100 for testing. Exclude the final UTC day of each month for a full 24 hours of follow-up. Within each hour, shuffle stories without using labels and drop incomplete groups.

* **Points** uses archived score minus one, clipped to [0,500]. The snapshot includes later votes and may contain edited titles. This is a retrospective ranking exercise.
* **Breadth** counts up to 50 distinct non-author accounts replying directly within 24 hours.
* **Depth** counts up to 16 levels of continuously linked replies within 24 hours, including self-replies. Comments without an author and chains missing a parent are skipped.
* **Speed** is 30 / (30 + minutes to the first direct non-author reply), or zero with no qualifying reply.

For the first three targets, apply log(1 + value) / log(1 + cap). The discussion targets use only the first 24 hours. The archived points target has a longer observation horizon.

### Order monitoring

Select three of eight orders for follow-up. A late warehouse handoff may warrant action from a seller while slow transit calls for a carrier check. Both demand attention, so this task ranks **higher risk first**. Evaluation measures risk identification. It cannot measure whether an intervention would prevent a delay.

The [Olist orders](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) are grouped by approval day. The [loader](delivery.py) includes delivered, reviewed orders with valid event order, taking the earliest answered review. It uses price, freight, weight, item and seller counts, state information, calendar features and the delivery promise. It excludes actual fulfillment events and review scores from features. Approval cohorts before 2018, in March–April 2018 and in July–August 2018 supply 5,226, 1,626 and 1,450 lists. Training and validation require delivery and review before the following period. The comparison is conditional on completed, reviewed orders.

Late arrival means after the promised calendar day. A poor review is at most two stars out of five. Wait measures approval to delivery, dispatch measures approval to carrier handoff and transit measures handoff to delivery. Durations are capped at 30, 10 and 30 days respectively and divided by their cap. All inputs are grouped by day without using these outcomes to assign competitors.

### Check whether there is a genuine conflict

[Disagreement counts](results/conflicts.csv) show how often the two objectives have **no common best item**. If two candidates tie on one goal and either also wins the other goal, the list counts as agreement. We used at least 10% disagreement across all training lists as a screen for the 12 added pairs. The original tasks remain unchanged. This is a property of the data, independent of the fitted rankers.

## What the researcher optimizes

Each network has two prediction heads. Rank candidates by a mixture of the two within-group standardized predictions. The **priority** expresses the product goal. The **mix** controls the model output. A 50% priority can select a 70% mix if it produces a better balanced list on validation.

1. Train a shared-bottom incumbent, then try six distinct architectures. Each gets 128 AdamW steps. The loss averages the two listwise cross-entropies over groups with a positive target, plus 0.2 times a pointwise binary cross-entropy with bounded gains.
2. For each architecture, test 11 output mixes from 0 to 1. Pick the model and mix that maximize validation utility separately for each left priority of 0%, 20%, 50%, 80% and 100%. Keep the incumbent eligible.
3. Freeze every choice before test refits. Evaluate both objectives on the same ranked list using NDCG@5 for web and retail, and NDCG@3 for video, news and delivery. A slate without positive gain for an objective is excluded from that objective’s denominator only.
4. At left priority *w*, utility is 100 × [*w* × left NDCG + (1 − *w*) × right NDCG]. Average equally over the three interior priorities, three draws and 24 pairs. The two endpoints diagnose conflicts. A higher score is better. The units are ranking points. A change in click-through rate would require separate measurement.

## How memory changes the experiment

The reference researcher is a deterministic program. **Plain** samples six compatible architectures uniformly without replacement. **Ranked** keeps the first five and gives memory one opportunity. **Guided** keeps the first two and gives memory up to four. Every arm can choose the same programs, including [mixtures of experts](https://github.com/shenweichen/DeepCTR-Torch/blob/9eccef78e5810c61d6a04ddc7d96279e3db9c970/deepctr_torch/models/multitask/mmoe.py) and, for nested events, [conditional event products](https://github.com/shenweichen/DeepCTR-Torch/blob/9eccef78e5810c61d6a04ddc7d96279e3db9c970/deepctr_torch/models/multitask/esmm.py). Instinct implements its own small [networks](models.py).

The [researcher](policy.py) describes the two objectives and opening proposals to [expanded memory](../../core/memory/expanded.py). Its reader scores the [700 mechanism records](../../examples/research_memory/mechanisms.md) with BM25. Recall keeps up to four executable alternatives. Reflection checks the assumptions and returns supported operators and risks. The researcher maps each operator to a registered two-head implementation, filters incompatible ideas, then fills any vacancies from Plain. The conditional product is available only for click with long view or completion.

This tests a constrained adaptation of [ranked memory](../../docs/ranked-memory.md). The researcher supplies domain hints, and the reader uses deterministic rules for reflection. Ten operators are available on every task, plus one nested-event operator. No model invents new code. No trial outcomes are written to memory. The comparison measures the combined effect of the query, retrieval and proposal order. It does not isolate reflection or estimate an Astra Max gain.

## Reproduce from source

Check the [terms](../../THIRD_PARTY.md#ranking-tradeoffs) before downloading. Retailrocket and Olist specify noncommercial use. Offline replay requires no source downloads. Use Linux x86-64, Python 3.12 and the pinned CPU dependencies. Allow about 2.0 GB of downloads plus 450 MB for derived packets and space for dependencies. The [input manifest](data.py) verifies each file before parsing. Keep your working directory outside the checkout.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmark/tradeoffs/requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
python -m benchmark.tradeoffs fetch "$work/raw"
python -m benchmark.tradeoffs prepare "$work/raw" "$work/packets"
python -m benchmark.tradeoffs conflicts "$work/packets"
python -m benchmark.tradeoffs search "$work/packets" "$work/run" --workers 4
```

Copy the commitment printed by search into the next command. Prefer one worker on small machines. Create a fresh run directory for another search. The validation ledger contains the receipts for all 72 task-and-draw combinations.

```bash
python -m benchmark.tradeoffs score "$work/packets" "$work/run" --workers 4 --commitment YOUR_LOCK_SHA256
python -m benchmark.tradeoffs replay "$work/run"
python -m unittest discover -s tests -p 'test_tradeoffs.py' -v
```

Scores can vary with CPU arithmetic. The digest detects changes to the locked decisions. The data are public and local Python callbacks execute in process. For untrusted participants, isolate test packets and the scorer on a separate machine and accept reviewed choices only.

### Try a custom researcher

A trusted callback receives a task and copies of the completed validation records, beginning with the shared model. Each record includes both scores at all 11 mixes. Return one unused name from `available(task)`. Here is a minimal deterministic control for one draw.

```python
from pathlib import Path
from benchmark.tradeoffs.custom import search_one, score_one
from benchmark.tradeoffs.policy import available
from benchmark.tradeoffs.suite import TASKS


def propose(task, history):
    used = {trial["model"] for trial in history}
    return next(name for name in available(task) if name not in used)


packets = Path("/path/to/packets")
row, commitment = search_one(packets, TASKS[0], 101, propose)
# Record the commitment before handing the row to the evaluator.
print(score_one(packets, row, commitment)["test"])
```
