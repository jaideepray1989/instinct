# Instinct benchmarks

[Quickstart](../docs/quickstart.md) · [Evaluate your own agent](../docs/evaluation.md) · [Astra Max results](../results/complementary/README.md)

| Goal | Where to start |
|---|---|
| Propose a change based on a historical experiment | [Research Proposals · 205 cases](proposals/README.md) |
| Train an architecture and measure its performance | [AutoResearch · 240 tasks](autoresearch/README.md) |
| Choose a task and configure a run | [Architecture Search](autoresearch/search/README.md) · [Transfer](autoresearch/transfer/README.md) · [Plateau](autoresearch/plateau/README.md) · [Configuration files](autoresearch/README.md#configuration-files) |
| Combine papers with local trials and external validation | [Combined Reflection](combined/README.md) · [Three-arm Astra High scorecard](combined/RESULTS.md) |
| Test paper memory in a matched search | [Astra High vs High + Reflect](paper_memory/README.md) · [Paired scorecard](paper_memory/RESULTS.md) |
| Diagnose, design or ablate a neural architecture | [Diagnosis](autoresearch/diagnosis/README.md) · [Discovery](autoresearch/discovery/README.md) · [Interactions](autoresearch/interactions/README.md) · [Replicated experiments](autoresearch/RESEARCH.md) |

## Does ModelGrove help develop recommender models?

**In this benchmark the KB slowed search and reduced held-out ranking quality.** After eight trials, models selected with the KB achieved 0.04512 test NDCG@10, compared with 0.04588 without it. The relative difference was **−1.64%**. Most of the loss came from generative retrieval. At 16 trials, the relative gap narrowed to −0.15%.

We used [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve) with a local Qwen2.5-Coder-0.5B proposer. OpenEvolve selected parents and tracked the population. Qwen ranked five possible edits to each base model. Only the retrieved context changed between the primary arms. This is a controlled study of which experiments to run first. It does not evaluate free-form code generation or larger reasoning models.

![Validation search curves and paired differences in test NDCG at eight trials](results/comparison.svg)

## Main results

Each trial evaluated one distinct recipe over three training seeds. The starting recipe counted as trial one. The two primary outcomes were fixed [before training](PROTOCOL.md). The intervals describe uncertainty on these nine tasks, conditional on this validation grid.

| Eight-trial metric | No KB | KB | KB minus no KB | Paired 95% interval |
|---|---:|---:|---:|---:|
| Test NDCG@10 | 0.045875 | 0.045124 | −0.000751 | [−0.001514, −0.000225] |
| Mean best validation NDCG@10 through trial 8 | 0.042857 | 0.042304 | −0.000553 | [−0.001082, −0.000188] |
| Reached 90% of available validation gain | 62.85% | 55.56% | −7.29 pp | [−13.89, −2.43] pp |
| Trials to that target, counting misses as 9 | 6.69 | 6.98 | +0.28 | [+0.09, +0.55] |

NDCG rewards correct items near the top of the list. The mean running best score measures how quickly the search finds useful changes. It fell 1.29%. In an additional 512 paired search seeds per task, this score also fell, by 0.000353 (Monte Carlo standard error 0.000049). The extra paths used validation only.

**Search and training are separate.** The KB only changes proposals. Given the same recipe, training is identical. On the selected models, fresh validation NDCG@10 rose from 0.02580 to 0.04786 over five epochs without the KB and from 0.02549 to 0.04701 with it. Those [curves](results/training_curve.csv) provide no evidence of faster learning. They do not establish convergence of a fixed optimizer or time to convergence in seconds.

## Where the gap appeared

Test NDCG@10 at trial eight, averaged equally across datasets. Model-family intervals are exploratory.

| Model | No KB | KB | Relative change | 95% interval on absolute difference |
|---|---:|---:|---:|---:|
| GR, two-token generative retrieval | 0.047044 | 0.045346 | −3.61% | [−0.003304, −0.000450] |
| SLM, frozen MiniLM with a learned ranker | 0.052876 | 0.052197 | −1.28% | [−0.001656, +0.000001] |
| DNN, collaborative MLP | 0.037706 | 0.037828 | +0.33% | [−0.000204, +0.000662] |

The DNN point estimate was positive on each dataset. Its interval spans zero. The aggregate difference stayed negative when [leaving out any one dataset](results/leave_one_out.csv).

| Dataset | GR no KB | GR KB | SLM no KB | SLM KB | DNN no KB | DNN KB |
|---|---:|---:|---:|---:|---:|---:|
| MovieLens 100K | 0.066675 | 0.063028 | 0.073098 | 0.072823 | 0.052728 | 0.053059 |
| Amazon Musical Instruments | 0.042763 | 0.042871 | 0.055834 | 0.055041 | 0.041945 | 0.041958 |
| Amazon Digital Music | 0.031693 | 0.030140 | 0.029696 | 0.028725 | 0.018444 | 0.018468 |

## Controls and budget

| Search policy | Test NDCG@10 at 4 | At 8 | At 16 | Recall@10 at 8 | Hit rate@10 at 8 |
|---|---:|---:|---:|---:|---:|
| No KB | 0.040845 | 0.045875 | 0.047403 | 7.95% | 12.02% |
| ModelGrove KB | 0.040230 | 0.045124 | 0.047331 | 7.83% | 11.85% |
| Placebo retrieval | 0.040162 | 0.045445 | 0.047387 | 7.88% | 11.92% |
| OpenEvolve with uniform edits | 0.041177 | 0.045793 | 0.047398 | 7.93% | 11.99% |
| Random recipes without replacement | 0.043119 | 0.045960 | 0.047277 | 7.97% | 12.04% |

The unedited models averaged 0.034726, a popularity ranking scored 0.036351 and the winner selected by validation across all 32 recipes scored 0.047996 on test. Random search was competitive. It can jump directly to a combination of edits. The evolutionary search usually makes one change at a time. These are equal recipe budgets. Prompt and training costs differ.

## Why the KB may have hurt

The two primary arms selected the same recipe in 240 of 288 paired searches. Of the 48 changed choices, 12 improved validation and 36 worsened it. The pair counts describe decisions on shared scores. They are not independent tests.

In GR, increasing the learning rate had the largest average validation benefit of the five edits. The KB lowered its first-edit probability from **18.6% to 13.9%**. The probability of trying semantic IDs rose from 22.1% to 24.0%, although that edit reduced validation NDCG by 0.00492 on average across matched recipes. The [retrieved cards](results/retrieval.json) cover implementation details such as loss and masking. They supply little evidence about which change improves this objective in five epochs. The placebo also lowered performance, and it shares a loss card with two KB queries. The experiment cannot attribute the loss to a specific card.

**Exploratory check after the main analysis.** We fixed the learning rate at each of its two values and repeated eight-trial searches over the remaining 16 recipes. The mean running best validation difference became +0.000041. With both learning rate and dropout fixed at each combination, four trials among eight history and architecture variants gave +0.000008, or +0.018%. These are tiny validation effects. The reduced spaces and starting recipes also changed, so this check does not isolate a single cause. No new test selections were made.

**Recommendation.** Keep the current KB available for implementation questions. For experiment selection, retain an unguided baseline and compare it with a version that retrieves measured changes, including unsuccessful trials, with the dataset, training budget and uncertainty attached. Test that change on untouched tasks before adopting it.

## How to verify

We crossed three datasets with three model families and exhaustively trained all 32 recipes per combination. That produced 864 validation fits. The main comparison replayed 1,440 matched search paths from that table across five arms, 32 seeds and nine tasks. Each search saw only its visited scores. After [locking the trajectories and finalists](results/lock.json), we made 825 fresh fits of 165 distinct finalists using five new initialization and data-order seeds. The total is **1,689 actual training runs**. Simulation paths reuse these fits.

The task is full-catalog next-event ranking on 6,542 eligible user histories across the datasets. Entire timestamp groups were held out. The two Amazon categories can share reviewers. Low ratings count as events. This is a short CPU training regime with a frozen title encoder, per-user chronological splits and a constrained proposer. The findings apply to that regime. They do not estimate engagement, revenue or the value of a KB for unrestricted coding agents.

* [Methods, data sources, constraints and reproduction commands](METHODS.md)
* [Aggregates](results/aggregate.csv), [all nine tasks](results/cells.csv), [paired intervals](results/paired.csv) and [search curves](results/search_curve.csv)
* [Qwen logits and priors](results/priors.json), [edit effects](results/edits.csv) and [changed decisions](results/decisions.csv)
* [Validation fits](results/validation.csv), [OpenEvolve paths](results/paths.csv.gz) and [held-out refits](results/refit.csv)
* [Additional search seeds](results/sensitivity_summary.csv) and [fixed-setting checks](results/architecture_summary.csv)

To verify the test scores without downloading any data, run `python analyze.py` from this directory with NumPy installed. It decodes every user-level top-ten hit mask and checks the metrics against every refit.
