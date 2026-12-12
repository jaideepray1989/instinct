# Does a strong coding agent benefit from ModelGrove?

**The implementation graph alone hurt ranking quality. Adding measured experiment outcomes helped agents search more efficiently, with no clear lift in final ranking quality over GPT alone.** After 20 trials, agents with outcome cards scored 0.08856 test NDCG@10 versus 0.08869 without references. They used 22.3% less CPU for their validation trials. This cost comparison initially excludes the work to create the cards.

Twenty fresh GPT-6.3 sessions wrote and tested PyTorch code for three recommendation model families on MovieLens 100K, Amazon Musical Instruments and Amazon Digital Music. Each condition had five sessions. Each session covered all nine tasks. Each task had four batches of five trials, including a common starting model. Agents saw validation scores before writing the next batch. No agent received test feedback.

![Mean validation curves and paired test differences](results/comparison.svg)

## Equal trial budget

| Reference available to GPT | Test NDCG@10 | Change vs no KB | Recall@10 | Mean best validation score | CPU seconds per search |
|---|---:|---:|---:|---:|---:|
| No KB | 0.08869 | Reference | 14.89% | 0.09021 | 21.13 |
| Raw repository files | 0.08496 | −4.21% | 14.30% | 0.08413 | 23.97 |
| Existing L1/L2/evidence graph | 0.08342 | −5.94% | 14.03% | 0.08199 | 21.74 |
| Graph plus measured outcomes | 0.08856 | −0.14% | 14.83% | 0.09222 | 16.42 |

The unedited starting models scored 0.03467 on test. The large gain across all arms shows the value of model development in this setup. Only the paired differences between reference conditions measure the KB's additional value.

### What the evidence supports

* **Existing graph vs no KB.** The graph scored lower in all five paired sessions. The mean test difference was −0.00527, with a paired bootstrap 95% interval of [−0.01054, −0.00089]. One session accounted for much of the gap.
* **Outcome cards vs existing graph.** Adding measurements improved test NDCG by 6.16% and mean running best validation score by 12.48%. Test scores increased in all five pairs. This combines access to explicit interventions and the results of 162 additional auxiliary fits. It does not establish that the graph format was responsible.
* **Outcome cards vs no KB.** The absolute test difference was −0.00013 [−0.00287, +0.00240]. Three sessions improved and two declined. The mean running best validation score increased 2.22%, but the fraction reaching 90% of the observed improvement fell from 91.1% to 84.4%. There is no consistent final accuracy or convergence win across metrics.

The intervals are conditional on these tasks. With only five paired agent runs, the smallest possible two-sided sign-flip p-value is 0.0625. Even the contrasts that moved in the same direction in all five runs cannot pass a 5% two-sided threshold. Treat these results as exploratory. See [run-level changes](results/run_effects.csv), [paired intervals](results/paired.csv) and [leave-one-dataset-out checks](results/leave_one_out.csv).

### Differences across tasks

| Model family | No KB | Raw files | Existing graph | Graph plus outcomes | Outcomes vs no KB |
|---|---:|---:|---:|---:|---:|
| GR, two-token retrieval | 0.08863 | 0.08451 | 0.08326 | 0.08883 | +0.23% |
| SLM, frozen MiniLM plus a learned ranker | 0.08845 | 0.08506 | 0.08355 | 0.08929 | +0.95% |
| DNN, collaborative MLP | 0.08900 | 0.08532 | 0.08346 | 0.08758 | −1.60% |

The outcome arm improved on MovieLens by 3.00% and lost 3.08% on Instruments and 1.92% on Music against no KB. The overall sign changes if one dataset is omitted. The auxiliary data included another MovieLens release. A new domain is needed before treating transfer to movies as reliable.

## What the agents did

The [no-KB agent in run 1](programs/J1/notes.md) independently found a useful combination of item transitions, grouped targets, title similarities and recency. The [outcome agent in run 2](programs/U2/notes.md) started from measured pair normalization, then adjusted direction, decay and smoothing. The [raw-source agent in run 5](programs/Q5/notes.md) replaced a dense calculation with embedding bags after hitting the CPU limit. These examples explain the search behavior. They do not isolate the causal effect of a single feature.

The [past experiment cards](results/outcome_graph.json) were created on MovieLens 1M and Amazon Patio. On those auxiliary datasets, adding normalized item-pair counts increased mean validation NDCG from 0.0370 to 0.1389 and from 0.0586 to 0.0731 respectively, compared with the same higher learning rate. The agents had to implement and test the ideas themselves. Strong agents also discovered related features without those measurements.

## Compute and verification

Across 45 searches per condition, no-KB agents used 951.0 CPU seconds. The outcome arm used 738.9 seconds. Its search CPU was lower in all five session groups. Replaying the 162 pilot fits cost 102.3 CPU seconds and exactly reproduced their scores. Charging that once to the outcome arm brings it to **841.2 CPU seconds, 11.5% lower** than no KB. At the observed 4.71-second saving per 20-trial task, the pilot fits would pay for themselves after approximately 22 searches. This estimate excludes language-model cost, title encoding, curation, storage and model serving. Agent generation time and total cost are unknown.

**Much of the performance came from inference features.** On a fresh validation seed, the outcome models already averaged 0.09853 before optimizing the neural weights. Five epochs raised that to 0.09966. The corresponding no-KB values were 0.09833 and 0.10077. These are hybrid recommenders using real training data at initialization. The result supports an experiment-selection claim. It cannot establish faster convergence of gradients on an identical architecture.

| Audit | Result |
|---|---|
| Search trials | 3,600 attempted, 3,566 valid, 27 timeouts and 7 late scores |
| Invalid slots | 3 no KB, 23 raw, 6 graph and 2 graph plus outcomes |
| Time cap sensitivity | Including the seven late results changed zero final winners |
| Reproduction | All 180 validation winners matched their archived NDCG and training losses on replay |
| Held-out fits | 900 winner refits and 45 unedited starter refits |
| Initialization check | 180 selected models and 9 starters, one fresh validation seed |

## Equal CPU budget

**Under a common search CPU cap, measured cards gave a promising but uncertain +2.31% test NDCG gain over no KB.** This was an exploratory analysis. The cap for each matched task and run was the shortest of its four search times, averaging 16.39 CPU seconds. It excludes the one-time pilot cost. We replayed each original sequence in order, then used the best validation candidate inside the cutoff. There were 98 changed choices and 490 additional test refits.

| Condition | Trials that fit on average | Mean CPU seconds used | Test NDCG@10 |
|---|---:|---:|---:|
| No KB | 15.22 | 15.77 | 0.08666 |
| Raw files | 12.98 | 15.66 | 0.07994 |
| Existing graph | 14.40 | 15.72 | 0.08159 |
| Graph plus outcomes | 19.91 | 16.28 | 0.08866 |

The outcome arm improved in five of five paired runs. The absolute difference was +0.00200 with a paired 95% interval of [−0.00057, +0.00436] and a two-sided sign-flip p-value of 0.0625. The result could reflect cheaper candidates and a larger number of completed trials. An explicit CPU budget might lead agents to choose different programs. A prospective replication is needed.

## How to use the KB

Treat the measured cards as a source of early experiments. Keep independent exploration available and let local validation decide. The experiments support an efficiency use case on these tasks. They do not justify a general promise of higher recommendation quality. A useful next test would give a fifth agent the same unstructured pilot log and compare it with the measured graph on a new domain.

I exported a [searchable validation case bank](results/cases.csv) with nine task questions, 36 playbooks and 180 program references. From this directory, try the following query.

```bash
python lessons.py --ask "Which GR programs worked on ml100k?"
```

These examples were produced after agent selection. They belong in future research on different tasks. Feeding them back into this evaluation would contaminate the comparison.

### Reproduction and audit files

* [Methods and commands](METHODS.md), [frozen study design](PLAN.md), [common agent task](TASK.md) and [agent submissions](programs/)
* [Validation trials](results/validation.jsonl.gz), [selection hashes](results/selection.json), [failed trials](results/errors.csv) and [winner replays](results/replay.csv)
* [Test refits](results/refits.jsonl.gz), [per-task results](results/summary.csv), [session results](results/task_runs.csv) and [initialization check](results/diagnostics.csv)
* [Measured CPU cost](results/cost.csv), [time-matched test results](results/cpu_summary.csv) and [time-matched intervals](results/cpu_paired.csv)
