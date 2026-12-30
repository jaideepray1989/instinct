# Ranking from an implementation catalogue

**The catalogue did not establish a statistically significant improvement over matched Max.** The mean difference was -0.031 Instinct points, with a paired task bootstrap 95% interval from -0.120 to 0.044. The two-sided exact Wilcoxon signed-rank p-value was 0.8125. The [prespecified](PLAN.md) Bonferroni adjustment for ten comparisons gave p = 1.

This comparison used the **14 original DNN and GR Hard Discovery tasks**. Both researchers used GPT-6.3 Astra with max reasoning, three new draws, six experiments per task and the same validation lock. The [supplemental transfer cohort](../operator_transfer/README.md) is separate. The tasks were familiar to the operator designers. Fresh draws and panels can assess performance on the fixed benchmark. They cannot establish generalization to unseen tasks.

## Results

Higher is better. The first three rows use three-draw means per task. Each draw row counts all 14 task pairs. Gains, wins and losses are relative to independent Max.

| Population | Independent Max | Catalogue + Max | Change | W / T / L |
| --- | ---: | ---: | ---: | ---: |
| ALL | 5.892 | 5.861 | -0.031 | 2 / 9 / 3 |
| DNN | 8.140 | 8.075 | -0.066 | 0 / 6 / 1 |
| GR | 3.644 | 3.646 | +0.003 | 2 / 3 / 2 |
| Draw 1 | 6.076 | 6.151 | +0.075 | 3 / 9 / 2 |
| Draw 2 | 5.660 | 5.575 | -0.085 | 1 / 11 / 2 |
| Draw 3 | 5.939 | 5.855 | -0.084 | 1 / 11 / 2 |

| Task | Independent Max | Catalogue + Max | Change | Draw W / T / L |
| --- | ---: | ---: | ---: | ---: |
| DNN · Catalog Center | -2.239 | -2.239 | 0.000 | 0 / 3 / 0 |
| DNN · Compatibility | 26.079 | 26.079 | 0.000 | 0 / 3 / 0 |
| DNN · Distinctiveness | 4.009 | 4.009 | 0.000 | 0 / 3 / 0 |
| DNN · Scarcity | 0.985 | 0.526 | -0.459 | 0 / 0 / 3 |
| DNN · Specialist | 7.510 | 7.510 | 0.000 | 0 / 3 / 0 |
| DNN · Substitutes | 14.625 | 14.625 | 0.000 | 0 / 3 / 0 |
| DNN · Veto | 6.014 | 6.014 | 0.000 | 0 / 3 / 0 |
| GR · Comeback | 3.660 | 3.660 | 0.000 | 0 / 3 / 0 |
| GR · Coupled Signals | 2.175 | 2.175 | 0.000 | 0 / 3 / 0 |
| GR · Follow Through | 2.586 | 2.678 | +0.092 | 1 / 2 / 0 |
| GR · Intent Blend | 10.568 | 10.490 | -0.078 | 2 / 0 / 1 |
| GR · Organic Click | 0.410 | 0.157 | -0.253 | 1 / 0 / 2 |
| GR · Price Fit | 4.801 | 5.059 | +0.259 | 1 / 2 / 0 |
| GR · Return Window | 1.304 | 1.304 | 0.000 | 0 / 3 / 0 |

## Which proposals were competitive?

| Stage | Independent Max | Catalogue + Max |
| --- | ---: | ---: |
| Proposals | 42 | 42 |
| Standalone models eligible | 42 | 40 |
| Residual models eligible | 42 | 42 |
| Reviews completed | 42 | 42 |
| Challengers trained in slot six | 23 | 29 |
| Challengers winning validation | 3 | 9 |

[Decisions and reviewer explanations](decisions.csv) · [All attempts](experiments.csv) · [14 task means](tasks.csv) · [42 paired scores](paired.csv) · [Panel measurements](panels.csv)

### Did the validation winners transfer?

The catalogue changed the finalist in 11 of 42 pairs, covering five tasks. The remaining 31 pairs selected the same program. Only five task differences enter the signed-rank test, so even unanimous gains would give a two-sided p-value of 2 / 2⁵ = 0.0625. The adjusted threshold needs at least nine nonzero task differences. Further refits of identical finalists cannot solve this problem.

The 29 catalogue challengers trained in the sixth slot represented 13 distinct programs. Their nine validation wins came from four distinct programs. In those nine comparisons the catalogue beat matched Max on the private score three times and lost six times. All three tasks with a catalogue validation winner averaged a loss. Both task-level gains came from **retaining a previous model**. In draw one of Follow Through and Price Fit, Max moved to its sixth backup and the catalogue workflow kept edit four or five. The other two draws tied in both tasks.

* **DNN Scarcity** asked when a leading attribute has few substitutes. Both workflows kept the slate model and added a residual. In the first draw, the catalogue used Deep Sets to compare an item with its rivals and separated positive and negative margins. The independent proposal also modeled extra leads on other attributes. They improved validation NDCG@10 by 0.000227 and 0.002725 respectively. Max led by 0.364 Instinct points on the private panels and also won the other two draws.
* **GR Organic Click** asked how much of a visit reflected genuine interest given its placement. In draw two, a small shared network adjusted dwell for exposure and satisfaction. It beat edit five on both validation seeds by an average of 0.000950 NDCG@10. It scored 0.930 on the private panels against 2.005 for the earlier model retained by Max. This example shows the risk of relying on small, consistent validation gains.

Keep this option experimental. The useful development targets are more distinct, competitive implementations and stronger evidence that validation improvements transfer. The experiment cannot identify a causal effect of retrieval alone.

[Per-seed validation differences](validation.csv) · [Model sizes and digests for tie-breaking](sizes.csv). Edit zero denotes the supplied incumbent. Validation deltas use NDCG@10 units. The primary score uses Instinct points.

## Design

The [researcher](../../evidence_blocks/catalogue.py) asks about both opening plans and lists compatible pairs of source records in its query. The full memory snapshot contains 700 mechanism records as well as papers, engineering posts and experiment history. The researcher may use only the seven DNN or eight GR implementations available for the public input layout. It can adapt one mechanism only after reflection retains the reviewed primary anchor and the operator record. The implementation is local to the agent. Its typed choices and dual source checks limit unsupported transfers. Automatic [preflight checks](probes.csv) cover both attachment modes on every compatible task. The search uses no task ID lookup. See the [integration guide](../../../../docs/ranked-memory.md#tell-the-researcher-which-mechanisms-it-can-implement).

The independent arm receives the same opening plans, public examples and validation feedback. It writes a new challenger from scratch. Each arm may propose a standalone program and a zero-start residual. A separate relevance reviewer screens actual code before ranking. The ranking reviewer sees anonymized labels, the leader after four experiments, the fifth proposal and the backup. Code style can reveal origin. The highest-ranked option is used, including close calls. The reviewer can abstain. The first five experiments are identical within each pair.

The protocols match challenger slots and training budgets. The catalogue adds retrieval and reflection, and requires prior implementation work. The contrast measures the resulting workflows together. All three draws retained the same sources within each problem. A one-to-one match between the exposed implementations and task needs can reduce diversity, even when the plans and reviewers differ. High admission here is not an independent retrieval accuracy estimate.

## Statistical checks

All 84 sessions were locked before new evaluation panels were generated. Two paired panels per draw and three refits per panel produced 168 panel measurements. The score is 100 times the worse of the two normalized headroom gains. A severe regression scores −100. Identical validation fits are shared only on matching task, protocol, program and seeds. The 42 pairs are collapsed to 14 task differences. Zero differences drop out of signed ranks. Absolute ties receive midranks. The interval uses 100,000 paired bootstrap resamples of tasks. Independence and symmetry are assumptions. Task families and shared model weights can induce correlations.

The [primary table](primary.csv) contains the raw and adjusted p-values. The correction includes nine earlier comparisons. Family and draw results and [leave-one-out changes](sensitivity.csv) are descriptive. No task, researcher response or panel was dropped for its outcome.

From the repository root, the commands below check the locks, panel calculations and exact test using the standard library. Install NumPy to reproduce the bootstrap interval too.

```bash
python -m examples.researchers.results.catalogue_ranked.verify
python -m unittest discover -s tests -p 'test_catalogue_results.py'
```

The accompanying study archive contains all requests, model responses, validation logs, commitments, code and evaluation receipts for offline replay. Private examples and seeds stay with the evaluator.
