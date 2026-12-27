# Results and verification

Choose the result that matches your decision. A trained architecture, a proposal with a documented winner and a retrieved code excerpt answer different questions. Keep their scores separate.

## Architecture experiments

| Question | Observed result | Evidence |
|---|---|---|
| Should a memory idea replace an independent draft? | With a margin for uncertainty, memory replaced 134 drafts across five orders. It confirmed 29.2 improvements per 50 tasks against 30 for plain Max. Only one task differed. | [Unified selection](../results/unified/README.md) · [Decision log](../results/unified/decisions.csv) |
| Does learning from prior applications improve ranking? | Over five orders of 50 tasks the evidence gate averaged 27.8 confirmations and every utility variant averaged 27.6. All six policies covered 125/200 plans with shared drafts. | [Ranking study](../results/utility/README.md) · [Learning curve](../results/utility/learning-curve.svg) |
| Does memory rescue missed improvements? | In 50 Hard Discovery tasks, existing evidence-gated memory confirmed 29 improvements. Independent generation confirmed 28, complementary generation 27 and plain Max 25. | [Four-policy study](../results/complementary/README.md) · [CSV](../results/complementary/discovery.csv) |
| Does reflection break a plateau? | Across 30 tasks in three orders, Astra High with combined reflection confirmed 45/90 breaks on the primary pack. Plain High confirmed 44. Literature-only High confirmed 47. | [Paired results and replication](../benchmark/combined/RESULTS.md) |
| How strong is a simple control? | A historical random search improved 79 of 100 starter models on the original three suites. These pilot labels used earlier rules. | [Control results](../benchmark/autoresearch/README.md#what-the-control-achieved) · [Current baselines](../benchmark/autoresearch/BASELINES.md) |

The [Hard Discovery profile](../benchmark/autoresearch/SCORING.md#hard-discovery) asks for improvement over an incumbent on validation and two independent test workloads. Read the per-task outcomes alongside the aggregate. A high mean can come from a handful of large gains. These small CPU experiments do not predict a production system's accuracy, latency or training cost.

## Research plans and retrieval

* **Plans.** In a 200-case subset of the [205 proposal cases](../benchmark/proposals/cases/README.md), the five original ideas covered 146 documented winners. Existing memory added one. [Plan outcomes](../results/complementary/plans.csv) show which prompts changed. The archive cannot determine whether a previously untested idea would work.
* **Retrieval.** On 100 questions, combined code and playbook search found all required excerpts in the first three hits 83 times. Code search alone succeeded 66 times. [Results by repository](../results/README.md) include the more challenging public issue subset.

## Reproduce a table

Use the repository root or the extracted source bundle. The following commands run without an API key and require only Python 3.10+.

```bash
python -m scripts.scorecard
python -m scripts.scorecard --json
python -m scripts.utility_scorecard
python -m scripts.unified_scorecard
python benchmark/proposals/oss/bench.py validate
python -m modelgrove impact
```

With the [CPU dependencies](quickstart.md#train-and-score-a-model), check saved validation choices and refit scores in all three policy comparisons, the architecture archive and the three-arm reflection study.

```bash
python -m scripts.scorecard --verify
python -m scripts.utility_scorecard --verify
python -m scripts.unified_scorecard --verify
python -m benchmark.autoresearch.report --check
python -m benchmark.combined.report --check
```

Verification recomputes scores from saved evidence. [A fresh evaluation](evaluation.md) requires new model proposals, separate test workloads and independent locks. Results can change. When publishing a comparison, identify the exact revision, input panel, model settings, costs, exceptions and reused observations.
