# Scoring architecture improvements

Use the [protocol](PROTOCOL.md), [threshold settings](configs/scoring.json) and [policy runner](BASELINES.md) together. The scorer records a digest of the rule implementation and settings in new sessions and assessments. Compare runs under the same rules. Existing pilot receipts and measurements are historical.

## Hard Discovery

New Discovery sessions compare an open PyTorch submission to a stronger incumbent at trial 2. The participant gets six further trials. Invalid and duplicate edits count against this budget. At least one valid proposal is required. The default lock picks the best eligible validation result and can retain the incumbent for zero points. The original starter at trial 1 is reserved for comparison.

A **confirmed** result must satisfy all three requirements in [the hard profile](configs/discovery.json).

1. On the mean of the two validation fits and separately on each of two held-out packs, reduce NLL or RMSE by at least 3% relative to the incumbent, or increase NDCG@10 by at least 0.005 absolute.
2. Win at least two of three paired refits on **each** pack. Each pair shares the training seed and test workload. The evaluator rejects repeated pack identities, equal input tensors or reuse of a refit seed between packs.
3. Avoid any severe regression. If any individual held-out refit doubles the incumbent loss or RMSE or loses 0.10 or more in NDCG, the submission fails and scores −100.

**Points** measure the size of the change separately from the pass threshold. Convert each pack mean to error, using loss or RMSE directly and `1 − NDCG` for retrieval. If the incumbent has error `a` and the submission has error `b`, the pack score is `100 × (a − b) / max(a, b, 1e-9)`. Use the lower of the two pack scores, subject to the severe regression rule. A drop in RMSE from 0.20 to 0.16 closes 20% of the remaining error. If the other pack improves from 0.20 to 0.18, the final score is 10. Report the mean across assigned tasks, including failures and retained incumbents.

The stricter `supported` flag requires confirmation and a paired 95% Student lower bound reaching the practical threshold on both packs. Record `points_per_edit`, attempted edits, invalid edits, model size ratio and validation CPU time alongside the score. Time covers completed edit fits and excludes the fixed history, aborted fits and researcher inference. Efficiency is descriptive because machine speed varies. Inspect [the calibration study](DISCOVERY.md) for limitations.

## Other suites and classic Discovery

Use the starter as the reference for a fresh search and the locked incumbent for a continuation. Report the raw measurements even on a loss. Check `assessment.confirmed` for a practical gain and `assessment.supported` for the stricter interval criterion.

| Goal | Required on validation **and** paired refits |
|---|---|
| Accuracy or NDCG@10 | Increase by at least 0.002 absolute and win a majority of refit pairs. |
| Log loss or RMSE | Reduce by at least 1% of the reference mean, with a 1e-9 absolute floor, and win a majority of refit pairs. |
| Model elements | Reduce parameter plus registered buffer count by at least 1% of the reference size. Satisfy every quality gate. |

For compression, mean accuracy or NDCG may decrease by at most 0.02 absolute. Mean loss or RMSE may increase by at most 5% relative. Compare against the starter **and** the incumbent independently on both splits. A failed quality gate gives no size credit. Report the saving relative to starter size, even when the improvement starts at the incumbent. The validation filter rejects new ineligible trials before selection. Historical prefixes remain intact.

The interval uses paired, direction-adjusted quality differences. Each pack has three refit seeds per model, except Interactions which has 24 per arm. The two-sided 95% Student interval describes variation across initializations on one workload. For quality, support requires its lower bound to reach the practical threshold. For compression, both paired quality margins (gain plus tolerated deterioration per seed) must have nonnegative lower bounds. A three-seed interval can be very wide. It does not capture workload uncertainty or correct for multiple comparisons. Use independent rounds and paired comparisons by task and source family for general claims. The thresholds are configurable research defaults, not calibrated production requirements.

## Interaction forecasts

[Interactions](RESEARCH.md#interactions) requires all four arms and two private workloads. For each matched seed, compute AB − A − B + base on a higher-is-better scale. Use the starter mean of that pack to set the practical margin. The full 95% paired interval must fall at or above the positive margin for synergy, at or below the negative margin for antagonism, or strictly between them for additivity.

Both packs must support the same category. Otherwise the forecast remains unresolved, even when both means suggest the same category. Report correct predictions over resolved cases and the count resolved over all assigned cases. Keep the selected architecture's gain in a separate column. A single pack's point estimate is descriptive.

## Share of the reference gain

Beating the starter is often easy. In Architecture Search, Transfer and Plateau the score file therefore also compares your model with a [reference design](PROTOCOL.md#reference-designs), the best validation result among all settings of the task. The evaluator retrains the reference on the same seeds and test data as your model.

| Field in `reference` | Meaning |
|---|---|
| `share` | Your gain over the starter divided by the reference's gain, limited to 0–1. A failed quality gate scores 0. |
| `matched` | Your model passes the quality gate and is at least as good as the reference, within the practical threshold in the table above. |
| `beaten` | Your model improves on the reference by a practical margin on validation and test. Only a reviewed custom model can do this, because no menu setting has a better validation result than the reference. |
| `scores`, `elements` | The reference's three test scores and its size. |

`share` and `matched` are empty when the reference has no practical gain on the test set, because there is no distance to measure. Leave those tasks out of averages. Read `matched` next to `share`. A model can reach 95% of the gain and still miss the best design.

The reference is the best setting on the menu for two validation seeds. It is not the best possible model, and a custom model can go further.

## Why both references matter

On the shared-TV pilot, a 430-element model improved on the starter's held-out NDCG (0.35901 to 0.38519) but lost much of the 1,151-element incumbent's 0.72246. On motor inertia, reducing 425 elements to 361 raised RMSE from 0.10131 to 0.19046, despite beating the starter's 0.22654. Both fail the incumbent gate. The historical screen allowed these choices. A development sweep found no smaller motor-inertia grid model meeting the new validation criteria. Treat this continuation as a negative control in choice-only runs and report open-code runs separately.

## Resource diagnostics

Add `--profile` to `score` to measure the reference and selection in the same process. The [profiler](resources.py) reports CPU inference timing, dispersion, parameter and buffer storage, and the largest observed module output. The latter is a proxy, not peak process memory. The Pareto comparison is descriptive. Run on the same hardware and do not infer latency from element counts. See [regression tests](../../tests/test_autoresearch_scoring.py).
