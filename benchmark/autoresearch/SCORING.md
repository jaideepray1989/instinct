# Scoring architecture improvements

Use the [protocol](PROTOCOL.md), [threshold settings](configs/scoring.json) and [policy runner](BASELINES.md) together. The scorer records a digest of the rule implementation and settings in new sessions and assessments. Compare runs under the same rules. Existing pilot receipts and measurements are historical.

## What earns credit

Use the starter as the reference for a fresh search and the locked incumbent for a continuation. Report the raw measurements even on a loss. Check `assessment.confirmed` for a practical gain and `assessment.supported` for the stricter interval criterion.

| Goal | Required on validation **and** paired refits |
|---|---|
| Accuracy or NDCG@10 | Increase by at least 0.002 absolute and win a majority of refit pairs. |
| Log loss or RMSE | Reduce by at least 1% of the reference mean, with a 1e-9 absolute floor, and win a majority of refit pairs. |
| Model elements | Reduce parameter plus registered buffer count by at least 1% of the reference size. Satisfy every quality gate. |

For compression, mean accuracy or NDCG may decrease by at most 0.02 absolute. Mean loss or RMSE may increase by at most 5% relative. Compare against the starter **and** the incumbent independently on both splits. A failed quality gate gives no size credit. Report the saving relative to starter size, even when the improvement starts at the incumbent. The validation filter rejects new ineligible trials before selection. Historical prefixes remain intact.

The interval uses paired, direction-adjusted quality differences on the same three refit seeds. The two-sided 95% Student interval describes variation across initializations on one workload. For quality, support requires its lower bound to reach the practical threshold. For compression, both paired quality margins (gain plus tolerated deterioration per seed) must have nonnegative lower bounds. A three-seed interval can be very wide. It does not capture workload uncertainty or correct for multiple comparisons. Use independent rounds and paired comparisons by task and source family for general claims. The thresholds are configurable research defaults, not calibrated production requirements.

## Why both references matter

On the shared-TV pilot, a 430-element model improved on the starter's held-out NDCG (0.35901 to 0.38519) but lost much of the 1,151-element incumbent's 0.72246. On motor inertia, reducing 425 elements to 361 raised RMSE from 0.10131 to 0.19046, despite beating the starter's 0.22654. Both fail the incumbent gate. The historical screen allowed these choices. A development sweep found no smaller motor-inertia grid model meeting the new validation criteria. Treat this continuation as a negative control in choice-only runs and report open-code runs separately.

## Resource diagnostics

Add `--profile` to `score` to measure the reference and selection in the same process. The [profiler](resources.py) reports CPU inference timing, dispersion, parameter and buffer storage, and the largest observed module output. The latter is a proxy, not peak process memory. The Pareto comparison is descriptive. Run on the same hardware and do not infer latency from element counts. See [regression tests](../../tests/test_autoresearch_scoring.py).
