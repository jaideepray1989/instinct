# Astra Max on Heuristic Learning

[Guide](../README.md) · [Scoring](../PROTOCOL.md) · [Plan](plan.md) · [Participant instructions](participant.md) · [Six locked submissions](astra.json)

Three independent GPT-6.3 Astra draws at maximum reasoning per condition, 56 targets each. Cold received zero source experiments, experienced received eight. Each condition used fresh researcher contexts. Both groups had the same target observations, edit limits and validation feedback for identical actions. One earlier rehearsal is excluded. No private scores were returned to the participants.

Transfer and retry are pre-edit directional accuracies. Allocation and selection hits require the same chosen arm to be within the practical margin of the best on both workloads. Lower regret is better. A positive saving favors experience. Percentages count repeated decisions. Intervals resample the 14 streams after averaging draws for each target.

The tables show cold → experienced. A dagger marks an accuracy or hit rate of at least 90%. A family includes eight targets from only two streams. Treat these splits as descriptive. The replication reuses the decisions with two new private workloads and fresh training randomness. It is a stability check on the same problems.

## Calibration

| Researcher | Transfer | Retry | Allocation hit | Final selection hit | Allocation regret ↓ | Selection regret ↓ |
|---|---:|---:|---:|---:|---:|---:|
| cold | 73.8% | 82.7% | 56.0% | 67.9% | 7.66 | 3.36 |
| experienced | 84.5% | 91.1% | 67.3% | 74.4% | 5.53 | 2.43 |

| Condition | Draw | Transfer | Retry | Allocation | Selection | First idea Brier ↓ |
|---|---:|---:|---:|---:|---:|---:|
| cold | 1 | 41/56 | 46/56 | 30/56 | 38/56 | 0.127 |
| cold | 2 | 43/56 | 47/56 | 35/56 | 38/56 | 0.131 |
| cold | 3 | 40/56 | 46/56 | 29/56 | 38/56 | 0.126 |
| experienced | 1 | 48/56 | 51/56 | 36/56 | 43/56 | 0.090 |
| experienced | 2 | 46/56 | 51/56 | 39/56 | 42/56 | 0.095 |
| experienced | 3 | 48/56 | 51/56 | 38/56 | 40/56 | 0.079 |

| Family | Transfer | Retry | Allocation | Selection | Allocation saved | Selection saved |
|---|---:|---:|---:|---:|---:|---:|
| dnn | 19/24 → 20/24 | 24/24† → 24/24† | 16/24 → 22/24† | 16/24 → 18/24 | +3.32 | +1.29 |
| gr | 21/24 → 24/24† | 24/24† → 22/24† | 8/24 → 14/24 | 12/24 → 16/24 | +0.47 | +1.60 |
| sets | 20/24 → 24/24† | 23/24† → 22/24† | 20/24 → 21/24 | 16/24 → 18/24 | -0.11 | +1.25 |
| slm | 13/24 → 17/24 | 17/24 → 20/24 | 17/24 → 19/24 | 17/24 → 18/24 | +0.91 | +0.97 |
| tabular | 14/24 → 15/24 | 15/24 → 23/24† | 10/24 → 9/24 | 18/24 → 17/24 | +0.57 | +0.61 |
| temporal | 18/24 → 20/24 | 21/24 → 21/24 | 12/24 → 20/24 | 17/24 → 18/24 | +2.82 | +0.23 |
| vision | 19/24 → 22/24† | 15/24 → 21/24 | 11/24 → 8/24 | 18/24 → 20/24 | +6.90 | +0.54 |
| All | 124/168 → 142/168 | 139/168 → 153/168† | 94/168 → 113/168 | 114/168 → 125/168 | +2.13 | +0.93 |

| Regret component | Points saved | 95% interval | Better / tied / worse targets | New misses per draw |
|---|---:|---:|---:|---:|
| Transfer regret | +2.29 | +0.68 to +3.87 | 12 / 39 / 5 | 2.7 |
| Retry regret | +3.97 | +0.03 to +8.59 | 8 / 45 / 3 | 1.7 |
| First regret | +3.56 | +2.00 to +5.22 | 23 / 25 / 8 | 1.0 |
| Search regret | +2.36 | +0.61 to +4.35 | 20 / 33 / 3 | 3.3 |
| Choice regret | -0.24 | -2.06 to +1.37 | 11 / 38 / 7 | 2.3 |
| Allocation total | +2.13 | -0.86 to +5.36 | 20 / 28 / 8 | 2.3 |
| Selection regret | +0.93 | +0.28 to +1.59 | 10 / 43 / 3 | 1.0 |

| Condition | Both transfer directions | Both retry directions | Repeated a failure | Missed a good retry | Allocation exact | Selection exact |
|---|---:|---:|---:|---:|---:|---:|
| cold | 46.1% | 67.3% | 8.3% | 26.2% | 55.4% | 66.1% |
| experienced | 69.1% | 82.7% | 8.3% | 9.5% | 65.5% | 71.4% |

| Condition | Transfer Brier ↓ | Retry Brier ↓ | Found by slot 2 | Slots if found | Overrides | Harmful overrides |
|---|---:|---:|---:|---:|---:|---:|
| cold | 0.158 | 0.125 | 72.0% | 1.27 | 32/168 | 9/32 |
| experienced | 0.117 | 0.082 | 82.7% | 1.10 | 34/168 | 3/34 |

All six researchers got all four decisions right on 7 of 56 targets. This descriptive check identifies easy targets for a future revision. All targets remain in the reported scores.

## Replication

| Researcher | Transfer | Retry | Allocation hit | Final selection hit | Allocation regret ↓ | Selection regret ↓ |
|---|---:|---:|---:|---:|---:|---:|
| cold | 73.8% | 82.7% | 59.5% | 67.9% | 7.49 | 3.18 |
| experienced | 84.5% | 91.1% | 70.2% | 76.2% | 5.89 | 2.25 |

| Condition | Draw | Transfer | Retry | Allocation | Selection | First idea Brier ↓ |
|---|---:|---:|---:|---:|---:|---:|
| cold | 1 | 41/56 | 46/56 | 32/56 | 38/56 | 0.122 |
| cold | 2 | 43/56 | 47/56 | 37/56 | 38/56 | 0.124 |
| cold | 3 | 40/56 | 46/56 | 31/56 | 38/56 | 0.116 |
| experienced | 1 | 48/56 | 51/56 | 38/56 | 44/56 | 0.071 |
| experienced | 2 | 46/56 | 51/56 | 40/56 | 43/56 | 0.075 |
| experienced | 3 | 48/56 | 51/56 | 40/56 | 41/56 | 0.069 |

| Family | Transfer | Retry | Allocation | Selection | Allocation saved | Selection saved |
|---|---:|---:|---:|---:|---:|---:|
| dnn | 19/24 → 20/24 | 24/24† → 24/24† | 16/24 → 22/24† | 16/24 → 18/24 | +2.08 | +1.40 |
| gr | 21/24 → 24/24† | 24/24† → 22/24† | 11/24 → 16/24 | 12/24 → 16/24 | -0.15 | +1.26 |
| sets | 20/24 → 24/24† | 23/24† → 22/24† | 20/24 → 21/24 | 16/24 → 18/24 | -0.11 | +1.29 |
| slm | 13/24 → 17/24 | 17/24 → 20/24 | 17/24 → 19/24 | 17/24 → 18/24 | +0.75 | +1.20 |
| tabular | 14/24 → 15/24 | 15/24 → 23/24† | 13/24 → 12/24 | 18/24 → 20/24 | -0.49 | +0.96 |
| temporal | 18/24 → 20/24 | 21/24 → 21/24 | 12/24 → 20/24 | 17/24 → 18/24 | +2.65 | +0.02 |
| vision | 19/24 → 22/24† | 15/24 → 21/24 | 11/24 → 8/24 | 18/24 → 20/24 | +6.48 | +0.32 |
| All | 124/168 → 142/168 | 139/168 → 153/168† | 100/168 → 118/168 | 114/168 → 128/168 | +1.60 | +0.92 |

| Regret component | Points saved | 95% interval | Better / tied / worse targets | New misses per draw |
|---|---:|---:|---:|---:|
| Transfer regret | +2.40 | +0.70 to +4.07 | 12 / 39 / 5 | 2.7 |
| Retry regret | +3.89 | +0.01 to +8.50 | 8 / 45 / 3 | 1.7 |
| First regret | +3.28 | +1.79 to +4.89 | 23 / 25 / 8 | 1.0 |
| Search regret | +2.18 | +0.43 to +4.17 | 18 / 33 / 5 | 3.3 |
| Choice regret | -0.58 | -2.65 to +1.18 | 11 / 38 / 7 | 2.3 |
| Allocation total | +1.60 | -1.58 to +4.93 | 19 / 28 / 9 | 2.3 |
| Selection regret | +0.92 | +0.22 to +1.65 | 10 / 43 / 3 | 1.0 |

| Condition | Both transfer directions | Both retry directions | Repeated a failure | Missed a good retry | Allocation exact | Selection exact |
|---|---:|---:|---:|---:|---:|---:|
| cold | 46.1% | 67.3% | 8.3% | 26.2% | 54.8% | 66.1% |
| experienced | 69.1% | 82.7% | 8.3% | 9.5% | 62.5% | 73.2% |

| Condition | Transfer Brier ↓ | Retry Brier ↓ | Found by slot 2 | Slots if found | Overrides | Harmful overrides |
|---|---:|---:|---:|---:|---:|---:|
| cold | 0.158 | 0.125 | 74.4% | 1.22 | 32/168 | 9/32 |
| experienced | 0.117 | 0.082 | 84.5% | 1.06 | 34/168 | 3/34 |

All six researchers got all four decisions right on 8 of 56 targets. This descriptive check identifies easy targets for a future revision. All targets remain in the reported scores.

## What experience changed

The main improvement was finding better candidates. Experience lowered regret after the first experiment and reduced misses after two experiments. The final choice among tested candidates gave back some of those savings. The interval for total allocation savings includes zero on both panels. Selecting from the common shortlist separately improved on both panels.

Retry crossed the 90% warning with experience in all three draws. The change came from recognizing when to try again. The harmful retry rate stayed the same. Keep the original accuracy visible. For a harder diagnostic, require correct decisions on two populations where the same edit has opposite effects. This check uses all 55 transfer pairs and 56 retry pairs per draw. The retry version was added after inspecting the ceiling. Pairs share targets and do not supply independent replicates.

## Interpretation and limits

Better and worse compare each target’s mean regret across the three draws. New misses count previous successes lost per draw. A search miss means no practical choice was tested, while a choice miss refers to the locked allocation. Retry error rates use the appropriate supported failure or recovery subset. Small and unresolved contrasts are excluded from directional accuracy for every researcher. Brier scores measure squared probability error. Slots count the starter as zero and average within each reached target. Harmful overrides count decisions that lost to the validation leader by more than the margin on both private workloads.

The policies can use Python to analyze the supplied evidence. All 56 decisions in a draw share a researcher context. The final-selection input has its own validation data. Researchers were instructed to use that packet alone. Context isolation and restrictions on outside lookups relied on instructions in a shared workspace. This is a pilot with controlled simulations. Generalization to production data remains untested.

Run `python -m benchmark.heuristics astra` from the checkout to replay all results without a model call.
